//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once.
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another. On an RX 7900 XTX an allocation takes about 310 microseconds
//! whatever its size, on one thread (`texture::allocation_costs`), and a
//! texture cut from a block 6: the pass that makes the textures shaders
//! pick by index (`draw.rs` `heap_textures`) got through 350-500 of the
//! 24,000 queued when the world loads in each of its 250 ms turns, some
//! forty seconds of a world without its textures.
//! `VICTORY_TEXTURE_POOL=0` makes every one an allocation of its own again.
//!
//! A piece given back is used again only two seconds later (nothing the card
//! was told before that is still running: Windows resets a card that takes
//! that long over one submission), and by then no list names it (the owners' rule, as for allocations of their own): a
//! texture's piece comes back when the last reference to the host texture
//! goes (an object of ours the texture holds says so), a staging buffer's
//! when the last list that recorded its copy is reset.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::{LazyLock, Mutex};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Bytes of a block; pieces of more than half of one are not pooled (with
/// blocks made ahead, [`ahead`]: of more than one).
const BLOCK: u64 = 64 << 20;
/// Smaller block size for `SMALL` (4 KiB-aligned textures <= 64 KiB) under
/// `VICTORY_VRAM_TIGHT=1`: 16 MiB instead of 64 MiB (4x finer reclamation
/// granularity and 4x smaller first-upload growth near the 8 GB budget).
const SMALL_BLOCK_TIGHT: u64 = 16 << 20;

fn small_block_bytes_for(tight: bool) -> u64 {
    if tight { SMALL_BLOCK_TIGHT } else { BLOCK }
}

fn small_block_bytes() -> u64 {
    small_block_bytes_for(crate::residency::vram_tight())
}
/// Blocks with nothing in them that are kept.
const SPARE: usize = 2;
/// The same while the card has room ([`room`]): 4 GiB of them.
const SPARE_KEPT: usize = 64;
/// The same of blocks of staging buffers, which are the PC's memory: run
/// crash-1 held 5.2 GB of them.
const STAGING_KEPT: usize = 8;
/// How many are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);
/// Independent limits for [`STAGING`] and for [`UPLOADS`] and [`SHARED`]
/// when [`staging_own`] is enabled.
static STAGING_SPARES: AtomicUsize = AtomicUsize::new(SPARE);
static BUFFER_SPARES: AtomicUsize = AtomicUsize::new(SPARE);

/// Whether the pools of the PC's memory (staging, upload and shared blocks)
/// keep empty blocks by a line of their own (`VICTORY_STAGING_OWN=1`; off by
/// default), as upstream e60ec469 does, and the submissions' send spares are
/// trimmed to a 16 MiB floor under memory pressure (upstream 158d3177's
/// `send::trim`).
///
/// Without it, [`room`] holds staging at one empty block under pressure or
/// with the PC's memory low, but every piece taken or given after reads the
/// texture line ([`SPARES`]: 2, or 64 while the card has room, capped at 8
/// for staging and 2 for buffers) and keeps empty blocks past that one
/// until the next second's sweep. With it, the line [`room`] sets
/// ([`host_spares`]) holds on that path too: 0 while commit is critical, 1
/// under pressure or with the PC's memory low (buffers included), else at
/// most 8 staging blocks and 2 of buffers. Not measured yet; the expected
/// saving is bounded (up to 7 staging blocks of 64 MiB in bursts, and the
/// send spares down from up to 768 MiB to 16 MiB under pressure), the cost
/// more blocks made again after a burst.
pub(crate) fn staging_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STAGING_OWN").is_some_and(|v| v == "1"))
}

/// Sets how many empty blocks stay, by the card's memory (budget and use):
/// [`SPARE_KEPT`] below 85 % ([`crate::host::keep_freed`]), else [`SPARE`].
/// Asked once a second.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    let pressure = crate::residency::pressured();
    let host_low = crate::residency::host_room_low();
    let tight = crate::residency::vram_tight();
    let (limit, small_limit) = if tight {
        let room_line = memory.map_or(0, |[budget, ..]| crate::resource::room_line(budget));
        spares_tight(memory, crate::host::keep_freed() && !pressure && !host_low, room_line, explicit_spare_blocks())
    } else {
        let l = if host_low { SPARE } else { spares(memory, crate::host::keep_freed() && !pressure) };
        (l, l)
    };
    SPARES.store(limit, Ordering::Relaxed);
    // Publish independent limits before trying the pool locks, even for busy pools.
    let own = if staging_own() {
        let (staging, buffers) = host_spares(limit, pressure, host_low, crate::residency::critical_commit());
        STAGING_SPARES.store(staging, Ordering::Relaxed);
        BUFFER_SPARES.store(buffers, Ordering::Relaxed);
        Some((staging, buffers))
    } else {
        None
    };
    let tick = now();
    let critical = crate::residency::critical_commit();
    let tex_over = memory.is_some_and(|[budget, used, ..]| {
        let line = crate::resource::room_line(budget);
        line > 0 && used >= line
    });
    // Pace empty-block destruction on the background sweep thread so freeing
    // several 64 MiB D3D12 heaps at once does not stall WDDM VidMm / MakeResident
    // for 60-300 ms; under critical commit, drop all immediately.
    let (max_64m, max_small) = room_drop_caps(critical, tex_over);
    // A full pool can become idle while another subsystem needs the VRAM.
    // A busy allocator observes the new limit on its next allocation or tick.
    // Evicted blocks are ALWAYS dropped outside the pool lock and paced one
    // heap at a time on the sweep thread.
    let gone = if let Ok(mut pool) = TEXTURES.try_lock() {
        pool.reclaim_taking(tick, limit, true, max_64m)
    } else {
        crate::host::sweeper::skipped();
        Vec::new()
    };
    crate::host::sweeper::drop_paced("the blocks' room", gone, 1);
    // (Only with the small textures apart: as before otherwise.)
    if small_apart() {
        let gone = if let Ok(mut pool) = SMALL.try_lock() {
            pool.reclaim_taking(tick, small_limit, true, max_small)
        } else {
            crate::host::sweeper::skipped();
            Vec::new()
        };
        crate::host::sweeper::drop_paced("the blocks' room", gone, 1);
    }
    let gone = if let Ok(mut pool) = STAGING.try_lock() {
        let staging_limit = if let Some((staging, _)) = own {
            staging
        } else if critical {
            0
        } else if pressure || host_low {
            1
        } else {
            limit
        };
        pool.reclaim_taking(tick, staging_limit, true, max_64m)
    } else {
        crate::host::sweeper::skipped();
        Vec::new()
    };
    crate::host::sweeper::drop_paced("the blocks' room", gone, 1);
    let buffers_limit = if let Some((_, buffers)) = own {
        buffers
    } else if critical {
        0
    } else if pressure {
        1
    } else {
        BUFFERS_KEPT
    };
    for buffers in [&UPLOADS, &SHARED] {
        let gone = if let Ok(mut pool) = buffers.try_lock() {
            pool.reclaim_taking(tick, buffers_limit, true, max_64m)
        } else {
            crate::host::sweeper::skipped();
            Vec::new()
        };
        crate::host::sweeper::drop_paced("the blocks' room", gone, 1);
    }
    if stats_on() {
        static ASKED: AtomicU64 = AtomicU64::new(0);
        if ASKED.fetch_add(1, Ordering::Relaxed).is_multiple_of(5) {
            stats();
        }
    }
}

/// Maximum empty blocks dropped per 1-second sweep pass `(64 MiB pools, 16 MiB small)`:
/// unlimited under critical commit; otherwise paced to avoid multi-heap WDDM stalls.
fn room_drop_caps(critical: bool, tex_over_line: bool) -> (usize, usize) {
    if critical {
        (usize::MAX, usize::MAX)
    } else if tex_over_line {
        (2, 2)
    } else {
        (1, 2)
    }
}

/// The empty blocks [`STAGING`] and the buffer pools keep with
/// [`staging_own`] (upstream e60ec469's `host_spares`): none while commit is
/// critical, one under pressure or with the PC's memory low, else the
/// texture line capped at [`STAGING_KEPT`], and [`BUFFERS_KEPT`]. No live
/// piece and none still resting is affected.
fn host_spares(texture_limit: usize, pressure: bool, host_low: bool, critical: bool) -> (usize, usize) {
    if critical {
        (0, 0)
    } else if pressure || host_low {
        (1, 1)
    } else {
        (texture_limit.min(STAGING_KEPT), BUFFERS_KEPT)
    }
}

fn spares(memory: Option<[u64; 4]>, keep: bool) -> usize {
    match memory {
        Some([budget, used, ..]) if keep && u128::from(used) * 100 < u128::from(budget) * 85 => spare_kept(),
        _ => SPARE,
    }
}

/// Empty-block limits `(textures, small)` under `VICTORY_VRAM_TIGHT=1`:
/// aligns the threshold to `min(room_line, 85%) - 5%` so `CARD8` (80% room line)
/// does not hoard empty 64 MiB blocks in the 75–85% band, and drops empty blocks
/// to `(1, 0)` (64 MiB max vs 256 MiB) once VRAM approaches or exceeds `room_line`.
fn explicit_spare_blocks() -> Option<usize> {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_SPARE_BLOCKS").ok().and_then(|v| v.trim().parse::<usize>().ok()))
}

fn spares_tight(memory: Option<[u64; 4]>, keep: bool, room_line: u64, explicit: Option<usize>) -> (usize, usize) {
    match memory {
        Some([budget, used, ..]) if keep && budget > 0 => {
            let line = room_line.min(budget / 100 * 85);
            let calm = line.saturating_sub(budget / 20);
            if used < calm {
                let tex = explicit.map_or(SPARE, |n| n.clamp(1, SPARE_KEPT));
                let small = explicit.map_or(1, |n| n.min(SPARE_KEPT));
                (tex, small)
            } else {
                (1, 0)
            }
        }
        _ => (1, 0),
    }
}

/// `VICTORY_SPARE_BLOCKS=<n>`: at most `n` empty 64 MiB texture blocks are
/// kept while the card has room (below 85 % of its budget, [`spares`]),
/// instead of [`SPARE_KEPT`] (64 of them: 4 GiB of the card's memory, which
/// the system also counts against the PC's commit). Clamped to
/// [`SPARE`]..=[`SPARE_KEPT`]: `0` (or 1, 2) keeps [`SPARE`], as under
/// pressure. Unset, empty or not a number: [`SPARE_KEPT`], as before. Off
/// by default; read once (`OnceLock`), at the first look with room. The
/// staging pool keeps the smaller of this and [`STAGING_KEPT`] while
/// nothing presses (as upstream at 409d3a7c; its later e60ec469 gives the
/// host pools budgets of their own and is not ported). Upstream 409d3a7c
/// published no measurement for it.
fn spare_kept() -> usize {
    static KEPT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *KEPT.get_or_init(|| spare_blocks_from(std::env::var("VICTORY_SPARE_BLOCKS").ok().as_deref()))
}

/// [`spare_kept`]'s value for the switch's text.
fn spare_blocks_from(value: Option<&str>) -> usize {
    value.and_then(|v| v.trim().parse::<usize>().ok()).map_or(SPARE_KEPT, |n| n.clamp(SPARE, SPARE_KEPT))
}

/// Whether `VICTORY_SPARE_BLOCKS` is set (to anything), for the log.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn spare_blocks_set() -> bool {
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SET.get_or_init(|| std::env::var_os("VICTORY_SPARE_BLOCKS").is_some())
}

/// How many empty blocks of textures are kept now, for the log.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn spares_now() -> usize {
    SPARES.load(Ordering::Relaxed)
}

/// Empty blocks let go to Windows, and their bytes, since the start (both
/// pools: a texture block and a staging block are the PC's memory alike).
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn let_go() -> [u64; 2] {
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed)]
}


/// Milliseconds until a piece given back is used again. (It was three
/// frames, a tenth of a second while the title shows a loading screen at 30
/// a second, with up to 18 submissions in the air.)
const REST: u64 = 2500;

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`VICTORY_RIPE_BLOCKS`, 12;
/// 0: none, and new blocks are used at once, as before).
///
/// A page fault of lists already on the card, in a texture made the same
/// tenth of a second as the first piece of a block made for it, lost the
/// device in runs n08 and n11 (2026-11-25): the title gives a slot that
/// those lists read by index a new texture. Why the card does not have the
/// new block's addresses yet is not known (n11 waited for `MakeResident`;
/// `indirect::tests::new_blocks_under_readers` never loses it). A block that
/// every submission begun before its making has left behind ([`Ripe`]) has
/// no such lists: pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var("VICTORY_RIPE_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(12))
}

/// Submissions begun and finished ([`crate::host::submissions`]), and how
/// many blocks to make ahead (0: every block is ripe at once).
#[derive(Clone, Copy)]
struct Ripe {
    started: u64,
    finished: u64,
    ahead: usize,
}

impl Ripe {
    const ALL: Ripe = Ripe { started: 0, finished: 0, ahead: 0 };

    fn now() -> Ripe {
        let (started, finished) = crate::host::submissions();
        // Not more than are kept ([`room`]): they would go and be made again.
        Ripe { started, finished, ahead: ahead().min(SPARES.load(Ordering::Relaxed)) }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        self.ahead == 0 || block.made <= self.finished
    }
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// The free ranges of a block: start and length, never two that touch.
struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges(BTreeMap::from([(0, size)]))
    }

    /// The lowest place for `len` bytes at a multiple of `align`.
    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        let (start, size, at) = self.0.iter().find_map(|(&start, &size)| {
            let at = start.next_multiple_of(align);
            (at + len <= start + size).then_some((start, size, at))
        })?;
        self.0.remove(&start);
        if at > start {
            self.0.insert(start, at - start);
        }
        if at + len < start + size {
            self.0.insert(at + len, start + size - at - len);
        }
        Some(at)
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        if let Some((&before, &size)) = self.0.range(..start).next_back()
            && before + size == start
        {
            self.0.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.0.remove(&(start + len)) {
            len += size;
        }
        self.0.insert(start, len);
    }

    fn whole(&self, size: u64) -> bool {
        self.0.get(&0) == Some(&size)
    }

    /// Whether [`Ranges::take`] would find a place for `len` bytes at a
    /// multiple of `align`, without taking it.
    fn fits(&self, len: u64, align: u64) -> bool {
        self.0.iter().any(|(&start, &size)| start.next_multiple_of(align) + len <= start + size)
    }
}

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// The newest submission begun when it was made ([`Ripe`]).
    made: u64,
    /// When that was (ms).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since: u64,
    /// Bytes of its pieces taken and not free again (resting ones count),
    /// kept only with [`fullest_first`] on (0 otherwise).
    held: u64,
}

struct Pool<B> {
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    /// Pieces given back, and when each may be used again.
    resting: VecDeque<(u64, Piece)>,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    /// The empty-block limit [`Pool::rested`] reads.
    budget: &'static AtomicUsize,
    retry_growth_at: u64,
    /// Blocks being made ahead by a thread outside the lock ([`take_from`]),
    /// counted as empty ones so that no two threads make the same one.
    making_ahead: usize,
    /// True for [`SMALL`]: resolves block size to [`small_block_bytes`] when
    /// `block_override == 0`.
    small_pool: bool,
    /// Explicit block size override (0: use [`BLOCK`] or [`small_block_bytes`]).
    block_override: u64,
}

impl<B: Clone> Pool<B> {
    const fn new(most: usize) -> Pool<B> {
        Self::with_budget(most, &SPARES)
    }

    const fn new_small(most: usize) -> Pool<B> {
        Pool {
            blocks: Vec::new(),
            resting: VecDeque::new(),
            spare: 0,
            most,
            budget: &SPARES,
            retry_growth_at: 0,
            making_ahead: 0,
            small_pool: true,
            block_override: 0,
        }
    }

    const fn with_budget(most: usize, budget: &'static AtomicUsize) -> Pool<B> {
        Pool {
            blocks: Vec::new(),
            resting: VecDeque::new(),
            spare: 0,
            most,
            budget,
            retry_growth_at: 0,
            making_ahead: 0,
            small_pool: false,
            block_override: 0,
        }
    }

    #[cfg(test)]
    const fn with_block_bytes(most: usize, budget: &'static AtomicUsize, block_bytes: u64) -> Pool<B> {
        Pool {
            blocks: Vec::new(),
            resting: VecDeque::new(),
            spare: 0,
            most,
            budget,
            retry_growth_at: 0,
            making_ahead: 0,
            small_pool: false,
            block_override: block_bytes,
        }
    }

    #[inline]
    fn block_bytes(&self) -> u64 {
        if self.block_override != 0 {
            self.block_override
        } else if self.small_pool {
            small_block_bytes()
        } else {
            BLOCK
        }
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    /// (`make` runs with the pool borrowed; the pools of the process are
    /// taken from with [`take_from`], which makes blocks with their lock let go.)
    #[cfg(test)]
    fn take(&mut self, len: u64, align: u64, now: u64, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_ripe(len, align, now, Ripe::ALL, make)
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty.
    #[cfg(test)]
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        let (i, start) = match self.cut(len, align, now, ripe)? {
            Some(found) => found,
            None => {
                if !self.may_grow(now) {
                    return None;
                }
                let Some(memory) = make() else {
                    self.failed_growth(now);
                    return None;
                };
                self.add_and_cut(memory, ripe.started, len, align)?
            }
        };
        if self.short_ahead(now, ripe) {
            match make() {
                Some(memory) => {
                    self.add(memory, ripe.started);
                }
                None => self.failed_growth(now),
            }
        }
        self.taken(i, start, len, ripe)
    }

    /// Where a piece of `len` bytes was cut from a block there is: `None`
    /// if it is never pooled, `Some(None)` if no block has room.
    #[cfg(test)]
    fn cut(&mut self, len: u64, align: u64, now: u64, ripe: Ripe) -> Option<Option<(usize, u64)>> {
        let (found, evicted) = self.cut_taking(len, align, now, ripe, usize::MAX);
        drop(evicted);
        found
    }

    /// As [`Pool::cut`], returning any evicted empty blocks to drop outside the
    /// pool mutex (dropping at most `max_drop` blocks).
    fn cut_taking(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        max_drop: usize,
    ) -> (Option<Option<(usize, u64)>>, Vec<Block<B>>) {
        // With blocks made ahead, what would be an allocation of its own (and
        // new when the card first reads it) lies in one of those too.
        let block_bytes = self.block_bytes();
        if len == 0 || len > if ripe.ahead > 0 { block_bytes } else { block_bytes / 2 } {
            return (None, Vec::new());
        }
        let evicted = self.rested_taking(now, max_drop);
        let mut found = None;
        if fullest_first() {
            found = self.cut_fullest(len, align, ripe);
        } else {
            for (i, block) in self.blocks.iter_mut().enumerate() {
                if let Some(block) = block
                    && ripe.is(block)
                    && let Some(start) = block.free.take(len, align)
                {
                    found = Some((i, start));
                    break;
                }
            }
        }
        if found.is_none() && ripe.ahead > 0 {
            // The one that has been there the longest.
            let mut unripe: Vec<(u64, usize)> =
                self.blocks.iter().enumerate().filter_map(|(i, b)| Some((b.as_ref()?.made, i))).collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align)?)));
        }
        (Some(found), evicted)
    }

    /// The piece cut from the ripe block with room that holds the most
    /// ([`fullest_first`]; of those that hold as much, the first, as
    /// upstream's stable sort): one pass over the blocks that looks at the
    /// free ranges only of those fuller than the best so far, then one cut;
    /// no allocation and no sort.
    fn cut_fullest(&mut self, len: u64, align: u64, ripe: Ripe) -> Option<(usize, u64)> {
        let mut best: Option<(usize, u64)> = None;
        for (i, block) in self.blocks.iter().enumerate() {
            if let Some(block) = block
                && ripe.is(block)
                && best.is_none_or(|(_, held)| block.held > held)
                && block.free.fits(len, align)
            {
                best = Some((i, block.held));
            }
        }
        let (i, _) = best?;
        Some((i, self.blocks[i].as_mut()?.free.take(len, align)?))
    }

    /// Whether a block may be made now: a failed 64 MiB block must not
    /// trigger another driver call for each small texture. Existing free
    /// ranges remain usable during backoff.
    fn may_grow(&self, now: u64) -> bool {
        now >= self.retry_growth_at
    }

    fn failed_growth(&mut self, now: u64) {
        self.retry_growth_at = now.saturating_add(500);
    }

    /// Adds a block just made and cuts the piece from it.
    fn add_and_cut(&mut self, memory: B, made: u64, len: u64, align: u64) -> Option<(usize, u64)> {
        let i = self.add(memory, made);
        Some((i, self.blocks[i].as_mut()?.free.take(len, align)?))
    }

    /// Whether a block is to be made ahead: fewer are empty (or being made)
    /// than are wanted.
    fn short_ahead(&self, now: u64, ripe: Ripe) -> bool {
        let block_bytes = self.block_bytes();
        ripe.ahead > 0
            && self.may_grow(now)
            && self.blocks.iter().flatten().filter(|b| b.free.whole(block_bytes)).count() + self.making_ahead < ripe.ahead
    }

    /// The piece cut at `start` of block `i`, its memory, and whether it was
    /// used before.
    fn taken(&mut self, i: usize, start: u64, len: u64, ripe: Ripe) -> Option<(Piece, B, bool)> {
        let block = self.blocks[i].as_mut()?;
        if ripe.ahead > 0 && !ripe.is(block) {
            let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
            }
        }
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        if fullest_first() {
            block.held += len;
        }
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    fn add(&mut self, memory: B, made: u64) -> usize {
        let block_bytes = self.block_bytes();
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[i] = Some(Block { memory, free: Ranges::new(block_bytes), used_to: 0, made, since: crate::host::now_ms(), held: 0 });
        i
    }

    fn give(&mut self, piece: Piece, now: u64) {
        self.resting.push_back((now + REST, piece));
    }

    /// Makes the pieces that rested long enough free, and lets go of empty
    /// blocks past [`SPARE`].
    #[cfg(test)]
    fn rested(&mut self, now: u64) {
        drop(self.rested_taking(now, usize::MAX));
    }

    fn rested_taking(&mut self, now: u64, max_drop: usize) -> Vec<Block<B>> {
        self.reclaim_taking(now, self.budget.load(Ordering::Relaxed), false, max_drop)
    }

    #[cfg(test)]
    fn reclaim(&mut self, now: u64, limit: usize, sweep: bool) {
        drop(self.reclaim_taking(now, limit, sweep, usize::MAX));
    }

    /// Reclaims rested pieces into their blocks' free lists and detaches up to
    /// `max_drop` empty blocks past `limit.min(self.most)` for the caller to
    /// drop OUTSIDE the pool mutex (never releasing 64 MiB D3D12 heaps under
    /// the lock).
    fn reclaim_taking(&mut self, now: u64, limit: usize, sweep: bool, max_drop: usize) -> Vec<Block<B>> {
        let block_bytes = self.block_bytes();
        let mut any = false;
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                if fullest_first() {
                    block.held = block.held.saturating_sub(piece.len);
                }
                any |= block.free.whole(block_bytes);
            }
        }
        // (Without a piece given back too, once there is less room.)
        let most = limit.min(self.most);
        let previous = std::mem::replace(&mut self.spare, most);
        let mut dropped = Vec::new();
        if (sweep || any || most < previous) && max_drop > 0 {
            let mut spare = 0;
            for block in &mut self.blocks {
                if block.as_ref().is_some_and(|b| b.free.whole(block_bytes)) {
                    spare += 1;
                    if spare > most
                        && let Some(gone) = block.take()
                    {
                        dropped.push(gone);
                        LET_GO[0].fetch_add(1, Ordering::Relaxed);
                        LET_GO[1].fetch_add(block_bytes, Ordering::Relaxed);
                        if dropped.len() >= max_drop {
                            break;
                        }
                    }
                }
            }
        }
        dropped
    }

    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }

    /// Whether a block there is has a free range for `len` bytes at a
    /// multiple of `align` ([`Pool::cut`] takes a ripe one first and, with
    /// blocks made ahead, any other after; without, every block is ripe).
    fn fits(&self, len: u64, align: u64) -> bool {
        self.blocks.iter().flatten().any(|b| b.free.fits(len, align))
    }

    /// Read only (review of ram-pool-close, finding 1): the pieces whose rest
    /// is over count as free, as [`Pool::cut`] would make them, but nothing is
    /// given back and no empty block is let go here, so the room the caller
    /// sampled before asking stays what the pool holds.
    fn first_upload_fit(&self, len: u64, align: u64, held: u64, now: u64) -> (u64, u64) {
        let block_bytes = self.block_bytes();
        let free = (self.blocks() as u64 * block_bytes).saturating_sub(held);
        let fits = self.fits(len, align) || self.fits_after_rest(len, align, now);
        (if fits { 0 } else { block_bytes }, free)
    }

    /// Whether a block would have a range for `len` bytes once the pieces
    /// whose rest is over by `now` were given back, without giving them back.
    fn fits_after_rest(&self, len: u64, align: u64, now: u64) -> bool {
        let mut rested: BTreeMap<usize, Ranges> = BTreeMap::new();
        for &(ready, piece) in &self.resting {
            if ready > now {
                break;
            }
            let Some(block) = self.blocks.get(piece.block).and_then(Option::as_ref) else { continue };
            rested.entry(piece.block).or_insert_with(|| Ranges(block.free.0.clone())).give(piece.start, piece.len);
        }
        rested.values().any(|r| r.fits(len, align))
    }

    /// What the blocks hold now, for [`stats`].
    fn census(&self) -> Census {
        let block_bytes = self.block_bytes();
        let mut c = Census::default();
        for block in self.blocks.iter().flatten() {
            c.blocks += 1;
            c.empty += u64::from(block.free.whole(block_bytes));
            let mut free = 0;
            for &len in block.free.0.values() {
                free += len;
                c.ranges += 1;
                c.largest = c.largest.max(len);
                if len >= 1 << 20 {
                    c.wide += len;
                }
            }
            c.free += free;
            // (Pieces that rest count as taken: they are not free yet.)
            c.full[((block_bytes - free) * 4 / block_bytes).min(3) as usize] += 1;
        }
        c.resting = self.resting.iter().map(|(_, piece)| piece.len).sum();
        c
    }
}

/// Whether a piece is cut from the fullest block that has room for it
/// (`VICTORY_POOL_FULLEST=1`; off by default: from the first one with room,
/// as before), in every pool of this file as upstream (textures, staging,
/// uploads, shared). Port of upstream 5b6d24c7, where it is on by default:
/// cut from the first block, new textures filled the holes old ones left in
/// every block, so that a block was seldom empty and let go (upstream run
/// f-s1: texture blocks of 9.3 GB with 0.6 to 1.9 GB of them free). Cut from
/// the fullest, the sparse ones empty as their textures go and are let go
/// ([`Pool::reclaim`]).
///
/// Read once (not `asked_for!`, so not for `VICTORY_AB`): what a block holds
/// ([`Block::held`]) is counted only while it is on, and a count begun
/// mid-run would misread the blocks filled before.
fn fullest_first_from(explicit: Option<&str>, tight: bool) -> bool {
    match explicit.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => tight,
    }
}

fn fullest_first() -> bool {
    #[cfg(test)]
    if FULLEST_IN_TEST.with(std::cell::Cell::get) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        fullest_first_from(std::env::var("VICTORY_POOL_FULLEST").ok().as_deref(), crate::residency::vram_tight())
    })
}

#[cfg(test)]
thread_local! {
    /// [`fullest_first`] on for the test running on this thread.
    static FULLEST_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A pool's blocks at one moment: how many there are and how many of them
/// are empty; the bytes free in them now, in how many ranges, the largest of
/// those, and the bytes in ranges of 1 MiB and more; the bytes of pieces
/// given back that rest; and the blocks by how full they are, in quarters.
#[derive(Default)]
struct Census {
    blocks: u64,
    empty: u64,
    free: u64,
    ranges: u64,
    largest: u64,
    wide: u64,
    resting: u64,
    full: [u64; 4],
}

/// A mapped upload buffer's memory.
#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8);
// SAFETY: the mapping is written by the owners of its pieces, each its own.
unsafe impl Send for Upload {}

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(SPARE_KEPT));
/// Blocks of their own for the textures placed at multiples of 4 KiB
/// ([`small_placement`], [`small_apart`]).
static SMALL: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new_small(SPARE_KEPT));

/// Whether the textures placed at multiples of 4 KiB are cut from blocks of
/// their own, never beside a texture of 64 KiB multiples
/// (`VICTORY_POOL_SMALL_APART=1`, off by default: from the same blocks, as
/// before, and [`SMALL`] is never touched). Upstream f590af8b has it on
/// whenever `VICTORY_POOL_SMALL` is; here both are asked for by name.
///
/// Run f-ps1 (`VICTORY_POOL_SMALL=1`, the same blocks): the house's walls
/// black from their first frame, every time, and no line in the log. A probe
/// on the card (RTX 4070 Ti SUPER) placed ten kinds of the title's small
/// textures side by side at 4 KiB, eight of a kind and one of each, and all
/// kept their own bytes: the card lays them out where they were placed. What is left is a small texture in the same 64 KiB of a
/// block as a texture of 64 KiB multiples (the card maps a block's memory
/// in pages of one size or the other); apart, none is.
pub(crate) fn small_apart() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_SMALL_APART").is_some_and(|v| v == "1"))
}

/// The pool a texture of `alignment` is cut from, and whether it is the
/// one of small textures.
fn pool_for(alignment: u64, apart: bool) -> (&'static Mutex<Pool<ID3D12Heap>>, bool) {
    let small = apart && alignment < 64 << 10;
    (if small { &SMALL } else { &TEXTURES }, small)
}
// The switch is fixed for the process. With it off, every allocation reads SPARES itself.
fn host_pool<B: Clone>(most: usize, budget: &'static AtomicUsize, own: bool) -> Mutex<Pool<B>> {
    Mutex::new(if own { Pool::with_budget(most, budget) } else { Pool::new(most) })
}

static STAGING: LazyLock<Mutex<Pool<Upload>>> = LazyLock::new(|| host_pool(STAGING_KEPT, &STAGING_SPARES, staging_own()));
static UPLOADS: LazyLock<Mutex<Pool<ID3D12Heap>>> = LazyLock::new(|| host_pool(BUFFERS_KEPT, &BUFFER_SPARES, staging_own()));
static SHARED: LazyLock<Mutex<Pool<ID3D12Heap>>> = LazyLock::new(|| host_pool(BUFFERS_KEPT, &BUFFER_SPARES, staging_own()));

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// [`Pool::take_ripe`] of a pool behind a lock, with blocks made while the
/// lock is let go. Making one is a 64 MiB heap or upload buffer, made
/// resident and waited for until it is mapped (`crate::host::resident`,
/// `crate::host::mapped`): a tenth of a millisecond to some, but over a
/// second near the card's budget (`MakeResident` waits for the system to
/// evict first). Under the lock every thread that took a texture, or gave
/// one back, waited for that.
///
/// `ripe` is asked again once a block is made: a block is ripe once the
/// submissions begun before it was made have finished, so its mark is
/// taken after the making (a mark taken before would be too low).
///
/// Two threads that both find no room may each make a block; the second
/// is a block made ahead, or a spare that [`Pool::reclaim`] lets go.
fn take_from<B: Clone + 'static>(
    pool: &'static Mutex<Pool<B>>,
    len: u64,
    align: u64,
    ripe: impl Fn() -> Ripe,
    mut make: impl FnMut() -> Option<B>,
) -> Option<(Piece, B, bool)> {
    let first = ripe();
    // When the background sweep thread is active and commit is not critical,
    // keep empty-block D3D12 heap teardowns off hot allocation threads (`room`
    // destroys them off-thread, lock-free, paced 1-2 per pass). Otherwise
    // detach excess blocks here and drop them outside the pool lock.
    let hot_max_drop = if crate::host::sweeper::on() && !crate::residency::critical_commit() {
        0
    } else {
        usize::MAX
    };
    let mut p = lock(pool);
    let (cut_res, mut evicted) = p.cut_taking(len, align, now(), first, hot_max_drop);
    let Some(found_opt) = cut_res else {
        drop(p);
        drop(evicted);
        return None;
    };
    let (i, start) = match found_opt {
        Some(found) => found,
        None => {
            if !p.may_grow(now()) {
                drop(p);
                drop(evicted);
                return None;
            }
            drop(p);
            evicted.clear();
            let made = make();
            let mark = ripe().started;
            p = lock(pool);
            let Some(memory) = made else {
                p.failed_growth(now());
                return None;
            };
            p.add_and_cut(memory, mark, len, align)?
        }
    };
    let ahead = p.short_ahead(now(), first);
    if ahead {
        p.making_ahead += 1;
    }
    let taken = p.taken(i, start, len, first);
    drop(p);
    drop(evicted);
    if ahead {
        /// Counts the block as made (or not) even if `make` unwinds.
        struct Making<B: Clone + 'static>(&'static Mutex<Pool<B>>);
        impl<B: Clone + 'static> Drop for Making<B> {
            fn drop(&mut self) {
                let mut p = lock(self.0);
                p.making_ahead = p.making_ahead.saturating_sub(1);
            }
        }
        let making = Making(pool);
        let made = make();
        let mark = ripe().started;
        let mut p = lock(pool);
        // Counted off under the same lock the block is added under.
        std::mem::forget(making);
        p.making_ahead = p.making_ahead.saturating_sub(1);
        match made {
            Some(memory) => {
                p.add(memory, mark);
            }
            None => p.failed_growth(now()),
        }
    }
    taken
}

/// Bytes of the pieces textures hold now.
static HELD: AtomicU64 = AtomicU64::new(0);
/// Of [`HELD`], the bytes of pieces of [`SMALL`] (0 unless the small
/// textures are apart).
static HELD_SMALL: AtomicU64 = AtomicU64::new(0);

/// Bytes of the texture blocks no texture holds: the card's memory in use
/// by us that new textures take first.
pub(crate) fn texture_room() -> u64 {
    let small_bytes = if small_apart() { lock(&SMALL).blocks() as u64 * small_block_bytes() } else { 0 };
    (lock(&TEXTURES).blocks() as u64 * BLOCK + small_bytes).saturating_sub(HELD.load(Ordering::Relaxed))
}

/// The free bytes a first upload at the card's budget may count on
/// (`crate::resource::room_for_first_upload`, `first_upload_headroom`): those
/// of the regular texture blocks alone when the small textures are apart
/// (`VICTORY_POOL_SMALL_APART=1`), whose free bytes no regular texture can
/// take (a 4 MiB texture credited with a free small block made a new 64 MiB
/// regular one: second review of 6db3be7b); else [`texture_room`], as
/// before. A small texture is credited no more than a regular one: it may
/// be refused at the budget while the small blocks have room, never let in
/// on room it cannot use.
pub(crate) fn texture_room_for_first_uploads() -> u64 {
    if !small_apart() {
        return texture_room();
    }
    let held = HELD.load(Ordering::Relaxed).saturating_sub(HELD_SMALL.load(Ordering::Relaxed));
    (lock(&TEXTURES).blocks() as u64 * BLOCK).saturating_sub(held)
}

/// The widest free range of the texture blocks now: a texture no wider is
/// placed without a new block. Unlike [`texture_room`], pieces that rest are
/// not in it, nor is free space split into ranges too small to use (upstream
/// a38716d9, for `VICTORY_FIRST_UPLOAD_WIDEST`).
///
/// `bytes`: the texture's. With the small textures apart, the pool it goes
/// to: a texture of 64 KiB or less may be one placed at 4 KiB multiples and
/// may take a range of either pool; a larger one only of [`TEXTURES`]
/// (a hole of the small ones' blocks is no room for it).
pub(crate) fn texture_widest_free(bytes: u64) -> u64 {
    let widest = |pool: &'static Mutex<Pool<ID3D12Heap>>| {
        lock(pool).blocks.iter().flatten().flat_map(|b| b.free.0.values()).copied().max().unwrap_or(0)
    };
    let regular = widest(&TEXTURES);
    if small_apart() && bytes <= 64 << 10 { regular.max(widest(&SMALL)) } else { regular }
}

/// For the memory line: blocks of textures and of staging buffers, in MiB.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 2] {
    [
        (lock(&TEXTURES).blocks() as u64 * BLOCK + lock(&SMALL).blocks() as u64 * small_block_bytes()) >> 20,
        lock(&STAGING).blocks() as u64 * (BLOCK >> 20),
    ]
}

/// Whether the texture blocks are counted in the log every five seconds
/// (`VICTORY_POOL_STATS=1`; off by default): how full the blocks are, how
/// their free bytes lie, the textures by the size of their pieces, and what
/// the small ones would hold at multiples of 4 KiB ([`small_placement`]),
/// which costs one more question of the host for each texture made.
///
/// What it showed on an RTX 4070 Laptop (8 GiB), Series S profile,
/// 2026-11-27, five minutes into a run with `VICTORY_POOL_SMALL=0`: 57
/// blocks (3,648 MB) for 2,387 MB of textures, 1,260 MB of them free in 1,655
/// ranges, 25 blocks less than half full and none empty; 13,363 of 15,836
/// textures in pieces of 64 KiB, and 13,748 that would hold 222 MB at
/// multiples of 4 KiB where they held 907 MB.
fn stats_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_STATS").is_some_and(|v| v == "1"))
}

/// The live textures by their piece's bytes (64 KiB and less, to 256 KiB, to
/// 1 MiB, to 4 MiB, more): how many, and the bytes.
static LIVE: [[AtomicU64; 2]; 5] = [const { [const { AtomicU64::new(0) }; 2] }; 5];
/// The live textures that could lie at multiples of 4 KiB and do not: how
/// many, the bytes their pieces hold, and the bytes they would hold there.
static SMALLER: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn class(len: u64) -> usize {
    match len {
        0..=0x1_0000 => 0,
        0x1_0001..=0x4_0000 => 1,
        0x4_0001..=0x10_0000 => 2,
        0x10_0001..=0x40_0000 => 3,
        _ => 4,
    }
}

/// A texture took `piece` (`made`) or gave it back; `small`: the bytes it
/// would hold at multiples of 4 KiB, 0 if it could not lie there or was not
/// asked ([`stats_on`]).
fn counted(piece: Piece, small: u64, made: bool) {
    let step = |counter: &AtomicU64, by: u64| {
        if made {
            counter.fetch_add(by, Ordering::Relaxed);
        } else {
            counter.fetch_sub(by, Ordering::Relaxed);
        }
    };
    let live = &LIVE[class(piece.len)];
    step(&live[0], 1);
    step(&live[1], piece.len);
    if small != 0 {
        step(&SMALLER[0], 1);
        step(&SMALLER[1], piece.len);
        step(&SMALLER[2], small);
    }
}

/// For the memory line of the spare pools (`crate::copystat`): of the
/// staging, upload and shared blocks, how many there are and how many hold
/// nothing; `None` where the pool's lock is busy (only tried, one at a time).
pub(crate) fn spare_blocks() -> [Option<(u64, u64)>; 3] {
    let staging = STAGING.try_lock().ok().map(|p| p.census());
    let [uploads, shared] = [&UPLOADS, &SHARED].map(|p| p.try_lock().ok().map(|p| p.census()));
    [staging, uploads, shared].map(|c| c.map(|c| (c.blocks, c.empty)))
}

/// The bytes of a block, for the line above.
pub(crate) const BLOCK_BYTES: u64 = BLOCK;

/// The log's line of [`stats_on`].
fn stats() {
    let c = lock(&TEXTURES).census();
    let live: [[u64; 2]; 5] = std::array::from_fn(|i| std::array::from_fn(|j| LIVE[i][j].load(Ordering::Relaxed)));
    let smaller: [u64; 3] = std::array::from_fn(|i| SMALLER[i].load(Ordering::Relaxed));
    let mb = |bytes: u64| bytes >> 20;
    tracing::info!(
        "texture blocks (VICTORY_POOL_STATS=1): {} of them ({} MB), {} MB held by {} textures, {} MB free now in {} ranges (the largest \
         {} KB; {} MB of it in ranges of 1 MiB and more), {} MB resting, {} blocks empty; blocks by how full: {} under a quarter, {} \
         under a half, {} under three quarters, {} above; textures by their piece: {} of 64 KiB ({} MB), {} to 256 KiB ({} MB), {} to \
         1 MiB ({} MB), {} to 4 MiB ({} MB), {} larger ({} MB); {} of them could lie at multiples of 4 KiB and would hold {} MB where \
         they hold {} MB",
        c.blocks,
        mb(c.blocks * BLOCK),
        mb(HELD.load(Ordering::Relaxed)),
        live.iter().map(|l| l[0]).sum::<u64>(),
        mb(c.free),
        c.ranges,
        c.largest >> 10,
        mb(c.wide),
        mb(c.resting),
        c.empty,
        c.full[0],
        c.full[1],
        c.full[2],
        c.full[3],
        live[0][0],
        mb(live[0][1]),
        live[1][0],
        mb(live[1][1]),
        live[2][0],
        mb(live[2][1]),
        live[3][0],
        mb(live[3][1]),
        live[4][0],
        mb(live[4][1]),
        smaller[0],
        mb(smaller[2]),
        mb(smaller[1]),
    );
}

/// Part of a block of mapped upload memory, back in the pool when dropped.
pub(crate) struct StagingPiece(Piece);

impl Drop for StagingPiece {
    fn drop(&mut self) {
        lock(&STAGING).give(self.0, now());
    }
}

/// `bytes` of upload memory, all zeros: the buffer it lies in, where in
/// that buffer, and its mapping. `None`: not pooled.
pub(crate) fn staging(host: &crate::host::Host, bytes: u64) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8)> {
    let (owned, buffer, start, data, again) = staging_raw(host, bytes)?;
    if again {
        // What is not detiled into it (an unmapped texture) uploads zeros,
        // as from a buffer of its own.
        // SAFETY: the piece is ours alone.
        unsafe { std::ptr::write_bytes(data, 0, bytes.next_multiple_of(512) as usize) };
    }
    Some((owned, buffer, start, data))
}

/// Like [`staging`], returning whether the piece was reused and still needs
/// zeroing (`needs_zero`) so a background worker can zero write-combined
/// upload memory off the pass thread.
pub(crate) fn staging_raw(
    host: &crate::host::Host,
    bytes: u64,
) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8, bool)> {
    if !on() {
        return None;
    }
    // Copies from a buffer begin at multiples of 512.
    let bytes = bytes.next_multiple_of(512);
    let (piece, memory, again) = take_from(&STAGING, bytes, 512, || Ripe::ALL, || {
        // Only gate speculative bindless prefetch on staging-pool growth
        // headroom; table-bound textures and decoration bakes are sampled
        // immediately and would otherwise read uninitialized/reused VRAM.
        let speculative = crate::texture::PICKING.get().is_some() && !crate::texture::BAKING.get();
        if speculative && !crate::residency::allow_staging_growth(false) {
            return None;
        }
        let (buffer, data) = host.upload_buffer(BLOCK)?;
        crate::host::name(&buffer, || "staging of textures (a block)".into());
        Some(Upload(buffer, data))
    })?;
    let owned = StagingPiece(piece);
    // SAFETY: the piece lies in the block's mapping.
    let data = unsafe { memory.1.add(piece.start as usize) };
    Some((owned, memory.0, piece.start, data, again))
}

/// An object the host texture holds and releases when it goes: its piece
/// is free then.
#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
    /// What [`counted`] was told of it.
    small: u64,
    /// The pool the piece goes back to.
    to: &'static Mutex<Pool<ID3D12Heap>>,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            if std::ptr::eq(gone.to, &TEXTURES) || std::ptr::eq(gone.to, &SMALL) {
                HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
                if std::ptr::eq(gone.to, &SMALL) {
                    HELD_SMALL.fetch_sub(gone.piece.len, Ordering::Relaxed);
                }
                counted(gone.piece, gone.small, false);
            }
            lock(gone.to).give(gone.piece, now());
        }
        left
    }
}

/// Whether textures of 64 KiB and less are placed at multiples of 4 KiB in
/// their block, where the host allows it (as before; `VICTORY_POOL_SMALL=0`:
/// at multiples of 64 KiB, as every other texture).
///
/// Ported from Belobug/VIctory-Belobug-AMD c278f0d, where 64 KiB multiples
/// are the default: the two device losses of the night of 2026-11-25 with
/// the pool in that fork's report (runs steps-ab2 and start-3) faulted in
/// the same kind of texture: 256x256, block-compressed, 7 levels, placed at
/// a 4 KiB multiple that is no 64 KiB one (offsets 0x406000 and 0x3fe6000 of
/// their blocks), never used before, read by the card the moment its slot
/// was made; the descriptor's base of both lies 0xa000 into the piece, on a
/// 64 KiB multiple, and its first level of 32 KiB from there ends 0x2000
/// past the piece. Why the card faulted there is not proven; textures at
/// 64 KiB multiples have none of that, for some memory (at most 60 KiB a
/// small texture).
fn small_placement() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_POOL_SMALL") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_SMALL").is_none_or(|v| v != "0"))
}

/// Diagnostics: whether the card reads a pooled texture inside the piece it
/// was placed in. A block's address is taken as the lowest of its textures'
/// descriptor bases less their pieces' starts (a texture's first level may
/// lie past its piece's start, never before it); a texture whose first level
/// the card would read from past its piece's end is said loudly. (Ported
/// from Belobug/VIctory-Belobug-AMD c278f0d.)
#[cfg(feature = "diagnostics")]
fn where_the_card_reads(heap: &ID3D12Heap, texture: &ID3D12Resource, piece: Piece) {
    static BLOCKS: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
    static SAID: AtomicU64 = AtomicU64::new(0);
    let Some(base) = crate::book::address(texture) else { return };
    let Some(seen) = base.checked_sub(piece.start) else { return };
    let raw = heap.as_raw() as usize;
    let block = {
        let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        match blocks.iter_mut().find(|b| b.0 == raw) {
            Some(b) => {
                b.1 = b.1.min(seen);
                b.1
            }
            None => {
                if blocks.len() >= 4096 {
                    blocks.remove(0);
                }
                blocks.push((raw, seen));
                seen
            }
        }
    };
    let into = base - block - piece.start;
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    // The first level's bytes, as a copy would have them.
    let mut level = 0u64;
    if let Some(host) = crate::host::made_host() {
        // SAFETY: plain query of a valid description.
        unsafe { host.device.GetCopyableFootprints(&desc, 0, 1, 0, None, None, None, Some(&raw mut level)) };
    }
    if into + level > piece.len {
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 50 || n.is_power_of_two() {
            tracing::error!(
                times = n,
                base = format_args!("{base:#x}"),
                piece_start = format_args!("{:#x}", piece.start),
                piece_len = format_args!("{:#x}", piece.len),
                into = format_args!("{into:#x}"),
                first_level_bytes = format_args!("{level:#x}"),
                width = desc.Width,
                height = desc.Height,
                levels = desc.MipLevels,
                format = desc.Format.0,
                "POOL: the card reads a pooled texture's first level past the end of the piece it was placed in"
            );
        }
    }
    // Every placement offset and where the first level lies, a few of them.
    static SHOWN: AtomicU64 = AtomicU64::new(0);
    if into > 0 && SHOWN.fetch_add(1, Ordering::Relaxed) < 40 {
        tracing::info!(
            into = format_args!("{into:#x}"),
            piece_start = format_args!("{:#x}", piece.start),
            piece_len = format_args!("{:#x}", piece.len),
            width = desc.Width,
            height = desc.Height,
            levels = desc.MipLevels,
            format = desc.Format.0,
            alignment = desc.Alignment,
            "pool: a texture's first level lies past its piece's start"
        );
    }
}

/// Textures made in the last second ([`fresh`]), and when.
static RECENT: Mutex<VecDeque<(usize, u64)>> = Mutex::new(VecDeque::new());

/// Whether `texture` was made in a block in the last second.
pub(crate) fn fresh(texture: &ID3D12Resource) -> bool {
    let raw = texture.as_raw() as usize;
    let since = now().saturating_sub(1000);
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().take_while(|r| r.1 >= since).any(|r| r.0 == raw)
}

fn made_now(texture: &ID3D12Resource) {
    let now = now();
    let raw = texture.as_raw() as usize;
    {
        let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
        while recent.front().is_some_and(|r| r.1 + 1000 < now) {
            recent.pop_front();
        }
        recent.push_back((raw, now));
    }
    if !crate::descriptor::host::show_new_later() {
        return;
    }
    let begun = crate::host::submissions().0;
    NEWEST_BEGUN.fetch_max(begun, Ordering::Relaxed);
    let mut unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    let finished = crate::host::submissions().1;
    // Those every submission begun before them has left behind are no
    // one's concern any more (and a raw pointer may come again).
    unseen.retain(|_, b| *b > finished);
    unseen.insert(raw, begun);
}

/// Pooled textures made while submissions begun before them may still run:
/// the submissions begun when each was made (with
/// `crate::descriptor::host::show_new_later` only). Ported from
/// Belobug/VIctory-Belobug-AMD 4cd2d13.
static UNSEEN: std::sync::LazyLock<Mutex<std::collections::HashMap<usize, u64>>> = std::sync::LazyLock::new(Default::default);
/// The newest of those numbers (nothing to look up once it has finished).
static NEWEST_BEGUN: AtomicU64 = AtomicU64::new(0);

/// Whether a texture was made in a block while a submission begun before
/// it may still run ([`begun_before`]).
fn any_unseen() -> bool {
    NEWEST_BEGUN.load(Ordering::Relaxed) > crate::host::submissions().1
}

/// The submissions begun when `texture` was made in a block, if one of
/// those may still be on the card: lists already sent then must not find it
/// in a slot they read by index (`crate::descriptor::host::show_new_later`).
/// Every device loss with the pool in the report of
/// Belobug/VIctory-Belobug-AMD (runs n08, n11, n15, steps-ab2, start-3 and a
/// user's play-1125-2107) was a page fault at the first byte of a texture
/// made that very millisecond, its title slot changed "at once" while lists
/// sent before it read that slot by index.
pub(crate) fn begun_before(texture: &ID3D12Resource) -> Option<u64> {
    if !any_unseen() {
        return None;
    }
    let finished = crate::host::submissions().1;
    let raw = texture.as_raw() as usize;
    let unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    unseen.get(&raw).copied().filter(|&begun| begun > finished)
}

/// The private data a resource cut from a block holds ([`Reclaim`]).
const KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);

/// Whether `resource` was cut from a block of this module's.
#[cfg(test)]
fn in_block(resource: &ID3D12Resource) -> bool {
    let mut size = 0u32;
    // SAFETY: asks only the size of the private data, if there is any.
    unsafe { resource.GetPrivateData(&KEY, &mut size, None) }.is_ok() && size > 0
}

/// Whether `texture` was placed inside a pool block (so D3D12 aliasing
/// barriers are legal on it; committed fallback textures > `TEXTURE_BLOCK`
/// must not receive aliasing barriers or `Close()` fails with `E_INVALIDARG`).
pub(crate) fn is_pooled(texture: &ID3D12Resource) -> bool {
    if !on() {
        return false;
    }
    let mut size = 0u32;
    // SAFETY: querying presence with `None` writes only `size` and does not AddRef.
    unsafe { texture.GetPrivateData(&KEY, &mut size, None).is_ok() }
}

/// Makes `texture` (a texture or a buffer) give `piece` back to `to` when
/// the last reference to it goes.
fn give_back_to(texture: &ID3D12Resource, piece: Piece, small: u64, to: &'static Mutex<Pool<ID3D12Heap>>) {
    let made = Box::into_raw(Box::new(Reclaim { methods: &RECLAIM.0, references: AtomicU32::new(1), piece, small, to }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the texture takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if texture.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: the piece stays taken, nothing is reused
            // under a texture that may be alive.
            std::mem::forget(object);
        }
    }
}

/// The description a texture of `desc` is placed with and the host's
/// allocation for it ([`texture`]): small textures lie at multiples of
/// 4 KiB where the host allows it (the top mip is 64 KiB at most) and
/// [`small_placement`] says so, 64 KiB each otherwise. `None`: the host
/// refused the description.
///
/// # Safety
/// `desc` is a valid description.
unsafe fn placed_info(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
) -> Option<(D3D12_RESOURCE_DESC, D3D12_RESOURCE_ALLOCATION_INFO)> {
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    d.Alignment = if small_placement() { u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) } else { 0 };
    // SAFETY: plain queries.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
        d.Alignment = 0;
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        return None;
    }
    Some((d, info))
}

/// Where [`texture`] would place a texture of `desc` (`crate::resource`'s
/// first-upload decision with the small textures apart): its bytes, its
/// alignment, and whether it is cut from a block (`pooled`: the caller's
/// conditions for asking [`texture`] at all; also pooling on and a piece no
/// wider than a block may hold). `None`: the host refused the description.
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn placement(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    pooled: bool,
) -> Option<(u64, u64, bool)> {
    // SAFETY: the caller's description.
    let (_, info) = unsafe { placed_info(device, desc) }?;
    let (len, align) = (info.SizeInBytes, info.Alignment.max(1));
    let (_, is_small) = pool_for(align, small_apart());
    let block_bytes = if is_small { small_block_bytes() } else { BLOCK };
    // (`Pool::cut`: wider than half a block, or a whole one with blocks made
    // ahead, is an allocation of its own.)
    let most = if ahead().min(SPARES.load(Ordering::Relaxed)) > 0 { block_bytes } else { block_bytes / 2 };
    Some((len, align, pooled && on() && len > 0 && len <= most))
}

/// For a first upload at the card's budget with the small textures apart
/// (`crate::resource::room_for_first_upload`): the card's memory a texture
/// of `len` bytes at multiples of `align` (as [`placement`] says) would add
/// now, and the free bytes of the blocks of the pool it goes to.
///
/// The added bytes are none if a range of a block of **its** pool takes it
/// now (as [`Pool::cut`] would find one, after the pieces that rested long
/// enough are free), a whole block if not, and its own bytes if it is not
/// cut from a block. The free bytes are those of its pool alone: a free
/// small block is no room for a regular texture, nor a regular hole for a
/// small one (second review of 6db3be7b, COMBO.md section 3). One look
/// under that pool's lock, taken alone.
pub(crate) fn first_upload_fit(len: u64, align: u64, pooled: bool) -> (u64, u64) {
    if !pooled {
        return (len, 0);
    }
    let (pool, small) = pool_for(align, small_apart());
    let held = if small {
        HELD_SMALL.load(Ordering::Relaxed)
    } else {
        HELD.load(Ordering::Relaxed).saturating_sub(HELD_SMALL.load(Ordering::Relaxed))
    };
    lock(pool).first_upload_fit(len, align, held, now())
}

/// Whether the small textures are both placed at 4 KiB ([`small_placement`])
/// and cut from blocks of their own ([`small_apart`]): only then does a
/// first upload ask its own pool (with APART alone every texture is regular,
/// and the decision is that of 14cbf4d6: review of a8643405, finding 4).
pub(crate) fn small_apart_active() -> bool {
    small_apart() && small_placement()
}

/// Whether a first upload of `reserve` bytes could take the card to its
/// budget by growing a block (or by its own allocation, if wider): only then
/// does its pool's answer change the decision ([`first_upload_fit`]).
pub(crate) fn first_upload_near_budget(budget: u64, used: u64, reserve: u64) -> bool {
    used.saturating_add(BLOCK.max(reserve)) >= budget
}

/// Heap flags for shared texture pool blocks: always zeroed (`not_resident`,
/// never `CREATE_NOT_ZEROED`) because shared pool blocks hold partially mapped
/// streaming textures and textures created while `VICTORY_SHOW_AFTER=0`.
pub(crate) fn texture_heap_flags() -> D3D12_HEAP_FLAGS {
    D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident()
}

/// A texture of `desc` (no target, depth or unordered access) in a block;
/// `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    if !on() {
        return None;
    }
    // SAFETY: the caller's description.
    let (d, info) = unsafe { placed_info(device, desc) }?;
    // For the census ([`stats_on`]): what its piece would be at multiples of
    // 4 KiB, if it does not lie at those and the host would have it there.
    let small = if stats_on() && info.Alignment > u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) {
        // SAFETY: the caller's description.
        let mut at = unsafe { *desc };
        at.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
        // SAFETY: a plain query.
        let there = unsafe { device.GetResourceAllocationInfo(0, &[at]) };
        if there.SizeInBytes != u64::MAX && there.Alignment == at.Alignment { there.SizeInBytes } else { 0 }
    } else {
        0
    };
    let (pool, is_small) = pool_for(info.Alignment.max(1), small_apart());
    let block_bytes = if is_small { small_block_bytes() } else { BLOCK };
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let (piece, heap, again) = take_from(pool, info.SizeInBytes, info.Alignment.max(1), Ripe::now, || {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: block_bytes,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: texture_heap_flags(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, "no block of texture memory");
        }
        if let Some(h) = &heap
            && let Err(e) = crate::host::resident(device, h).and_then(|()| crate::host::mapped(device))
        {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, "a block of texture memory is not resident");
            return None;
        }
        heap
    })?;
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            HELD.fetch_add(piece.len, Ordering::Relaxed);
            if std::ptr::eq(pool, &SMALL) {
                HELD_SMALL.fetch_add(piece.len, Ordering::Relaxed);
            }
            counted(piece, small, true);
            give_back_to(&made, piece, small, pool);
            made_now(&made);
            #[cfg(feature = "diagnostics")]
            {
                crate::book::made(&made, || "a texture in a block".into());
                where_the_card_reads(&heap, &made, piece);
                crate::book::block(&heap, &made, piece.start, block_bytes);
                crate::book::note(made.as_raw() as usize, || {
                    let block = lock(pool).blocks.get(piece.block).and_then(Option::as_ref).map(|b| (b.made, b.since));
                    let (submission, since) = block.unwrap_or_default();
                    format!(
                        "; piece {:#x}+{:#x} of block {} {:#x} made {:.1} s before it at submission {submission}, used before: {again}, made at submissions {:?}",
                        piece.start,
                        piece.len,
                        piece.block,
                        heap.as_raw() as usize,
                        now().saturating_sub(since) as f64 / 1e3,
                        crate::host::submissions()
                    )
                });
            }
            Some(made)
        }
        _ => {
            lock(pool).give(piece, now());
            None
        }
    }
}

/// Whether upload buffers and shared buffers (the PC's memory, which the
/// CPU maps) of up to [`BUFFER_MOST`] are cut from blocks
/// (`VICTORY_BUFFER_POOL=0`: each an allocation of its own, as before).
///
/// Each was a committed resource made resident on the thread that asked
/// for it, about a millisecond each and up to 22 ms while the system pages.
/// A play log of 2026-11-28 02:20
/// counted in each 5 seconds of play 300 to 441 upload buffers made (355 to
/// 693 ms of waiting) and 220 to 382 shared buffers (180 to 790 ms), on the
/// threads that translate and submit the title's lists; the card's own
/// buffers were 44 to 51 (about 30 ms). Cut from a block, a buffer is one
/// placement and one mapping; the block's residency is waited for once per
/// 64 MiB.
///
/// A piece used before is zeroed by the CPU before it is handed out: a
/// committed buffer starts as zeros, and callers count on that (the host
/// copies of title buffers are compared against their card side, which
/// began as zeros). The card's own buffers are not pooled: no CPU can zero
/// them.
pub(crate) fn buffers_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BUFFER_POOL").is_none_or(|v| v != "0"))
}

/// The largest buffer [`cpu_buffer`] cuts from a block; larger ones are
/// allocations of their own.
const BUFFER_MOST: u64 = 4 << 20;

/// Empty blocks of buffers kept ([`room`]): they are the PC's memory, and
/// commit charge (a log of 2026-11-28 had 674 MB of it left).
const BUFFERS_KEPT: usize = 2;

/// The piece a buffer of `size` bytes takes in a block: buffers lie at
/// multiples of 64 KiB. `None`: larger than [`BUFFER_MOST`], not cut from
/// a block.
fn buffer_piece(size: u64) -> Option<u64> {
    (size <= BUFFER_MOST).then(|| size.max(1).next_multiple_of(u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT)))
}

/// Where a buffer of [`cpu_buffer`] lies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum CpuBuffer {
    /// An upload buffer (`crate::host::Host::upload_buffer`): the card
    /// reads it, the CPU writes it (write-combined).
    Upload,
    /// A shared buffer (`crate::host::Host::shared_buffer_now`): the PC's
    /// memory, cached, which shaders may read and write.
    Shared,
}

/// Buffers cut from blocks since the start, by kind (upload, shared).
pub(crate) static CUT_BUFFERS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A buffer of `size` bytes in a block of `kind`, mapped, all zeros: what
/// `Host::upload_buffer` or `Host::shared_buffer_now` would have made.
/// `None`: not pooled (switched off, or larger than [`BUFFER_MOST`]) or the
/// host refused; the caller makes an allocation of its own then.
pub(crate) fn cpu_buffer(device: &ID3D12Device, kind: CpuBuffer, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    if !buffers_on() {
        return None;
    }
    const ALIGN: u64 = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;
    let len = buffer_piece(size)?;
    let pool = match kind {
        CpuBuffer::Upload => &UPLOADS,
        CpuBuffer::Shared => &SHARED,
    };
    let (piece, heap, again) = take_from(pool, len, ALIGN, || Ripe::ALL, || {
        let properties = match kind {
            CpuBuffer::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            CpuBuffer::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        };
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: BLOCK,
            Properties: properties,
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | crate::host::not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, ?kind, "no block of buffers");
            return None;
        }
        let heap = heap?;
        let waited = crate::host::resident(device, &heap).and_then(|()| match kind {
            CpuBuffer::Upload => Ok(()),
            CpuBuffer::Shared => crate::host::mapped(device),
        });
        if let Err(e) = waited {
            tracing::warn!(error = %e, ?kind, "a block of buffers is not resident");
            return None;
        }
        Some(heap)
    })?;
    let (flags, state) = match kind {
        CpuBuffer::Upload => (D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ),
        CpuBuffer::Shared => (D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON),
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let placed = unsafe { device.CreatePlacedResource(&heap, piece.start, &desc, state, None, &mut made) };
    let Some(made) = placed.ok().and(made) else {
        lock(pool).give(piece, now());
        return None;
    };
    let mut data = std::ptr::null_mut();
    // SAFETY: the whole of a CPU-visible buffer.
    if unsafe { made.Map(0, None, Some(&mut data)) }.is_err() || data.is_null() {
        lock(pool).give(piece, now());
        return None;
    }
    if again {
        // SAFETY: the mapping holds `size` bytes, ours alone.
        unsafe { std::ptr::write_bytes(data.cast::<u8>(), 0, size as usize) };
    }
    give_back_to(&made, piece, 0, pool);
    CUT_BUFFERS[kind as usize].fetch_add(1, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    crate::book::made(&made, || match kind {
        CpuBuffer::Upload => "an upload buffer in a block".into(),
        CpuBuffer::Shared => "a shared buffer in a block".into(),
    });
    Some((made, data.cast()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Pool::fits` (the first-upload check with the small textures apart)
    /// says yes exactly when `Pool::cut` would find a range in a block there
    /// is, without taking it: fragmented free bytes that no range holds are
    /// no room, alignment counts, and nothing changes.
    #[test]
    fn fits_answers_as_cut_would_without_taking() {
        const K: u64 = 1 << 10;
        let mut pool: Pool<u32> = Pool::new(SPARE_KEPT);
        assert!(!pool.fits(4 * K, 4 * K), "no block, no room");
        pool.add(1, 0);
        // A block cut into 64 KiB pieces, every other one given back: 32 MiB
        // free in all, no range wider than 64 KiB.
        let pieces: Vec<u64> = (0..BLOCK / (64 * K)).map(|_| pool.blocks[0].as_mut().unwrap().free.take(64 * K, 64 * K).unwrap()).collect();
        for &start in pieces.iter().step_by(2) {
            pool.blocks[0].as_mut().unwrap().free.give(start, 64 * K);
        }
        assert!(pool.fits(64 * K, 64 * K));
        assert!(pool.fits(4 * K, 4 * K));
        assert!(!pool.fits(128 * K, 64 * K), "32 MiB free, but in 64 KiB ranges");
        // Alignment: a 60 KiB range at 4 KiB takes 8 KiB at 4 KiB, not at 64 KiB.
        let ranges = Ranges(BTreeMap::from([(4 * K, 60 * K)]));
        assert!(ranges.fits(8 * K, 4 * K));
        assert!(!ranges.fits(8 * K, 64 * K));
        // As `take`, for every length and both alignments, and unchanged.
        for len in [4 * K, 8 * K, 60 * K, 64 * K, 128 * K] {
            for align in [4 * K, 64 * K] {
                let before = ranges.0.clone();
                let fits = ranges.fits(len, align);
                assert_eq!(ranges.0, before);
                let mut copy = Ranges(before);
                assert_eq!(fits, copy.take(len, align).is_some(), "len {len} align {align}");
            }
        }
        let free_before: u64 = pool.blocks[0].as_ref().unwrap().free.0.values().sum();
        let _ = pool.fits(64 * K, 64 * K);
        assert_eq!(pool.blocks[0].as_ref().unwrap().free.0.values().sum::<u64>(), free_before);
        // A second, empty block: any piece a block may hold fits.
        pool.add(2, 0);
        assert!(pool.fits(BLOCK / 2, 64 * K));
    }

    #[test]
    fn first_upload_fit_matches_cut_before_and_after_a_piece_rests() {
        for ripe in [Ripe::ALL, Ripe { started: 5, finished: 4, ahead: 1 }] {
            let mut pool = Pool::new(SPARE_KEPT);
            pool.add((), ripe.started);
            let len = BLOCK / 2;
            let align = 64 << 10;
            let (block, start) = pool.cut(len, align, 0, ripe).unwrap().unwrap();
            pool.cut(len, align, 0, ripe).unwrap().unwrap();
            pool.give(Piece { block, start, len }, 0);

            for time in [REST - 1, REST] {
                let resting = pool.resting.len();
                let (added, free) = pool.first_upload_fit(len, align, len, time);
                assert_eq!(free, len); // Includes the resting piece.
                // Read only: the piece still rests, the ranges are as they were.
                assert_eq!(pool.resting.len(), resting);
                assert!(!pool.fits(len, align));
                // ... and the answer is what a cut at that moment finds.
                assert_eq!(added == 0, time == REST);
                assert_eq!(pool.cut(len, align, time, ripe).unwrap().is_some(), added == 0);
            }
        }
        // Above the half-block cutoff only a pool with blocks made ahead
        // can cut the piece, even when an entire block is empty.
        let mut pool = Pool::new(SPARE_KEPT);
        pool.add((), 5);
        assert_eq!(pool.cut(BLOCK, 4096, 0, Ripe::ALL), None);
        let ripe = Ripe { started: 5, finished: 4, ahead: 1 };
        assert!(pool.fits(BLOCK, 4096));
        assert!(pool.cut(BLOCK, 4096, 0, ripe).unwrap().is_some());
    }

    #[test]
    fn first_upload_at_budget_uses_the_pool_selected_by_host_alignment() {
        use crate::resource::{FirstUpload, first_upload_decision_with};
        const MIB: u64 = 1 << 20;
        let budget = 10_500 * MIB;
        for (free_small, len, align, expected) in [
            (true, 256 << 10, 4096, FirstUpload::Allow),
            (false, 256 << 10, 4096, FirstUpload::WholeCard),
            (true, 4 * MIB, 64 << 10, FirstUpload::WholeCard),
        ] {
            let mut small = Pool::new(SPARE_KEPT);
            let mut regular = Pool::new(SPARE_KEPT);
            if free_small { &mut small } else { &mut regular }.add((), 0);
            let decision = first_upload_decision_with(Some([budget, budget, 0, 0]), len, false, false, 128, 5000 * MIB, || {
                let pool = if pool_for(align, true).1 { &mut small } else { &mut regular };
                pool.first_upload_fit(len, align, 0, 0).0
            });
            assert_eq!(decision, expected);
        }
    }

    /// The pool is asked only where a new block (or a wider allocation of
    /// its own) could reach the budget.
    #[test]
    fn first_upload_asks_its_pool_only_near_the_budget() {
        const M: u64 = 1 << 20;
        let budget = 10_000 * M;
        assert!(!first_upload_near_budget(budget, budget - BLOCK - 1, M));
        assert!(first_upload_near_budget(budget, budget - BLOCK, M));
        assert!(first_upload_near_budget(budget, budget + 500 * M, M));
        // Wider than a block: its own bytes count.
        assert!(first_upload_near_budget(budget, budget - 100 * M, 100 * M));
        assert!(!first_upload_near_budget(budget, budget - 101 * M, 100 * M));
    }

    /// What size of buffer is cut from a block, and the piece it takes.
    #[test]
    fn buffers_up_to_four_mib_are_cut_at_multiples_of_64_kib() {
        assert_eq!(buffer_piece(0), Some(64 << 10));
        assert_eq!(buffer_piece(1), Some(64 << 10));
        assert_eq!(buffer_piece(64 << 10), Some(64 << 10));
        assert_eq!(buffer_piece((64 << 10) + 1), Some(128 << 10));
        assert_eq!(buffer_piece(BUFFER_MOST), Some(BUFFER_MOST));
        assert_eq!(buffer_piece(BUFFER_MOST + 1), None);
        assert_eq!(buffer_piece(64 << 20), None);
    }

    /// Upload and shared buffers cut from blocks: apart, mapped, all zeros
    /// (also a piece used again after its rest), known as cut from a block,
    /// and their pieces back in the pool once they go.
    #[test]
    fn buffers_cut_from_blocks_start_as_zeros_and_come_back() {
        let Some(host) = crate::host::host() else { return };
        if !buffers_on() {
            return;
        }
        for kind in [CpuBuffer::Upload, CpuBuffer::Shared] {
            let a = cpu_buffer(&host.device, kind, 1000).expect("a buffer");
            let b = cpu_buffer(&host.device, kind, 70_000).expect("a buffer");
            assert!(in_block(&a.0) && in_block(&b.0));
            // SAFETY: plain queries of live buffers.
            let (at_a, at_b) = unsafe { (a.0.GetGPUVirtualAddress(), b.0.GetGPUVirtualAddress()) };
            assert!(at_a.abs_diff(at_b) >= 1000, "{kind:?}: the buffers overlap");
            // SAFETY: the buffers' mappings.
            unsafe {
                assert!(std::slice::from_raw_parts(a.1, 1000).iter().all(|&x| x == 0));
                std::ptr::write_bytes(a.1, 0xab, 1000);
                std::ptr::write_bytes(b.1, 0xcd, 70_000);
            }
            drop((a, b));
            // Past the rest, the same pieces are cut again, and zeroed.
            std::thread::sleep(std::time::Duration::from_millis(REST + 100));
            let mut again = Vec::new();
            for _ in 0..4 {
                let c = cpu_buffer(&host.device, kind, 70_000).expect("a buffer");
                // SAFETY: the buffer's mapping.
                assert!(unsafe { std::slice::from_raw_parts(c.1, 70_000) }.iter().all(|&x| x == 0), "{kind:?}: not zeros");
                again.push(c);
            }
        }
        // A committed buffer is not one.
        let (own, _) = host.upload_buffer_own(4096).expect("a buffer");
        assert!(!in_block(&own));
    }

    /// The card reads what the CPU wrote into an upload buffer cut from a
    /// block, and writes a shared buffer cut from a block where the CPU
    /// reads it: buffers at other places than a block's start, beside
    /// others in the same block.
    #[test]
    fn the_card_reads_and_writes_buffers_cut_from_blocks() {
        let Some(host) = crate::host::host() else { return };
        if !buffers_on() {
            return;
        }
        const LEN: usize = 100_000;
        let device = &host.device;
        // Two of each, so that the second lies past the first in its block.
        let _first_upload = cpu_buffer(device, CpuBuffer::Upload, LEN as u64).expect("an upload buffer");
        let _first_shared = cpu_buffer(device, CpuBuffer::Shared, LEN as u64).expect("a shared buffer");
        let (from, from_data) = cpu_buffer(device, CpuBuffer::Upload, LEN as u64).expect("an upload buffer");
        let (to, to_data) = cpu_buffer(device, CpuBuffer::Shared, LEN as u64).expect("a shared buffer");
        let pattern: Vec<u8> = (0..LEN).map(|i| (i * 7 + i / 251) as u8).collect();
        // SAFETY: the buffers' mappings, `LEN` bytes each.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), from_data, LEN);
            std::ptr::write_bytes(to_data, 0xee, LEN);
        }
        // SAFETY: plain object creation and a copy between two live
        // buffers, waited for before they go.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .expect("a queue");
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("an allocator");
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).expect("a list");
            list.CopyBufferRegion(&to, 0, &from, 0, LEN as u64);
            list.Close().expect("the list closed");
            queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence");
            queue.Signal(&fence, 1).expect("a signal");
            let started = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                assert!(started.elapsed() < std::time::Duration::from_secs(10), "the copy never ran");
                std::thread::yield_now();
            }
            assert!(std::slice::from_raw_parts(to_data, LEN) == pattern.as_slice(), "the card's copy differs");
        }
    }

    /// Acceptance: buffers of 64 KiB, the size most are, cut from a block
    /// against made each as an allocation of its own (what the threads that
    /// translate and submit lists made 60 to 90 a second of, each kind, in
    /// a play log of 2026-11-28). Prints both times; with
    /// `VICTORY_ACCEPTANCE=1`, in a release build and a run of its own
    /// (`cargo test --release -p victory-gpu --lib acceptance_buffers --
    /// --test-threads=1`), fails unless the pool is at least five times as
    /// fast. Measured 118 to 139 times on an RTX 5070 Ti.
    #[test]
    fn acceptance_buffers_cut_from_blocks() {
        let Some(host) = crate::host::host() else { return };
        if !buffers_on() {
            return;
        }
        const N: usize = 256;
        const SIZE: u64 = 64 << 10;
        let best_of = |work: &mut dyn FnMut()| {
            (0..3)
                .map(|_| {
                    let began = std::time::Instant::now();
                    work();
                    began.elapsed()
                })
                .min()
                .unwrap_or_default()
        };
        for kind in [CpuBuffer::Upload, CpuBuffer::Shared] {
            let own = best_of(&mut || {
                let made: Vec<_> = (0..N)
                    .map(|_| match kind {
                        CpuBuffer::Upload => host.upload_buffer_own(SIZE),
                        CpuBuffer::Shared => host.shared_buffer_own(SIZE),
                    })
                    .collect();
                assert!(made.iter().all(Option::is_some));
            });
            // The block is made first, once, as a frame's first buffer
            // would make it; what is timed is a frame's buffers after it.
            drop(cpu_buffer(&host.device, kind, SIZE));
            let cut = best_of(&mut || {
                let made: Vec<_> = (0..N).map(|_| cpu_buffer(&host.device, kind, SIZE)).collect();
                assert!(made.iter().all(Option::is_some));
            });
            let ratio = own.as_secs_f64() / cut.as_secs_f64().max(1e-9);
            eprintln!(
                "acceptance: {N} {kind:?} buffers of 64 KiB: own allocations {:.3} ms, cut from a block {:.3} ms, {ratio:.1} times as fast",
                own.as_secs_f64() * 1e3,
                cut.as_secs_f64() * 1e3
            );
            let checked = std::env::var_os("VICTORY_ACCEPTANCE").is_some_and(|v| v == "1");
            assert!(!checked || cfg!(debug_assertions) || ratio >= 5.0, "{kind:?}: {ratio:.2} times as fast, asked for 5");
        }
    }

    /// Textures of 4 KiB multiples go to blocks of their own when kept
    /// apart; everything else, and everything when not, to the others.
    #[test]
    fn small_textures_are_cut_from_blocks_of_their_own() {
        let small = |alignment: u64, apart: bool| pool_for(alignment, apart).1;
        assert!(small(4096, true));
        assert!(!small(64 << 10, true));
        assert!(!small(4 << 20, true));
        assert!(!small(4096, false));
        assert!(std::ptr::eq(pool_for(4096, true).0, &SMALL));
        assert!(std::ptr::eq(pool_for(64 << 10, true).0, &TEXTURES));
    }

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.take(100, 64), Some(0));
        assert_eq!(r.take(100, 64), Some(128));
        assert_eq!(r.take(28, 4), Some(100));
        assert_eq!(r.take(2000, 4), None);
        r.give(128, 100);
        r.give(0, 100);
        assert!(!r.whole(1024));
        r.give(100, 28);
        assert!(r.whole(1024));
    }

    /// Two blocks, the first left with one piece, the second half full; a
    /// new piece is cut from the block `fullest` asks for. Returns the
    /// block of the new piece, the sparse block, and the pool.
    fn sparse_and_half(fullest: bool) -> (usize, Piece, Pool<u32>) {
        FULLEST_IN_TEST.with(|c| c.set(fullest));
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let pieces: Vec<Piece> = (0..48).map(|_| pool.take(BLOCK / 32, 65536, 0, make).unwrap().0).collect();
        assert_eq!(pool.blocks(), 2);
        let first = pieces[0].block;
        let (sparse, _dense): (Vec<Piece>, Vec<Piece>) = pieces.into_iter().partition(|p| p.block == first);
        let kept = sparse[0];
        for p in sparse.into_iter().skip(1) {
            pool.give(p, 0);
        }
        pool.rested(REST);
        if fullest {
            // What a block holds is what of it is not free.
            for block in pool.blocks.iter().flatten() {
                assert_eq!(block.held, BLOCK - block.free.0.values().sum::<u64>());
            }
        }
        let (p, _, _) = pool.take(BLOCK / 32, 65536, REST, make).unwrap();
        FULLEST_IN_TEST.with(|c| c.set(false));
        (p.block, kept, pool)
    }

    /// With `VICTORY_POOL_FULLEST=1` a piece is cut from the fullest block
    /// with room, so that a sparse block empties as its pieces go and is let
    /// go (upstream 5b6d24c7's test); off, from the first block with room.
    #[test]
    fn pieces_are_cut_from_the_fullest_block_with_room() {
        let (to, kept, _) = sparse_and_half(false);
        assert_eq!(to, kept.block, "off: the first block with room, as before");

        let (to, kept, mut pool) = sparse_and_half(true);
        assert_ne!(to, kept.block, "on: a new piece goes to the fuller block");
        // The last piece of the sparse block back: the block goes.
        FULLEST_IN_TEST.with(|c| c.set(true));
        let blocks = pool.blocks();
        pool.give(kept, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), blocks - 1);
        FULLEST_IN_TEST.with(|c| c.set(false));
    }

    /// [`Ranges::fits`] says what [`Ranges::take`] would find.
    #[test]
    fn ranges_fit_where_they_would_be_taken() {
        let mut r = Ranges::new(1024);
        r.take(100, 1);
        r.take(300, 1);
        r.give(0, 100);
        // Free: [0, 100) and [400, 1024).
        for (len, align) in [(100, 1), (101, 1), (624, 1), (625, 1), (600, 256), (512, 512), (513, 512), (90, 64)] {
            let fits = r.fits(len, align);
            let mut copy = Ranges(r.0.clone());
            assert_eq!(fits, copy.take(len, align).is_some(), "{len} at {align}");
        }
    }

    #[test]
    fn the_census_counts_what_is_free_resting_and_how_full_blocks_are() {
        let mut pool: Pool<u32> = Pool::new(2);
        let (kept, ..) = pool.take(BLOCK / 2, 64 << 10, 0, || Some(1)).unwrap();
        let (given, ..) = pool.take(1 << 20, 64 << 10, 0, || Some(1)).unwrap();
        assert_eq!((kept.start, given.start), (0, BLOCK / 2));
        let c = pool.census();
        assert_eq!((c.blocks, c.empty, c.ranges, c.resting), (1, 0, 1, 0));
        assert_eq!(c.free, BLOCK / 2 - (1 << 20));
        assert_eq!(c.full, [0, 0, 1, 0]);
        // A piece given back rests: neither held nor free.
        pool.give(given, 0);
        let c = pool.census();
        assert_eq!((c.resting, c.free, c.full), (1 << 20, BLOCK / 2 - (1 << 20), [0, 0, 1, 0]));
        pool.reclaim(REST, 2, false);
        let c = pool.census();
        assert_eq!((c.resting, c.free, c.ranges, c.largest, c.wide), (0, BLOCK / 2, 1, BLOCK / 2, BLOCK / 2));
        assert_eq!(c.full, [0, 0, 1, 0]);
    }

    #[test]
    fn textures_are_counted_by_their_piece() {
        assert_eq!([0x1_0000, 0x1_0001, 0x4_0000, 0x10_0000, 0x40_0000, 0x40_0001].map(class), [0, 1, 1, 2, 3, 4]);
    }

    #[test]
    fn empty_blocks_stay_while_the_card_has_room() {
        assert_eq!(spares(Some([100, 84, 0, 0]), true), SPARE_KEPT);
        assert_eq!(spares(Some([100, 85, 0, 0]), true), SPARE);
        assert_eq!(spares(Some([100, 10, 0, 0]), false), SPARE);
        assert_eq!(spares(None, true), SPARE);
    }

    /// `VICTORY_SPARE_BLOCKS`: unset or not a number keeps 64, as before;
    /// a number is clamped to 2..=64, so `0` keeps 2, as under pressure.
    #[test]
    fn spare_blocks_cap_the_empty_blocks_kept_with_room() {
        assert_eq!(spare_blocks_from(None), SPARE_KEPT);
        assert_eq!(spare_blocks_from(Some("")), SPARE_KEPT);
        assert_eq!(spare_blocks_from(Some("many")), SPARE_KEPT);
        assert_eq!(spare_blocks_from(Some("-1")), SPARE_KEPT);
        assert_eq!(spare_blocks_from(Some("0")), SPARE);
        assert_eq!(spare_blocks_from(Some("1")), SPARE);
        assert_eq!(spare_blocks_from(Some(" 8 ")), 8);
        assert_eq!(spare_blocks_from(Some("64")), SPARE_KEPT);
        assert_eq!(spare_blocks_from(Some("1000")), SPARE_KEPT);
    }

    #[test]
    fn a_failed_block_is_not_retried_for_each_small_upload() {
        let mut pool: Pool<u32> = Pool::new(2);
        let calls = std::cell::Cell::new(0);
        let refuse = || { calls.set(calls.get() + 1); None };
        for size in [704008, 179720, 179720, 24080, 48648, 524288, 89616, 351760] {
            assert!(pool.take(size, 512, 12, refuse).is_none());
        }
        assert_eq!(calls.get(), 1);
        assert!(pool.take(24080, 512, 1012, || Some(1)).is_some());
    }

    // (Upstream e60ec469's two tests, as they were.)
    #[test]
    fn host_spare_budget_is_independent_of_vram_and_recovers() {
        assert_eq!(host_spares(SPARE_KEPT, false, false, false), (STAGING_KEPT, BUFFERS_KEPT));
        assert_eq!(host_spares(SPARE_KEPT, false, true, false), (1, 1));
        assert_eq!(host_spares(SPARE_KEPT, true, false, false), (1, 1));
        assert_eq!(host_spares(SPARE_KEPT, false, false, true), (0, 0));
        assert_eq!(host_spares(SPARE, false, false, false), (SPARE, BUFFERS_KEPT));
    }

    #[test]
    fn host_budget_survives_four_hundred_allocation_cycles() {
        // Independent fixture budgets: no modifications to production globals.
        static BUDGET: AtomicUsize = AtomicUsize::new(0);
        BUDGET.store(0, Ordering::Relaxed);
        let mut pool = Pool::with_budget(STAGING_KEPT, &BUDGET);
        // Hold half a block across all cycles. A resting piece cannot be
        // reclaimed or reused until REST has elapsed.
        let (live, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1u32)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        pool.rested(REST - 1);
        assert_eq!(pool.resting.len(), 1);
        assert_eq!(pool.blocks(), 1);
        for i in 0..400u64 {
            let tick = REST + i * (REST + 1);
            // Fill the free half of the live block, then force one new
            // block. Returning both must leave no entirely idle blocks.
            let (half, _, _) = pool.take(BLOCK / 2, 1, tick, || Some(3)).unwrap();
            assert_eq!(half.block, live.block);
            let (piece, _, _) = pool.take(BLOCK / 2, 1, tick, || Some(4)).unwrap();
            assert_ne!(piece.block, live.block);
            pool.give(half, tick);
            pool.give(piece, tick);
            pool.rested(tick + REST);
            assert_eq!(pool.census().empty, 0);
            assert_eq!(pool.blocks(), 1);
            assert!(pool.blocks[live.block].is_some());
            assert!(pool.blocks[piece.block].is_none());
        }
        // Recovery restores a bounded spare budget on the allocation path.
        BUDGET.store(2, Ordering::Relaxed);
        for i in 0..4 {
            pool.add(i, 0);
        }
        pool.reclaim(1_000_000, BUDGET.load(Ordering::Relaxed), true);
        assert_eq!(pool.census().empty, 2);
        assert_eq!(pool.blocks(), 3);
        BUDGET.store(0, Ordering::Relaxed);
        pool.rested(1_000_001);
        assert_eq!(pool.blocks(), 1);
    }

    /// A mirror with the same value would still race across a limit change.
    #[test]
    fn each_pool_reads_its_own_line() {
        assert!(std::ptr::eq(lock(&TEXTURES).budget, &SPARES));
        assert!(std::ptr::eq(lock(&SMALL).budget, &SPARES));
        for (most, budget) in [(STAGING_KEPT, &STAGING_SPARES), (BUFFERS_KEPT, &BUFFER_SPARES)] {
            for own in [false, true] {
                let pool = host_pool::<()>(most, budget, own).into_inner().unwrap();
                assert!(std::ptr::eq(pool.budget, if own { budget } else { &SPARES }));
            }
        }
        let staging = if staging_own() { &STAGING_SPARES } else { &SPARES };
        let buffers = if staging_own() { &BUFFER_SPARES } else { &SPARES };
        assert!(std::ptr::eq(lock(&STAGING).budget, staging));
        assert!(std::ptr::eq(lock(&UPLOADS).budget, buffers));
        assert!(std::ptr::eq(lock(&SHARED).budget, buffers));
    }

    #[test]
    fn budget_tick_reclaims_idle_blocks_without_reusing_live_or_resting_pieces() {
        let mut pool = Pool::new(STAGING_KEPT);
        let (held, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        for i in 0..12 {
            pool.add(i, 0);
        }
        pool.reclaim(0, SPARE_KEPT, true);
        assert_eq!(pool.blocks(), STAGING_KEPT + 1);
        pool.reclaim(REST - 1, SPARE, true);
        assert_eq!(pool.blocks(), SPARE + 1);
        assert_eq!(pool.resting.len(), 1);
        pool.reclaim(REST, 0, true);
        assert_eq!(pool.blocks(), 1);
        assert!(pool.resting.is_empty());
        pool.give(held, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn pieces_never_overlap_and_rest_before_they_are_used_again() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken: Vec<Piece> = Vec::new();
        for i in 0..500u64 {
            let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
            assert!(!again);
            assert!(taken.iter().all(|q| q.block != p.block || p.start + p.len <= q.start || q.start + q.len <= p.start));
            taken.push(p);
        }
        let blocks = pool.blocks();
        assert!(blocks >= 2);
        // Given back at 10: not used again before 10 + REST.
        let first = taken[0];
        pool.give(first, 10);
        let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
        assert_ne!((p.block, p.start), (first.block, first.start));
        let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
        assert_eq!((q.block, q.start, again), (first.block, first.start, true));
        // Everything back: the empty blocks past the spare ones go.
        for p in taken.drain(1..).chain([p, q]) {
            pool.give(p, 20);
        }
        pool.rested(20 + REST);
        assert_eq!(pool.blocks(), blocks.min(SPARE));
        // Too big for a block, and a block that cannot be made.
        assert!(pool.take(BLOCK, 65536, 30, make).is_none());
        let mut none: Pool<u32> = Pool::new(SPARE);
        assert!(none.take(65536, 65536, 0, || None).is_none());
    }

    /// A block is made with the pool's lock let go (making one waits for
    /// residency, up to a second near the card's budget), it is marked with
    /// the submissions begun after its making, and a block made ahead is
    /// counted off again whether it was made or not.
    #[test]
    fn blocks_are_made_with_the_pool_let_go() {
        static POOL: Mutex<Pool<u64>> = Mutex::new(Pool::new(SPARE_KEPT));
        let made = std::cell::Cell::new(0u64);
        let make = || {
            assert!(POOL.try_lock().is_ok(), "a block was made with the pool's lock held");
            made.set(made.get() + 1);
            Some(made.get())
        };
        // Ten more submissions begun for every block made: a mark taken
        // before a making would be ten lower.
        let ripe = || Ripe { started: made.get() * 10, finished: 0, ahead: 2 };
        let (piece, memory, again) = take_from(&POOL, BLOCK / 2, 65536, ripe, make).unwrap();
        assert_eq!((piece.start, memory, again), (0, 1, false));
        assert_eq!(made.get(), 2, "one more made ahead");
        {
            let p = lock(&POOL);
            let marks: Vec<u64> = p.blocks.iter().flatten().map(|b| b.made).collect();
            assert_eq!(marks, [10, 20]);
            assert_eq!(p.making_ahead, 0);
        }
        // Block 2 is empty, so one more is made ahead; then that one fails.
        assert_eq!(take_from(&POOL, BLOCK / 2, 65536, ripe, make).unwrap().1, 1);
        assert_eq!(made.get(), 3);
        let refuse = || {
            assert!(POOL.try_lock().is_ok(), "a block was made with the pool's lock held");
            None
        };
        let full = || Ripe { started: 100, finished: 100, ahead: 4 };
        assert!(take_from(&POOL, BLOCK / 2, 65536, full, refuse).is_some(), "cut from a block there is");
        let p = lock(&POOL);
        assert_eq!(p.making_ahead, 0, "a block not made is counted off");
        assert!(!p.may_grow(now()), "and blocks are not asked for again at once");
    }

    #[test]
    fn pieces_come_from_blocks_older_than_the_lists_that_run() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let at = |started, finished| Ripe { started, finished, ahead: 2 };
        let take = |pool: &mut Pool<u64>, ripe| pool.take_ripe(BLOCK / 2, 65536, 0, ripe, make).unwrap().1;
        // Nothing runs: at once, and two are made ahead, one a time.
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 2);
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 3);
        // 4 is made while submission 5 runs.
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(made.get(), 4);
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        // None is ripe: the oldest; it is ripe once 5 has finished.
        assert_eq!(take(&mut pool, at(7, 4)), 4);
        assert_eq!(take(&mut pool, at(7, 5)), 4);
        // A whole block's worth too.
        assert_eq!(pool.take_ripe(BLOCK, 65536, 0, at(8, 7), make).unwrap().1, 5);
        // Off: the first with room, whatever its age, none ahead.
        let n = made.get();
        assert_eq!(pool.take(BLOCK / 2, 65536, 0, make).unwrap().1, 6);
        assert_eq!(made.get(), n);
        assert!(pool.take(BLOCK, 65536, 0, make).is_none());
    }

    /// Milliseconds calls took, summed up: mean, median, 99th percentile,
    /// longest.
    fn spread(mut ms: Vec<f64>) -> String {
        ms.sort_by(f64::total_cmp);
        let at = |q: f64| ms[((ms.len() - 1) as f64 * q).round() as usize];
        format!(
            "{} calls: mean {:.3} ms, median {:.3}, 99th {:.3}, longest {:.3}",
            ms.len(),
            ms.iter().sum::<f64>() / ms.len() as f64,
            at(0.5),
            at(0.99),
            ms[ms.len() - 1]
        )
    }

    /// A texture of `side` x `side` RGBA8, one level: 4 x side^2 bytes.
    fn square(side: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: side,
            Height: side as u32,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    /// Bench (`--ignored --nocapture`, with `VICTORY_RIPE_BLOCKS=0`): a
    /// thread places textures of 256 KiB, which blocks with pieces have
    /// room for, while another places textures of 24 MiB, which need a new
    /// block every second one.
    #[test]
    #[ignore]
    fn bench_textures_placed_while_another_thread_makes_blocks() {
        let Some(host) = crate::host::host() else { return };
        let (small, big) = (square(256), square(2560));
        let stop = std::sync::atomic::AtomicBool::new(false);
        // SAFETY: valid descriptions, here and below.
        let mut keep: Vec<ID3D12Resource> = (0..4).filter_map(|_| unsafe { texture(&host.device, &small, D3D12_RESOURCE_STATE_COMMON) }).collect();
        let mut ms = Vec::new();
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut held = std::collections::VecDeque::new();
                while !stop.load(Ordering::Relaxed) {
                    held.extend(unsafe { texture(&host.device, &big, D3D12_RESOURCE_STATE_COMMON) });
                    if held.len() > 16 {
                        held.pop_front();
                    }
                }
            });
            std::thread::sleep(std::time::Duration::from_millis(100));
            for _ in 0..1000 {
                let began = std::time::Instant::now();
                keep.extend(unsafe { texture(&host.device, &small, D3D12_RESOURCE_STATE_COMMON) });
                ms.push(began.elapsed().as_secs_f64() * 1e3);
            }
            stop.store(true, Ordering::Relaxed);
        });
        eprintln!(
            "textures of 256 KiB placed while another thread makes blocks: {}",
            spread(ms)
        );
    }



    /// Bench (`--ignored --nocapture`): a thread stages pieces of 64 KiB
    /// while another stages pieces of 8 MiB and keeps them, so that new
    /// staging blocks are made.
    #[test]
    #[ignore]
    fn bench_staging_while_another_thread_makes_blocks() {
        let Some(host) = crate::host::host() else { return };
        let stop = std::sync::atomic::AtomicBool::new(false);
        let mut ms = Vec::new();
        let mut keep = Vec::new();
        keep.extend(staging(host, 64 << 10));
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut held = std::collections::VecDeque::new();
                while !stop.load(Ordering::Relaxed) {
                    held.extend(staging(host, 8 << 20));
                    if held.len() > 64 {
                        held.pop_front();
                    }
                }
            });
            std::thread::sleep(std::time::Duration::from_millis(100));
            for _ in 0..1000 {
                let began = std::time::Instant::now();
                keep.extend(staging(host, 64 << 10));
                ms.push(began.elapsed().as_secs_f64() * 1e3);
            }
            stop.store(true, Ordering::Relaxed);
        });
        eprintln!(
            "staging of 64 KiB while another thread makes staging blocks: {}",
            spread(ms)
        );
    }

    /// Threads that place textures at once, some of them making new blocks
    /// (outside the pool's lock, [`take_from`]), get every texture,
    /// each in a piece of its own.
    #[test]
    fn threads_that_place_textures_at_once_make_blocks_and_keep_their_pieces_apart() {
        let Some(host) = crate::host::host() else { return };
        // 4 MiB each: 16 to a block, so 8 threads of 24 need new blocks
        // while others place theirs.
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1024,
            Height: 1024,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let made: Vec<ID3D12Resource> = std::thread::scope(|s| {
            let threads: Vec<_> = (0..8)
                .map(|_| {
                    s.spawn(|| {
                        (0..24)
                            // SAFETY: a valid description.
                            .filter_map(|_| unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            threads.into_iter().flat_map(|t| t.join().unwrap()).collect()
        });
        assert_eq!(made.len(), 8 * 24, "every texture was placed");
        // Each texture's piece is its own: no two of a block overlap.
        let pool = lock(&TEXTURES);
        let mut taken: Vec<(usize, u64, u64)> = Vec::new();
        for (i, block) in pool.blocks.iter().enumerate() {
            let Some(block) = block else { continue };
            let mut at = 0;
            for (&start, &len) in &block.free.0 {
                if start > at {
                    taken.push((i, at, start));
                }
                at = start + len;
            }
            if at < BLOCK {
                taken.push((i, at, BLOCK));
            }
        }
        let held: u64 = taken.iter().map(|&(_, a, b)| b - a).sum();
        drop(pool);
        assert!(held >= 8 * 24 * (4 << 20), "the pieces held cover every texture");
        drop(made);
        // SAFETY: plain query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        assert_eq!(host.log_messages(), None, "the debug layer found an error");
    }

    /// Threads that stage at once, some making new staging blocks (outside
    /// the pool's lock), each get pieces of their own that begin as zeros.
    #[test]
    fn threads_that_stage_at_once_get_zeroed_pieces_of_their_own() {
        let Some(host) = crate::host::host() else { return };
        const BYTES: usize = 8 << 20;
        // Bytes looked at: upload memory is write-combined, and the CPU
        // reads it slowly. One in every 4 KiB, and the last.
        let looked = |data: *mut u8| (0..BYTES).step_by(4096).chain([BYTES - 1]).map(move |i| unsafe { *data.add(i) });
        std::thread::scope(|s| {
            for t in 0..8u8 {
                s.spawn(move || {
                    // 8 of 8 MiB a thread: 64 MiB each, so new blocks are made.
                    let pieces: Vec<_> = (0..8).filter_map(|_| staging(host, BYTES as u64)).collect();
                    assert_eq!(pieces.len(), 8);
                    for (_, _, _, data) in &pieces {
                        // SAFETY: the piece's mapping, ours alone.
                        unsafe {
                            assert!(looked(*data).all(|b| b == 0), "a piece is not zeros");
                            std::ptr::write_bytes(*data, t + 1, BYTES);
                        }
                    }
                    for (_, _, _, data) in &pieces {
                        assert!(looked(*data).all(|b| b == t + 1), "another thread wrote this piece");
                    }
                });
            }
        });
    }

    /// A pooled texture's piece comes back when its last reference goes, not
    /// before; its staging piece begins as zeros.
    #[test]
    fn a_texture_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: a valid description.
        let Some(t) = (unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }) else { return };
        assert_eq!(crate::host::references(&t), 1, "what the texture holds is no reference to it");
        let resting = || lock(&TEXTURES).resting.len();
        let before = resting();
        let other = t.clone();
        drop(t);
        assert_eq!(resting(), before);
        drop(other);
        assert_eq!(resting(), before + 1);
        // SAFETY: the piece's mapping, 4096 bytes of it ours.
        unsafe {
            let (piece, _, at, data) = staging(host, 4096).unwrap();
            assert!(at.is_multiple_of(512));
            std::ptr::write_bytes(data, 0xAB, 4096);
            drop(piece);
            lock(&STAGING).rested(u64::MAX);
            let (_piece, _, _, data) = staging(host, 4096).unwrap();
            assert!((0..4096).all(|i| *data.add(i) == 0));
            // SAFETY: plain query.
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    /// Regression test (fails on pre-fix `pool::texture` using `host::fresh(1)`):
    /// shared texture pool blocks hold partially-uploaded streaming textures and
    /// textures created with `VICTORY_SHOW_AFTER=0`, so they must NEVER use
    /// `D3D12_HEAP_FLAG_CREATE_NOT_ZEROED` even when `VICTORY_NOT_ZEROED` is 1 or 2.
    #[test]
    fn shared_texture_pool_heap_flags_stay_zeroed() {
        for level in [0u8, 1, 2] {
            crate::host::set_not_zeroed_in_test(Some(level));
            let flags = texture_heap_flags();
            assert_eq!(
                flags & D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
                D3D12_HEAP_FLAG_NONE,
                "shared pool heap must never set CREATE_NOT_ZEROED at VICTORY_NOT_ZEROED={level}"
            );
        }
        crate::host::set_not_zeroed_in_test(None);
    }

    #[test]
    fn vram_tight_pool_small_blocks_fullest_and_room_line_spares() {
        // Unset parity: exact rel/v2.2-tester defaults.
        assert_eq!(small_block_bytes_for(false), BLOCK);
        assert_eq!(small_block_bytes_for(true), SMALL_BLOCK_TIGHT);
        assert!(!fullest_first_from(None, false));
        assert!(fullest_first_from(Some("1"), false));
        assert!(fullest_first_from(None, true));
        assert!(!fullest_first_from(Some("0"), true));

        // CARD8 80% room line: spares_tight stops hoarding empty blocks at 75% (not 85%!)
        // and drops to (1 regular, 0 small) = 64 MiB max empty blocks under pressure.
        let budget = 7000u64 << 20;
        let line_80 = budget / 100 * 80; // 5600 MiB; calm = 5250 MiB (75%)
        assert_eq!(spares_tight(Some([budget, 4800 << 20, 0, 0]), true, line_80, None), (SPARE, 1));
        assert_eq!(spares_tight(Some([budget, 5250 << 20, 0, 0]), true, line_80, None), (1, 0));
        assert_eq!(spares_tight(Some([budget, 5500 << 20, 0, 0]), true, line_80, None), (1, 0));
        assert_eq!(spares_tight(Some([budget, 4800 << 20, 0, 0]), false, line_80, None), (1, 0));
        assert_eq!(spares_tight(None, true, line_80, None), (1, 0));

        // 16 MiB small-texture Pool: allocates, reports 16 MiB first_upload_fit growth, and reclaims cleanly.
        static TIGHT_BUDGET: AtomicUsize = AtomicUsize::new(0);
        TIGHT_BUDGET.store(0, Ordering::Relaxed);
        let mut small_pool: Pool<u32> = Pool::with_block_bytes(SPARE_KEPT, &TIGHT_BUDGET, SMALL_BLOCK_TIGHT);
        let (p1, _, _) = small_pool.take(8 << 20, 4096, 0, || Some(1)).unwrap();
        let (p2, _, _) = small_pool.take(8 << 20, 4096, 0, || Some(2)).unwrap();
        assert_eq!(p1.block, p2.block);
        assert_eq!(small_pool.blocks(), 1);
        // Full 16 MiB block -> next piece would grow by 16 MiB (not 64 MiB!).
        assert_eq!(small_pool.first_upload_fit(64 << 10, 4096, SMALL_BLOCK_TIGHT, 0), (SMALL_BLOCK_TIGHT, 0));
        small_pool.give(p1, 0);
        small_pool.give(p2, 0);
        small_pool.reclaim(REST, 0, true);
        assert_eq!(small_pool.blocks(), 0, "empty 16 MiB block must reclaim to 0 under pressure");
    }

    #[test]
    fn ram_stack_vram_tight_pool_small_blocks_and_spares() {
        vram_tight_pool_small_blocks_fullest_and_room_line_spares();
    }

    #[test]
    fn reclaim_taking_paces_empty_block_drops_outside_lock() {
        assert_eq!(room_drop_caps(true, false), (usize::MAX, usize::MAX));
        assert_eq!(room_drop_caps(true, true), (usize::MAX, usize::MAX));
        assert_eq!(room_drop_caps(false, false), (1, 2));
        assert_eq!(room_drop_caps(false, true), (2, 2));

        let mut pool: Pool<u32> = Pool::new(SPARE_KEPT);
        for i in 1..=6u32 {
            pool.add(i, 0);
        }
        assert_eq!(pool.blocks(), 6);
        // Limit to 1 spare, paced at max_drop = 2: detaches exactly 2 empty blocks for off-lock drop.
        let batch1 = pool.reclaim_taking(0, 1, true, 2);
        assert_eq!(batch1.len(), 2);
        assert_eq!(pool.blocks(), 4);
        let batch2 = pool.reclaim_taking(0, 1, true, 2);
        assert_eq!(batch2.len(), 2);
        assert_eq!(pool.blocks(), 2);
        let batch3 = pool.reclaim_taking(0, 1, true, 2);
        assert_eq!(batch3.len(), 1);
        assert_eq!(pool.blocks(), 1);
        // Critical commit (usize::MAX) drops all remaining empty blocks down to limit=0 immediately.
        let batch4 = pool.reclaim_taking(0, 0, true, usize::MAX);
        assert_eq!(batch4.len(), 1);
        assert_eq!(pool.blocks(), 0);
    }
}
