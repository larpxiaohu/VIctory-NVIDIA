//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use crate::frame_trace::refresh_probe::{self as probe, Phase};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    /// Title memory's pages of 4 KiB (from the one `start` lies in on), a bit
    /// each, that what shaders wrote was put into since a refresh last looked
    /// at them ([`Shadow::take_landed`]); empty until then.
    landings: Mutex<Vec<u64>>,
    /// Whether any is.
    landing: std::sync::atomic::AtomicBool,
    /// The bytes of `buffer`, once asked.
    width: std::sync::OnceLock<u64>,
    /// Whether `buffer` was created with `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`.
    uav_ok: std::sync::OnceLock<bool>,
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    /// Under `VICTORY_REFRESH_FAST=1`: lock-free mirror of `copied`, written
    /// with `Release` strictly AFTER `take_all` / merge / land finishes.
    copied_fast: Option<Box<[AtomicU64]>>,
    /// With `VICTORY_REFRESH_SPLIT=1` (`crate::refresh_split`), made at the
    /// first refresh that copies: per page as `copied`, the frame it was
    /// last taken in (`crate::refresh_split::stamp`). Written under
    /// `copied`'s lock only; read by nothing else.
    stamps: std::sync::OnceLock<Box<[AtomicU64]>>,
    /// Two ranges of title memory taken whole, the last one and the longest,
    /// and the asking after which each was ([`Shadow::copy_stale`]). A page
    /// a range holds in part cannot say so in `copied`. Locked inside
    /// `copied`'s lock.
    ranged: Mutex<[(usize, usize, u64); 2]>,
    /// Under `VICTORY_REFRESH_FAST=1`: Boehm seqlock mirroring `ranged`.
    /// `0` = never written, odd = writer active, even > 0 = valid snapshot.
    ranged_seq: AtomicU64,
    ranged_snap: [AtomicU64; 6],
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// Lock-free fast-path mirror of `!pending.is_empty()`, updated under `pending`'s lock.
    has_pending: std::sync::atomic::AtomicBool,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// Held shared while pieces of the copy are landed (`crate::land`), each
    /// its own bytes of it on several threads, and alone while title bytes
    /// go in under shader writes ([`Shadow::merge_under_writes`]), which
    /// takes `before`'s lock too. Taken ahead of that one.
    merging: RwLock<()>,
    /// With [`no_mirror`]: held shared while refreshes, sends, merges, or
    /// landings inspect `nomirror.off` / `self.data`, and exclusive while
    /// `revive_mirror` commits or `release_mirror` decommits a [`CardCpu::Lazy`]
    /// mirror. Lock order: acquired BEFORE `merging`, `before`, `pending`,
    /// `copied`, `ranged`, `kept`, `dirty`, `TOUCHED`, `landings`. Never taken
    /// when `VICTORY_NO_MIRROR` is off.
    mirror_lock: RwLock<()>,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// Whether shaders were ever declared to write it.
    written: std::sync::atomic::AtomicBool,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// Of a copy with two sides: only the dwords the title changed go up,
    /// as with [`send_changed`] ([`by_address`]).
    changes_only: std::sync::atomic::AtomicBool,
    /// Whether its title memory is write-combined ([`Shadow::write_combined`]):
    /// 0 not known yet, 1 no, 2 yes.
    wc: AtomicU8,
    /// A window in card memory the CPU maps ([`window_mapped_for`]).
    mapped: bool,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64)>,
    /// Write marks (`crate::write_marks`): the first MARKS dword of the
    /// copy's run, one per piece (0: none, its marks go to the sink).
    #[allow(dead_code)] // given by the marks allocator
    pub(crate) marks: std::sync::atomic::AtomicU32,
    /// Write marks: the pieces declared but neither compared nor hashed
    /// anew, compared in full next time ([`Unsure`]).
    #[allow(dead_code)] // kept by the compare's part
    pub(crate) unsure: Mutex<Unsure>,
    /// Runtime ownership classification (`VICTORY_CARD_OWNER=1`).
    pub(crate) owner: crate::card_owner::OwnerState,
}

/// Global count of currently unsure pieces across all live [`Shadow`] copies.
/// Zero whenever no copy has unsure pieces, letting `VICTORY_COMPARE_FETCH_FAST=1`
/// skip ~800 empty `shadow.unsure.lock()` acquisitions and `Vec` clones per frame.
pub(crate) static ANY_UNSURE: AtomicU64 = AtomicU64::new(0);

/// Of a copy, the pieces whose stored hash may not be their bytes with their
/// mark 0 (declared written, but neither compared nor hashed anew): the next
/// compare of each is in full. Empty: none.
#[derive(Debug, Default)]
#[allow(dead_code)]
pub(crate) struct Unsure {
    /// Runs of pieces (first, count), sorted, apart.
    pub(crate) runs: Vec<(u32, u32)>,
}

impl Drop for Unsure {
    fn drop(&mut self) {
        if !self.runs.is_empty() {
            let n: u64 = self.runs.iter().map(|r| u64::from(r.1)).sum();
            if n > 0 {
                ANY_UNSURE.fetch_sub(n, Ordering::Release);
            }
        }
    }
}

#[allow(dead_code)]
impl Shadow {
    /// Write marks: the first MARKS dword of the copy's run, or none (its
    /// marks go to the sink, its declarations are unmarked).
    pub(crate) fn mark_base(&self) -> Option<u32> {
        match self.marks.load(Ordering::Relaxed) {
            0 => None,
            base => Some(base),
        }
    }

    /// Whether a copy in the card's memory may have marks: not title memory
    /// in place, not a write-combined mapping, and on 16 bytes (the
    /// compare's hashes start there). Others mark the sink and are compared
    /// in full.
    fn may_mark(&self) -> bool {
        self.card.is_some() && !self.in_place() && !self.mapped && self.start.is_multiple_of(16)
    }

    /// Write marks (`VICTORY_WRITE_MARKS=1`): a run of MARKS dwords for the
    /// copy just made, one per piece and one more ([`Shadow::mark_base`]);
    /// none if it may not mark ([`Shadow::may_mark`]) or none are left.
    fn give_marks(&self) {
        if !crate::write_marks::marks_live() || !self.may_mark() || self.mark_base().is_some() {
            return;
        }
        if let Some(first) = crate::write_marks::take_run(crate::write_marks::run_dwords(self.start, self.len)) {
            self.marks.store(first, Ordering::Relaxed);
        } else {
            static FULL: std::sync::Once = std::sync::Once::new();
            FULL.call_once(|| tracing::warn!("write marks: no MARKS left for a copy; its pieces are compared in full"));
        }
    }
}

/// CPU-side backing for a two-sided card copy (`Card::staging`).
///
/// With `VICTORY_NO_MIRROR` off (default), every two-sided card copy uses
/// [`CardCpu::Shared`], an `ID3D12Resource` in L0 shared memory, matching
/// `rel/v2.2-tester` identically.
///
/// With `VICTORY_NO_MIRROR=1` (when `VICTORY_SEND_OWN` is on, `upcheck` is off,
/// and `VICTORY_SEND_CHANGED` is off), new card-backed buffers and windows use
/// [`CardCpu::Lazy`]: only a `VirtualAlloc(MEM_RESERVE)` range is reserved
/// (0 Private Bytes, 0 WS, 0 DXGI Shared, 0 `MakeResident`). Pages covering the
/// logical length (rounded to 4 KiB OS pages, not 64 KiB) are committed via
/// `VirtualAlloc(MEM_COMMIT)` only if a shader writes the copy, and decommitted
/// via `VirtualFree(MEM_DECOMMIT)` once shader writes stay idle for
/// `VICTORY_NO_MIRROR_FRAMES` frames with nothing in flight.
enum CardCpu {
    Shared { buffer: ID3D12Resource, size: u64 },
    Lazy {
        address: usize,
        commit_size: u64,
        committed: std::sync::atomic::AtomicBool,
    },
}

static SHARED_CPU_BYTES: AtomicU64 = AtomicU64::new(0);
static PRIVATE_CPU_BYTES: AtomicU64 = AtomicU64::new(0);

impl CardCpu {
    fn from_shared(buffer: ID3D12Resource, size: u64) -> Self {
        SHARED_CPU_BYTES.fetch_add(size, Ordering::Relaxed);
        Self::Shared { buffer, size }
    }

    fn lazy(reserve_size: u64, logical_len: u64) -> Option<(Self, *mut u8)> {
        use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let bytes = usize::try_from(reserve_size.max(1)).ok()?;
        let commit_size = logical_len.max(1).next_multiple_of(4096).min(reserve_size.max(4096));
        // SAFETY: fresh process virtual-address reservation (0 committed bytes),
        // released in `Drop`.
        let data = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE, PAGE_READWRITE) };
        if data.is_null() {
            return None;
        }
        Some((
            Self::Lazy {
                address: data as usize,
                commit_size,
                committed: std::sync::atomic::AtomicBool::new(false),
            },
            data.cast(),
        ))
    }

    /// Allocates an immediately committed private CPU mirror (0 DXGI Shared,
    /// 0 `MakeResident`) for `by_address` arenas under `VICTORY_NO_MIRROR=1`.
    fn lazy_committed(size: u64) -> Option<(Self, *mut u8)> {
        let (cpu, ptr) = Self::lazy(size, size)?;
        if !cpu.commit() {
            return None;
        }
        Some((cpu, ptr))
    }

    fn shared(&self) -> Option<&ID3D12Resource> {
        match self {
            Self::Shared { buffer, .. } => Some(buffer),
            Self::Lazy { .. } => None,
        }
    }

    fn is_lazy(&self) -> bool {
        matches!(self, Self::Lazy { .. })
    }

    fn commit(&self) -> bool {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
        let Self::Lazy { address, commit_size, committed, .. } = self else {
            return true;
        };
        if committed.load(Ordering::Acquire) {
            return true;
        }
        let Ok(bytes) = usize::try_from((*commit_size).max(1)) else {
            return false;
        };
        // SAFETY: commits 4 KiB-aligned pages covering `[0, logical_len)` inside
        // our own `MEM_RESERVE` region.
        if unsafe { VirtualAlloc(*address as *const _, bytes, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
            return false;
        }
        committed.store(true, Ordering::Release);
        PRIVATE_CPU_BYTES.fetch_add(*commit_size, Ordering::Relaxed);
        true
    }

    fn decommit(&self) {
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
        let Self::Lazy { address, commit_size, committed, .. } = self else {
            return;
        };
        if !committed.swap(false, Ordering::AcqRel) {
            return;
        }
        let Ok(bytes) = usize::try_from((*commit_size).max(1)) else {
            return;
        };
        // SAFETY: decommits pages within our own `MEM_RESERVE` region; caller
        // holds `mirror_lock.write()` and set `nomirror.off = true`.
        unsafe { VirtualFree(*address as *mut _, bytes, MEM_DECOMMIT) };
        PRIVATE_CPU_BYTES.fetch_sub(*commit_size, Ordering::Relaxed);
    }
}

impl Drop for CardCpu {
    fn drop(&mut self) {
        match self {
            Self::Shared { size, .. } => {
                SHARED_CPU_BYTES.fetch_sub(*size, Ordering::Relaxed);
            }
            Self::Lazy { address, commit_size, committed, .. } => {
                use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
                // SAFETY: base of our own `VirtualAlloc(MEM_RESERVE)` region.
                unsafe { VirtualFree(*address as *mut _, 0, MEM_RELEASE) };
                if *committed.get_mut() {
                    PRIVATE_CPU_BYTES.fetch_sub(*commit_size, Ordering::Relaxed);
                }
            }
        }
    }
}

/// Whether card-backed copies keep no committed CPU mirror while no shader
/// writes them (`VICTORY_NO_MIRROR=1`; off by default so unset matches
/// `rel/v2.2-tester` identically).
///
/// Inspired by Darner's `DARNER_NO_MIRROR` + `CardCpu::Lazy` (Darner contributors,
/// `02c8969`), extended to use `MEM_RESERVE` / 4 KiB-aligned on-demand
/// `MEM_COMMIT` / `MEM_DECOMMIT` with strict `mirror_lock` reader protection.
pub(crate) fn no_mirror() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_NO_MIRROR").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                frames = no_mirror_frames(),
                "VICTORY_NO_MIRROR=1: card-backed copies reserve a lazy CPU mirror (0 commit until a shader writes them)"
            );
        }
        on
    })
}

/// Whether new card-backed copies can allocate [`CardCpu::Lazy`] right now:
/// requires `VICTORY_NO_MIRROR=1`, own submission sends (`VICTORY_SEND_OWN!=0`),
/// upload checker off, and `VICTORY_SEND_CHANGED` off.
pub(crate) fn no_mirror_active() -> bool {
    no_mirror() && crate::host::own_sends() && !crate::host::upcheck::on() && !send_changed()
}

fn no_mirror_frames() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_NO_MIRROR_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(1800)
    })
}

/// A copy that had its mirror revived this many times keeps it committed.
const NO_MIRROR_REVIVALS: u32 = 2;

#[derive(Default)]
struct NoMirror {
    /// Mirror is uncommitted/off: sends read directly from title memory and
    /// refreshes record dirty ranges without touching `self.data`.
    off: std::sync::atomic::AtomicBool,
    /// Frame of the last declared shader write (0: none yet).
    wrote: AtomicU64,
    /// Number of times this copy's mirror was revived after starting/going off.
    revived: std::sync::atomic::AtomicU32,
    /// Set if a landing/merge stored GPU bytes into `self.data` while title
    /// memory was unmapped (cannot be reconstructed from title memory, so
    /// skip idle decommit).
    unmapped_land: std::sync::atomic::AtomicBool,
}

/// Bytes currently saved (uncommitted) by mirrorless card copies.
static NO_MIRROR_NOW: AtomicU64 = AtomicU64::new(0);
/// `[releases, released_bytes, revivals, revived_bytes]`.
static NO_MIRROR_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Bytes sent directly out of title memory since the last `mirror_line`.
static NO_MIRROR_SENT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn sent_from_title(bytes: u64) {
    NO_MIRROR_SENT.fetch_add(bytes, Ordering::Relaxed);
}

/// Periodic status line when `VICTORY_NO_MIRROR=1` is active (at most once every 600 frames).
pub(crate) fn mirror_line() {
    if !no_mirror() {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    let last = LAST.load(Ordering::Relaxed);
    if frame < last + 600 || LAST.compare_exchange(last, frame, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let mb = |b: u64| b >> 20;
    let shared = SHARED_CPU_BYTES.load(Ordering::Relaxed);
    let private = PRIVATE_CPU_BYTES.load(Ordering::Relaxed);
    let saved = NO_MIRROR_NOW.load(Ordering::Relaxed);
    let [releases, released, revivals, revived] = NO_MIRROR_STATS.each_ref().map(|s| s.load(Ordering::Relaxed));
    let sent = NO_MIRROR_SENT.swap(0, Ordering::Relaxed);
    let frames = frame.saturating_sub(last).max(1) as f64;
    tracing::info!(
        "CPU mirrors of card copies (VICTORY_NO_MIRROR=1): {} MB committed ({} MB shared D3D12, {} MB private lazy), \
         {} MB mirrorless (0 commit); since start: {releases} decommitted ({} MB), {revivals} revived for shader writes ({} MB); \
         {:.2} MB/frame sent directly from title memory",
        mb(shared + private),
        mb(shared),
        mb(private),
        mb(saved),
        mb(released),
        mb(revived),
        sent as f64 / frames / f64::from(1u32 << 20),
    );
}

/// Per-tick pacing caps for idle lazy-mirror decommit (`VICTORY_NO_MIRROR=1`)
/// so `VirtualFree(MEM_DECOMMIT)` VAD locks and cross-core TLB shootdowns
/// never burst across 1,000+ buffers in a single sweep tick.
const DECOMMIT_MAX_PER_TICK: usize = 16;
const DECOMMIT_MAX_BYTES: u64 = 16 << 20;
const DECOMMIT_MAX_US: u64 = 1_500;

/// Paced idle lazy-mirror decommit pass starting at `*cursor` (advancing
/// `*cursor` round-robin so every idle mirror drains smoothly without
/// single-tick TLB-shootdown spikes). Returns `(decommitted_count, freed_bytes)`.
fn release_idle_mirrors_paced(
    carded: &[Arc<Shadow>],
    frame: u64,
    idle_frames: u64,
    cursor: &mut usize,
) -> (usize, u64) {
    let n = carded.len();
    if n == 0 {
        *cursor = 0;
        return (0, 0);
    }
    let start = *cursor % n;
    let started = std::time::Instant::now();
    let mut decommitted = 0usize;
    let mut freed_bytes = 0u64;
    let mut scanned = 0usize;
    while scanned < n {
        let idx = (start + scanned) % n;
        scanned += 1;
        if let Some(bytes) = carded[idx].release_mirror_lazy(frame, idle_frames) {
            decommitted += 1;
            freed_bytes += bytes;
            if decommitted >= DECOMMIT_MAX_PER_TICK
                || freed_bytes >= DECOMMIT_MAX_BYTES
                || started.elapsed().as_micros() as u64 >= DECOMMIT_MAX_US
            {
                break;
            }
        }
    }
    *cursor = (start + scanned) % n;
    (decommitted, freed_bytes)
}

/// Sweeper pass (paced when `VICTORY_NO_MIRROR=1`): decommits lazy CPU mirrors
/// of card copies whose shaders have not written them for `no_mirror_frames()`
/// frames and have no pending flights.
fn release_idle_mirrors() {
    if !no_mirror_active() {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    static NEXT_GAP: AtomicU64 = AtomicU64::new(60);
    static CURSOR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let frame = crate::frame::current();
    let last = LAST.load(Ordering::Relaxed);
    let gap = NEXT_GAP.load(Ordering::Relaxed);
    if frame < last + gap || LAST.compare_exchange(last, frame, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let carded = carded_copies();
    let mut cur = CURSOR.load(Ordering::Relaxed);
    let (decommitted, freed_bytes) = release_idle_mirrors_paced(&carded, frame, no_mirror_frames(), &mut cur);
    CURSOR.store(cur, Ordering::Relaxed);
    NEXT_GAP.store(
        if decommitted >= DECOMMIT_MAX_PER_TICK || freed_bytes >= DECOMMIT_MAX_BYTES { 15 } else { 60 },
        Ordering::Relaxed,
    );
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps (or a reserved-only
    /// [`CardCpu::Lazy`] range when `VICTORY_NO_MIRROR=1` and no shader writes it).
    staging: CardCpu,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too, with its cached GPU virtual address:
    /// set once when shader writes are first declared for the copy, and
    /// compared with the card's side on the card after each submission that
    /// declares some.
    before: std::sync::OnceLock<(ID3D12Resource, u64)>,
    /// Serializes one-time creation of `before` in [`Shadow::card_make_before`].
    before_lock: Mutex<()>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<SentRuns>,
    /// Whether something was put into `dirty` since it was last taken.
    touched: std::sync::atomic::AtomicBool,
    /// The copy itself, set once it is in an `Arc` ([`carded`]): put on
    /// [`TOUCHED`] when `touched` is set.
    me: std::sync::OnceLock<std::sync::Weak<Shadow>>,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
    /// [`no_mirror`] state: whether `staging` is currently uncommitted/off.
    nomirror: NoMirror,
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// Default `(min_mb, max_mb)` for [`card_limits`] chosen from the adapter's
/// local VRAM budget (`DXGI_QUERY_VIDEO_MEMORY_INFO.Budget`), in bytes.
///
/// - Unknown (`None`, e.g. WARP): `(16, 512)` MiB.
/// - `<= 12 GiB` (8–12 GB cards, whose WDDM budget is below 12 GiB): 16 MiB,
///   and 18% of the budget between 512 and 2048 MiB. At 512 an RTX 4070
///   SUPER (budget 11,229 MB) kept 592 MB of copies on the card and 5.7 GB in
///   the PC's memory, which its shaders read over the bus: the opening
///   cutscene's six heaviest compute passes took 42, 32, 27, 22, 19 and 19 ms
///   and the card was 97% busy at 3 fps; at 2048 (1,979 MB on the card) the
///   three heaviest took 0.19, 0.25 and 0.41 ms, all of the title's commands
///   27-44 ms a frame, and the release build ran gameplay at 21-25 fps
///   (2026-11-26, logs coolfox-20261126-134258 / -140021 / -140546).
/// - `> 12 GiB` and `< 20 GiB` (16 GB cards, whose WDDM budget is typically
///   ~13.5–15.2 GiB): `(4, 2048)` MiB.
/// - `>= 20 GiB` (24–32+ GB cards): `(1, (budget_mb / 4).min(8192))` MiB,
///   capping at 25% of local budget (at most 8 GiB) so "before" twins (up to 2x)
///   still leave headroom for textures and render targets.
fn default_card_limits_mb(local_vram_budget: Option<u64>) -> (u64, u64) {
    let Some(budget_bytes) = local_vram_budget else {
        return (16, 512);
    };
    let budget_mb = budget_bytes >> 20;
    const TWELVE_GIB_MB: u64 = 12 * 1024;
    const TWENTY_GIB_MB: u64 = 20 * 1024;
    if budget_mb <= TWELVE_GIB_MB {
        (16, (budget_mb * 18 / 100).clamp(512, 2048))
    } else if budget_mb < TWENTY_GIB_MB {
        (4, 2048)
    } else {
        (1, (budget_mb / 4).min(8192))
    }
}

/// Resolve `(min_bytes, max_bytes)` from the adapter's local VRAM budget and
/// optional explicit MiB overrides from `VICTORY_CARD_BUFFERS_MIN_MB` /
/// `VICTORY_CARD_BUFFERS_MB`.
fn resolve_card_limits(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let (default_min_mb, default_max_mb) = default_card_limits_mb(local_vram_budget);
    let min_bytes = min_mb_override.unwrap_or(default_min_mb).saturating_mul(MIB).max(MIB);
    let max_bytes = max_mb_override.unwrap_or(default_max_mb).saturating_mul(MIB);
    (min_bytes, max_bytes)
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` and `VICTORY_CARD_BUFFERS_MB`.
/// Defaults scale with the adapter's local VRAM budget (16 MiB / 512 MiB on
/// `<= 12 GiB` budgets, 4 MiB / 2048 MiB on 16 GB cards, 1 MiB / up to 8192 MiB
/// on `>= 20 GiB` budgets), and explicit env vars always override.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let env_mb = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let vram_budget = crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let (mut min_bytes, max_bytes) = resolve_card_limits(
            vram_budget,
            env_mb("VICTORY_CARD_BUFFERS_MIN_MB"),
            env_mb("VICTORY_CARD_BUFFERS_MB"),
        );
        // `VICTORY_CARD_BUFFERS_MIN_KB` (after fxceless c36971b2) says the
        // least size in KiB, so that it can go under 1 MiB: 64 is every title
        // buffer. Copies under 1 MiB are nearly all there are and few bytes;
        // in the PC's memory every load, store and atomic a shader does on
        // them crosses the bus.
        if let Some(kib) = std::env::var("VICTORY_CARD_BUFFERS_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok())
            && kib > 0
        {
            min_bytes = kib << 10;
        }
        if card_all() {
            min_bytes = 0;
        }
        tracing::info!(
            vram_budget_mb = vram_budget.map(|b| b >> 20),
            card_buffers_min_kb = min_bytes >> 10,
            card_buffers_max_mb = max_bytes >> 20,
            "card buffer limits"
        );
        (min_bytes, max_bytes)
    })
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    // Not more than such copies came to in any session, whatever they may
    // come to: on a card of 24 GB a quarter of its budget was kept for them,
    // 5 GB that never came (941 MB in 97 copies after fifteen minutes), and
    // no texture was made any more with 5 GB of the card free (session
    // play-1125-0127: 1,453 passes refused, the ground and people black).
    const SEEN: u64 = 1 << 30;
    card_limits().1.min(SEEN).saturating_sub(CARD_BYTES[0].load(Ordering::Relaxed) + CARD_REFUSED[1].load(Ordering::Relaxed))
}

/// The copies in the card's memory, with their title-memory `[start, end)` span
/// so [`send_copied`] can skip non-overlapping copies without upgrading every `Weak`.
static CARDED: Mutex<Vec<(usize, usize, std::sync::Weak<Shadow>)>> = Mutex::new(Vec::new());

/// The copies in the card's memory whose `touched` was set since
/// [`card_dirty`] last took them (a copy may be on it twice). Before, each
/// submission looked at every copy (some 3,900 in the first gameplay area,
/// about 28 submissions a frame) to find the few dozen with changes.
static TOUCHED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// `shadow`, just made with a card side, is noted among the copies in the
/// card's memory; the copies let go are dropped from the list once it has
/// doubled since that was last done.
fn carded(shadow: &Arc<Shadow>) {
    static KEPT: AtomicUsize = AtomicUsize::new(0);
    let Some(card) = &shadow.card else {
        return;
    };
    let _ = card.me.set(Arc::downgrade(shadow));
    shadow.give_marks();
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    let start = shadow.start as usize;
    let end = (shadow.start + shadow.len) as usize;
    carded.push((start, end, Arc::downgrade(shadow)));
    if carded.len() >= 2 * KEPT.load(Ordering::Relaxed).max(1024) {
        carded.retain(|(_, _, weak)| weak.strong_count() > 0);
        KEPT.store(carded.len(), Ordering::Relaxed);
    }
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

pub(crate) fn live_span_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
}

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|(_, _, w)| w.strong_count() > 0).count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for(size: u64) -> Option<ID3D12Resource> {
    let there = card_room_for(size);
    if there.is_some() || !card_all() || size >= 1 << 30 {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// Whether every title buffer's copy has two sides, however small
/// (`VICTORY_CARD_ALL=1`; off by default).
///
/// A copy with one side, in the PC's memory, is what the card reads while
/// our refreshes write it: a submission that is prepared changes it under
/// the ones in the air ahead of it. The title's CPU does not write what they
/// still read, but its own buffer copies are done by us at preparing
/// (`crate::host::send` has the order of those right for copies with two
/// sides), and so are the bytes put in beside shaders' writes.
fn card_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ALL").is_some_and(|v| v == "1"))
}

/// [`card_for`] in the card's own memory.
fn card_room_for(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    crate::ahead::want_card();
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * hundredths
    {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    // (one made ahead, if it is of that size and one is in store: `crate::ahead`)
    let ahead = if size == crate::ahead::SIZE { crate::ahead::card() } else { None };
    let buffer = ahead.or_else(|| host.uav_buffer(size));
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// Reserves `size` in [`CARD_BYTES`] when a buffer qualifies for a card copy
/// (`VICTORY_RESIDENT_FAST=1` pair-batched allocation when `!no_mirror_active()`).
fn try_reserve_card_room(host: &crate::host::Host, size: u64) -> bool {
    if !cards() {
        return false;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 || !host.card_ready() {
        return false;
    }
    crate::ahead::want_card();
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * hundredths
    {
        return false;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return false;
    }
    true
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; 0, the default, none).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
///
/// Unset, it follows the card's budget ([`default_window_card_mb`]).
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let asked = std::env::var("VICTORY_CARD_WINDOWS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        let budget = || crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let mb = asked.unwrap_or_else(|| default_window_card_mb(budget()));
        tracing::info!(window_card_mb = mb, asked = asked.is_some(), "card room for windows");
        mb << 20
    })
}

/// The default of [`window_card_most`], in MiB, from the card's budget in
/// bytes: none when it is not known; 9% of it, at most 1024 MiB, from 8 GiB
/// on. 1024 on an RTX 4070 SUPER (budget 11,229 MB), with the copies of title
/// buffers at 2048 ([`default_card_limits_mb`]), moved the reads of the
/// title's allocator off the bus: the release build's gameplay went from
/// 3 to 21-25 fps (2026-11-26, log coolfox-20261126-140546).
fn default_window_card_mb(local_vram_budget: Option<u64>) -> u64 {
    match local_vram_budget.map(|b| b >> 20) {
        Some(mb) if mb >= 8 * 1024 => (mb * 9 / 100).min(1024),
        _ => 0,
    }
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
fn window_card_for(size: u64) -> Option<ID3D12Resource> {
    let there = window_room_for(size);
    if there.is_some() || !windows_own() || !cards() {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let (buffer, _) = if windows_unpooled() { host.shared_buffer_own(size)? } else { host.shared_buffer(size)? };
    WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// Whether windows' buffers in the PC's memory are allocations of their own
/// instead of being cut from the shared buffer blocks (`crate::pool::cpu_buffer`)
/// as every shared buffer of up to 4 MiB is (`VICTORY_WINDOWS_UNPOOLED=1`;
/// off by default). Upstream PR #2910 (f20a38d2) makes this its default
/// (`VICTORY_WINDOWS_POOLED=1` there restores the blocks); the name differs
/// here because `VICTORY_WINDOWS_OWN` already means two sides ([`windows_own`]).
///
/// Only windows of 4 MiB or less are concerned (`VICTORY_WINDOW_KB` below
/// 4096, `VICTORY_WINDOW_TAILS`, `VICTORY_WINDOW_REACH_KB=0`): the default
/// 4 MiB cell with its 2 MiB reach is larger and is never cut from a block,
/// so with the default grid this changes nothing. A window lives for
/// minutes; the 64 MiB block it was cut from stays as long as any piece in
/// it does. Upstream, growing windows with a 1 MiB grid and tails (RTX
/// 4070 Ti, 2026-11-29): the windows' memory fell from 4,682 MB to 2,772 MB,
/// but the shared blocks rose from 512 MB to 3,136 MB in 49 blocks, about
/// 945 MB of them live, and the PC's memory shared with the card went from
/// 7,604 MB to 8,131-8,263 MB; with windows outside the blocks it was
/// 5,868 MB at the same frame rate. Not measured on this PC. The price is
/// one committed resource (64 KiB granular) per small window. Nothing else
/// changes: a window's buffer is let go as a window larger than 4 MiB's
/// always was (an allocation of its own already), and no pool lock is taken
/// under `LOOSE`'s writer lock.
fn windows_unpooled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOWS_UNPOOLED").is_some_and(|v| v == "1"))
}

/// The most bytes of windows outside buffers that lie in the card's memory
/// and are filled by the CPU through the bus (`VICTORY_WINDOWS_BAR_MB`; 0, the
/// default, none): one buffer (`D3D12_HEAP_TYPE_GPU_UPLOAD`), no CPU's side, no
/// copy to send and no list of changes, unlike [`window_card_most`]. The CPU
/// only writes them, as no shader is declared to write a window; if one were,
/// its snapshot and compare would read through the bus, right but slow. In a
/// captured frame the lists take 26 ms of the card instead of 29, the frame 32
/// instead of 36; filling them costs the CPU what it did.
///
/// Windows go there while a fifth of the card's budget is free, as with
/// [`window_room_for`], which this comes before.
fn window_mapped_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_WINDOWS_BAR_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of windows in card memory the CPU maps.
static WINDOW_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer for a window of `size` bytes in card memory the CPU maps, if it is
/// to be there ([`window_mapped_most`]).
fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let most = window_mapped_most();
    if most == 0 {
        return None;
    }
    let host = host()?;
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size
            > crate::residency::windows_bar_ceiling_bytes(
                budget,
                crate::residency::windows_bar_ceil_percent(),
                crate::resource::keep_free_bytes(),
            )
    {
        return None;
    }
    if WINDOW_MAPPED_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = host.mapped_card_buffer(size, true);
    if made.is_none() {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// Whether windows outside buffers have two sides too, so that submissions
/// in the air read the bytes they were prepared with (`VICTORY_WINDOWS_OWN=1`;
/// off by default: it takes the windows' bytes again, 3.3 GB in capture
/// replay2, and what changes in them under submissions in the air is what the
/// title's CPU writes, which it does not while they read it).
fn windows_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOWS_OWN").is_some_and(|v| v == "1"))
}

/// [`window_card_for`] in the card's own memory.
fn window_room_for(size: u64) -> Option<ID3D12Resource> {
    let most = window_card_most();
    if most == 0 || !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// Reserves `size` in [`WINDOW_CARD_BYTES`] when a window qualifies for a card
/// copy (`VICTORY_RESIDENT_FAST=1` pair-batched allocation when `!no_mirror_active()`).
fn try_reserve_window_room(host: &crate::host::Host, size: u64) -> bool {
    let most = window_card_most();
    if most == 0 || !cards() || !host.card_ready() {
        return false;
    }
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return false;
    }
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return false;
    }
    true
}

/// Pair-batched `(shared, card)` creation (`VICTORY_RESIDENT_FAST=1`) runs
/// ONLY when `VICTORY_NO_MIRROR=1` is NOT active — otherwise lazy mirrors
/// eliminate the shared D3D12 resource and its `MakeResident` completely.
fn use_pair_batch(resident_fast: bool, no_mirror: bool) -> bool {
    resident_fast && !no_mirror
}

/// Whether a stretch fetched after a submission that is the same as the
/// CPU's side has the card's hashes of it made anew, on the card, ahead of
/// the next submission's lists ([`Shadow::card_merge`], [`card_rehash_only`];
/// `VICTORY_COMPARE_SAME_REHASH`, on; `0` turns it off, as before). Nothing
/// is sent up for it: the copy's source may be staging a later placed copy
/// writes. Not on the relay's path, which keeps its own merge.
fn same_rehash() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMPARE_SAME_REHASH").is_none_or(|v| v != "0"))
}

/// Whole pieces fetched the same as the CPU's side and queued to be hashed
/// anew ([`same_rehash`]), since the start.
pub(crate) static SAME_REHASHED: AtomicU64 = AtomicU64::new(0);

/// Those stretches, until the next submission takes them.
static REHASH_ONLY: Mutex<Vec<(std::sync::Weak<Shadow>, usize, usize)>> = Mutex::new(Vec::new());

/// The stretches to hash anew on the card, nothing sent up ([`same_rehash`]),
/// per copy still alive.
pub(crate) fn card_rehash_only() -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    let taken = std::mem::take(&mut *REHASH_ONLY.lock().unwrap_or_else(|e| e.into_inner()));
    let mut out: Vec<(Arc<Shadow>, Vec<(usize, usize)>)> = Vec::new();
    for (weak, from, to) in taken {
        let Some(shadow) = weak.upgrade() else {
            continue;
        };
        match out.iter_mut().find(|(s, _)| Arc::ptr_eq(s, &shadow)) {
            Some((_, ranges)) => ranges.push((from, to)),
            None => out.push((shadow, vec![(from, to)])),
        }
    }
    out
}

/// Joined dirty ranges of a card copy, either owned (default path) or shared
/// via `Arc` between `CardTake` and `SentRuns` under `VICTORY_FAST_COPIES=1`
/// to avoid cloning ~108k ranges (~1.7 MB/frame) per submission.
#[derive(Debug)]
pub(crate) enum DirtyRanges {
    Owned(Vec<(usize, usize)>),
    Shared(Arc<Vec<(usize, usize)>>),
}

impl DirtyRanges {
    pub(crate) fn empty() -> Self {
        Self::Owned(Vec::new())
    }

    pub(crate) fn as_slice(&self) -> &[(usize, usize)] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Shared(v) => v.as_slice(),
        }
    }

    fn into_vec(self) -> Vec<(usize, usize)> {
        match self {
            Self::Owned(v) => v,
            Self::Shared(v) => Arc::try_unwrap(v).unwrap_or_else(|a| (*a).clone()),
        }
    }
}

impl std::ops::Deref for DirtyRanges {
    type Target = [(usize, usize)];
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<'a> IntoIterator for &'a DirtyRanges {
    type Item = &'a (usize, usize);
    type IntoIter = std::slice::Iter<'a, (usize, usize)>;
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<const N: usize> PartialEq<[(usize, usize); N]> for DirtyRanges {
    fn eq(&self, other: &[(usize, usize); N]) -> bool {
        self.as_slice() == other.as_slice()
    }
}

/// What went up, by send: its number, and the offsets, in order and joined
/// (a refresh sends thousands of runs of a few words).
#[derive(Default)]
struct SentRuns(Vec<(u64, DirtyRanges)>);

impl SentRuns {
    #[cfg(test)]
    fn note(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.note_joined(number, joined(ranges));
    }

    /// `ranges` are in order and joined.
    fn note_joined(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        if ranges.is_empty() {
            return;
        }
        self.note_joined_ranges(number, DirtyRanges::Owned(ranges));
    }

    /// `ranges` are in order and joined (owned or `Arc`-shared).
    fn note_joined_ranges(&mut self, number: u64, ranges: DirtyRanges) {
        if ranges.is_empty() {
            return;
        }
        match self.0.iter_mut().find(|s| s.0 == number) {
            Some((_, all)) => {
                let mut combined = std::mem::replace(all, DirtyRanges::empty()).into_vec();
                combined.extend_from_slice(&ranges);
                *all = DirtyRanges::Owned(if crate::safecopy::fast_copies() || crate::safecopy::copies_mt() {
                    joined_fast(combined)
                } else {
                    joined(combined)
                });
            }
            None => self.0.push((number, ranges)),
        }
    }

    /// Sends up to `number` are of no use any more.
    fn forget(&mut self, number: u64) {
        self.0.retain(|s| s.0 > number);
    }

    /// Adds to `out` what sends after `number` took of `[from, to)`.
    fn near(&self, number: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        for (_, ranges) in self.0.iter().filter(|s| s.0 > number) {
            let first = ranges.partition_point(|r| r.1 <= from);
            out.extend(ranges[first..].iter().take_while(|r| r.0 < to).copied());
        }
    }

    #[cfg(test)]
    fn of(all: &[(usize, usize, u64)]) -> SentRuns {
        let mut sent = SentRuns::default();
        for &(a, b, number) in all {
            sent.note(number, vec![(a, b)]);
        }
        sent
    }
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, DirtyRanges)> {
    let fast = crate::safecopy::fast_copies();
    let mt = crate::safecopy::copies_mt();
    let wide = wide_fast();
    let v2 = crate::host::submit_v2_copies();
    let mut out: Vec<(Arc<Shadow>, DirtyRanges)> = Vec::new();
    let mut touched = std::mem::take(&mut *TOUCHED.lock().unwrap_or_else(|e| e.into_inner()));
    touched.sort_unstable_by_key(|weak| weak.as_ptr() as usize);
    touched.dedup_by(|a, b| a.ptr_eq(b));
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    for weak in touched {
        let Some(shadow) = weak.upgrade() else {
            continue;
        };
        let ranges = shadow
            .card
            .as_ref()
            .filter(|c| c.touched.swap(false, Ordering::AcqRel))
            .map(|c| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let raw = std::mem::take(&mut *dirty);
                if fast || mt || wide || v2 {
                    let joined = if mt || v2 { joined_mt(raw) } else { joined_fast(raw) };
                    if joined.is_empty() {
                        return DirtyRanges::empty();
                    }
                    if relay() {
                        let shared = Arc::new(joined);
                        let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                        sent.forget(fetched);
                        sent.note_joined_ranges(sent_as, DirtyRanges::Shared(Arc::clone(&shared)));
                        DirtyRanges::Shared(shared)
                    } else {
                        DirtyRanges::Owned(joined)
                    }
                } else {
                    let ranges = joined(raw);
                    if relay() {
                        let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                        sent.forget(fetched);
                        sent.note_joined(sent_as, ranges.clone());
                    }
                    DirtyRanges::Owned(ranges)
                }
            })
            .unwrap_or_else(DirtyRanges::empty);
        if !ranges.is_empty() {
            out.push((shadow, ranges));
        }
    }
    out
}

/// Fast [`card_dirty`] under `VICTORY_COMPARE_FETCH_FAST=1`: uses O(N) in-place
/// [`joined_fast`] and shares the joined range vector via `Arc` between
/// `CardTake` and `SentRuns`, eliminating ~1.8 MB/frame range clones and merge
/// sort scratch allocations.
pub(crate) fn card_dirty_fast(sent_as: u64) -> Vec<(Arc<Shadow>, DirtyRanges)> {
    let mut out: Vec<(Arc<Shadow>, DirtyRanges)> = Vec::new();
    let mut touched = std::mem::take(&mut *TOUCHED.lock().unwrap_or_else(|e| e.into_inner()));
    touched.sort_unstable_by_key(|weak| weak.as_ptr() as usize);
    touched.dedup_by(|a, b| a.ptr_eq(b));
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    for weak in touched {
        let Some(shadow) = weak.upgrade() else {
            continue;
        };
        let ranges = shadow
            .card
            .as_ref()
            .filter(|c| c.touched.swap(false, Ordering::AcqRel))
            .map(|c| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let raw = std::mem::take(&mut *dirty);
                let joined = joined_fast(raw);
                if joined.is_empty() {
                    return DirtyRanges::empty();
                }
                if relay() {
                    let shared = Arc::new(joined);
                    let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                    sent.forget(fetched);
                    sent.note_joined_ranges(sent_as, DirtyRanges::Shared(Arc::clone(&shared)));
                    DirtyRanges::Shared(shared)
                } else {
                    DirtyRanges::Owned(joined)
                }
            })
            .unwrap_or_else(DirtyRanges::empty);
        if !ranges.is_empty() {
            out.push((shadow, ranges));
        }
    }
    out
}

/// Diagnostics (`crate::host::upcheck`, nothing in the air): copies whose
/// pages the write watch and the guards hold for unchanged since they were
/// taken, compared with title memory, `most` bytes a call in turn. `say` gets
/// the copy, the title address of a page that is not the same, the words that
/// differ and the first of them (its address, the copy's value, title
/// memory's). Returns the bytes compared.
pub(crate) fn stale_pages(most: usize, say: &mut dyn FnMut(&Shadow, usize, usize, (usize, u32, u32))) -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut all: Vec<Arc<Shadow>> = buffers_read().values().filter_map(|e| e.shadow.clone()).collect();
    with_loose_read(|loose| all.extend(loose.values().cloned()));
    all.retain(|s| s.place.is_none() && s.watched.load(Ordering::Relaxed) == 1);
    all.sort_by_key(|s| s.id);
    let next = NEXT.load(Ordering::Relaxed);
    let turn = all.partition_point(|s| s.id < next);
    let mut done = 0;
    let mut title = vec![0u8; PAGE];
    for shadow in all[turn..].iter().chain(&all[..turn]) {
        if done >= most {
            NEXT.store(shadow.id, Ordering::Relaxed);
            break;
        }
        let _mirror = shadow.mirror_read_guard();
        if shadow.mirrorless() {
            continue;
        }
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        // (What it finds written stays noted for the next refresh.)
        let Some((_, written)) = crate::watch::writes(start, end, true) else {
            continue;
        };
        let written: std::collections::HashMap<usize, u64> = written.into_iter().collect();
        let copied = shadow.copied.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for (i, &at) in copied.iter().enumerate() {
            let page = start / PAGE + i;
            if at == 0 || written.get(&page).is_some_and(|&w| w > at) {
                continue;
            }
            let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
            let title = &mut title[..hi - lo];
            if !crate::host::read_into(lo as *const u8, title) {
                continue;
            }
            done += hi - lo;
            // SAFETY: inside the mapping; nothing is in the air and the
            // submission lock is held.
            let held = unsafe { std::slice::from_raw_parts(shadow.data.add(lo - start).cast_const(), hi - lo) };
            if held == title {
                continue;
            }
            let word = |b: &[u8], k: usize| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
            let differ: Vec<usize> = (0..(hi - lo) & !3).step_by(4).filter(|&k| word(held, k) != word(title, k)).collect();
            // Written meanwhile: not stale, and the next refresh sees it.
            let again = crate::watch::writes(lo, hi, true).is_none_or(|(_, w)| w.iter().any(|&(p, w)| p == page && w > at));
            if let Some(&k) = differ.first()
                && !again
            {
                say(shadow, lo, differ.len(), (lo + k, word(held, k), word(title, k)));
            }
        }
    }
    done
}

/// Copies of memory (from, to, bytes: apart), on several threads if they are
/// many.
#[allow(dead_code)]
pub(crate) fn copy_all(copies: Vec<(usize, usize, usize)>) {
    let bytes: usize = copies.iter().map(|c| c.2).sum();
    if bytes > 4 << 20 {
        wide(copy_jobs(copies));
        return;
    }
    for (src, dst, len) in copies {
        // SAFETY: the caller's ranges.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    }
}

/// A title buffer copy was done on the CPU into `[dst, dst + len)`: all of it
/// goes up to the copies in the card's memory that hold it, whether their
/// CPU side held the same before or not. Left out is what shaders in the air
/// may be writing (such a copy waits for them, or is done on the card).
pub(crate) fn send_copied(dst: usize, len: usize) {
    if len == 0 {
        return;
    }
    let dst_end = dst.saturating_add(len);
    if crate::host::fast_alloc() || crate::host::submit_v2_copies() {
        // Filter by cached [start, end) under the lock before upgrading any Weak,
        // avoiding thousands of atomic Arc refcount bumps and a ~36 KiB Vec per copy.
        let mut hits: Vec<Arc<Shadow>> = Vec::new();
        {
            let carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
            for &(start, end, ref weak) in carded.iter() {
                if dst < end && dst_end > start
                    && let Some(shadow) = weak.upgrade()
                {
                    hits.push(shadow);
                }
            }
        }
        for shadow in hits {
            let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
            let (from, to) = (dst.max(start), dst_end.min(end));
            if from >= to {
                continue;
            }
            let _mirror = shadow.mirror_read_guard();
            if !shadow.has_pending.load(Ordering::Acquire) {
                shadow.copy(from, to);
                continue;
            }
            let busy: Vec<(usize, usize)> =
                shadow.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().filter(|&(a, b)| a < to && b > from).collect();
            if busy.is_empty() {
                shadow.copy(from, to);
            } else {
                for (a, b) in outside(from, to, busy) {
                    shadow.copy(a, b);
                }
            }
        }
        return;
    }
    for shadow in carded_copies() {
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        let (from, to) = (dst.max(start), dst_end.min(end));
        if from >= to {
            continue;
        }
        let _mirror = shadow.mirror_read_guard();
        let busy: Vec<(usize, usize)> =
            shadow.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().filter(|&(a, b)| a < to && b > from).collect();
        for (a, b) in outside(from, to, busy) {
            shadow.copy(a, b);
        }
    }
}

/// The copies in the card's memory (diagnostics: `crate::host::upcheck`).
pub(crate) fn carded_copies() -> Vec<Arc<Shadow>> {
    CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(|(_, _, w)| w.upgrade()).collect()
}

/// Ranges in order, those that overlap or touch as one (in place).
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    if ranges.len() <= 1 {
        return ranges;
    }
    // (The sort that finds what is in order already: they come as a few
    // stretches of tens of thousands in order, put behind one another.)
    ranges.sort();
    let mut w = 0usize;
    for r in 1..ranges.len() {
        let (from, to) = ranges[r];
        if from <= ranges[w].1 {
            ranges[w].1 = ranges[w].1.max(to);
        } else {
            w += 1;
            ranges[w] = (from, to);
        }
    }
    ranges.truncate(w + 1);
    ranges
}

#[cfg(test)]
pub(crate) fn test_joined_baseline(ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    joined(ranges)
}

#[cfg(test)]
pub(crate) fn test_card_runs_baseline(start: usize, len: usize, ranges: &[(usize, usize)]) -> Vec<CardSpan> {
    if ranges.is_empty() || len == 0 {
        return Vec::new();
    }
    let mut runs: Vec<CardSpan> = Vec::new();
    for &(a, b) in ranges {
        let to = b.min(len);
        let run = card_span_of(start, a.min(to.saturating_sub(1)), to);
        match runs.last_mut() {
            Some(last) if (last.first, last.pieces) == (run.first, run.pieces) => last.to = last.to.max(run.to),
            _ => runs.push(run),
        }
    }
    joined_piece_runs(runs)
}

/// [`joined`] in place under `VICTORY_FAST_COPIES=1`: skips sorting when
/// `ranges` is already non-decreasing by start offset (the common case for
/// `merge_under_writes`), uses `sort_unstable` otherwise (no scratch alloc),
/// and coalesces in place without allocating a second `Vec`.
pub(crate) fn joined_fast(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    if ranges.len() <= 1 {
        return ranges;
    }
    let mut sorted = ranges[0].0 <= ranges[0].1;
    if sorted {
        for i in 1..ranges.len() {
            if ranges[i].0 < ranges[i - 1].0 || ranges[i].1 < ranges[i].0 {
                sorted = false;
                break;
            }
        }
    }
    if !sorted {
        ranges.sort_unstable();
    }
    let mut write = 0usize;
    for read in 1..ranges.len() {
        let (from, to) = ranges[read];
        if from <= ranges[write].1 {
            ranges[write].1 = ranges[write].1.max(to);
        } else {
            write += 1;
            ranges[write] = (from, to);
        }
    }
    ranges.truncate(write + 1);
    ranges
}

/// Parallel [`joined_fast`] under `VICTORY_COPIES_MT=1`: fast-paths already
/// sorted ranges in place, otherwise splits large unsorted lists (`>= 16_384`)
/// across `crate::land::each_under` to sort and coalesce chunks in parallel
/// before a linear k-way merge. Produces identical output to [`joined`].
pub(crate) fn joined_mt(ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    joined_mt_on(ranges, crate::land::under_threads_count(), crate::land::each_under)
}

pub(crate) fn joined_mt_on(
    mut ranges: Vec<(usize, usize)>,
    workers: usize,
    each: impl Fn(usize, &(dyn Fn(usize) + Sync)),
) -> Vec<(usize, usize)> {
    if ranges.len() <= 1 {
        return ranges;
    }
    let mut sorted = ranges[0].0 <= ranges[0].1;
    if sorted {
        for i in 1..ranges.len() {
            if ranges[i].0 < ranges[i - 1].0 || ranges[i].1 < ranges[i].0 {
                sorted = false;
                break;
            }
        }
    }
    if sorted {
        let mut write = 0usize;
        for read in 1..ranges.len() {
            let (from, to) = ranges[read];
            if from <= ranges[write].1 {
                ranges[write].1 = ranges[write].1.max(to);
            } else {
                write += 1;
                ranges[write] = (from, to);
            }
        }
        ranges.truncate(write + 1);
        return ranges;
    }
    if workers < 2 || ranges.len() < 16_384 {
        return joined_fast(ranges);
    }
    let n_chunks = workers.min(ranges.len() / 4_096).max(2);
    let chunk_len = ranges.len().div_ceil(n_chunks);
    let n_chunks = ranges.len().div_ceil(chunk_len);
    let base = ranges.as_mut_ptr() as usize;
    let total_in = ranges.len();
    let lens: Vec<AtomicUsize> = (0..n_chunks).map(|_| AtomicUsize::new(0)).collect();
    each(n_chunks, &|c| {
        let lo = c * chunk_len;
        let hi = (lo + chunk_len).min(total_in);
        let len = hi - lo;
        if len == 0 {
            return;
        }
        // SAFETY: chunks `[lo, hi)` are strictly disjoint sub-slices of `ranges`,
        // which outlives `each`.
        let slice = unsafe { std::slice::from_raw_parts_mut((base as *mut (usize, usize)).add(lo), len) };
        slice.sort_unstable();
        let mut write = 0usize;
        for read in 1..slice.len() {
            let (from, to) = slice[read];
            if from <= slice[write].1 {
                slice[write].1 = slice[write].1.max(to);
            } else {
                write += 1;
                slice[write] = (from, to);
            }
        }
        lens[c].store(write + 1, Ordering::Relaxed);
    });
    let mut active: Vec<(usize, usize)> = Vec::with_capacity(n_chunks);
    let mut total_out = 0usize;
    for (c, len_atom) in lens.iter().enumerate() {
        let len = len_atom.load(Ordering::Relaxed);
        if len > 0 {
            let lo = c * chunk_len;
            active.push((lo, lo + len));
            total_out += len;
        }
    }
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(total_out);
    while !active.is_empty() {
        let mut best = 0usize;
        let mut best_from = ranges[active[0].0].0;
        for j in 1..active.len() {
            let f = ranges[active[j].0].0;
            if f < best_from {
                best_from = f;
                best = j;
            }
        }
        let (from, to) = ranges[active[best].0];
        active[best].0 += 1;
        if active[best].0 == active[best].1 {
            active.swap_remove(best);
        }
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Single-pass O(N) piece-run builder for sorted, disjoint `ranges`
/// (`VICTORY_FAST_COPIES=1`): produces the exact same `Vec<CardSpan>` as
/// `joined_piece_runs(ranges.iter().map(|&(a, b)| shadow.card_run(a, b)).collect())`
/// without calling `card_run` or sorting ~108k runs per frame.
pub(crate) fn card_runs_sorted(shadow: &Shadow, ranges: &[(usize, usize)]) -> Vec<CardSpan> {
    card_runs_sorted_raw(shadow.start as usize, shadow.len as usize, ranges)
}

/// Parallel piece-run builder under `VICTORY_COPIES_MT=1`: slices large sorted
/// `ranges` (`>= 16_384`) across `crate::land::each_under`, builds per-chunk
/// `CardSpan`s in parallel, and merges boundaries in exact order.
pub(crate) fn card_runs_sorted_mt(shadow: &Shadow, ranges: &[(usize, usize)]) -> Vec<CardSpan> {
    card_runs_sorted_mt_raw(
        shadow.start as usize,
        shadow.len as usize,
        ranges,
        crate::land::under_threads_count(),
        crate::land::each_under,
    )
}

pub(crate) fn card_runs_sorted_raw(start: usize, len: usize, ranges: &[(usize, usize)]) -> Vec<CardSpan> {
    if ranges.is_empty() || len == 0 {
        return Vec::new();
    }
    let first_base = start / PIECE;
    let skew = (start % PIECE) as u32;
    let mut runs: Vec<CardSpan> = Vec::new();
    let mut cur_end_addr = 0usize;
    for &(a, b) in ranges {
        let to = b.min(len);
        let from = a.min(to.saturating_sub(1));
        if let Some(last) = runs.last_mut()
            && start + to <= cur_end_addr
        {
            last.to = last.to.max(to as u32);
            continue;
        }
        let p_first = ((start + from) / PIECE - first_base) as u32;
        let p_end = ((start + to.saturating_sub(1)) / PIECE - first_base + 1) as u32;
        match runs.last_mut() {
            Some(last) if p_first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(p_end - last.first);
                last.to = last.to.max(to as u32);
                cur_end_addr = (first_base + last.first as usize + last.pieces as usize) * PIECE;
            }
            _ => {
                let pieces = p_end - p_first;
                cur_end_addr = (first_base + p_first as usize + pieces as usize) * PIECE;
                runs.push(CardSpan {
                    from: from as u32,
                    to: to as u32,
                    first: p_first,
                    pieces,
                    skew,
                });
            }
        }
    }
    runs
}

pub(crate) fn card_runs_sorted_mt_raw(
    start: usize,
    len: usize,
    ranges: &[(usize, usize)],
    workers: usize,
    each: impl Fn(usize, &(dyn Fn(usize) + Sync)),
) -> Vec<CardSpan> {
    if ranges.is_empty() || len == 0 {
        return Vec::new();
    }
    if workers < 2 || ranges.len() < 16_384 {
        return card_runs_sorted_raw(start, len, ranges);
    }
    let n_chunks = (ranges.len() / 8_192).clamp(2, workers * 2);
    let chunk_len = ranges.len().div_ceil(n_chunks);
    let n_chunks = ranges.len().div_ceil(chunk_len);
    let slots: Vec<Mutex<Vec<CardSpan>>> = (0..n_chunks).map(|_| Mutex::new(Vec::new())).collect();
    each(n_chunks, &|c| {
        let lo = c * chunk_len;
        let hi = (lo + chunk_len).min(ranges.len());
        let partial = card_runs_sorted_raw(start, len, &ranges[lo..hi]);
        *slots[c].lock().unwrap_or_else(|e| e.into_inner()) = partial;
    });
    let mut out: Vec<CardSpan> = Vec::new();
    for slot in slots {
        for run in slot.into_inner().unwrap_or_else(|e| e.into_inner()) {
            match out.last_mut() {
                Some(last) if run.first <= last.first + last.pieces => {
                    last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                    last.to = last.to.max(run.to);
                }
                _ => out.push(run),
            }
        }
    }
    out
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    if runs.len() <= 1 {
        return runs;
    }
    runs.sort_unstable_by_key(|r| r.first);
    let mut w = 0usize;
    for r in 1..runs.len() {
        let run = runs[r];
        if run.first <= runs[w].first + runs[w].pieces {
            runs[w].pieces = runs[w].pieces.max(run.first + run.pieces - runs[w].first);
            runs[w].to = runs[w].to.max(run.to);
        } else {
            w += 1;
            runs[w] = run;
        }
    }
    runs.truncate(w + 1);
    runs
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The offsets [`Shadow::card_hashed`] gives, for a card's buffer of `size`
/// bytes for title memory from `start` on.
fn card_hashed_of(start: usize, size: usize, piece: usize) -> (usize, usize) {
    let (lo, hi) = piece_at(start, size, piece);
    (lo & !15, hi.next_multiple_of(16))
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_hashed_of, card_piece_of, card_span_of, joined, joined_piece_runs};

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    /// What is fetched of a piece to hash it is what the shader hashes.
    #[test]
    fn a_piece_is_hashed_here_as_on_the_card() {
        for start in [0usize, 0x10_0000, 0xd_5edb_c780, 0x12_3456_7008] {
            for size in [1usize << 16, 5 << 16, 0x20_0000] {
                let span = card_span_of(start, 0, size);
                for i in 0..span.pieces {
                    // As `CARD_COMPARE` has it.
                    let (piece, skew, size) = (span.first + i, span.skew, size as u32);
                    let lo = (piece * 65536).saturating_sub(skew);
                    let hi = ((piece + 1) * 65536 - skew).min(size);
                    let shader = (lo & !15, (hi + 15) & !15);
                    let here = card_hashed_of(start, size as usize, piece as usize);
                    assert_eq!((here.0 as u32, here.1 as u32), shader, "start {start:#x} size {size:#x} piece {piece}");
                }
            }
        }
    }

    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(std::collections::HashMap<(usize, usize), (u32, u64), std::hash::BuildHasherDefault<crate::host::AddressHash>>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, number));
        if f.0 == 0 || f.1 != number {
            *f = (f.0 + 1, number);
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds, in order.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) if f.0 > 1 => f.0 -= 1,
                Some(_) => {
                    self.0.remove(range);
                    free.push(*range);
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free.sort_unstable();
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// With `VICTORY_LAND_TITLE_WINS=1` ([`crate::land_clash::title_wins`]) a
/// byte the title changed too (`title` is not what `held` holds) keeps the
/// title's value; `held` takes the card's byte all the same (see
/// [`merge_piece_keep`]).
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    merge_piece_keep(now, held, title, false).0
}

/// [`merge_piece`]; with `keep` (`held` is what goes up to the card: the
/// CPU's side of a copy in the card's memory, and `title` is title memory
/// as read) and title wins, `held` takes the title's byte where that was
/// kept, as `card_merge` does, for the caller to send up. Whether `title`
/// changed, and whether `held` took a title byte.
fn merge_piece_keep(now: &[u8], held: &mut [u8], title: &mut [u8], keep: bool) -> (bool, bool) {
    merge_piece_keep_with_wins(now, held, title, keep, crate::land_clash::title_wins())
}

fn merge_piece_keep_with_wins(now: &[u8], held: &mut [u8], title: &mut [u8], keep: bool, wins: bool) -> (bool, bool) {
    let keep = keep && wins;
    let (mut differs, mut kept) = (0u8, 0u8);
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        // (Title wins: the card's byte only where the title left it as held.)
        let card = if (*n != *h) & (!wins | (*t == *h)) { 0xffu8 } else { 0 };
        let merged = (*t & !card) | (*n & card);
        differs |= merged ^ *t;
        // Keep: where the card wrote, the merged byte (the title's where it
        // was kept), else the card's.
        let took = if keep { merged } else { *n };
        kept |= (took ^ *n) & wrote;
        *t = merged;
        *h = (*h & !wrote) | (took & wrote);
    }
    (differs != 0, kept != 0)
}

/// [`Shadow::card_merge`]'s bytes: `gpu` what the card's side holds, `old`
/// the CPU's side (what the card held before the submission), `title`
/// title memory as read. The card's byte where it differs from `old`, else
/// the title's, goes into `title` and `old` (as `copy_back`'s `back_piece`).
/// With `VICTORY_LAND_TITLE_WINS=1` ([`crate::land_clash::title_wins`]) the
/// card's byte only where the title left it as `old` held it. Whether
/// `title` changed.
#[cfg_attr(not(test), allow(dead_code))]
fn card_merge_bytes(gpu: &[u8], old: &mut [u8], title: &mut [u8]) -> bool {
    card_merge_bytes_with_wins(gpu, old, title, crate::land_clash::title_wins())
}

fn card_merge_bytes_with_wins(gpu: &[u8], old: &mut [u8], title: &mut [u8], wins: bool) -> bool {
    let mut differs = 0u8;
    for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
        let wrote = if (*g != *o) & (!wins | (*t == *o)) { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*g & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *o = merged;
    }
    differs != 0
}

/// `[from, to)` without the ranges of `skip`, in order.
fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// `[from, to)` without the sorted, non-overlapping ranges of `skip`, written
/// into `out` as offsets relative to `from`.
fn outside_sorted_into(from: usize, to: usize, skip: &[(usize, usize)], out: &mut Vec<(usize, usize)>) {
    out.clear();
    let mut at = from;
    let first = skip.partition_point(|&(_, b)| b <= from);
    for &(a, b) in &skip[first..] {
        if a >= to {
            break;
        }
        if a > at {
            out.push((at - from, a - from));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at - from, to - from));
    }
}

fn push_dirty_runs(dirty: &mut Vec<(usize, usize)>, runs: impl IntoIterator<Item = (usize, usize)>) {
    for (from, to) in runs {
        if from >= to {
            continue;
        }
        match dirty.last_mut() {
            Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
            _ => dirty.push((from, to)),
        }
    }
}

#[cfg(test)]
mod relay_tests {
    use super::{CardSpan, Flights, card_merge_bytes, card_runs_sorted, card_span_of, changed_runs, joined, joined_fast, joined_piece_runs, merge_piece, merge_piece_keep, outside, outside_sorted_into, push_dirty_runs};

    #[test]
    fn fast_copies_joined_and_card_runs_match_default() {
        let mut seed = 0xDEAD_BEEFu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        // Test empty, single, sorted, nearly-sorted, reversed, and random with duplicates/overlaps.
        for case in 0..400usize {
            let n = match case {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => next() % 600,
            };
            let mut input = Vec::with_capacity(n);
            if case % 4 == 0 {
                let mut at = 0usize;
                for _ in 0..n {
                    let len = (next() % 64) + 1;
                    input.push((at, at + len));
                    at += if next() % 3 == 0 { len } else { len + (next() % 16) };
                }
            } else if case % 4 == 1 {
                for i in (0..n).rev() {
                    let a = i * 8;
                    input.push((a, a + 4 + (next() % 12)));
                }
            } else {
                for _ in 0..n {
                    let a = next() % 4096;
                    let len = (next() % 128) + 1;
                    input.push((a, a + len));
                }
            }
            let off = joined(input.clone());
            let on = joined_fast(input);
            assert_eq!(on, off, "joined_fast mismatch on case {case}");
        }
        // Verify card_runs_sorted matches joined_piece_runs(ranges.iter().map(|&(a, b)| card_run(a, b))).
        for start in [0usize, 0x1000, 0x12340, 0x10_0000] {
            let len = 4 << 20;
            let mut ranges = Vec::new();
            let mut at = 0usize;
            while at + 64 < len && ranges.len() < 4000 {
                let step = if next() % 50 == 0 { 131_072 } else { 16 };
                let rlen = ((next() % 32) + 1) * 4;
                if at + rlen <= len {
                    ranges.push((at, at + rlen));
                }
                at += rlen + step;
            }
            let expected: Vec<CardSpan> = joined_piece_runs(
                ranges
                    .iter()
                    .map(|&(a, b)| {
                        let to = b.min(len);
                        card_span_of(start, a.min(to.saturating_sub(1)), to)
                    })
                    .collect(),
            );
            // Direct helper test on a dummy Shadow-equivalent computation:
            let first_base = start / super::PIECE;
            let skew = (start % super::PIECE) as u32;
            let mut got: Vec<CardSpan> = Vec::new();
            let mut cur_end_addr = 0usize;
            for &(a, b) in &ranges {
                let to = b.min(len);
                let from = a.min(to.saturating_sub(1));
                if let Some(last) = got.last_mut()
                    && start + to <= cur_end_addr
                {
                    last.to = last.to.max(to as u32);
                    continue;
                }
                let p_first = ((start + from) / super::PIECE - first_base) as u32;
                let p_end = ((start + to.saturating_sub(1)) / super::PIECE - first_base + 1) as u32;
                match got.last_mut() {
                    Some(last) if p_first <= last.first + last.pieces => {
                        last.pieces = last.pieces.max(p_end - last.first);
                        last.to = last.to.max(to as u32);
                        cur_end_addr = (first_base + last.first as usize + last.pieces as usize) * super::PIECE;
                    }
                    _ => {
                        let pieces = p_end - p_first;
                        cur_end_addr = (first_base + p_first as usize + pieces as usize) * super::PIECE;
                        got.push(CardSpan { from: from as u32, to: to as u32, first: p_first, pieces, skew });
                    }
                }
            }
            assert_eq!(got, expected, "card_runs_sorted mismatch for start={start:#x}");
        }
        let _ = card_runs_sorted;
    }

    #[test]
    fn copies_mt_joined_and_card_runs_match_serial() {
        let _mt = crate::safecopy::TestCopiesMt::on();
        let mut seed = 0xCAFE_BABEu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        // 40,000 ranges across 4 unsorted stretches with overlaps + duplicates + touching runs
        let mut raw = Vec::with_capacity(40_000);
        for stretch in (0..4usize).rev() {
            let mut at = stretch * 2_000_000;
            for _ in 0..10_000 {
                let len = ((next() % 16) + 1) * 4;
                raw.push((at, at + len));
                if next() % 11 == 0 {
                    raw.push((at + 4, at + len + 8));
                }
                at += if next() % 5 == 0 { len } else { len + 12 };
            }
        }
        let expected_joined = joined(raw.clone());
        for w in [1usize, 2, 4, 8] {
            let got = super::joined_mt_on(raw.clone(), w, |n, f| crate::land::test_pool_each(w, n, f));
            assert_eq!(got, expected_joined, "joined_mt_on mismatch at w={w}");
        }
        // Verify already-sorted input too
        for w in [1usize, 4, 8] {
            let got = super::joined_mt_on(expected_joined.clone(), w, |n, f| crate::land::test_pool_each(w, n, f));
            assert_eq!(got, expected_joined, "joined_mt_on sorted mismatch at w={w}");
        }
        // Verify card_runs_sorted_mt_raw matches joined_piece_runs across 1/2/4/8 workers
        for start in [0usize, 0x1000, 0x12340] {
            let len = 32 << 20;
            let expected_runs = joined_piece_runs(
                expected_joined
                    .iter()
                    .map(|&(a, b)| {
                        let to = b.min(len);
                        card_span_of(start, a.min(to.saturating_sub(1)), to)
                    })
                    .collect(),
            );
            for w in [1usize, 2, 4, 8] {
                let got_runs = super::card_runs_sorted_mt_raw(start, len, &expected_joined, w, |n, f| {
                    crate::land::test_pool_each(w, n, f)
                });
                assert_eq!(got_runs, expected_runs, "card_runs_sorted_mt_raw mismatch at start={start:#x} w={w}");
            }
        }
    }

    #[test]
    #[ignore]
    fn cpu_copies_dirty_bench() {
        // 108,475 sorted ranges (typical HEAVY frame card_dirty + card_record)
        let mut sorted_ranges = Vec::with_capacity(108_475);
        let mut at = 0usize;
        for i in 0..108_475usize {
            let len = if i % 109 == 0 { 22_000 } else { ((i % 8) + 1) * 4 };
            sorted_ranges.push((at, at + len));
            at += len + 16;
        }
        let mut best_off = f64::MAX;
        let mut best_on = f64::MAX;
        for _ in 0..15 {
            let v1 = sorted_ranges.clone();
            let t0 = std::time::Instant::now();
            let j1 = joined(v1);
            let c1 = j1.clone();
            best_off = best_off.min(t0.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box((&j1, &c1));

            let v2 = sorted_ranges.clone();
            let t0 = std::time::Instant::now();
            let j2 = std::sync::Arc::new(joined_fast(v2));
            let c2 = std::sync::Arc::clone(&j2);
            best_on = best_on.min(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(*j2, j1);
            std::hint::black_box(&c2);
        }
        println!("[card_dirty joined+clone 108,475 sorted ranges] OFF {best_off:.3} ms -> ON {best_on:.3} ms ({:.2}x)", best_off / best_on);

        // card_record piece runs over 108,475 ranges
        let start = 0x10_0000usize;
        let len = at + 65_536;
        let mut best_r_off = f64::MAX;
        let mut best_r_on = f64::MAX;
        for _ in 0..15 {
            let t0 = std::time::Instant::now();
            let mut runs: Vec<CardSpan> = Vec::new();
            for run in sorted_ranges.iter().map(|&(a, b)| {
                let to = b.min(len);
                card_span_of(start, a.min(to.saturating_sub(1)), to)
            }) {
                match runs.last_mut() {
                    Some(last) if (last.first, last.pieces) == (run.first, run.pieces) => last.to = last.to.max(run.to),
                    _ => runs.push(run),
                }
            }
            let r_off = joined_piece_runs(runs);
            best_r_off = best_r_off.min(t0.elapsed().as_secs_f64() * 1e3);

            let t0 = std::time::Instant::now();
            let first_base = start / super::PIECE;
            let skew = (start % super::PIECE) as u32;
            let mut r_on: Vec<CardSpan> = Vec::new();
            let mut cur_end_addr = 0usize;
            for &(a, b) in &sorted_ranges {
                let to = b.min(len);
                let from = a.min(to.saturating_sub(1));
                if let Some(last) = r_on.last_mut()
                    && start + to <= cur_end_addr
                {
                    last.to = last.to.max(to as u32);
                    continue;
                }
                let p_first = ((start + from) / super::PIECE - first_base) as u32;
                let p_end = ((start + to.saturating_sub(1)) / super::PIECE - first_base + 1) as u32;
                match r_on.last_mut() {
                    Some(last) if p_first <= last.first + last.pieces => {
                        last.pieces = last.pieces.max(p_end - last.first);
                        last.to = last.to.max(to as u32);
                        cur_end_addr = (first_base + last.first as usize + last.pieces as usize) * super::PIECE;
                    }
                    _ => {
                        let pieces = p_end - p_first;
                        cur_end_addr = (first_base + p_first as usize + pieces as usize) * super::PIECE;
                        r_on.push(CardSpan { from: from as u32, to: to as u32, first: p_first, pieces, skew });
                    }
                }
            }
            best_r_on = best_r_on.min(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(r_on, r_off);
        }
        println!("[card_record piece runs 108,475 ranges] OFF {best_r_off:.3} ms -> ON {best_r_on:.3} ms ({:.2}x)", best_r_off / best_r_on);
    }

    // VICTORY_LAND_TITLE_WINS: the three classes of byte, for both merges
    // of this file (`merge_piece`: relay_merge and card_merge_relay;
    // `card_merge_bytes`: card_merge). Byte 0: card only; 1: clash (card
    // and title both changed it); 2: agreed; 3: the title's own change.
    const HELD: [u8; 4] = [10, 20, 30, 40];
    const NOW: [u8; 4] = [11, 21, 31, 40];
    const TITLE: [u8; 4] = [10, 29, 31, 49];

    /// Both merges, with title wins on and off: title memory and the
    /// reference after the merge.
    fn both_merges(wins: bool) -> [([u8; 4], [u8; 4]); 2] {
        let _wins = wins.then(crate::land_clash::TestWins::new);
        let (mut held, mut title) = (HELD, TITLE);
        merge_piece(&NOW, &mut held, &mut title);
        let piece = (title, held);
        let (mut old, mut title) = (HELD, TITLE);
        card_merge_bytes(&NOW, &mut old, &mut title);
        [piece, (title, old)]
    }

    /// `merge_piece_keep` (card_merge_relay, where `held` is the CPU's side
    /// that goes up): with title wins and `keep`, `held` takes the title's
    /// byte where it was kept, and says so; else as `merge_piece`.
    #[test]
    fn clash_byte_kept_in_cpu_side_with_keep() {
        for (wins, keep) in [(true, true), (true, false), (false, true)] {
            let _wins = wins.then(crate::land_clash::TestWins::new);
            let (mut held, mut title) = (HELD, TITLE);
            let (changed, kept) = merge_piece_keep(&NOW, &mut held, &mut title, keep);
            assert!(changed);
            assert_eq!(kept, wins && keep, "wins {wins} keep {keep}");
            let clash = if wins { 29 } else { 21 };
            let held_clash = if wins && keep { 29 } else { 21 };
            assert_eq!(title, [11, clash, 31, 49], "wins {wins} keep {keep}");
            assert_eq!(held, [11, held_clash, 31, 40], "wins {wins} keep {keep}");
        }
    }

    #[test]
    fn clash_byte_keeps_title_value() {
        let [(piece, held), (card, old)] = both_merges(true);
        assert_eq!((piece[1], card[1]), (29, 29), "title wins: the title's byte stays");
        // The reference takes the card's byte (merge_piece), or the result
        // (card_merge, whose CPU side is sent up).
        assert_eq!((held[1], old[1]), (21, 29));
        // Off (as shipped): the card's byte goes over the title's.
        let [(piece, _), (card, _)] = both_merges(false);
        assert_eq!((piece[1], card[1]), (21, 21));
    }

    #[test]
    fn card_only_byte_lands() {
        for wins in [true, false] {
            let [(piece, held), (card, old)] = both_merges(wins);
            assert_eq!((piece[0], held[0], card[0], old[0]), (11, 11, 11, 11), "title wins {wins}");
        }
    }

    #[test]
    fn agreed_byte_unchanged() {
        for wins in [true, false] {
            let [(piece, held), (card, old)] = both_merges(wins);
            assert_eq!((piece[2], card[2]), (31, 31), "agreed, title wins {wins}");
            assert_eq!((held[2], old[2]), (31, 31));
            // The title's own change, which the card did not touch: kept.
            assert_eq!((piece[3], held[3], card[3], old[3]), (49, 40, 49, 49));
        }
    }


    #[test]
    fn outside_sorted_into_matches_outside() {
        let raw = vec![(150, 200), (50, 120), (110, 140), (260, 300), (20, 40)];
        let sorted = joined(raw.clone());
        let mut out = Vec::new();
        for (from, to) in [(0, 320), (40, 260), (100, 210), (140, 150), (300, 400)] {
            outside_sorted_into(from, to, &sorted, &mut out);
            let expected: Vec<(usize, usize)> = outside(from, to, raw.clone())
                .into_iter()
                .map(|(a, b)| (a - from, b - from))
                .collect();
            assert_eq!(out, expected, "range {from}..{to}");
        }
        outside_sorted_into(64, 128, &[], &mut out);
        assert_eq!(out, vec![(0, 64)]);
    }

    #[test]
    fn push_dirty_runs_coalesces_adjacent_and_overlapping_ranges() {
        let mut dirty = Vec::new();
        push_dirty_runs(&mut dirty, [(10, 20), (20, 30), (25, 40), (50, 50), (60, 70), (55, 65)]);
        assert_eq!(dirty, vec![(10, 40), (55, 70)]);
    }

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// How many snapshot buffers are kept (`VICTORY_SNAPSHOT_POOL`; `8`: as
/// before).
///
/// A frame gives some 330 ranges of copies in the PC's memory to shaders, and
/// most are of copies of their own; with two or three frames in the air eight
/// buffers were the eight largest, and every other snapshot was memory fresh
/// from the kernel and given back to it: 11 % of the submitting thread in the
/// opening (profile cpu-1: `NtAllocateVirtualMemory` under
/// [`Shadow::writing`]), and the page faults of filling it.
fn snapshots_kept() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_SNAPSHOT_POOL").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024))
}

/// Returns a snapshot buffer to the pool: at most [`snapshots_kept`] kept,
/// the largest, and of those the largest one and the next ones up to `KEPT`
/// bytes in all.
fn give_back(v: Vec<u8>) {
    const KEPT: usize = 512 << 20;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    let (mut kept, mut total) = (0, 0usize);
    for v in pool.iter().take(snapshots_kept()) {
        total = total.saturating_add(v.capacity());
        if kept > 0 && total > KEPT {
            break;
        }
        kept += 1;
    }
    // (Given back to the kernel without the lock: milliseconds.)
    let gone = pool.split_off(kept);
    drop(pool);
    drop(gone);
}

/// Trims idle write-back snapshot `Vec<u8>` buffers in [`POOL`] down to `floor`
/// bytes (dropping excess outside the lock). Used by `host::reclaim_for_commit`
/// on OOM retry.
pub(crate) fn trim_snapshot_pool_to(floor: u64) -> u64 {
    let gone = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let mut total: u64 = pool.iter().map(|v| v.capacity() as u64).sum();
        let mut freed = Vec::new();
        while total > floor && !pool.is_empty() {
            // `give_back` keeps largest first; drop largest first.
            let v = pool.remove(0);
            total = total.saturating_sub(v.capacity() as u64);
            freed.push(v);
        }
        freed
    };
    let bytes: u64 = gone.iter().map(|v| v.capacity() as u64).sum();
    drop(gone);
    bytes
}

const NOT_WATCHED: u8 = 2;
/// Watched, not by the kernel but by the guards, when last asked about.
const GUARDED: u8 = 3;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

/// Cut backwards to a piece boundary inside the span being scanned. The
/// first cut of a span that does not start on a piece is the span's start:
/// subtracting its offset into the piece would run below it (and wrap).
fn scan_boundary(start: usize, from: usize, at: usize) -> usize {
    at.saturating_sub((start + at) % PIECE).max(from)
}

#[cfg(test)]
mod difference_tests {
    use super::{PIECE, first_difference, last_difference, scan_boundary};

    #[test]
    fn unaligned_parallel_scan_covers_the_first_piece() {
        let span = 48 << 20;
        for start in [0, 1, 31, PIECE - 1] {
            for from in [0, 1, 31, PIECE - 1, PIECE + 3] {
                let end = from + span;
                let cuts = [
                    scan_boundary(start, from, from),
                    scan_boundary(start, from, from + span / 3),
                    scan_boundary(start, from, from + 2 * span / 3),
                    end,
                ];
                assert_eq!(cuts[0], from);
                assert!(cuts.windows(2).all(|pair| pair[0] < pair[1]));
                assert_eq!((start + cuts[1]) % PIECE, 0);
                assert_eq!((start + cuts[2]) % PIECE, 0);
            }
        }
    }

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Calls `f` with `[from, to)` cut at multiples of [`PIECE`].
fn for_pieces_of(from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
    let mut at = from;
    while at < to {
        let next = ((at / PIECE + 1) * PIECE).min(to);
        f(at, next);
        at = next;
    }
}

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

/// Zero-allocation scoped parallel batch slot integrated directly into the
/// existing `victory-wide-*` [`Workers`] pool (`VICTORY_REFRESH_FAST=1`).
/// Spawns zero extra threads and allocates zero `Arc`/`Box` objects per flush.
struct FastBatchState {
    generation: AtomicU64,
    work_ptr: std::sync::atomic::AtomicPtr<()>,
    active_helpers: AtomicUsize,
    sleeping: AtomicUsize,
    done_waiting: std::sync::atomic::AtomicBool,
    caller_lock: Mutex<()>,
    done_lock: Mutex<()>,
    done_cv: std::sync::Condvar,
}

impl FastBatchState {
    fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            work_ptr: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
            active_helpers: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            done_waiting: std::sync::atomic::AtomicBool::new(false),
            caller_lock: Mutex::new(()),
            done_lock: Mutex::new(()),
            done_cv: std::sync::Condvar::new(),
        }
    }
}

struct FastWork {
    n: usize,
    single: usize,
    next: AtomicUsize,
    long: bool,
    run: unsafe fn(*const (), usize, usize),
    data: *const (),
}

thread_local! {
    static IN_FAST_WIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct InFastWideGuard(bool);

impl InFastWideGuard {
    #[inline]
    fn enter() -> Self {
        Self(IN_FAST_WIDE.replace(true))
    }
}

impl Drop for InFastWideGuard {
    #[inline]
    fn drop(&mut self) {
        IN_FAST_WIDE.set(self.0);
    }
}

struct FastHelperGuard<'a> {
    fast: &'a FastBatchState,
}

impl Drop for FastHelperGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        let prev = self.fast.active_helpers.fetch_sub(1, Ordering::SeqCst);
        if prev == 1 && self.fast.done_waiting.load(Ordering::SeqCst) {
            let _g = self.fast.done_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.fast.done_cv.notify_all();
        }
    }
}

struct FastCallerGuard<'a> {
    fast: &'a FastBatchState,
}

impl Drop for FastCallerGuard<'_> {
    fn drop(&mut self) {
        // Clear `work_ptr` first with SeqCst so no new helper can enter and
        // dereference stack-pinned `FastWork`.
        self.fast.work_ptr.store(std::ptr::null_mut(), Ordering::SeqCst);
        // Bounded yield-assisted micro-spin (<= 32 us) eliminates OS condvar wake
        // latency on short tail finishes without stealing cores from title/list threads.
        if self.fast.active_helpers.load(Ordering::Acquire) > 0 {
            let began = std::time::Instant::now();
            let mut turns = 0u32;
            while self.fast.active_helpers.load(Ordering::Acquire) > 0
                && began.elapsed().as_micros() < 32
            {
                for _ in 0..16 {
                    std::hint::spin_loop();
                }
                turns = turns.wrapping_add(1);
                if turns.is_multiple_of(8) {
                    std::thread::yield_now();
                }
            }
        }
        if self.fast.active_helpers.load(Ordering::Acquire) > 0 {
            let mut g = self.fast.done_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.fast.done_waiting.store(true, Ordering::SeqCst);
            while self.fast.active_helpers.load(Ordering::SeqCst) > 0 {
                g = self.fast.done_cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            self.fast.done_waiting.store(false, Ordering::Relaxed);
        }
    }
}

#[inline]
fn claim_adaptive(next: &AtomicUsize, n: usize, single: usize) -> Option<(usize, usize)> {
    let mut from = next.load(Ordering::Relaxed);
    loop {
        if from >= n {
            return None;
        }
        let rem = n - from;
        let step = if from < single {
            1
        } else if rem >= 128 {
            16
        } else if rem >= 32 {
            8
        } else if rem >= 8 {
            2
        } else {
            1
        };
        let to = (from + step).min(n);
        match next.compare_exchange_weak(from, to, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some((from, to)),
            Err(now) => from = now,
        }
    }
}

#[inline]
fn shares_adaptive(n: usize, single: usize) -> usize {
    let single = single.min(n);
    let tail = n - single;
    if tail == 0 {
        return single;
    }
    single + tail.div_ceil(16).max(1)
}

fn help_fast_batch(workers: &Workers, last_gen: &mut u64) {
    let fast = &workers.fast;
    let cur_gen = fast.generation.load(Ordering::SeqCst);
    if cur_gen == *last_gen {
        return;
    }
    fast.active_helpers.fetch_add(1, Ordering::SeqCst);
    let _helper_guard = FastHelperGuard { fast };
    let ptr = fast.work_ptr.load(Ordering::SeqCst);
    if ptr.is_null() {
        *last_gen = cur_gen;
        return;
    }
    *last_gen = fast.generation.load(Ordering::Acquire);
    let began = now_us();
    workers.busy_at.store(began, Ordering::Relaxed);
    // SAFETY: `active_helpers >= 1` while `work_ptr` was observed non-null; the
    // caller waits until `active_helpers == 0` after clearing `work_ptr` before
    // dropping `FastWork`.
    let work = unsafe { &*(ptr.cast::<FastWork>()) };
    {
        let _in = InFastWideGuard::enter();
        while let Some((from, to)) = claim_adaptive(&work.next, work.n, work.single) {
            // SAFETY: `work.data` points to caller's live `F: Sync`.
            unsafe { (work.run)(work.data, from, to) };
            if work.long {
                help_long();
            }
        }
    }
    let ended = now_us();
    workers.busy_at.store(ended, Ordering::Relaxed);
    if crate::refresh_split::on() {
        crate::refresh_split::helper_worked(ended.saturating_sub(began));
    }
}

/// Zero-allocation scoped parallel chunked execution on the existing
/// `victory-wide-*` workers + calling thread (`VICTORY_REFRESH_FAST=1`).
/// `work_chunk(from, to)` is called for disjoint `[from, to)` index slices
/// covering `0..n` exactly once (with `0..single` handed out 1 at a time).
pub(crate) fn wide_each_fast<F: Fn(usize, usize) + Sync>(n: usize, single: usize, work_chunk: F) {
    if n == 0 {
        return;
    }
    if n == 1 || wide_threads() == 0 || IN_FAST_WIDE.get() {
        work_chunk(0, n);
        return;
    }
    // Unify `VICTORY_REFRESH_FAST=1` and `VICTORY_WIDE_FAST=1` onto ONE shared
    // `FastWidePool` so `shadow::hot()` keeps the exact workers running refreshes
    // warm without spawning a second competing 6-thread `victory-wide-*` pool.
    if wide_fast() {
        fast_wide_pool().run_chunks(n, single, &work_chunk);
        return;
    }
    let workers = workers();
    let Ok(_caller_lock) = workers.fast.caller_lock.try_lock() else {
        work_chunk(0, n);
        return;
    };
    unsafe fn trampoline<F: Fn(usize, usize) + Sync>(data: *const (), from: usize, to: usize) {
        // SAFETY: `data` points to `work_chunk` on the caller's stack while active.
        let f = unsafe { &*(data.cast::<F>()) };
        f(from, to);
    }
    let single = single.min(n);
    let long = split_long();
    let fast_work = FastWork {
        n,
        single,
        next: AtomicUsize::new(0),
        long,
        run: trampoline::<F>,
        data: std::ptr::from_ref(&work_chunk).cast(),
    };
    let caller_guard = FastCallerGuard { fast: &workers.fast };
    let fast = &workers.fast;
    let next_gen = fast.generation.load(Ordering::Relaxed).wrapping_add(1).max(1);
    fast.work_ptr.store(std::ptr::from_ref(&fast_work) as *mut (), Ordering::Release);
    fast.generation.store(next_gen, Ordering::SeqCst);
    let wake = shares_adaptive(n, single).saturating_sub(1).min(wide_threads());
    if wake > 0 && fast.sleeping.load(Ordering::SeqCst) > 0 {
        let _queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        if wake >= wide_threads() {
            workers.more.notify_all();
        } else {
            (0..wake).for_each(|_| workers.more.notify_one());
        }
    }
    {
        let _in = InFastWideGuard::enter();
        while let Some((from, to)) = claim_adaptive(&fast_work.next, n, single) {
            work_chunk(from, to);
            if long {
                help_long();
            }
        }
    }
    {
        let _wall = crate::cpu_counts::wall::span("wide join");
        drop(caller_guard);
    }
}

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    jobs: Mutex<std::collections::VecDeque<Job>>,
    more: std::sync::Condvar,
    /// How many jobs there are, for [`spin`].
    there: std::sync::atomic::AtomicUsize,
    /// How many [`Hot`] stand: while one does, an idle helper waits awake
    /// ([`passes_hot_us`]).
    hot: AtomicUsize,
    /// [`now_us`] of the last job begun or ended, or of the last [`hot`].
    busy_at: AtomicU64,
    /// Scoped zero-alloc parallel batch slot (`VICTORY_REFRESH_FAST=1`).
    fast: FastBatchState,
}

/// Microseconds since the first call (for [`Workers::busy_at`]).
fn now_us() -> u64 {
    static BASE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    BASE.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

static HOT_US: AtomicU64 = AtomicU64::new(u64::MAX);

/// `VICTORY_PASSES_HOT` (read here; microseconds, `0` by default: off, as
/// before): while a submission is prepared ([`hot`], from its start to its
/// end) the helpers are woken at its start, and an idle one waits awake for
/// the next pass instead of sleeping, up to this long after the last work
/// or the start, giving way to other threads of its core now and then
/// (`yield_now`). A pass then finds them awake, and the waking at the start
/// overlaps the submission's asking and planning. Only when work starts
/// changes, not what is done nor by whom it may be done.
///
/// Measured in the title with `1` (the helpers woken at each submission's
/// start, back asleep soon after; RTX 4090, Ryzen 9 7950X3D, DLSS Quality,
/// the walking route through the first boat mission at the 30 fps cap): the
/// longest frame walking went from 525 to 145 ms, 29.1 to 29.3 fps. Longer
/// values keep cores spinning: in `wide_tests::pass_overhead` 2000 (with the
/// submitting thread also waiting awake at the join) cut a pass's cost
/// beyond its work from 18 to 3 us on an idle machine, but with more
/// threads busy than cores (40 on 32) it grew from 28 to 119 us, the
/// spinning helpers taking the cores the submitting thread and the title
/// need.
pub(crate) fn passes_hot_us() -> u64 {
    let v = HOT_US.load(Ordering::Relaxed);
    if v != u64::MAX {
        return v;
    }
    let v = std::env::var("VICTORY_PASSES_HOT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
    HOT_US.store(v, Ordering::Relaxed);
    v
}

/// Tests and benchmarks: [`passes_hot_us`] (`None`: as the environment
/// says).
#[cfg(test)]
pub(crate) fn set_passes_hot(hot: Option<u64>) {
    HOT_US.store(hot.unwrap_or(u64::MAX), Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    static WIDE_FAST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_WIDE_FAST=1`: zero-allocation generation-indexed `FastWidePool`
/// with adaptive chunking and bounded hot-submission spin for `wide_each` /
/// `wide_each_from`, lock-free atomic `land::Pool::each` + bounded join spin
/// for `victory-under` / `victory-land`, zero-clone `Arc` + O(N) sorted
/// `card_dirty`, and single-pass `lay_fast` + 4x direct WC scatter in
/// `send::take` (unset: off, exact `rel/v2.2-tester` path).
pub(crate) fn wide_fast() -> bool {
    #[cfg(test)]
    if let Some(over) = WIDE_FAST_OVERRIDE.get() {
        return over;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_WIDE_FAST");
        if on {
            tracing::info!(
                "VICTORY_WIDE_FAST=1: zero-alloc lock-free FastWidePool, atomic land::Pool, zero-clone card_dirty, and direct WC scatter enabled"
            );
        }
        on
    })
}

#[cfg(test)]
pub(crate) fn with_wide_fast<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = WIDE_FAST_OVERRIDE.replace(Some(on));
    let out = f();
    WIDE_FAST_OVERRIDE.set(prev);
    out
}

/// While held, the helpers of [`wide`] are kept awake ([`passes_hot_us`] or
/// [`wide_fast`]). `0`: inactive, `1`: legacy `Workers`, `2`: `FastWidePool`.
pub(crate) struct Hot(u8);

/// Keeps the helpers awake for a while ([`passes_hot_us`]): taken where a
/// submission's preparing begins, dropped where it ends.
pub(crate) fn hot() -> Hot {
    if wide_fast() {
        let pool = fast_wide_pool();
        pool.busy_at.store(now_us(), Ordering::Relaxed);
        pool.hot.fetch_add(1, Ordering::AcqRel);
        {
            let _gate = pool.gate.lock().unwrap_or_else(|e| e.into_inner());
            pool.more.notify_all();
        }
        return Hot(2);
    }
    if passes_hot_us() == 0 {
        return Hot(0);
    }
    let workers = workers();
    workers.busy_at.store(now_us(), Ordering::Relaxed);
    if workers.hot.fetch_add(1, Ordering::AcqRel) == 0 {
        // Woken now, they are awake when the first pass comes.
        let _queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        workers.more.notify_all();
    }
    Hot(1)
}

impl Drop for Hot {
    fn drop(&mut self) {
        match self.0 {
            1 => {
                workers().hot.fetch_sub(1, Ordering::AcqRel);
            }
            2 => {
                fast_wide_pool().hot.fetch_sub(1, Ordering::AcqRel);
            }
            _ => {}
        }
    }
}

/// With [`hot`]: whether an idle helper is to stay awake.
fn stay_awake(workers: &Workers) -> bool {
    let most = crate::host::affinity::zero_waste_spin_cap_us(passes_hot_us());
    most != 0
        && workers.hot.load(Ordering::Acquire) > 0
        && now_us().saturating_sub(workers.busy_at.load(Ordering::Relaxed)) < most
}

/// Waits awake until `there` says so, `VICTORY_WIDE_SPIN` microseconds at
/// most (0, the default: not at all): asleep, a thread is woken in 50 us and
/// more, 95 times a frame.
fn spin(there: impl Fn() -> bool) {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        let raw = std::env::var("VICTORY_WIDE_SPIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        crate::host::affinity::zero_waste_spin_cap_us(raw)
    });
    spin_for(most, there);
}

/// Waits awake until `there` says so, `most` microseconds at most (0: not at
/// all).
pub(crate) fn spin_for(most: u64, there: impl Fn() -> bool) {
    if most == 0 {
        return;
    }
    let began = std::time::Instant::now();
    while !there() && (began.elapsed().as_micros() as u64) < most {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
}

/// `VICTORY_WAIT_SPIN=<microseconds>` (0, the default: not at all): how long
/// the thread that spread work over helpers ([`wide`], `crate::land`'s
/// pools) waits awake for the last of it before it sleeps.
///
/// Why: that thread is the one a frame waits for (the submitting thread, 50
/// to 54 ms of a 57 ms frame in session 2026-11-28 00:45). It does its own
/// share, and then sleeps until a helper is done with its last piece, which
/// is microseconds away more often than not; woken, it is not running for 50
/// us and more (2 to 4 ms a frame of "woken, not running yet" on the frame's
/// chain, timeline of 2026-11-27). `VICTORY_WIDE_SPIN` keeps the helpers awake
/// too, after every job, on cores the title's threads want; this is the one
/// waiting thread, for a bounded time, and only while helpers are at work.
pub(crate) fn wait_spin() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let most = std::env::var("VICTORY_WAIT_SPIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0u64).min(2000);
        if most > 0 {
            tracing::info!(
                micros = most,
                "the thread that spreads work over helpers waits awake for the last of it (VICTORY_WAIT_SPIN)"
            );
        }
        most
    })
}

/// How many threads are kept for [`wide`]: three eighths of the logical processors, 2 to 8
/// (`VICTORY_WIDE_THREADS=<n>`, 1 to 32, in its place). A quarter of them, 2 to 6, until
/// 2026-11-27: on 16 logical processors 4 threads; with 8, the opening's cutscenes had 13
/// seconds of 256 at 40 ms a frame or more in place of 28, and the stretch in which a scene
/// streams in 38.9 ms a frame in place of 41.6 (runs v5q, v6q; gameplay not measured, the
/// title's own threads want processors there, hence 6 of 16).
fn wide_threads() -> usize {
    static ASKED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        let n = std::env::var("VICTORY_WIDE_THREADS").ok()?.trim().parse::<usize>().ok()?.clamp(1, 32);
        tracing::info!(n, "threads kept for refreshes on several threads (VICTORY_WIDE_THREADS)");
        Some(n)
    });
    asked.unwrap_or_else(|| {
        if let Some(hybrid_n) = crate::host::affinity::smart_wide_worker_count(asked) {
            return hybrid_n;
        }
        let cap = if crate::safecopy::copies_mt() { 12 } else { 8 };
        std::thread::available_parallelism().map_or(4, |n| n.get() * 3 / 8).clamp(2, cap)
    })
}

pub(crate) fn wide_threads_count() -> usize {
    wide_threads()
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(std::collections::VecDeque::new()),
        more: std::sync::Condvar::new(),
        there: std::sync::atomic::AtomicUsize::new(0),
        hot: AtomicUsize::new(0),
        busy_at: AtomicU64::new(0),
        fast: FastBatchState::new(),
    });
    STARTED.call_once(|| {
        for i in 0..wide_threads() {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                if !crate::host::affinity::place_wide_worker("victory-wide") {
                    crate::cores::keep_helper_on_fast_cores("victory-wide");
                }
                let mut priority = crate::cores::Priority::new();
                let workers = WORKERS.get().expect("made above");
                let mut last_fast_gen = 0u64;
                loop {
                    priority.keep();
                    let job = 'found: loop {
                        if workers.fast.generation.load(Ordering::Acquire) != last_fast_gen
                            && !workers.fast.work_ptr.load(Ordering::Acquire).is_null()
                        {
                            help_fast_batch(workers, &mut last_fast_gen);
                            continue;
                        }
                        // A little while awake first: the next work comes
                        // within microseconds more often than not.
                        spin(|| {
                            workers.there.load(Ordering::Acquire) > 0
                                || (workers.fast.generation.load(Ordering::Acquire) != last_fast_gen
                                    && !workers.fast.work_ptr.load(Ordering::Acquire).is_null())
                        });
                        // While a submission is prepared: awake until work
                        // comes (`passes_hot_us`).
                        let mut turns = 0u32;
                        while workers.there.load(Ordering::Acquire) == 0
                            && (workers.fast.generation.load(Ordering::Acquire) == last_fast_gen
                                || workers.fast.work_ptr.load(Ordering::Acquire).is_null())
                            && stay_awake(workers)
                        {
                            for _ in 0..32 {
                                std::hint::spin_loop();
                            }
                            turns = turns.wrapping_add(1);
                            if turns.is_multiple_of(16) {
                                std::thread::yield_now();
                            }
                        }
                        if workers.fast.generation.load(Ordering::Acquire) != last_fast_gen
                            && !workers.fast.work_ptr.load(Ordering::Acquire).is_null()
                        {
                            help_fast_batch(workers, &mut last_fast_gen);
                            continue;
                        }
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(job) = jobs.pop_front() {
                            workers.there.fetch_sub(1, Ordering::AcqRel);
                            break 'found job;
                        }
                        if stay_awake(workers) {
                            continue;
                        }
                        workers.fast.sleeping.fetch_add(1, Ordering::SeqCst);
                        if workers.fast.generation.load(Ordering::SeqCst) != last_fast_gen
                            && !workers.fast.work_ptr.load(Ordering::Acquire).is_null()
                        {
                            workers.fast.sleeping.fetch_sub(1, Ordering::Relaxed);
                            drop(jobs);
                            help_fast_batch(workers, &mut last_fast_gen);
                            continue;
                        }
                        jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        workers.fast.sleeping.fetch_sub(1, Ordering::Relaxed);
                        if let Some(job) = jobs.pop_front() {
                            workers.there.fetch_sub(1, Ordering::AcqRel);
                            break 'found job;
                        }
                        if workers.fast.generation.load(Ordering::Acquire) != last_fast_gen
                            && !workers.fast.work_ptr.load(Ordering::Acquire).is_null()
                        {
                            drop(jobs);
                            help_fast_batch(workers, &mut last_fast_gen);
                            continue;
                        }
                        // (Woken by `hot`, or for a job another took.)
                    };
                    let began = now_us();
                    workers.busy_at.store(began, Ordering::Relaxed);
                    let _working = crate::timeline::span("a job for another thread");
                    job();
                    let ended = now_us();
                    workers.busy_at.store(ended, Ordering::Relaxed);
                    // (The two clock reads above, no other.)
                    if crate::refresh_split::on() {
                        crate::refresh_split::helper_worked(ended.saturating_sub(began));
                    }
                }
            });
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if crate::refresh_split::on() {
        if let Some([own, wait]) = wide_timed(jobs, true) {
            crate::refresh_split::fan_out(own, wait);
        }
    } else {
        wide_timed(jobs, false);
    }
}

/// [`wide`]; `timed`: also returns nanoseconds of this thread at its own
/// share (from the start to the last job it took done) and waiting for the
/// last of the others' (from there to the end). `None`: not timed, or not
/// spread (fewer than two jobs).
fn wide_timed(jobs: Vec<Job>, timed: bool) -> Option<[u64; 2]> {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return None;
    }
    if wide_fast() {
        let slots: Vec<Mutex<Option<Job>>> = jobs.into_iter().map(|j| Mutex::new(Some(j))).collect();
        let n = slots.len();
        let began = timed.then(std::time::Instant::now);
        fast_wide_pool().run(n, n, 1, &|i| {
            if let Some(job) = slots[i].lock().unwrap_or_else(|e| e.into_inner()).take() {
                job();
            }
        });
        return began.map(|b| [b.elapsed().as_nanos() as u64, 0]);
    }
    let began = if timed { Some(std::time::Instant::now()) } else { None };
    let workers = workers();
    let _wide = crate::timeline::span("work spread over threads");
    // Helpers woken: one for each job beyond the one this thread takes
    // first, at most all of them. All were woken for every call (4 for 2
    // jobs), and those that found nothing went back to sleep; a helper busy
    // meanwhile looks at the queue before it sleeps again, and this thread
    // takes what nobody took.
    let wake = (jobs.len() - 1).min(wide_threads());
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    // Jobs not done yet, for [`wait_spin`]: read without the lock the helpers
    // take when they are done (the count under the lock is the one waited on).
    let undone = Arc::new(std::sync::atomic::AtomicUsize::new(jobs.len()));
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            let left = left.clone();
            let undone = undone.clone();
            workers.there.fetch_add(1, Ordering::AcqRel);
            queue.push_back(Box::new(move || {
                job();
                undone.fetch_sub(1, Ordering::Release);
                let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                *n -= 1;
                if *n == 0 {
                    left.1.notify_all();
                }
            }));
        }
    }
    if wake >= wide_threads() {
        workers.more.notify_all();
    } else {
        (0..wake).for_each(|_| workers.more.notify_one());
    }
    loop {
        let job = workers.jobs.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
        match job {
            Some(job) => {
                workers.there.fetch_sub(1, Ordering::AcqRel);
                job()
            }
            None => break,
        }
    }
    let own = began.map(|began| began.elapsed());
    let _wall = crate::cpu_counts::wall::span("wide join");
    spin_for(wait_spin(), || undone.load(Ordering::Acquire) == 0);
    spin(|| left.0.try_lock().is_ok_and(|n| *n == 0));
    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
    while *n > 0 {
        n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
    }
    drop(n);
    let (began, own) = (began?, own?);
    let all = began.elapsed();
    Some([own.as_nanos() as u64, all.saturating_sub(own).as_nanos() as u64])
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

#[derive(Clone, Copy)]
enum FastWideWork {
    Item(*const (dyn Fn(usize) + Sync)),
    Range(*const (dyn Fn(usize, usize) + Sync)),
}

// SAFETY: `FastWidePool::run` / `run_chunks` waits until `state.running == 0`
// under `gate` before returning, so the borrowed closure lives for every worker call.
unsafe impl Send for FastWideWork {}

struct FastWideState {
    generation: u64,
    work: Option<FastWideWork>,
    n: usize,
    single: usize,
    chunk: usize,
    long: bool,
    budget: usize,
    running: usize,
    panicked: bool,
}

/// Zero-allocation generation-indexed work-stealing pool shared by `wide_each`,
/// `wide_each_from`, `wide_each_fast`, and `wide` under `VICTORY_WIDE_FAST=1`.
struct FastWidePool {
    turn: Mutex<()>,
    gate: Mutex<FastWideState>,
    more: std::sync::Condvar,
    idle: std::sync::Condvar,
    workers: usize,
    gen_atomic: AtomicU64,
    next: AtomicUsize,
    running_atomic: AtomicUsize,
    hot: AtomicUsize,
    busy_at: AtomicU64,
}

impl FastWidePool {
    const HOT_SPIN_US: u64 = 500;
    const JOIN_SPIN_US: u64 = 150;

    fn new(workers: usize) -> &'static Self {
        let pool: &'static Self = Box::leak(Box::new(Self {
            turn: Mutex::new(()),
            gate: Mutex::new(FastWideState {
                generation: 0,
                work: None,
                n: 0,
                single: 0,
                chunk: 1,
                long: false,
                budget: 0,
                running: 0,
                panicked: false,
            }),
            more: std::sync::Condvar::new(),
            idle: std::sync::Condvar::new(),
            workers,
            gen_atomic: AtomicU64::new(0),
            next: AtomicUsize::new(0),
            running_atomic: AtomicUsize::new(0),
            hot: AtomicUsize::new(0),
            busy_at: AtomicU64::new(0),
        }));
        for i in 0..workers {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                if !crate::host::affinity::place_wide_worker("victory-wide") {
                    crate::cores::keep_helper_on_fast_cores("victory-wide");
                }
                pool.help();
            });
        }
        pool
    }

    #[inline]
    fn stay_hot(&self) -> bool {
        let cap_us = crate::host::affinity::zero_waste_spin_cap_us(Self::HOT_SPIN_US);
        cap_us != 0
            && self.hot.load(Ordering::Acquire) > 0
            && now_us().saturating_sub(self.busy_at.load(Ordering::Relaxed)) < cap_us
    }

    fn help(&self) {
        let mut priority = crate::cores::Priority::new();
        let mut seen_gen = 0u64;
        loop {
            priority.keep();
            let (work, n, single, chunk, long) = {
                let mut state = self.gate.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if state.generation != seen_gen {
                        if let Some(work) = state.work
                            && state.budget > 0
                        {
                            seen_gen = state.generation;
                            state.budget -= 1;
                            state.running += 1;
                            self.running_atomic.fetch_add(1, Ordering::Release);
                            break (work, state.n, state.single, state.chunk, state.long);
                        }
                        seen_gen = state.generation;
                    }
                    if self.stay_hot() {
                        drop(state);
                        // Lock-free spin on `gen_atomic` while inside an active
                        // submission (bounded by HOT_SPIN_US / hybrid 4 us cap) —
                        // zero gate lock contention with `run()` / `run_chunks()`.
                        let mut turns = 0u32;
                        while self.gen_atomic.load(Ordering::Acquire) == seen_gen && self.stay_hot() {
                            for _ in 0..32 {
                                std::hint::spin_loop();
                            }
                            turns = turns.wrapping_add(1);
                            if turns.is_multiple_of(16) {
                                std::thread::yield_now();
                            }
                        }
                        state = self.gate.lock().unwrap_or_else(|e| e.into_inner());
                        continue;
                    }
                    state = self.more.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            };
            let began = now_us();
            let _working = crate::timeline::span("a job for another thread");
            let prev_in = IN_FAST_WIDE.replace(true);
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match work {
                FastWideWork::Item(f) => {
                    while let Some((from, to)) = claim(&self.next, n, single, chunk) {
                        for i in from..to {
                            // SAFETY: caller holds `work` alive until `state.running == 0`.
                            unsafe { (*f)(i) };
                        }
                        if long {
                            help_long();
                        }
                    }
                }
                FastWideWork::Range(f) => {
                    while let Some((from, to)) = claim_adaptive(&self.next, n, single) {
                        // SAFETY: caller holds `work` alive until `state.running == 0`.
                        unsafe { (*f)(from, to) };
                        if long {
                            help_long();
                        }
                    }
                }
            }));
            IN_FAST_WIDE.set(prev_in);
            let ended = now_us();
            self.busy_at.store(ended, Ordering::Relaxed);
            if crate::refresh_split::on() {
                crate::refresh_split::helper_worked(ended.saturating_sub(began));
            }
            let mut state = self.gate.lock().unwrap_or_else(|e| e.into_inner());
            state.running -= 1;
            self.running_atomic.fetch_sub(1, Ordering::Release);
            state.panicked |= ran.is_err();
            if state.running == 0 && state.work.is_none() {
                self.idle.notify_one();
            }
        }
    }

    fn run(&self, n: usize, single: usize, chunk: usize, f: &(dyn Fn(usize) + Sync)) {
        let single = single.min(n);
        let eff_chunk = if chunk > 1 {
            chunk
        } else {
            let tail = n.saturating_sub(single);
            if tail >= 128 {
                4
            } else if tail >= 32 {
                2
            } else {
                1
            }
        };
        let total_shares = shares(n, single, eff_chunk);
        let threads = (self.workers + 1).min(total_shares);
        if threads < 2 || IN_FAST_WIDE.get() {
            (0..n).for_each(f);
            return;
        }
        let wake = threads - 1;
        let long = split_long();
        let timed = crate::refresh_split::on();
        let began = timed.then(std::time::Instant::now);
        let _wide = crate::timeline::span("work spread over threads");
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `self.gate` guarantees `state.running == 0` before we return.
        let work = FastWideWork::Item(unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync + 'static)>(f)
        });
        self.next.store(0, Ordering::Relaxed);
        let gen_now = {
            let mut state = self.gate.lock().unwrap_or_else(|e| e.into_inner());
            state.generation = state.generation.wrapping_add(1);
            state.work = Some(work);
            state.n = n;
            state.single = single;
            state.chunk = eff_chunk;
            state.long = long;
            state.budget = wake;
            state.panicked = false;
            self.gen_atomic.store(state.generation, Ordering::Release);
            state.generation
        };
        let _ = gen_now;
        if wake >= self.workers {
            self.more.notify_all();
        } else {
            for _ in 0..wake {
                self.more.notify_one();
            }
        }
        let prev_in = IN_FAST_WIDE.replace(true);
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            while let Some((from, to)) = claim(&self.next, n, single, eff_chunk) {
                for i in from..to {
                    f(i);
                }
                if long {
                    help_long();
                }
            }
        }));
        IN_FAST_WIDE.set(prev_in);
        if ran.is_err() {
            self.next.fetch_max(n, Ordering::Relaxed);
        }
        let own = began.map(|b| b.elapsed());
        let panicked = {
            let _wall = crate::cpu_counts::wall::span("wide join");
            let mut state = self.gate.lock().unwrap_or_else(|e| e.into_inner());
            state.work = None;
            state.budget = 0;
            if state.running > 0 {
                drop(state);
                let spin_us = crate::host::affinity::zero_waste_spin_cap_us(wait_spin().max(Self::JOIN_SPIN_US));
                spin_for(spin_us, || self.running_atomic.load(Ordering::Acquire) == 0);
                state = self.gate.lock().unwrap_or_else(|e| e.into_inner());
                while state.running > 0 {
                    state = self.idle.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            }
            state.panicked
        };
        self.busy_at.store(now_us(), Ordering::Relaxed);
        if let (Some(began), Some(own)) = (began, own) {
            let all = began.elapsed();
            crate::refresh_split::fan_out(own.as_nanos() as u64, all.saturating_sub(own).as_nanos() as u64);
        }
        if let Err(panic) = ran {
            std::panic::resume_unwind(panic);
        }
        assert!(!panicked, "a wide job panicked");
    }

    /// Scoped range-chunked execution on the shared `FastWidePool`
    /// (`VICTORY_REFRESH_FAST=1` + `VICTORY_WIDE_FAST=1`), using adaptive
    /// chunk claiming (`claim_adaptive`) and the same hot workers woken by
    /// [`hot()`].
    fn run_chunks(&self, n: usize, single: usize, f: &(dyn Fn(usize, usize) + Sync)) {
        let single = single.min(n);
        let total_shares = shares_adaptive(n, single);
        let threads = (self.workers + 1).min(total_shares);
        if threads < 2 || IN_FAST_WIDE.get() {
            f(0, n);
            return;
        }
        let Ok(_turn) = self.turn.try_lock() else {
            f(0, n);
            return;
        };
        let wake = threads - 1;
        let long = split_long();
        let timed = crate::refresh_split::on();
        let began = timed.then(std::time::Instant::now);
        let _wide = crate::timeline::span("work spread over threads");
        // SAFETY: `self.gate` guarantees `state.running == 0` before we return.
        let work = FastWideWork::Range(unsafe {
            std::mem::transmute::<*const (dyn Fn(usize, usize) + Sync + '_), *const (dyn Fn(usize, usize) + Sync + 'static)>(f)
        });
        self.next.store(0, Ordering::Relaxed);
        {
            let mut state = self.gate.lock().unwrap_or_else(|e| e.into_inner());
            state.generation = state.generation.wrapping_add(1);
            state.work = Some(work);
            state.n = n;
            state.single = single;
            state.chunk = 1;
            state.long = long;
            state.budget = wake;
            state.panicked = false;
            self.gen_atomic.store(state.generation, Ordering::Release);
        }
        if wake >= self.workers {
            self.more.notify_all();
        } else {
            for _ in 0..wake {
                self.more.notify_one();
            }
        }
        let prev_in = IN_FAST_WIDE.replace(true);
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            while let Some((from, to)) = claim_adaptive(&self.next, n, single) {
                f(from, to);
                if long {
                    help_long();
                }
            }
        }));
        IN_FAST_WIDE.set(prev_in);
        if ran.is_err() {
            self.next.fetch_max(n, Ordering::Relaxed);
        }
        let own = began.map(|b| b.elapsed());
        let panicked = {
            let _wall = crate::cpu_counts::wall::span("wide join");
            let mut state = self.gate.lock().unwrap_or_else(|e| e.into_inner());
            state.work = None;
            state.budget = 0;
            if state.running > 0 {
                drop(state);
                let spin_us = crate::host::affinity::zero_waste_spin_cap_us(wait_spin().max(Self::JOIN_SPIN_US));
                spin_for(spin_us, || self.running_atomic.load(Ordering::Acquire) == 0);
                state = self.gate.lock().unwrap_or_else(|e| e.into_inner());
                while state.running > 0 {
                    state = self.idle.wait(state).unwrap_or_else(|e| e.into_inner());
                }
            }
            state.panicked
        };
        self.busy_at.store(now_us(), Ordering::Relaxed);
        if let (Some(began), Some(own)) = (began, own) {
            let all = began.elapsed();
            crate::refresh_split::fan_out(own.as_nanos() as u64, all.saturating_sub(own).as_nanos() as u64);
        }
        if let Err(panic) = ran {
            std::panic::resume_unwind(panic);
        }
        assert!(!panicked, "a wide job panicked");
    }
}

fn fast_wide_pool() -> &'static FastWidePool {
    static POOL: std::sync::OnceLock<&'static FastWidePool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| FastWidePool::new(wide_threads()))
}

/// Calls `work` with every number under `n`, on the kept threads and on
/// this one, the next number to whichever is free: for thousands of small
/// pieces of work, where a job each ([`wide`]) is mostly the jobs' queue.
pub(crate) fn wide_each(n: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    if wide_fast() {
        fast_wide_pool().run(n, 0, wide_chunk(), &work);
        return;
    }
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let work = Arc::new(work);
    let threads = (wide_threads() + 1).min(n);
    // (`VICTORY_REFRESH_SPLIT_LONG`: between two pieces, a long refresh's.)
    let long = split_long();
    let jobs = (0..threads)
        .map(|_| {
            let (next, work) = (next.clone(), work.clone());
            Box::new(move || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    work(i);
                    if long {
                        help_long();
                    }
                }
            }) as Job
        })
        .collect();
    wide(jobs);
}

/// `VICTORY_WIDE_CHUNK=<n>` (1, the default: as before): a submission's
/// refreshes of copies go to the kept threads `n` at a time, and a thread is
/// woken for every `n` of them ([`wide_each_from`]).
///
/// Why: 9,584 refreshes a frame in 38 flushes, 8,438 of them known to copy
/// nothing and 9,086 of them told so on the threads (session 2026-11-28
/// 00:45): each took its number from one counter all the threads share, and
/// a flush of a few small ones woke as many threads as it had pieces.
pub(crate) fn wide_chunk() -> usize {
    static CHUNK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CHUNK.get_or_init(|| {
        let chunk =
            std::env::var("VICTORY_WIDE_CHUNK").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1usize).clamp(1, 256);
        if chunk > 1 {
            tracing::info!(chunk, "refreshes of copies go to the kept threads several at a time (VICTORY_WIDE_CHUNK)");
        }
        chunk
    })
}

/// [`wide_each`] for many small pieces behind a few long ones: the numbers
/// under `single` go one at a time (the long pieces: each may be a thread's
/// whole share), the others `chunk` at a time, and no more threads take part
/// than there are such shares. With `chunk` 1 it is [`wide_each`].
pub(crate) fn wide_each_from(n: usize, single: usize, chunk: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    if wide_fast() {
        fast_wide_pool().run(n, single, chunk, &work);
        return;
    }
    let (single, chunk) = (single.min(n), chunk.max(1));
    if chunk == 1 {
        return wide_each(n, work);
    }
    let threads = (wide_threads() + 1).min(shares(n, single, chunk));
    if threads < 2 {
        (0..n).for_each(work);
        return;
    }
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let work = Arc::new(work);
    // (`VICTORY_REFRESH_SPLIT_LONG`: between two shares, a long refresh's.)
    let long = split_long();
    let jobs = (0..threads)
        .map(|_| {
            let (next, work) = (next.clone(), work.clone());
            Box::new(move || {
                while let Some((from, to)) = claim(&next, n, single, chunk) {
                    (from..to).for_each(|i| work(i));
                    if long {
                        help_long();
                    }
                }
            }) as Job
        })
        .collect();
    wide(jobs);
}

/// How many shares [`claim`] cuts `n` numbers into.
fn shares(n: usize, single: usize, chunk: usize) -> usize {
    let single = single.min(n);
    single + (n - single).div_ceil(chunk.max(1))
}

/// The next numbers under `n` for one thread, counted on in `next`: one while
/// they are under `single`, then up to `chunk`. `None`: all are taken.
fn claim(next: &std::sync::atomic::AtomicUsize, n: usize, single: usize, chunk: usize) -> Option<(usize, usize)> {
    let mut from = next.load(Ordering::Relaxed);
    loop {
        if from >= n {
            return None;
        }
        let to = if from < single { from + 1 } else { (from + chunk).min(n) };
        match next.compare_exchange_weak(from, to, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some((from, to)),
            Err(now) => from = now,
        }
    }
}

/// `VICTORY_REFRESH_SPLIT_LONG=1` (off by default): a refresh of a copy long
/// enough to be cut into pieces ([`LONG_REFRESH`], [`Shadow::take_all`]) has
/// its pieces done by every kept thread that is between two pieces of its
/// own work, and a flush begins with the refreshes of long ranges
/// ([`long_first`]).
///
/// Why: such pieces went to the jobs' queue, where the kept threads look
/// only when their whole share of a flush is done. With
/// `VICTORY_REFRESH_SPLIT=1` in the heavy test scenes (30 Nov) the longest
/// item of a flush was a refresh of 4 MB or more in half of the seconds, 8.6
/// MB in 3.2 ms in the mean, which is one thread's copying speed, while the
/// six helpers stood idle 11.8 ms a frame inside flushes. With the switch the
/// pieces are put where those threads look between two pieces of their own
/// work ([`help_long`]), sleeping helpers are woken for them, and the
/// refreshing thread takes only those pieces until they are done, not a job
/// of another spreading as [`wide`]'s loop may. A long range begins first:
/// its asking, which its one thread does, overlaps the others' work.
///
/// What is copied does not change: the same pieces, each done once, the
/// refresh returning when all are done, under the same lock of the copy, and
/// the same refreshes in each flush. Only which thread does which piece, and
/// when within the flush, changes.
pub(crate) fn split_long() -> bool {
    #[cfg(test)]
    if let Some(on) = split_long_set() {
        return on;
    }
    if crate::safecopy::copies_mt() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_REFRESH_SPLIT_LONG").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "long refreshes of copies in pieces for every kept thread, long ranges first in a flush (VICTORY_REFRESH_SPLIT_LONG)"
            );
        }
        on
    })
}

/// Tests: how many tests hold [`split_long`] on ([`split_long_on`]).
#[cfg(test)]
static SPLIT_LONG_ON: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
fn split_long_set() -> Option<bool> {
    (SPLIT_LONG_ON.load(Ordering::Relaxed) > 0).then_some(true)
}

/// Tests: [`split_long`] on while this lives, whatever other tests do
/// meanwhile: it is on while any test holds one.
#[cfg(test)]
#[must_use = "the switch is on while this lives"]
pub(crate) struct SplitLongOn(());

/// Tests: [`split_long`] on until what this gives is dropped.
#[cfg(test)]
pub(crate) fn split_long_on() -> SplitLongOn {
    SPLIT_LONG_ON.fetch_add(1, Ordering::Relaxed);
    SplitLongOn(())
}

#[cfg(test)]
impl Drop for SplitLongOn {
    fn drop(&mut self) {
        SPLIT_LONG_ON.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Tests: the copies (by [`Shadow::id`]) whose refreshes went through
/// [`wide_long`].
#[cfg(test)]
pub(crate) static LONG_COPIES: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// A refresh that copies this much or more is cut into pieces for the kept
/// threads ([`Shadow::take_all`]), and with [`split_long`] a range this long
/// or longer begins first in a flush ([`long_first`]): only such a range can
/// hold that much to copy. Below it one thread copies a refresh in about 0.2
/// ms (5 to 8 GB a second), a few times what waking a sleeping helper costs
/// (50 us and more), and the pieces would cost more than they save.
const LONG_REFRESH: usize = 1 << 20;

/// A long refresh's pieces ([`wide_long`]): `work` with every number under
/// `n`, handed out one at a time by `next`; `done` of them are done.
struct Long {
    n: usize,
    next: AtomicUsize,
    done: AtomicUsize,
    /// The refreshing thread: woken by the piece done last, if it sleeps.
    owner: std::thread::Thread,
    work: Box<dyn Fn(usize) + Send + Sync>,
}

impl Long {
    /// Does pieces until every one is taken.
    fn help(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.n {
                return;
            }
            (self.work)(i);
            if self.done.fetch_add(1, Ordering::Release) + 1 == self.n {
                self.owner.unpark();
            }
        }
    }
}

/// The long refreshes whose pieces are being handed out ([`wide_long`]).
static LONGS: Mutex<Vec<Arc<Long>>> = Mutex::new(Vec::new());

/// How many there are in [`LONGS`]: read without its lock between two pieces
/// of work ([`help_long`]).
static LONGS_OPEN: AtomicUsize = AtomicUsize::new(0);

/// With [`split_long`], between two pieces of a thread's own work: the
/// pieces of the long refreshes being handed out first, until none is left
/// to take ([`wide_long`]). One load when there are none.
fn help_long() {
    if LONGS_OPEN.load(Ordering::Acquire) == 0 {
        return;
    }
    loop {
        // (The list's lock is let go before any piece is done.)
        let long = LONGS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|long| long.next.load(Ordering::Relaxed) < long.n)
            .cloned();
        let Some(long) = long else {
            return;
        };
        long.help();
    }
}

/// [`wide_each`] of the pieces of one long refresh, with [`split_long`]:
/// `work` with every number under `n`, done by this thread and by every kept
/// thread that is between two pieces of its own work ([`help_long`]) or
/// asleep (woken with a job for these pieces). Returns when every piece is
/// done. Meanwhile this thread does pieces of these alone: a job of another
/// spreading, which [`wide`]'s loop may take, would end the refresh late.
fn wide_long(n: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    if n < 2 {
        (0..n).for_each(work);
        return;
    }
    let began = crate::refresh_split::clock();
    let _wide = crate::timeline::span("work spread over threads");
    let long = Arc::new(Long {
        n,
        next: AtomicUsize::new(0),
        done: AtomicUsize::new(0),
        owner: std::thread::current(),
        work: Box::new(work),
    });
    LONGS.lock().unwrap_or_else(|e| e.into_inner()).push(long.clone());
    LONGS_OPEN.fetch_add(1, Ordering::AcqRel);
    // Helpers asleep: woken with a job that does these pieces and no other.
    let workers = workers();
    let wake = (n - 1).min(wide_threads());
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for _ in 0..wake {
            let long = long.clone();
            workers.there.fetch_add(1, Ordering::AcqRel);
            queue.push_back(Box::new(move || long.help()));
        }
    }
    if wake >= wide_threads() {
        workers.more.notify_all();
    } else {
        (0..wake).for_each(|_| workers.more.notify_one());
    }
    long.help();
    // Every piece is taken: off the list.
    {
        let mut longs = LONGS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = longs.iter().position(|other| Arc::ptr_eq(other, &long)) {
            longs.swap_remove(at);
        }
    }
    LONGS_OPEN.fetch_sub(1, Ordering::AcqRel);
    let own = began.map(|began| began.elapsed());
    // The pieces other threads took end within a piece's time. One held up
    // (title memory paged out, its thread not running): asleep, woken by the
    // piece done last, and at most 200 us between two looks. (A wake-up
    // before the sleep is kept, and the sleep then ends at once.)
    let spin_limit = if crate::host::affinity::smart_idle_parking_enabled() { 128u32 } else { 1 << 10 };
    let mut turns = 0u32;
    let _wall = crate::cpu_counts::wall::span("long join");
    while long.done.load(Ordering::Acquire) < n {
        if turns < spin_limit {
            turns += 1;
            std::hint::spin_loop();
        } else {
            std::thread::park_timeout(std::time::Duration::from_micros(200));
        }
    }
    // (`VICTORY_REFRESH_SPLIT`: a spreading of work, as [`wide`] counts one.)
    if let (Some(began), Some(own)) = (began, own) {
        crate::refresh_split::fan_out(own.as_nanos() as u64, began.elapsed().saturating_sub(own).as_nanos() as u64);
    }
}

/// With [`split_long`]: `items`, refreshes of ranges `range` bytes long, in
/// the order a flush begins them: those of [`LONG_REFRESH`] or more first,
/// the longest first, then the others in their order. Returns how many come
/// first. (In which order the copies of a flush are refreshed changes
/// nothing that is copied: each refresh writes its own copy alone.)
pub(crate) fn long_first<T>(items: &mut Vec<T>, range: impl Fn(&T) -> usize) -> usize {
    let threshold = if crate::safecopy::copies_mt() { 256 << 10 } else { LONG_REFRESH };
    if !items.iter().any(|item| range(item) >= threshold) {
        return 0;
    }
    let (mut long, rest): (Vec<T>, Vec<T>) = std::mem::take(items).into_iter().partition(|item| range(item) >= threshold);
    long.sort_by_key(|item| std::cmp::Reverse(range(item)));
    let first = long.len();
    long.extend(rest);
    *items = long;
    first
}

/// A flush's own number (its textures first, then its refreshes) of the piece
/// of work its threads take `at`-th, when it begins with `long` long
/// refreshes ([`long_first`]) ahead of its `textures` textures, and the rest
/// after them. With `long` 0 it is `at`.
pub(crate) fn front_index(at: usize, long: usize, textures: usize) -> usize {
    if at < long {
        textures + at
    } else if at < long + textures {
        at - long
    } else {
        at
    }
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    wide(copy_jobs(snaps));
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    let wide_job = if crate::safecopy::copies_mt() { 256 << 10 } else { WIDE_JOB };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (wide_job - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= wide_job {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if now != old {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, PIECE, WIDE_JOB, copy_jobs, find_pieces, wide, wide_timed};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Waits awake `us` microseconds.
    fn busy(us: u64) {
        let began = std::time::Instant::now();
        while (began.elapsed().as_micros() as u64) < us {
            std::hint::spin_loop();
        }
    }

    /// What a pass costs beyond its work (`VICTORY_PASSES_HOT`): passes of
    /// as many pieces as there are threads, each 20 us of work, with 300 us
    /// of the submitting thread's own work between them (as between a
    /// submission's passes), as before (the helpers asleep between passes)
    /// and with the helpers kept awake. Run with `cargo test --release -p
    /// victory-gpu -- --ignored --nocapture pass_overhead`.
    #[test]
    #[ignore = "benchmark"]
    fn pass_overhead() {
        const WORK: u64 = 20;
        const PASSES: usize = 400;
        let pieces = super::wide_threads() + 1;
        // `VICTORY_BENCH_LOAD=n`: n threads busy beside, as the title's are.
        let load: usize = std::env::var("VICTORY_BENCH_LOAD").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let busy_threads: Vec<_> = (0..load)
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let mut x = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        for i in 0..10_000u64 {
                            x = std::hint::black_box(x.wrapping_mul(31).wrapping_add(i));
                        }
                    }
                })
            })
            .collect();
        for (name, hot) in [("as before", 0), ("helpers hot", 2000)] {
            super::set_passes_hot(Some(hot));
            let _hot = super::hot();
            let mut took: Vec<f64> = Vec::with_capacity(PASSES);
            for _ in 0..PASSES {
                busy(300);
                let began = std::time::Instant::now();
                super::wide_each(pieces, |_| busy(WORK));
                took.push(began.elapsed().as_secs_f64() * 1e6 - WORK as f64);
            }
            took.sort_by(f64::total_cmp);
            let mean = took.iter().sum::<f64>() / PASSES as f64;
            println!(
                "{name} ({load} threads busy beside): {pieces} pieces of {WORK} us on {} threads and this one: beyond the work \
                 {mean:.1} us a pass in the mean, median {:.1}, p90 {:.1}; for 24 passes {:.2} ms",
                super::wide_threads(),
                took[PASSES / 2],
                took[PASSES * 9 / 10],
                mean * 24.0 / 1000.0
            );
        }
        super::set_passes_hot(None);
        stop.store(true, Ordering::Relaxed);
        busy_threads.into_iter().for_each(|t| t.join().unwrap());
    }

    /// With the helpers kept awake ([`super::hot`]), every job still runs
    /// once, and `wide` returns only when all have.
    #[test]
    fn hot_helpers_run_every_job() {
        super::set_passes_hot(Some(2000));
        let hot = super::hot();
        for n in [2usize, 3, 7, 40, 1000] {
            let done = Arc::new(AtomicUsize::new(0));
            let seen = done.clone();
            super::wide_each(n, move |_| {
                seen.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(done.load(Ordering::Relaxed), n);
        }
        drop(hot);
        super::set_passes_hot(None);
    }

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// `VICTORY_REFRESH_SPLIT`: the spreading thread's own share and its
    /// wait for the last piece add up to the spreading's time: no more than
    /// the time around it, no less than its longest job; every job ran.
    /// Not timed, or not spread, nothing is said.
    #[test]
    fn own_share_and_wait_add_up_to_the_spreading() {
        const LONG: u64 = 3000;
        for n in [2usize, 7, 40] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        busy(if i == n - 1 { LONG } else { 50 });
                        ran.fetch_add(1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            let began = std::time::Instant::now();
            let [own, wait] = wide_timed(jobs, true).expect("timed and spread");
            let around = began.elapsed().as_nanos() as u64;
            assert_eq!(ran.load(Ordering::Relaxed), n, "{n} jobs");
            assert!(own + wait <= around, "{n} jobs: own {own} + wait {wait} > around {around}");
            assert!(own + wait >= LONG * 1000, "{n} jobs: own {own} + wait {wait} < the longest job");
        }
        let job = || Box::new(|| busy(10)) as Job;
        assert_eq!(wide_timed(vec![job(), job()], false), None);
        assert_eq!(wide_timed(vec![job()], true), None);
        assert_eq!(wide_timed(Vec::new(), true), None);
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }

    /// Done once, each of `n` counts ([`super::wide_long`]'s tests).
    fn counts(n: usize) -> Arc<Vec<AtomicUsize>> {
        Arc::new((0..n).map(|_| AtomicUsize::new(0)).collect())
    }

    /// `VICTORY_REFRESH_SPLIT_LONG`: every piece of a long refresh is done
    /// once, and `wide_long` returns only when every one is, however many
    /// there are.
    #[test]
    fn a_long_refreshs_pieces_are_each_done_once() {
        for n in [0usize, 1, 2, 7, 64, 1000] {
            let done = counts(n);
            let seen = done.clone();
            super::wide_long(n, move |i| {
                if i % 7 == 0 {
                    busy(20);
                }
                seen[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(done.iter().all(|d| d.load(Ordering::Relaxed) == 1), "{n} pieces");
        }
    }

    /// `VICTORY_REFRESH_SPLIT_LONG`: long refreshes begun inside a spreading,
    /// as in a flush, with the threads looking for their pieces between two
    /// pieces of their own: every piece of both is done once, and each
    /// returns only when all of its own are.
    #[test]
    fn long_refreshes_inside_a_spreading_are_each_done_once() {
        let _on = super::split_long_on();
        let (pieces, items) = (counts(3 * 32), counts(300));
        // (Asserted after the spreading: a panic on a kept thread would leave
        // the spreading waiting.)
        let early = Arc::new(AtomicUsize::new(0));
        let (p, it, e) = (pieces.clone(), items.clone(), early.clone());
        super::wide_each(300, move |i| {
            if let Some(k) = [3usize, 150, 299].iter().position(|&at| at == i) {
                let q = p.clone();
                super::wide_long(32, move |j| {
                    busy(30);
                    q[k * 32 + j].fetch_add(1, Ordering::Relaxed);
                });
                if !(0..32).all(|j| p[k * 32 + j].load(Ordering::Relaxed) == 1) {
                    e.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                busy(10);
            }
            it[i].fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(early.load(Ordering::Relaxed), 0, "a long refresh returned before all its pieces were done");
        assert!(pieces.iter().all(|d| d.load(Ordering::Relaxed) == 1), "the long refreshes' pieces");
        assert!(items.iter().all(|d| d.load(Ordering::Relaxed) == 1), "the spreading's pieces");
    }

    /// `VICTORY_REFRESH_SPLIT_LONG`: a thread between two pieces of its own
    /// work does the pieces of a long refresh being handed out until none is
    /// left to take; with none, it does nothing.
    #[test]
    fn a_thread_between_pieces_does_a_long_refreshs_pieces() {
        use super::{LONGS, LONGS_OPEN, Long, help_long};
        let done = counts(40);
        let seen = done.clone();
        let long = Arc::new(Long {
            n: 40,
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            owner: std::thread::current(),
            work: Box::new(move |i: usize| {
                seen[i].fetch_add(1, Ordering::Relaxed);
            }),
        });
        LONGS.lock().unwrap_or_else(|e| e.into_inner()).push(long.clone());
        LONGS_OPEN.fetch_add(1, Ordering::AcqRel);
        help_long();
        assert!(long.next.load(Ordering::Relaxed) >= 40, "every piece taken");
        // (A thread of another test may have taken some: done soon.)
        while long.done.load(Ordering::Acquire) < 40 {
            std::hint::spin_loop();
        }
        {
            let mut longs = LONGS.lock().unwrap_or_else(|e| e.into_inner());
            let at = longs.iter().position(|other| Arc::ptr_eq(other, &long)).expect("still listed");
            longs.swap_remove(at);
        }
        LONGS_OPEN.fetch_sub(1, Ordering::AcqRel);
        assert!(done.iter().all(|d| d.load(Ordering::Relaxed) == 1));
        help_long();
        assert!(done.iter().all(|d| d.load(Ordering::Relaxed) == 1));
    }

    /// `VICTORY_REFRESH_SPLIT_LONG`: a flush's refreshes of 1 MiB ranges or
    /// longer come first, the longest first (equal ones in their order), the
    /// others after them in their order; with none, nothing moves.
    #[test]
    fn long_ranges_begin_first() {
        const M: usize = 1 << 20;
        let mut items = vec![("a", 10), ("b", 2 * M), ("c", 5), ("d", 8 * M), ("e", M), ("f", M - 1), ("g", 3 * M), ("h", 0), ("i", 2 * M)];
        assert_eq!(super::long_first(&mut items, |item| item.1), 5);
        let order: Vec<&str> = items.iter().map(|item| item.0).collect();
        assert_eq!(order, ["d", "g", "b", "i", "e", "a", "c", "f", "h"]);
        let mut short = vec![("a", 1), ("b", M - 1), ("c", 0)];
        assert_eq!(super::long_first(&mut short, |item| item.1), 0);
        assert_eq!(short, [("a", 1), ("b", M - 1), ("c", 0)]);
        let mut none: Vec<(&str, usize)> = Vec::new();
        assert_eq!(super::long_first(&mut none, |item| item.1), 0);
    }

    /// `VICTORY_REFRESH_SPLIT_LONG`: a flush's threads take its long
    /// refreshes (its first refreshes) first, then its textures, then the
    /// rest in order, each once; with no long ones, in the flush's own order.
    #[test]
    fn a_flush_takes_long_refreshes_then_textures_then_the_rest() {
        for (long, textures, n) in [(0usize, 0usize, 5usize), (0, 3, 10), (2, 0, 6), (2, 3, 10), (4, 4, 8), (1, 7, 9), (3, 1, 4)] {
            let order: Vec<usize> = (0..n).map(|at| super::front_index(at, long, textures)).collect();
            let want: Vec<usize> = (textures..textures + long).chain(0..textures).chain(textures + long..n).collect();
            assert_eq!(order, want, "{long} long, {textures} textures, {n} in all");
            let mut each = order.clone();
            each.sort_unstable();
            assert_eq!(each, (0..n).collect::<Vec<_>>(), "{long} long, {textures} textures, {n} in all");
        }
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Why [`Shadow::merge_under_writes`] last left the caller to wait.
static STALE_WHY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_stale(why: usize) {
    STALE_WHY.store(why, Ordering::Relaxed);
}

/// [`STALE_WHY`] in words (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn stale_why() -> &'static str {
    const WHY: [&str; 4] = [
        "the memory is not watched",
        "the journal does not say what was written",
        "more changed runs than a submission sends up",
        "no snapshot",
    ];
    WHY[STALE_WHY.load(Ordering::Relaxed).min(3)]
}

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs_into(now: &[u8], was: &[u8], runs: &mut Vec<(usize, usize)>) {
    runs.clear();
    let n = now.len().min(was.len());
    let mut i = 0;
    while i < n {
        // Equal bytes, many at a time while they last (a page looked at
        // under a flight's writes hardly ever differs at all).
        while i + 512 <= n && now[i..i + 512] == was[i..i + 512] {
            i += 512;
        }
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
}

fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    changed_runs_into(now, was, &mut runs);
    runs
}

/// The kernel's page.
const KERNEL_PAGE: usize = 4096;

/// Whether a refresh looks if what counts as written is only what a landing
/// put there, and then sends nothing of it up (`VICTORY_LAND_ECHO=0`: it copies
/// and sends it, as before).
///
/// What shaders wrote comes down, goes into title memory and into the CPU's
/// side of the copy alike. In memory the kernel watches that is a write like
/// any other (it cannot be told as the guards' blocks can, `crate::land`), and
/// the next refresh of it copied the pages and sent them up again: in the dorm
/// 14.4 MB a frame of one copy of 90 MB whose 263 pieces were all fetched and
/// all sent, 28 of 72 MB over the bus in all (run submit-2). Only pages a
/// landing was noted in are compared, 4 KiB at a time: a page that is not the
/// same goes up whole, as before, and so does every other.
fn land_echo() -> bool {
    crate::toggled!("VICTORY_LAND_ECHO")
}

/// `VICTORY_SKIN_ORDER=1` (opt-in, OFF by default): closes skinned-vertex and
/// HW RT ordering hazards without changing shader cache keys:
/// 1. `Shadow::take_landed` sends only exact differing 4-byte word runs
///    (`word_runs_into`) instead of whole 4 KiB pages over GPU-written VRAM;
/// 2. `hwrt` `copy_vb` / `clamp_ib` / TLAS `remap` read UAV-capable source
///    shadows via `RWByteAddressBuffer` (UAV) behind the existing legacy
///    `UAV(NULL)` barrier, guaranteeing Blackwell/Ada L1/L2 visibility without
///    Enhanced-vs-Legacy barrier mixing;
/// 3. `hwrt` BLAS refits refuse unsubmitted out-of-order `VICTORY_THIN=1`
///    `HostAs` entries as `SourceAccelerationStructureData`, falling back to
///    a clean full BLAS build instead of refitting from uninitialized VRAM.
pub(crate) fn skin_order_on() -> bool {
    #[cfg(test)]
    if let Some(v) = SKIN_ORDER_TEST.with(std::cell::Cell::get) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_SKIN_ORDER")
            .ok()
            .is_some_and(|v| v.trim() == "1")
    })
}

#[cfg(test)]
thread_local! {
    static SKIN_ORDER_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_skin_order_for_test<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            SKIN_ORDER_TEST.with(|c| c.set(self.0));
        }
    }
    let prev = SKIN_ORDER_TEST.with(|c| c.replace(Some(on)));
    let _g = Guard(prev);
    f()
}

/// Since the last frame-rate line: bytes found to be a landing's alone, and
/// bytes a landing was noted in that were the title's too.
pub(crate) static ECHO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Title memory the title asked for write-combined (the console's 0x400
/// protection bit), as `[start, end)` ([`title_memory_write_combined`]).
static WRITE_COMBINED: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());

/// The title asked for `[at, at + len)` write-combined: its CPU writes the
/// memory and does not read it (reads of such memory are uncached on the
/// console, the GDK's read-back memory is cacheable).
pub fn title_memory_write_combined(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let mut all = WRITE_COMBINED.write().unwrap_or_else(|e| e.into_inner());
    all.push((at as u64, (at + len) as u64));
}

/// The title let go of `[at, at + len)` (`len` 0: of the allocation at `at`):
/// write-combined regions in it are forgotten.
pub(crate) fn write_combined_freed(at: usize, len: usize) {
    let (at, end) = (at as u64, at.saturating_add(len) as u64);
    let mut all = WRITE_COMBINED.write().unwrap_or_else(|e| e.into_inner());
    all.retain(|&(from, to)| {
        if len == 0 {
            from != at
        } else {
            to <= at || from >= end
        }
    });
}

/// Whether all of `[start, start + len)` lies in write-combined title memory
/// (in one region the title asked for so: regions are hundreds of MB to GB).
fn is_write_combined(start: u64, len: u64) -> bool {
    let all = WRITE_COMBINED.read().unwrap_or_else(|e| e.into_inner());
    all.iter()
        .any(|&(from, to)| from <= start && start + len <= to)
}

/// Whether what shaders write into copies in the card's memory of
/// write-combined title memory stays on the card and is not compared,
/// fetched and merged into title memory (`VICTORY_WC_NO_BACK=1`; off by
/// default: an experiment).
///
/// The write-back of shader writes (`Shadow::gpu_writes`: hashes after
/// sends, compare passes after the lists, fetches of the pieces that differ
/// and their merge into title memory) keeps title memory the newest for the
/// title's CPU. Of what the gameplay frame compared (log
/// coolfox-20261126-184458), seven of the eight largest ranges, about 360 of
/// 730 MB a frame, lie in the title's write-combined memory (protection
/// 0x2404: 2.2 and 3.2 GB), and 36 MB a frame of it came back.
///
/// What it risks, and why it may hold:
/// - The title's CPU reading what shaders wrote there reads older bytes.
///   Write-combined memory is what the CPU writes and the GPU reads; read
///   back it is uncached on the console too, and results the CPU reads go
///   to cacheable memory.
/// - A page the CPU writes goes up whole from title memory (as before) and
///   so takes back what shaders wrote in the same 4 KiB page since: mixed
///   pages lose the shaders' bytes (with the write-back they were in title
///   memory). Not the dwords alone (`send_changed`): the title writing a
///   value it wrote before (a counter set to 0 again) would not go up.
/// - Another host copy of the same bytes (a texture placed there) does not
///   see what shaders wrote through title memory.
fn wc_no_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("VICTORY_WC_NO_BACK").is_some_and(|v| v == "1");
        asked
            && (!crate::hwrt::requested()
                || std::env::var_os("VICTORY_WC_NO_BACK_RT").is_none_or(|v| v != "0"))
    })
}

/// The smallest copy whose shader writes [`wc_no_back`] leaves on the card,
/// in bytes (`VICTORY_WC_NO_BACK_MIN_KB`, 0 unset: all). With every copy
/// left, the 4070 SUPER's cutscenes went near black (run xd-wcnoback,
/// 2026-11-26: small results the title reads back, such as exposure, came
/// back stale) while most of the saving is in a few ranges of hundreds of MB.
fn wc_no_back_min() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_WC_NO_BACK_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) * 1024
    })
}

/// Bytes shaders were declared to write in write-combined copies and that
/// were left on the card ([`wc_no_back`]), since the last frame-rate line.
pub(crate) static WC_LEFT: AtomicU64 = AtomicU64::new(0);

/// Whether a title buffer in write-combined memory gets one copy, in card
/// memory the CPU maps (`D3D12_HEAP_TYPE_GPU_UPLOAD`: a resizable BAR, this
/// PC's 4070 SUPER has a 16 GiB one) instead of two sides
/// (`VICTORY_WC_BAR=1`; off by default: an experiment).
///
/// Refreshes write title memory into the mapping through the bus (as they
/// write a CPU's side now); shaders read and write the card's memory; there
/// is no CPU's side, no send of what changed (a copy on the card before each
/// submission), no hashes and no compare, and what shaders write stays
/// there as with [`wc_no_back`], whose risks it takes: the CPU reading the
/// mapping would cross the bus a few bytes at a time, so nothing of ours
/// reads it for shader writes. A refresh writes whole pages, so a page the
/// title writes takes back what shaders wrote in it.
///
/// What it costs: the same card memory as the card's side of a copy with
/// two sides, counted with them ([`card_limits`]) and made only while a
/// fifth of the budget is free; the PC's memory of the CPU's side is saved.
/// Copies already made, or turned down for room, keep their two sides or
/// stay in the PC's memory.
fn wc_bar() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_BAR").is_some_and(|v| v == "1"))
}

/// A buffer of `size` bytes in card memory the CPU maps, for [`wc_bar`],
/// counted with the card sides of copies ([`card_limits`]).
fn wc_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let (_, most) = card_limits();
    if size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = host.mapped_card_buffer(size, true);
    if made.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// Whether a refresh of a copy in the card's memory takes, and sends up,
/// the dwords that title memory changed and no others
/// (`VICTORY_SEND_CHANGED=1`; off: the 64 KiB pages written since it last
/// took them, whole). Off since run tile1-0: the room lost its indirect light
/// and geometry exploded; run bis1-0, the same but for this, was right.
///
/// A page that counts as written is mostly not the title's doing, or not all
/// of it: a word the title wrote, and around it what shaders wrote and the
/// title never touched; or only what the relay put into title memory, which
/// the card and the CPU's side hold already ([`Shadow::card_merge_relay`]).
/// Sent up whole, such a page goes over whatever the card holds there that
/// did not come back yet, or never will (a write through a view nobody
/// declared): what stood on the card, newer, was gone.
///
/// What it rests on: the CPU's side is what the card's side was last known
/// to hold, for every range no shader may be writing (no refresh touches
/// the others). So a dword goes up only if title memory holds another value
/// of it than the CPU's side, which then holds it too; title memory is read
/// once, what is compared is what is stored and sent. Dwords, not bytes:
/// no shader writes less, and the title's bytes beside a changed one in its
/// dword are those the CPU's side holds.
///
/// A page never taken goes up whole as long as no shader's write was ever
/// declared for the copy. After that it is compared as any other: the CPU's
/// side and the card's began as zeros, both.
///
/// What it cannot know: that the title wrote a value over the same value.
/// Where a shader wrote in between, through a view nobody declared, the
/// shader's stays.
fn send_changed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() != 0 {
            return false;
        }
        std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0")
    })
}

/// Since the last frame-rate line, of pages taken into copies in the
/// card's memory ([`send_changed`]): bytes compared, those of pages that
/// held the same, bytes to go up, and the runs they are.
static SEND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`SEND`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn send_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| SEND[i].swap(0, Ordering::Relaxed))
}

/// Whether what shaders wrote goes into title memory run by run
/// ([`put_changed`]; on by default, `VICTORY_EXACT_BACK=0` writes the whole
/// stretch from the first changed byte to the last, as before).
pub(crate) fn exact_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXACT_BACK").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: pieces put back by [`put_changed`], the
/// writes they took, the bytes written, and the pieces whose runs were
/// joined over bytes that had not changed.
pub(crate) static PUT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The dwords (of title memory from `at` on) where `merged` differs from
/// `title`, as (offset, bytes) in order, joined where at most `gap` bytes
/// lie between, appended into `runs` (cleared first).
fn dword_runs_into(at: usize, title: &[u8], merged: &[u8], gap: usize, runs: &mut Vec<(usize, usize)>) {
    runs.clear();
    let n = merged.len().min(title.len());
    let mut i = 0;
    while i < n {
        while i + 512 <= n && merged[i..i + 512] == title[i..i + 512] {
            i += 512;
        }
        while i + 8 <= n && merged[i..i + 8] == title[i..i + 8] {
            i += 8;
        }
        while i < n && merged[i] == title[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let from = i;
        while i < n && merged[i] != title[i] {
            i += 1;
        }
        let len = i - from;
        // Shaders write dwords: the whole of each.
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + len + 3) & !3).min(at + title.len()) - at;
        match runs.last_mut() {
            Some((a, rlen)) if lo <= *a + *rlen + gap => *rlen = (*rlen).max(hi - *a),
            _ => runs.push((lo, hi - lo)),
        }
    }
}

fn dword_runs(at: usize, title: &[u8], merged: &[u8], gap: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    dword_runs_into(at, title, merged, gap, &mut runs);
    runs
}

/// [`dword_runs`] with no gap, reusing `runs` (cleared first).
fn word_runs_into(at: usize, title: &[u8], held: &[u8], runs: &mut Vec<(usize, usize)>) {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        unsafe { word_runs_avx2_into(title, held, runs) };
        return;
    }
    dword_runs_into(at, title, held, 0, runs);
}

/// [`dword_runs`] with no gap, the fast way where it can be: a frame compares
/// 12 MB this way and finds 80,000 runs.
fn word_runs(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    word_runs_into(at, title, held, &mut runs);
    runs
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2_into(title: &[u8], held: &[u8], runs: &mut Vec<(usize, usize)>) {
    use std::arch::x86_64::*;
    runs.clear();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => {
            if runs.capacity() < 128 {
                runs.reserve(128 - runs.len());
            }
            runs.push((from, len));
        }
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            // SAFETY: inside both slices (`i + 256 <= n`).
            let same = unsafe {
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(title.as_ptr().add(i + 32 * k).cast()),
                    _mm256_loadu_si256(held.as_ptr().add(i + 32 * k).cast()),
                )
            };
            differ |= u64::from(!_mm256_movemask_ps(_mm256_castsi256_ps(same)) as u8) << (8 * k);
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            push(i, 4);
        }
        i += 4;
    }
}

/// Whether the pages of [`Shadow::merge_under_writes`] are compared on several
/// threads (`VICTORY_UNDER_WIDE=0`: on the submitting one).
fn under_wide() -> bool {
    crate::toggled!("VICTORY_UNDER_WIDE")
}

/// Contiguous `[sub_lo, sub_hi)` ranges inside `[lo, hi)` (within 64 KiB
/// `page`) whose 4 KiB sub-page bits are set in `mask`.
/// Stack-allocated: at most 8 disjoint runs can exist in 16 bits.
fn dirty_subranges(page: usize, lo: usize, hi: usize, mask: u16) -> ([(usize, usize); 8], usize) {
    let mut out = [(0usize, 0usize); 8];
    let mut len = 0usize;
    if lo >= hi || mask == 0 {
        return (out, 0);
    }
    if mask == u16::MAX {
        out[0] = (lo, hi);
        return (out, 1);
    }
    let page_base = page * PAGE;
    let mut m = mask;
    while m != 0 {
        let first = m.trailing_zeros() as usize;
        let run = (m >> first).trailing_ones() as usize;
        let end = first + run;
        let sub_lo = (page_base + first * KERNEL_PAGE).max(lo);
        let sub_hi = (page_base + end * KERNEL_PAGE).min(hi);
        if sub_lo < sub_hi {
            out[len] = (sub_lo, sub_hi);
            len += 1;
        }
        if end >= 16 {
            break;
        }
        m &= !(((1u16 << run) - 1) << first);
    }
    (out, len)
}

/// Atomically reserves `copies` long-run slots from `left` without ever
/// over-subtracting or leaking on failure (`VICTORY_WATCH_FAST=1`).
fn reserve_long_runs(left: &std::sync::atomic::AtomicI64, copies: i64) -> bool {
    copies <= 0
        || left
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| (cur >= copies).then_some(cur - copies))
            .is_ok()
}

/// Copies strictly `[src .. src + m)` into `[dst .. dst + m)` without touching
/// any byte outside that range (safe for GPU-visible `card.staging` where
/// unchanged neighbour dwords may be read concurrently by earlier DMA).
///
/// # Safety
/// `src` and `dst` are valid, non-overlapping slices of at least `m` bytes.
#[inline(always)]
unsafe fn copy_short_exact(src: *const u8, dst: *mut u8, m: usize) {
    // SAFETY: caller guarantees `src` and `dst` are valid non-overlapping `m`-byte regions.
    unsafe {
        match m {
            0 => {}
            4 => dst.cast::<u32>().write_unaligned(src.cast::<u32>().read_unaligned()),
            8 => dst.cast::<u64>().write_unaligned(src.cast::<u64>().read_unaligned()),
            12 => {
                dst.cast::<u64>().write_unaligned(src.cast::<u64>().read_unaligned());
                dst.add(8).cast::<u32>().write_unaligned(src.add(8).cast::<u32>().read_unaligned());
            }
            16 => dst.cast::<u128>().write_unaligned(src.cast::<u128>().read_unaligned()),
            20 => {
                dst.cast::<u128>().write_unaligned(src.cast::<u128>().read_unaligned());
                dst.add(16).cast::<u32>().write_unaligned(src.add(16).cast::<u32>().read_unaligned());
            }
            24 => {
                dst.cast::<u128>().write_unaligned(src.cast::<u128>().read_unaligned());
                dst.add(16).cast::<u64>().write_unaligned(src.add(16).cast::<u64>().read_unaligned());
            }
            28 => {
                dst.cast::<u128>().write_unaligned(src.cast::<u128>().read_unaligned());
                dst.add(16).cast::<u64>().write_unaligned(src.add(16).cast::<u64>().read_unaligned());
                dst.add(24).cast::<u32>().write_unaligned(src.add(24).cast::<u32>().read_unaligned());
            }
            32 => {
                dst.cast::<u128>().write_unaligned(src.cast::<u128>().read_unaligned());
                dst.add(16).cast::<u128>().write_unaligned(src.add(16).cast::<u128>().read_unaligned());
            }
            _ => std::ptr::copy_nonoverlapping(src, dst, m),
        }
    }
}

/// Branchless 256-byte AVX2 read-only compare for `VICTORY_WATCH_FAST=1`:
/// compares `title` against `held` (same length, whole dwords) without writing
/// `held`, and appends coalesced differing runs as shadow-relative
/// `(base_off + from, base_off + to)` into `runs`. Never emits unchanged dwords.
///
/// # Safety
/// AVX2 available, `title.len() == held.len()`, and `title.len().is_multiple_of(4)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_word_runs_avx2(title: &[u8], held: &[u8], base_off: usize, runs: &mut Vec<(usize, usize)>) {
    use std::arch::x86_64::*;
    let n = title.len();
    let t_ptr = title.as_ptr();
    let h_ptr = held.as_ptr();
    let mut i = 0;
    while i + 256 <= n {
        // Branchless 256-byte AVX2 compare across 8 YMM vectors (read-only).
        // SAFETY: `i + 256 <= n == title.len() == held.len()`.
        let mut differ = unsafe {
            let m0 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i).cast()),
                _mm256_loadu_si256(h_ptr.add(i).cast()),
            )))) as u8;
            let m1 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i + 32).cast()),
                _mm256_loadu_si256(h_ptr.add(i + 32).cast()),
            )))) as u8;
            let m2 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i + 64).cast()),
                _mm256_loadu_si256(h_ptr.add(i + 64).cast()),
            )))) as u8;
            let m3 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i + 96).cast()),
                _mm256_loadu_si256(h_ptr.add(i + 96).cast()),
            )))) as u8;
            let m4 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i + 128).cast()),
                _mm256_loadu_si256(h_ptr.add(i + 128).cast()),
            )))) as u8;
            let m5 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i + 160).cast()),
                _mm256_loadu_si256(h_ptr.add(i + 160).cast()),
            )))) as u8;
            let m6 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i + 192).cast()),
                _mm256_loadu_si256(h_ptr.add(i + 192).cast()),
            )))) as u8;
            let m7 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i + 224).cast()),
                _mm256_loadu_si256(h_ptr.add(i + 224).cast()),
            )))) as u8;

            u64::from(m0)
                | (u64::from(m1) << 8)
                | (u64::from(m2) << 16)
                | (u64::from(m3) << 24)
                | (u64::from(m4) << 32)
                | (u64::from(m5) << 40)
                | (u64::from(m6) << 48)
                | (u64::from(m7) << 56)
        };
        if differ != 0 {
            if runs.is_empty() {
                runs.reserve(256);
            } else {
                // At most 32 disjoint runs can exist in 64 bits.
                runs.reserve(32);
            }
            let chunk_base = base_off + i;
            if differ == u64::MAX {
                match runs.last_mut() {
                    Some((_, prev_hi)) if *prev_hi == chunk_base => *prev_hi = chunk_base + 256,
                    _ => runs.push((chunk_base, chunk_base + 256)),
                }
            } else {
                // Only a run starting at bit 0 can coalesce with `runs.last()`.
                let first = differ.trailing_zeros();
                let count = (differ >> first).trailing_ones();
                let lo = chunk_base + 4 * first as usize;
                let hi = lo + 4 * count as usize;
                if first == 0
                    && let Some((_, prev_hi)) = runs.last_mut()
                    && *prev_hi == lo
                {
                    *prev_hi = hi;
                } else {
                    runs.push((lo, hi));
                }
                if first + count < 64 {
                    differ &= u64::MAX << (first + count);
                    while differ != 0 {
                        let f = differ.trailing_zeros();
                        let c = (differ >> f).trailing_ones();
                        let r_lo = chunk_base + 4 * f as usize;
                        runs.push((r_lo, r_lo + 4 * c as usize));
                        if f + c >= 64 {
                            break;
                        }
                        differ &= u64::MAX << (f + c);
                    }
                }
            }
        }
        i += 256;
    }
    let mut push_tail = |from: usize, len: usize| {
        let lo = base_off + from;
        let hi = lo + len;
        match runs.last_mut() {
            Some((_, prev_hi)) if *prev_hi == lo => *prev_hi = hi,
            _ => runs.push((lo, hi)),
        }
    };
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n`.
        let mut d = unsafe {
            let same = _mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i).cast()),
                _mm256_loadu_si256(h_ptr.add(i).cast()),
            );
            (!_mm256_movemask_ps(_mm256_castsi256_ps(same))) as u8
        };
        while d != 0 {
            let first = d.trailing_zeros();
            let count = (d >> first).trailing_ones();
            push_tail(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 8 {
                break;
            }
            d &= u8::MAX << (first + count);
        }
        i += 32;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            push_tail(i, 4);
        }
        i += 4;
    }
}

/// Read-only dword diff appending shadow-relative `(lo, hi)` differing runs
/// into `runs` without writing `held`.
fn find_word_runs_into(title_addr: usize, title: &[u8], held: &[u8], base_off: usize, runs: &mut Vec<(usize, usize)>) {
    #[cfg(target_arch = "x86_64")]
    if title_addr.is_multiple_of(4)
        && title.len().is_multiple_of(4)
        && title.len() == held.len()
        && std::arch::is_x86_feature_detected!("avx2")
    {
        // SAFETY: AVX2 is available and lengths are equal multiples of 4.
        unsafe { find_word_runs_avx2(title, held, base_off, runs) };
        return;
    }
    for (r, m) in dword_runs(title_addr, title, held, 0) {
        let lo = base_off + r;
        let hi = lo + m;
        match runs.last_mut() {
            Some((_, prev_hi)) if *prev_hi == lo => *prev_hi = hi,
            _ => runs.push((lo, hi)),
        }
    }
}

/// Branchless 256-byte AVX2 read-only compare for `VICTORY_SUBMIT_HOTPATH_V2=1`:
/// identical run emission to [`find_word_runs_avx2`], additionally tracking
/// whether any emitted or coalesced run exceeds 256 bytes or is not 4-byte
/// aligned (`any_long`). When `!any_long` and `send::own()` is on, every run
/// goes as scatter pairs and the caller skips the per-run `goes_as_words` scan.
///
/// # Safety
/// AVX2 available, `title.len() == held.len()`, and `title.len().is_multiple_of(4)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_word_runs_avx2_v2(title: &[u8], held: &[u8], base_off: usize, runs: &mut Vec<(usize, usize)>) -> bool {
    use std::arch::x86_64::*;
    let n = title.len();
    let t_ptr = title.as_ptr();
    let h_ptr = held.as_ptr();
    let mut any_long = !base_off.is_multiple_of(4);
    let mut i = 0;
    while i + 256 <= n {
        // SAFETY: `i + 256 <= n == title.len() == held.len()`.
        let mut differ = unsafe {
            let m0 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i).cast()),
                _mm256_loadu_si256(h_ptr.add(i).cast()),
            )))) as u8;
            let m1 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i + 32).cast()),
                _mm256_loadu_si256(h_ptr.add(i + 32).cast()),
            )))) as u8;
            let m2 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i + 64).cast()),
                _mm256_loadu_si256(h_ptr.add(i + 64).cast()),
            )))) as u8;
            let m3 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i + 96).cast()),
                _mm256_loadu_si256(h_ptr.add(i + 96).cast()),
            )))) as u8;
            let m4 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i + 128).cast()),
                _mm256_loadu_si256(h_ptr.add(i + 128).cast()),
            )))) as u8;
            let m5 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i + 160).cast()),
                _mm256_loadu_si256(h_ptr.add(i + 160).cast()),
            )))) as u8;
            let m6 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i + 192).cast()),
                _mm256_loadu_si256(h_ptr.add(i + 192).cast()),
            )))) as u8;
            let m7 = (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i + 224).cast()),
                _mm256_loadu_si256(h_ptr.add(i + 224).cast()),
            )))) as u8;

            u64::from(m0)
                | (u64::from(m1) << 8)
                | (u64::from(m2) << 16)
                | (u64::from(m3) << 24)
                | (u64::from(m4) << 32)
                | (u64::from(m5) << 40)
                | (u64::from(m6) << 48)
                | (u64::from(m7) << 56)
        };
        if differ != 0 {
            if runs.capacity() < runs.len() + 32 {
                runs.reserve(runs.len().max(256).min(512).max(32));
            }
            let chunk_base = base_off + i;
            if differ == u64::MAX {
                match runs.last_mut() {
                    Some((prev_lo, prev_hi)) if *prev_hi == chunk_base => {
                        *prev_hi = chunk_base + 256;
                        if *prev_hi - *prev_lo > 256 {
                            any_long = true;
                        }
                    }
                    _ => runs.push((chunk_base, chunk_base + 256)),
                }
            } else {
                let first = differ.trailing_zeros();
                let count = (differ >> first).trailing_ones();
                let lo = chunk_base + 4 * first as usize;
                let hi = lo + 4 * count as usize;
                if first == 0
                    && let Some((prev_lo, prev_hi)) = runs.last_mut()
                    && *prev_hi == lo
                {
                    *prev_hi = hi;
                    if *prev_hi - *prev_lo > 256 {
                        any_long = true;
                    }
                } else {
                    runs.push((lo, hi));
                }
                if first + count < 64 {
                    differ &= u64::MAX << (first + count);
                    while differ != 0 {
                        let f = differ.trailing_zeros();
                        let c = (differ >> f).trailing_ones();
                        let r_lo = chunk_base + 4 * f as usize;
                        runs.push((r_lo, r_lo + 4 * c as usize));
                        if f + c >= 64 {
                            break;
                        }
                        differ &= u64::MAX << (f + c);
                    }
                }
            }
        }
        i += 256;
    }
    let mut push_tail = |from: usize, len: usize| {
        let lo = base_off + from;
        let hi = lo + len;
        match runs.last_mut() {
            Some((prev_lo, prev_hi)) if *prev_hi == lo => {
                *prev_hi = hi;
                if *prev_hi - *prev_lo > 256 {
                    any_long = true;
                }
            }
            _ => runs.push((lo, hi)),
        }
    };
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n`.
        let mut d = unsafe {
            let same = _mm256_cmpeq_epi32(
                _mm256_loadu_si256(t_ptr.add(i).cast()),
                _mm256_loadu_si256(h_ptr.add(i).cast()),
            );
            (!_mm256_movemask_ps(_mm256_castsi256_ps(same))) as u8
        };
        while d != 0 {
            let first = d.trailing_zeros();
            let count = (d >> first).trailing_ones();
            push_tail(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 8 {
                break;
            }
            d &= u8::MAX << (first + count);
        }
        i += 32;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            push_tail(i, 4);
        }
        i += 4;
    }
    any_long
}

/// [`find_word_runs_into`] returning whether any emitted run may exceed 256
/// bytes or be unaligned (so `goes_as_words` must be checked per run).
pub(crate) fn find_word_runs_into_v2(
    title_addr: usize,
    title: &[u8],
    held: &[u8],
    base_off: usize,
    runs: &mut Vec<(usize, usize)>,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if title_addr.is_multiple_of(4)
        && title.len().is_multiple_of(4)
        && title.len() == held.len()
        && std::arch::is_x86_feature_detected!("avx2")
    {
        // SAFETY: AVX2 is available and lengths are equal multiples of 4.
        return unsafe { find_word_runs_avx2_v2(title, held, base_off, runs) };
    }
    let mut any_long = false;
    for (r, m) in dword_runs(title_addr, title, held, 0) {
        let lo = base_off + r;
        let hi = lo + m;
        let (r_lo, r_hi) = match runs.last_mut() {
            Some((prev_lo, prev_hi)) if *prev_hi == lo => {
                *prev_hi = hi;
                (*prev_lo, *prev_hi)
            }
            _ => {
                runs.push((lo, hi));
                (lo, hi)
            }
        };
        let len = r_hi - r_lo;
        if len > 256 || !r_lo.is_multiple_of(4) || !len.is_multiple_of(4) {
            any_long = true;
        }
    }
    any_long
}

#[cfg(test)]
pub(crate) fn test_dirty_subranges(page: usize, lo: usize, hi: usize, mask: u16) -> ([(usize, usize); 8], usize) {
    dirty_subranges(page, lo, hi, mask)
}

#[cfg(test)]
pub(crate) fn test_apply_runs_exact(title: &[u8], held: &mut [u8], base_off: usize, runs: &[(usize, usize)]) -> u64 {
    apply_runs_exact(title, held, base_off, runs)
}

#[cfg(test)]
pub(crate) fn test_word_runs(title_addr: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    word_runs(title_addr, title, held)
}

#[cfg(test)]
pub(crate) fn test_reserve_long_runs(left: &std::sync::atomic::AtomicI64, copies: i64) -> bool {
    reserve_long_runs(left, copies)
}

/// Copies strictly the differing runs in `runs` (shadow-relative `(lo, hi)`
/// inside `base_off .. base_off + title.len()`) from `title` into `held`.
/// Never writes a single unchanged byte in `held`.
fn apply_runs_exact(title: &[u8], held: &mut [u8], base_off: usize, runs: &[(usize, usize)]) -> u64 {
    let mut bytes = 0u64;
    let t_ptr = title.as_ptr();
    let h_ptr = held.as_mut_ptr();
    for &(r_lo, r_hi) in runs {
        let off = r_lo - base_off;
        let m = r_hi - r_lo;
        // SAFETY: `off + m <= title.len() == held.len()`, disjoint slices.
        unsafe { copy_short_exact(t_ptr.add(off), h_ptr.add(off), m) };
        bytes += m as u64;
    }
    bytes
}

/// What shaders wrote goes into title memory from `at` on: `title` is what
/// was read there, `merged` the same with their bytes put in. Only the
/// dwords that differ are written. The whole stretch from the first changed
/// byte to the last was: between the read and the write the title's own
/// threads, or data streamed in, may have written the bytes between (a heap
/// holds what shaders write beside what the CPU does), and those writes were
/// undone. Beside running title threads (the relay) that is a piece of
/// memory going back in time now and then: runs pool1, blame1 and seriess2
/// ended in the title decoding garbage.
///
/// shortcut: a piece with very many runs has them joined over small gaps,
/// where the old race is left.
fn put_changed(at: usize, title: &[u8], merged: &[u8]) -> usize {
    let put = put_changed_now(at, title, merged);
    // With `VICTORY_ASK_FIRST`: in the journal, after the bytes are in.
    crate::watch::landed_range(at, title.len());
    put
}

/// [`put_changed`] before its note.
fn put_changed_now(at: usize, title: &[u8], merged: &[u8]) -> usize {
    crate::watch::landing(at, title.len());
    if !exact_back() {
        crate::host::write_mapped(at as *mut u8, merged.as_ptr(), merged.len());
        return merged.len();
    }
    if crate::safecopy::on() {
        PUT[0].fetch_add(1, Ordering::Relaxed);
        PUT[2].fetch_add(merged.len() as u64, Ordering::Relaxed);
        let since = crate::watch::changes();
        // SAFETY: title memory; a page of it that is not there fails the
        // put, and the rest is put page by page.
        if unsafe { crate::safecopy::put_changed(at as *mut u8, title, merged) } {
            return merged.len();
        }
        let mut from = 0;
        while from < merged.len() {
            let n = (4096 - (at + from) % 4096).min(merged.len() - from);
            let (was, now) = (&title[from..from + n], &merged[from..from + n]);
            // SAFETY: as above.
            let put = || unsafe { crate::safecopy::put_changed((at + from) as *mut u8, was, now) };
            // A page that is away only while the runtime changes a mapping
            // beside it gets its bytes when that is done.
            if !put() && !crate::watch::again_after_change(since, put) {
                crate::watch::lost("what shaders wrote", at + from, n);
            }
            from += n;
        }
        return merged.len();
    }
    let mut runs = word_runs(at, title, merged);
    if runs.len() > 64 {
        runs = dword_runs(at, title, merged, 32);
        PUT[3].fetch_add(1, Ordering::Relaxed);
    }
    let mut written = 0;
    for &(from, n) in &runs {
        crate::host::write_mapped((at + from) as *mut u8, merged[from..].as_ptr(), n);
        written += n;
    }
    PUT[0].fetch_add(1, Ordering::Relaxed);
    PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
    PUT[2].fetch_add(written as u64, Ordering::Relaxed);
    written
}

/// For `crate::land`'s measurement: a piece as [`Shadow::card_merge_relay`]
/// lands it without `VICTORY_LAND`: `n` bytes at `now`, `held` what the CPU's
/// side held, both the caller's alone.
#[cfg(test)]
pub(crate) fn land_as_before(start: usize, now: usize, held: usize, n: usize, title: &mut Vec<u8>) {
    // SAFETY: the caller's.
    let (gpu, held) = unsafe { (std::slice::from_raw_parts(now as *const u8, n), std::slice::from_raw_parts_mut(held as *mut u8, n)) };
    let Some(first) = first_difference(gpu, held) else {
        return;
    };
    let last = last_difference(gpu, held).unwrap_or(first);
    let n = last + 1 - first;
    title.clear();
    title.resize(n, 0);
    assert!(crate::host::read_into((start + first) as *const u8, title));
    let was = title.clone();
    if merge_piece(&gpu[first..=last], &mut held[first..=last], title) {
        put_changed(start + first, &was, title);
    }
}

#[cfg(test)]
mod merge_tests {
    use super::{CardSpan, PIECE, back_piece, changed_runs, dword_runs, joined, joined_piece_runs, put_changed, word_runs, word_runs_into};

    /// A piece put back takes the GPU's bytes where the copy changed and
    /// the title's everywhere else, reads and writes title memory only from
    /// the first change to the last, and its scratch holds that stretch and
    /// no more: not the 64 KiB per range it once was.
    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }


    /// What shaders wrote reaches a page that is away only while the runtime
    /// changes a mapping; a page that stays away loses it, and nothing else.
    #[test]
    fn a_put_waits_for_a_change_of_mapping() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a reservation of ours, nothing of it committed.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        put_changed(at, &[0; 64], &[3; 64]);
        let (began, wait) = std::sync::mpsc::channel();
        let change = std::thread::spawn(move || {
            let _changing = crate::watch::title_memory_remapping();
            began.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            // SAFETY: the reservation's first page.
            assert!(!unsafe { VirtualAlloc(at as _, 4096, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        });
        wait.recv().unwrap();
        put_changed(at, &[0; 64], &[1; 64]);
        change.join().unwrap();
        // SAFETY: committed by now.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, 64) }, [1; 64]);
        // SAFETY: our reservation.
        unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
    }

    /// Whole dwords around every changed byte and no other, whatever the
    /// alignment; small gaps joined only when asked.
    #[test]
    fn dword_runs_hold_the_dwords_that_changed() {
        let title: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        for at in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            for changes in [vec![0], vec![199], vec![5, 6], vec![8, 12, 40, 41, 43, 120]] {
                let mut merged = title.clone();
                for &c in &changes {
                    merged[c] ^= 0x55;
                }
                let runs = dword_runs(at, &title, &merged, 0);
                let held: Vec<usize> = runs.iter().flat_map(|&(a, n)| a..a + n).collect();
                let mut expect: Vec<usize> = (0..200).filter(|i| changes.iter().any(|c| (at + c) / 4 == (at + i) / 4)).collect();
                expect.dedup();
                assert_eq!(held, expect, "{at:#x} {changes:?}");
                let joined = dword_runs(at, &title, &merged, 32);
                assert!(joined.len() <= runs.len());
                assert!(runs.iter().all(|r| joined.iter().any(|j| j.0 <= r.0 && r.0 + r.1 <= j.0 + j.1)));
            }
        }
        assert!(dword_runs(0, &title, &title, 0).is_empty());
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    /// What looking at a page that did not change costs, against the look
    /// eight bytes at a time that it was (a frame has some 250 of them, on
    /// the submitting thread). Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn runs_of_equal_pages() {
        let (a, b) = (vec![7u8; 64 << 10], vec![7u8; 64 << 10]);
        let eights = || {
            let (now, was) = (std::hint::black_box(&a), std::hint::black_box(&b));
            let mut i = 0;
            while i + 8 <= now.len() && now[i..i + 8] == was[i..i + 8] {
                i += 8;
            }
            std::hint::black_box(i);
        };
        let best = |f: &dyn Fn()| {
            (0..500)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e6
                })
                .fold(f64::MAX, f64::min)
        };
        let runs = || drop(std::hint::black_box(changed_runs(std::hint::black_box(&a), std::hint::black_box(&b))));
        println!("64 KiB that are the same: {:.1} us by eights, {:.1} us now", best(&eights), best(&runs));
    }

    #[test]
    fn word_runs_are_the_dword_runs() {
        let mut seed = 7u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..200 {
            let n = 4 * (random() as usize % 400);
            let was: Vec<u8> = (0..n).map(|_| random() as u8).collect();
            let mut now = was.clone();
            for _ in 0..random() % 200 {
                if n == 0 {
                    break;
                }
                let at = random() as usize % n;
                let len = (random() as usize % 24).min(n - at);
                for b in &mut now[at..at + len] {
                    *b = random() as u8;
                }
            }
            assert_eq!(word_runs(0x1000, &now, &was), dword_runs(0x1000, &now, &was, 0), "round {round}");
        }
    }

    #[test]
    fn word_runs_into_matches_word_runs_and_reuses_buffer() {
        let mut seed = 19u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        let mut buf: Vec<(usize, usize)> = Vec::new();
        let mut cap_after_warm = 0usize;
        for round in 0..200 {
            let n = 4 * (1 + random() as usize % 256);
            let was: Vec<u8> = (0..n).map(|_| random() as u8).collect();
            let mut now = was.clone();
            for _ in 0..1 + random() % 64 {
                let at = random() as usize % n;
                now[at] ^= 0x55;
            }
            let expected = word_runs(0x1000, &now, &was);
            word_runs_into(0x1000, &now, &was, &mut buf);
            assert_eq!(buf, expected, "round {round}");
            if round == 20 {
                cap_after_warm = buf.capacity();
            } else if round > 20 {
                assert!(buf.capacity() >= cap_after_warm);
            }
        }
        assert!(cap_after_warm >= 128);
    }

    #[test]
    fn joined_and_joined_piece_runs_inplace_exact() {
        assert!(joined(Vec::new()).is_empty());
        assert_eq!(joined(vec![(4, 8)]), vec![(4, 8)]);
        assert_eq!(joined(vec![(10, 20), (0, 5), (5, 12), (25, 30), (26, 28)]), vec![(0, 20), (25, 30)]);

        let span = |first, pieces, to| CardSpan { from: 0, to, first, pieces, skew: 0 };
        assert!(joined_piece_runs(Vec::new()).is_empty());
        let got = joined_piece_runs(vec![span(5, 2, 100), span(0, 3, 50), span(3, 2, 80), span(10, 1, 200)]);
        assert_eq!(got.len(), 2);
        assert_eq!((got[0].first, got[0].pieces, got[0].to), (0, 7, 100));
        assert_eq!((got[1].first, got[1].pieces, got[1].to), (10, 1, 200));
    }

    /// Timing test for per-page `word_runs_into` (6,375 x 4 KiB pages = 24.9 MB/frame)
    /// and in-place `joined` (108,475 ranges/frame). Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn word_runs_and_joined_timing() {
        use std::time::Instant;
        let pages = 6375usize;
        let was = vec![0x3Au8; 4096];
        let mut now = was.clone();
        // ~17 dirty dword runs per page (108,475 / 6,375 ~= 17).
        for k in 0..17 {
            now[k * 200] ^= 0xFF;
            now[k * 200 + 4] ^= 0xFF;
        }
        fn median_us(mut f: impl FnMut()) -> f64 {
            f();
            let mut v = Vec::with_capacity(9);
            for _ in 0..9 {
                let t = Instant::now();
                f();
                v.push(t.elapsed().as_secs_f64() * 1e6);
            }
            v.sort_by(f64::total_cmp);
            v[4]
        }
        let old_wr = median_us(|| {
            let mut total = 0usize;
            for _ in 0..pages {
                total += word_runs(0x1000, &now, &was).len();
            }
            std::hint::black_box(total);
        });
        let mut buf = Vec::new();
        let new_wr = median_us(|| {
            let mut total = 0usize;
            for _ in 0..pages {
                word_runs_into(0x1000, &now, &was, &mut buf);
                total += buf.len();
            }
            std::hint::black_box(total);
        });

        let template: Vec<(usize, usize)> = (0..108_475usize).map(|i| (i * 16, i * 16 + 8)).collect();
        let old_joined = median_us(|| {
            let mut r = template.clone();
            r.sort();
            let mut out: Vec<(usize, usize)> = Vec::with_capacity(r.len());
            for (from, to) in r {
                match out.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => out.push((from, to)),
                }
            }
            std::hint::black_box(out.len());
        });
        let new_joined = median_us(|| {
            let out = joined(template.clone());
            std::hint::black_box(out.len());
        });
        println!("word_runs (6375 x 4 KiB): old={old_wr:.1} us | new={new_wr:.1} us | save={:.1} us ({:.2}x)", old_wr - new_wr, old_wr / new_wr.max(0.1));
        println!("joined (108475 ranges):   old={old_joined:.1} us | new={new_joined:.1} us | save={:.1} us ({:.2}x)", old_joined - new_joined, old_joined / new_joined.max(0.1));
    }

    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Shadow {
    fn drop(&mut self) {
        // Its marks, once what runs now has run (a shader may still mark).
        if let Some(first) = self.mark_base() {
            let (start, len) = self.span();
            crate::host::retire(crate::write_marks::MarkRun { first, n: crate::write_marks::run_dwords(start, len) });
        }
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let window = self.window;
        if self.mapped && window {
            WINDOW_MAPPED_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        } else if self.mapped {
            // A write-combined buffer's (`wc_bar`), counted with card sides.
            CARD_BYTES[0].fetch_sub(self.width(), Ordering::Relaxed);
        }
        if let Some(card) = &mut self.card {
            if window {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            } else {
                CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            }
            if card.before.get_mut().is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
            if *card.nomirror.off.get_mut() {
                NO_MIRROR_NOW.fetch_sub(card.size, Ordering::Relaxed);
            }
        }
        self.owner.on_drop();
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// `VICTORY_SHADOW_HOT=1`, off by default: a refresh of a copy takes fewer
/// locks and touches fewer shared counters for the same bytes copied and the
/// same ranges noted (port of upstream `f37bf099`, which has no switch and
/// quotes no measurement). On: [`Shadow::update`] looks at `has_pending`
/// before it locks `pending`; [`Shadow::update_free`] stores `watched` only
/// when it changes; [`Shadow::copy_stale`] does not read the journal's lock
/// (`parts_written`) for no pages, nor take an empty list of runs;
/// [`Shadow::take`] and [`Shadow::take_landed`] mark what changed once a
/// call (one `kept` and one `dirty` lock) and add to `SEND`/`ECHO` once a
/// call, not once a page. Off: as before. Safe to flip while the title runs
/// (`VICTORY_AB`): it is read once a call, and both ways leave the same state.
fn shadow_hot() -> bool {
    crate::asked_for!("VICTORY_SHADOW_HOT")
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

/// `runs` (from, to, whether the copy held it before), cut in those of pages
/// held before (`pages`: page number and asking, in order) to the parts of
/// each page that were written since (`parts`: a bit for each 4 KiB).
fn by_parts(runs: Vec<(usize, usize, bool)>, pages: &[(usize, u64)], parts: &[u16]) -> Vec<(usize, usize, bool)> {
    const PART: usize = PAGE / 16;
    if parts.iter().all(|&p| p == u16::MAX) {
        return runs;
    }
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len() + pages.len());
    let mut pages = pages.iter().zip(parts).peekable();
    for (from, to, known) in runs {
        if !known {
            out.push((from, to, known));
            continue;
        }
        while let Some((&(page, _), &parts)) = pages.next_if(|((page, _), _)| page * PAGE < to) {
            for k in (0..16).filter(|k| parts >> k & 1 != 0) {
                let (a, b) = ((page * PAGE + k * PART).max(from), (page * PAGE + (k + 1) * PART).min(to));
                if a >= b {
                    continue;
                }
                match out.last_mut() {
                    Some((_, end, true)) if *end == a => *end = b,
                    _ => out.push((a, b, true)),
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod landing_tests {
    use super::{KERNEL_PAGE, Shadow};

    /// A page that only a landing wrote is not sent up again; one the title
    /// wrote too is, and so is every page no landing was noted in.
    #[test]
    fn what_a_landing_wrote_is_not_sent_up_again() {
        // Both ways of noting it (`VICTORY_SHADOW_HOT`).
        landing_not_sent_up_again(false);
        landing_not_sent_up_again(true);
    }

    fn landing_not_sent_up_again(hot: bool) {
        const PAGES: usize = 6;
        let room = vec![7u8; (PAGES + 1) * KERNEL_PAGE];
        let title = room.as_ptr() as usize;
        let title = title.next_multiple_of(KERNEL_PAGE);
        let mut side = vec![7u8; PAGES * KERNEL_PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        let write = |page: usize| {
            // SAFETY: in `room`.
            unsafe { ((title + page * KERNEL_PAGE + 9) as *mut u8).write_volatile(8) }
        };
        let page = |from: usize, to: usize| (title + from * KERNEL_PAGE, title + to * KERNEL_PAGE);
        copy.note_landing(KERNEL_PAGE, 4 * KERNEL_PAGE);
        // Page 2: the title's too.
        write(2);
        let (from, to) = page(0, 6);
        copy.take_landed(from, to, hot);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        let part = |a: usize, b: usize| (a * KERNEL_PAGE, b * KERNEL_PAGE);
        assert_eq!(super::joined(dirty), [part(0, 1), part(2, 3), part(4, 6)]);
        assert_eq!(side[2 * KERNEL_PAGE + 9], 8);
        // Looked at: from here on as any other.
        let (from, to) = page(1, 2);
        copy.take_landed(from, to, hot);
        assert_eq!(copy.take_dirty(), [part(1, 2)]);
        // In part: looked at again when the rest is.
        copy.note_landing(3 * KERNEL_PAGE, 3 * KERNEL_PAGE + 1);
        let (from, to) = page(3, 4);
        copy.take_landed(from, from + 100, hot);
        copy.take_landed(from, to, hot);
        assert_eq!(copy.take_dirty(), []);
        drop(room);
    }

    #[test]
    fn skin_order_take_landed_sends_only_differing_subpage_word_runs() {
        const PAGES: usize = 3;
        let room = vec![7u8; (PAGES + 1) * KERNEL_PAGE];
        let title = (room.as_ptr() as usize).next_multiple_of(KERNEL_PAGE);
        let mut side = vec![7u8; PAGES * KERNEL_PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        copy.note_landing(0, 3 * KERNEL_PAGE);
        // Title modifies only 1 byte at offset +9 in page 1 (inside dword 8..12)
        // and 1 byte at offset +3001 in page 1 (inside dword 3000..3004).
        // SAFETY: inside `room`.
        unsafe {
            ((title + KERNEL_PAGE + 9) as *mut u8).write_volatile(0x42);
            ((title + KERNEL_PAGE + 3001) as *mut u8).write_volatile(0x99);
        }
        super::with_skin_order_for_test(true, || {
            copy.take_landed(title, title + 3 * KERNEL_PAGE, true);
        });
        let dirty = super::joined(copy.take_dirty());
        assert_eq!(
            dirty,
            vec![(KERNEL_PAGE + 8, KERNEL_PAGE + 12), (KERNEL_PAGE + 3000, KERNEL_PAGE + 3004)],
            "VICTORY_SKIN_ORDER=1 must upload only exact differing word runs, never whole 4 KiB pages"
        );
        assert_eq!(side[KERNEL_PAGE + 9], 0x42);
        assert_eq!(side[KERNEL_PAGE + 3001], 0x99);
        assert_eq!(side[KERNEL_PAGE + 12], 7);
        drop(room);
    }

    #[test]
    fn skin_order_written_card_partial_refresh_preserves_gpu_bytes() {
        const PAGES: usize = 3;
        let room = vec![0u8; (PAGES + 1) * KERNEL_PAGE];
        let title = (room.as_ptr() as usize).next_multiple_of(KERNEL_PAGE);
        let mut side = vec![0u8; PAGES * KERNEL_PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        // Simulate a `wc_no_back` or GPU-written skinning buffer (`written = true`,
        // `before = None`, `known = false` on a partial 64 KiB block refresh).
        copy.written.store(true, std::sync::atomic::Ordering::Release);
        super::with_skin_order_for_test(true, || {
            copy.take(title, title + 2 * KERNEL_PAGE, false, true);
        });
        assert!(
            copy.take_dirty().is_empty(),
            "VICTORY_SKIN_ORDER=1 must not upload unchanged zeros over GPU-written skinning VRAM"
        );
        // Now CPU writes a 4-byte bone/header value inside the same range.
        // SAFETY: inside `room`.
        unsafe {
            ((title + 16) as *mut u32).write_volatile(0x1234_5678);
        }
        super::with_skin_order_for_test(true, || {
            copy.take(title, title + 2 * KERNEL_PAGE, false, true);
        });
        assert_eq!(
            super::joined(copy.take_dirty()),
            vec![(16, 20)],
            "only the changed CPU dword uploads; neighbouring GPU-written skinning bytes stay untouched"
        );
        drop(room);
    }

    /// Upstream `f37bf099`'s test, both ways (`VICTORY_SHADOW_HOT`): a take
    /// whole notes all of it in one run, a take of what the copy held notes
    /// the words that differ, and one of nothing new notes nothing.
    #[test]
    fn take_batches_dirty_runs_for_whole_and_diff_paths() {
        use super::PAGE;
        const PAGES: usize = 3;
        let mut seen = Vec::new();
        for hot in [false, true] {
            let mut room = vec![0x11u8; (PAGES + 1) * PAGE];
            let title = (room.as_ptr() as usize).next_multiple_of(PAGE);
            let title_off = title - room.as_ptr() as usize;
            let mut side = vec![0u8; PAGES * PAGE];
            let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
            copy.changes_only.store(true, std::sync::atomic::Ordering::Relaxed);

            // Whole (`known` false, `before` unset): all of it, one run.
            copy.take(title, title + PAGES * PAGE, false, hot);
            let whole = copy.take_dirty();
            assert_eq!(whole, [(0, PAGES * PAGE)]);
            assert!(side.iter().all(|&b| b == 0x11));

            // Held before (`known`): two words on pages apart.
            room[title_off + 64..title_off + 68].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
            room[title_off + 2 * PAGE + 128..title_off + 2 * PAGE + 132].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
            copy.take(title, title + PAGES * PAGE, true, hot);
            let mut words = copy.take_dirty();
            words.sort_unstable();
            assert_eq!(words, [(64, 68), (2 * PAGE + 128, 2 * PAGE + 132)]);
            assert_eq!(&side[64..68], &0xDEAD_BEEFu32.to_le_bytes());
            assert_eq!(&side[2 * PAGE + 128..2 * PAGE + 132], &0xCAFE_BABEu32.to_le_bytes());

            // Nothing new: nothing noted.
            copy.take(title, title + PAGES * PAGE, true, hot);
            assert_eq!(copy.take_dirty(), []);
            seen.push((whole, words, side.clone()));
            drop(room);
        }
        assert_eq!(seen[0], seen[1]);
    }
}

#[cfg(test)]
mod parts_tests {
    use super::{PAGE, by_parts};

    #[test]
    fn runs_are_cut_to_the_parts_written() {
        const P: usize = PAGE / 16;
        let at = |page: usize, part: usize| page * PAGE + part * P;
        // Pages 10 and 11 again (from the middle of 10's part 1 on), 12
        // never taken, 14 again.
        let runs = vec![
            (at(10, 1) + 100, at(12, 0), true),
            (at(12, 0), at(13, 0), false),
            (at(14, 0), at(14, 9) + 7, true),
        ];
        let pages = [(10, 5), (11, 5), (14, 6)];
        assert_eq!(by_parts(runs.clone(), &pages, &[u16::MAX; 3]), runs);
        assert_eq!(
            by_parts(runs, &pages, &[0b1000_0000_0000_0011, 0b11, 0b10_0000_0000]),
            [
                (at(10, 1) + 100, at(10, 2), true),
                (at(10, 15), at(11, 2), true),
                (at(12, 0), at(13, 0), false),
                (at(14, 9), at(14, 9) + 7, true),
            ]
        );
    }
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Asks of draws on the 4 MiB grid that took a longer window of their cell
/// there was already instead of making the cell's own, since the start, and
/// the bytes of the windows not made ([`find_any`], `VICTORY_WINDOW_TAKE=1`;
/// upstream b520c0f4). Each would have been more of the PC's memory shared
/// with the card while both lived, and the same memory copied twice.
/// Counted on every such ask, under the read lock or the writer lock.
static TAKEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: [`TAKEN`], then what windows cut nearer to what is
/// asked for would not hold of the windows alive ([`trim`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_trim() -> [u64; 5] {
    let cut = with_loose_read(|loose| {
        trim(loose.iter().map(|(&(start, bytes), s)| {
            let asked = [s.asked[0].load(Ordering::Relaxed), s.asked[1].load(Ordering::Relaxed)];
            (start, bytes, asked, s.unsized_asks.load(Ordering::Relaxed) > 0)
        }))
    });
    [TAKEN[0].load(Ordering::Relaxed), TAKEN[1].load(Ordering::Relaxed), cut[0], cut[1], cut[2]]
}

/// Of `windows` (start, bytes, the lowest and highest address asked for,
/// whether an ask gave no length): the bytes below the tail step of the
/// lowest ask ([`TAIL_STEP`]), memory nothing ever asked for; of them, those
/// in windows asked for without a length, which `VICTORY_WINDOW_TAILS=1`
/// would not make; and the bytes past the 1 MiB line above the highest ask
/// in windows only asked for with a length, which `VICTORY_WINDOW_KB=1024`
/// would not make. Root views read to their cell's end, so nothing is cut
/// above theirs.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn trim(windows: impl Iterator<Item = (u64, u64, [u64; 2], bool)>) -> [u64; 3] {
    let mut out = [0u64; 3];
    for (start, bytes, [low, high], unsized_ask) in windows {
        if low >= high {
            continue;
        }
        let below = (low & !(TAIL_STEP - 1)).saturating_sub(start).min(bytes);
        out[0] += below;
        if unsized_ask {
            out[1] += below;
        } else {
            out[2] += (start + bytes).saturating_sub(high.next_multiple_of(1 << 20).max(start + below));
        }
    }
    out
}

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = with_loose_read(|loose| {
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    });
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    with_loose_read(|loose| {
        for s in loose.values() {
            let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
            let pages = copied.iter().filter(|&&at| at != 0).count() as u64;
            out[0] += (pages * PAGE as u64).min(s.len);
            if crate::host::references(&s.buffer) > 1 {
                out[1] += 1;
                out[2] += s.len;
            }
            if Arc::strong_count(s) > 1 {
                out[3] += 1;
                out[4] += s.len;
            }
            if s.unsized_asks.load(Ordering::Relaxed) > 0 {
                out[5] += 1;
                out[6] += s.len;
            }
        }
    });
    out[7] = window();
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    let pressured = crate::residency::pressured();
    trim_exact_pool(pressured);
    release_idle_mirrors();
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        let held = std::time::Instant::now();
        let avail = crate::host::available_physical_ram();
        let base_idle_ms = crate::host::ram_idle_ms(avail);
        let idle_ms = window_idle_ms_for(
            base_idle_ms,
            window_idle_pace(),
            avail,
            LOOSE_BYTES.load(Ordering::Relaxed),
        );
        let idle: Vec<(u64, u64)> = map
            .iter()
            .filter(|(_, s)| {
                Arc::strong_count(s) == 1
                    && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                    && crate::host::references(&s.buffer) == 1
            })
            .map(|(key, _)| *key)
            .collect();
        let gone = idle.into_iter().filter_map(|key| loose_remove(&mut map, &key)).collect();
        drop(map);
        crate::host::sweeper::held(crate::host::sweeper::Held::Windows, held);
        gone
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire(shadow);
    }
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = with_loose_read(|loose| {
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    });
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// Cached GPU virtual address of `self.buffer`.
    #[inline]
    pub(crate) fn buffer_gpu(&self) -> u64 {
        self.gpu
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Whether a submission asks the kernel about the copy's ranges ahead:
    /// not of memory that is not watched, nor of view memory, which the
    /// kernel would refuse (and with it the ranges asked about together).
    pub(crate) fn asked_ahead(&self) -> bool {
        let watched = self.watched.load(Ordering::Relaxed);
        watched != NOT_WATCHED && (watched != GUARDED || !crate::watch::light())
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Whether it is no copy but title memory in place (`crate::inplace`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.copied_fast = None;
        shadow.window = window;
        shadow.place = Some((placed.heap, placed.bias));
        shadow
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        if crate::card_owner::on() && self.card.is_some() && self.owner.is_gpu_only() {
            // Card-owned (`GpuOnly`): keep the copy alive until list reset
            // without queueing `Step::Refresh` (skips `watch::ask_once`,
            // `Batch::refresh_front`, and `Shadow::update` completely).
            list.hold_shadow(self);
            crate::card_owner::note_skip_refresh(len);
            return;
        }
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// The bytes of the host buffer.
    pub(crate) fn width(&self) -> u64 {
        // SAFETY: a live buffer.
        *self.width.get_or_init(|| unsafe { self.buffer.GetDesc() }.Width)
    }

    /// Whether the host buffer supports unordered-access views
    /// (`D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`), cached once.
    pub(crate) fn allows_uav(&self) -> bool {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        // SAFETY: a live buffer.
        *self.uav_ok.get_or_init(|| {
            (unsafe { self.buffer.GetDesc() }.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) != 0
        })
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            landings: Mutex::default(),
            landing: Default::default(),
            width: Default::default(),
            uav_ok: Default::default(),
            buffer,
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(vec![0; pages as usize]),
            copied_fast: crate::watch::refresh_fast()
                .then(|| (0..pages as usize).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice()),
            stamps: std::sync::OnceLock::new(),
            ranged: Mutex::default(),
            ranged_seq: AtomicU64::new(0),
            ranged_snap: [const { AtomicU64::new(0) }; 6],
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            has_pending: std::sync::atomic::AtomicBool::new(false),
            flights: Mutex::default(),
            before: Mutex::default(),
            merging: RwLock::default(),
            mirror_lock: RwLock::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            written: Default::default(),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            changes_only: Default::default(),
            wc: AtomicU8::new(0),
            mapped: false,
            place: None,
            marks: Default::default(),
            unsure: Mutex::default(),
            owner: crate::card_owner::OwnerState::new(),
        }
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    ///
    /// No write mark covers the range ([`Shadow::gpu_writes_marked`]).
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        self.gpu_writes_marked(list, address, len, false);
    }

    /// Whether `VICTORY_LAND_TITLE_WINS=1` should let title bytes win over GPU
    /// writes on `[title_addr, title_addr + len)`. Under `VICTORY_CARD_OWNER=1`,
    /// standalone GPU-written buffers with no observed post-GPU CPU writes always
    /// let the card win (`mode = 0`, preventing stale title bytes from overwriting
    /// GPU skinning/vertex output).
    pub(crate) fn title_wins_at(&self, title_addr: usize, len: usize) -> bool {
        if !crate::land_clash::title_wins() {
            return false;
        }
        if !crate::card_owner::on() || self.card.is_none() {
            return true;
        }
        let in_ro = crate::gpu_ro::overlaps_fast(title_addr as u64, len as u64);
        self.owner.title_wins_for_shared(self.window, self.len, in_ro)
    }

    /// [`Shadow::gpu_writes`], and whether write marks cover every store of
    /// the list's shaders into the range (`crate::host::DeclRange::marked`).
    pub(crate) fn gpu_writes_marked(self: &Arc<Self>, list: &HostList, address: u64, len: u64, marked: bool) {
        self.gpu_writes_inner(list, address, len, marked, false);
    }

    fn gpu_writes_inner(
        self: &Arc<Self>,
        list: &HostList,
        address: u64,
        len: u64,
        marked: bool,
        owner_checked: bool,
    ) {
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.place.is_some() {
            list.note_batch_write(address, len.min(self.left(address)));
            return;
        }
        if !owner_checked && crate::card_owner::on() && self.card.is_some() && !self.mapped {
            let clamped = len.min(self.left(address));
            if self.window {
                crate::card_owner::note_gpu_write(crate::card_owner::BUCKET_SHARED, clamped);
            } else {
                let is_wc = self.write_combined();
                let action = self.owner.on_gpu_write(false, clamped, self.len, is_wc, false, crate::frame::current());
                if action == crate::card_owner::GpuWriteAction::SkipWriteBackCardOnly {
                    list.note_batch_write(address, clamped);
                    self.written.store(true, Ordering::Relaxed);
                    WC_LEFT.fetch_add(clamped, Ordering::Relaxed);
                    return;
                }
            }
        }
        // Write-combined title memory, which the title's CPU does not read
        // (`VICTORY_WC_NO_BACK`, and always for `VICTORY_WC_BAR`'s copies,
        // which the CPU would read through the bus): what shaders write stays
        // on the card.
        if (self.card.is_some() && wc_no_back() && self.len >= wc_no_back_min() || self.mapped && !self.window)
            && self.write_combined()
        {
            let clamped = len.min(self.left(address));
            list.note_batch_write(address, clamped);
            self.written.store(true, Ordering::Relaxed);
            WC_LEFT.fetch_add(clamped, Ordering::Relaxed);
            return;
        }
        self.written.store(true, Ordering::Relaxed);
        self.note_shader_write();
        let len = len.min(self.left(address));
        list.defer_gpu_write(self, address as usize, len as usize, marked);
    }

    /// Shaders of `list` may write `[address, address + len)` through a view
    /// for unordered access: [`Shadow::gpu_writes`], unchanged. With
    /// `VICTORY_RO_COUNT=1` the bytes that call declared written are counted
    /// against title memory read-only for the card (`crate::gpu_ro`); the
    /// checks below only read what `gpu_writes` already decided.
    ///
    /// With `VICTORY_GPU_RO_SKIP=1` (off by default) the parts of the range
    /// in such memory are left out of the declaration (`crate::gpu_ro::skip_on`;
    /// upstream `Shadow::shader_writes`). Where `gpu_writes` would declare
    /// nothing (in place, write-combined left on the card) it still decides.
    pub(crate) fn shader_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        self.shader_writes_marked(list, address, len, false);
    }

    /// [`Shadow::shader_writes`], and whether write marks cover every store
    /// of the list's shaders into the range (as [`Shadow::gpu_writes_marked`]).
    pub(crate) fn shader_writes_marked(self: &Arc<Self>, list: &HostList, address: u64, len: u64, marked: bool) {
        let mut owner_checked = false;
        if crate::card_owner::on() && self.card.is_some() && self.place.is_none() && !self.mapped {
            owner_checked = true;
            let clamped = len.min(self.left(address));
            if self.window {
                crate::card_owner::note_gpu_write(crate::card_owner::BUCKET_SHARED, clamped);
            } else {
                let is_wc = self.write_combined();
                let wholly_ro = !self.owner.ro_failed()
                    && crate::gpu_ro::owner_ro_intact()
                    && crate::gpu_ro::readonly_bytes(self.start, self.len) == self.len;
                match self
                    .owner
                    .on_gpu_write(true, clamped, self.len, is_wc, wholly_ro, crate::frame::current())
                {
                    crate::card_owner::GpuWriteAction::SkipWriteBackCardOnly => {
                        list.note_batch_write(address, clamped);
                        self.written.store(true, Ordering::Relaxed);
                        WC_LEFT.fetch_add(clamped, Ordering::Relaxed);
                        return;
                    }
                    crate::card_owner::GpuWriteAction::SkipWriteBackVerifiedRo => {
                        return;
                    }
                    crate::card_owner::GpuWriteAction::DeclareShared => {}
                }
            }
        }
        if crate::gpu_ro::skip_on()
            && self.place.is_none()
            && !((self.card.is_some() && wc_no_back() && self.len >= wc_no_back_min() || self.mapped && !self.window)
                && self.write_combined())
        {
            let n = len.min(self.left(address));
            if let Some(kept) = crate::gpu_ro::writable_subranges(address, n) {
                if crate::gpu_ro::count_on() {
                    crate::gpu_ro::count_declared(address, n);
                }
                crate::gpu_ro::clipped(address, n, &kept);
                // (Wholly read-only: nothing declared, as upstream.)
                if !kept.is_empty() {
                    self.written.store(true, Ordering::Relaxed);
                    self.note_shader_write();
                    for (a, b) in kept {
                        list.defer_gpu_write(self, a as usize, (b - a) as usize, marked);
                    }
                }
                return;
            }
        }
        self.gpu_writes_inner(list, address, len, marked, owner_checked);
        if !crate::gpu_ro::count_on() || self.place.is_some() {
            return;
        }
        // (`gpu_writes` found `write_combined` whenever the first half
        // holds: its answer is in `wc` by now, 2 for yes.)
        if (self.card.is_some() && wc_no_back() && self.len >= wc_no_back_min() || self.mapped && !self.window)
            && self.wc.load(Ordering::Relaxed) == 2
        {
            return;
        }
        crate::gpu_ro::count_declared(address, len.min(self.left(address)));
    }

    /// Whether all of the copy's title memory was asked for write-combined
    /// ([`title_memory_write_combined`]); found once.
    fn write_combined(&self) -> bool {
        // 0 unknown, 1 no, 2 yes.
        match self.wc.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                let wc = is_write_combined(self.start, self.len);
                self.wc.store(if wc { 2 } else { 1 }, Ordering::Relaxed);
                if wc {
                    tracing::info!(
                        start = format_args!("{:#x}", self.start),
                        len = format_args!("{:#x}", self.len),
                        "write-combined title memory: what shaders write in its copy is not copied back (VICTORY_WC_NO_BACK)"
                    );
                }
                wc
            }
        }
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.place.is_some() {
            return;
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            self.has_pending.store(true, Ordering::Release);
            drop(pending);
            self.note_shader_write();
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = vec![self.inside(address, len)];
        for &(a, e) in pending.iter() {
            let (a, e) = self.inside(a, e - a);
            let mut rest = Vec::with_capacity(parts.len() + 1);
            for (from, to) in parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            parts = rest;
        }
        pending.push(range);
        self.has_pending.store(true, Ordering::Release);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.data.add(lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.data as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(self.data.add(from), snapshot.as_mut_ptr().add(from), to - from);
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// `VICTORY_GPU_RO_CHECK=1`, or `VICTORY_GPU_RO_PLAN=1` while active: what
    /// shaders wrote was merged into title memory at `[title_at, title_at +
    /// len)` by `path`: looked at against title memory read-only for the card
    /// (`crate::gpu_ro::check`). Nothing when off.
    fn check_gpu_ro_merge(&self, title_at: usize, len: usize, path: &'static str) {
        if crate::gpu_ro::watching() && len != 0 {
            crate::gpu_ro::check(title_at as u64, len as u64, path, (self.start, self.len), self.card.is_some());
        }
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        if self.place.is_some() {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::remap_wait::read_title((start + at + first) as *const u8, title);
                let Some((first, n)) = back_piece(host, old, &mut title, &mut mask, &mut runs, read) else {
                    continue;
                };
                // Title memory as read, beside it with the card's bytes put
                // in: only the dwords that differ are written.
                let was: Vec<u8> = title.iter().zip(&mask).map(|(now, changed)| now ^ changed).collect();
                if !runs.is_empty() {
                    let put = put_changed(start + at + first, &was[..n], &title[..n]);
                    if put > 0 {
                        self.check_gpu_ro_merge(start + at + first, n, "copy_back");
                    }
                    written += put;
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        // (With VICTORY_REMAP_WAIT_TOUCHING=1, read again once a change of
        // mapping beside it is done: `remap_wait::read_title`.)
        if !crate::host::remap_wait::read_title((start + at) as *const u8, title) {
            return 0;
        }
        let was = title.clone();
        crate::land_clash::look(crate::land_clash::Path::RelayMerge, start + at, now, held, title, (self.start, self.len));
        if !merge_piece(now, held, title) {
            return 0;
        }
        let put = put_changed(start + at, &was, title);
        if put > 0 {
            self.check_gpu_ro_merge(start + at, n, "relay_merge");
        }
        put
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.data as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if host != &before[at - from..at - from + n] {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            scan_boundary(start, from, at)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| free.binary_search(r).is_err());
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        self.has_pending.store(!pending.is_empty(), Ordering::Release);
        if crate::card_owner::on() && self.card.is_some() && self.owner.is_ro_probe() {
            let still_ro = crate::gpu_ro::readonly_bytes(self.start, self.len) == self.len;
            self.owner.note_ro_clean_compare(still_ro);
        }
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = probe::measure(Phase::KeptLock, 0, || self.kept.lock()).unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }

    /// Whether one of those submissions may be writing in title memory
    /// `[from, to)`.
    pub(crate) fn writes_pending_in(&self, from: usize, to: usize) -> bool {
        self.has_pending.load(Ordering::Acquire)
            && self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().any(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => !stale_pages_in(base, &copied, a, e, &written).is_empty(),
            None => true,
        })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        if crate::host::submit_v2_under() {
            return self.merge_under_writes_v2(address, len, runs_left);
        }
        if crate::watch::watch_fast() {
            return self.merge_under_writes_fast(address, len, runs_left);
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            note_stale(0);
            return true;
        }
        // The declared ranges overlap (views of the title's whole heap from
        // dozens of offsets): as one range each page is asked about and
        // compared once. Every byte of it is in a declared range, and of a
        // copy in the PC's memory in the snapshot.
        let busy = if crate::watch::light() { joined(busy) } else { busy };
        let base = start / PAGE;
        for (a, e) in busy {
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, written)) = crate::watch::writes(a, e, true) else {
                note_stale(1);
                return true;
            };
            let stale: Vec<usize> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                stale_pages_in(base, &copied, a, e, &written)
            };
            if stale.is_empty() {
                continue;
            }
            // The lock of the copy's reference (the snapshot, or the
            // CPU's side of a copy in the card's memory), from before
            // title memory is read until the title's bytes are in: with
            // the copy-back on its own thread ([`relay`]) that thread
            // puts what the card wrote into title memory and into the
            // reference under the same lock, and a page read before
            // such a merge and compared after it would take the card's
            // bytes for the title's.
            let _mirror = self.mirror_read_guard();
            let merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
            let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let held = if self.card.is_some() {
                if self.mirrorless() { 0 } else { self.data as usize }
            } else {
                before.as_mut().map_or(0, |snapshot| snapshot.as_mut_ptr() as usize)
            };
            if held == 0 {
                note_stale(3);
                return true;
            }
            // A page's part in the range, compared and put in: the runs it
            // changed; unread if the page is not there (left as it is, and
            // looked at again next time), or over if it had too many.
            enum PageMerge {
                Unread,
                Over,
                Merged(Vec<(usize, usize)>, u64),
            }
            struct UnderSlots(Vec<std::cell::UnsafeCell<PageMerge>>);
            // SAFETY: each worker writes exclusively to its own index `i`.
            unsafe impl Sync for UnderSlots {}
            impl UnderSlots {
                unsafe fn write(&self, index: usize, value: PageMerge) {
                    // SAFETY: caller guarantees exclusive access to `index`.
                    unsafe { *self.0[index].get() = value };
                }
            }
            let left = std::sync::atomic::AtomicI64::new(*runs_left as i64);
            let over = std::sync::atomic::AtomicBool::new(false);
            let done = UnderSlots((0..stale.len()).map(|_| std::cell::UnsafeCell::new(PageMerge::Unread)).collect());
            let page_of = |i: usize| -> (usize, usize) { ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e)) };
            let one = |i: usize| {
                let (lo, hi) = page_of(i);
                if lo < hi && !over.load(Ordering::Relaxed) {
                    // SAFETY: the reference holds the copy's bytes at the
                    // copy's offsets, and these are in a declared range; the
                    // locks held above keep out what else writes them, and
                    // no two pages are the same.
                    let outcome = match unsafe { self.merge_page_under_writes(lo, hi - lo, held as *mut u8, &left) } {
                        Ok(Some((runs, bytes))) => PageMerge::Merged(runs, bytes),
                        Ok(None) => PageMerge::Unread,
                        Err(()) => {
                            over.store(true, Ordering::Relaxed);
                            PageMerge::Over
                        }
                    };
                    // SAFETY: index `i` is written exclusively by this worker.
                    unsafe { done.write(i, outcome) };
                }
            };
            // (Not on the threads of `wide`: the thread that waits there
            // takes whatever work comes, and a landing's takes the lock.)
            if stale.len() > 2 && under_wide() {
                crate::land::each_under(stale.len(), &one);
            } else {
                (0..stale.len()).for_each(one);
            }
            *runs_left = left.into_inner().max(0) as usize;
            let done: Vec<PageMerge> = done.0.into_iter().map(std::cell::UnsafeCell::into_inner).collect();
            let mut total_runs = 0usize;
            for entry in &done {
                if let PageMerge::Merged(runs, _) = entry {
                    total_runs += runs.len();
                }
            }
            if total_runs > 0
                && let Some(card) = &self.card
            {
                let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
                dirty.reserve(total_runs);
                for (i, entry) in done.iter().enumerate() {
                    let PageMerge::Merged(runs, _) = entry else {
                        continue;
                    };
                    if runs.is_empty() {
                        continue;
                    }
                    let lo = (stale[i] * PAGE).max(a);
                    let base_off = lo - start;
                    push_dirty_runs(&mut dirty, runs.iter().map(|&(r, m)| (base_off + r, base_off + r + m)));
                }
                // (Under the lock: what takes the list sees it or finds it set.)
                if !card.touched.swap(true, Ordering::AcqRel)
                    && let Some(me) = card.me.get()
                {
                    TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).push(me.clone());
                }
            }
            drop(before);
            drop(merging);
            let mut pages_read = 0u64;
            let mut total_bytes = 0u64;
            {
                let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                for (i, entry) in done.iter().enumerate() {
                    match entry {
                        PageMerge::Unread => continue,
                        PageMerge::Over => {
                            pages_read += 1;
                            continue;
                        }
                        PageMerge::Merged(_, bytes) => {
                            pages_read += 1;
                            total_bytes += *bytes;
                        }
                    }
                    let (lo, hi) = ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e));
                    // Taken, if the range holds all of the page that is in the
                    // copy; else the rest of it is the refresh's, which notes
                    // only whole pages, and the page is looked at again.
                    if lo < hi && (stale[i] * PAGE).max(start) >= a && ((stale[i] + 1) * PAGE).min(end) <= e
                        && let Some(at) = copied.get_mut(stale[i] - base)
                    {
                        *at = now;
                        if let Some(cf) = &self.copied_fast {
                            cf[stale[i] - base].store(now, Ordering::Release);
                        }
                    }
                }
            }
            if pages_read > 0 {
                MERGED[0].fetch_add(pages_read, Ordering::Relaxed);
            }
            if total_runs > 0 {
                MERGED[1].fetch_add(total_runs as u64, Ordering::Relaxed);
            }
            if total_bytes > 0 {
                MERGED[2].fetch_add(total_bytes, Ordering::Relaxed);
                if crate::card_owner::on() && self.card.is_some() {
                    crate::card_owner::note_upload(self.owner.class().bucket(), total_bytes);
                    if self.written() {
                        self.owner.note_cpu_write_after_gpu(crate::card_owner::DemoteReason::InteriorCpuWrite);
                    }
                }
            }
            drop(done);
            if over.into_inner() {
                note_stale(2);
                return true;
            }
        }
        false
    }

    /// Of [`Shadow::merge_under_writes`]: title memory `[lo, lo + n)`, in one
    /// page, compared with the reference, which begins at `held`, and put in.
    /// The runs that changed and their total bytes, none if it cannot be read,
    /// and an error if there were more to copy one by one than `left`.
    ///
    /// # Safety
    /// The reference holds the copy's length, and nothing else writes these
    /// bytes of it during the call.
    unsafe fn merge_page_under_writes(
        &self,
        lo: usize,
        n: usize,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
    ) -> Result<Option<(Vec<(usize, usize)>, u64)>, ()> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let title = &mut title[..n];
            if !crate::host::read_into(lo as *const u8, title) {
                return Ok(None);
            }
            let at = lo - self.start as usize;
            // SAFETY: the caller's.
            let held = unsafe { std::slice::from_raw_parts_mut(held.add(at), n) };
            if self.card.is_some() {
                // Whole words go up as pairs, all of them in one
                // dispatch: only what is a copy of its own counts.
                let words_under = crate::host::words_under();
                let runs = if words_under { word_runs(lo, title, held) } else { changed_runs(title, held) };
                let copies = if words_under {
                    runs.iter().filter(|&&(r, m)| !crate::host::goes_as_words(at + r, m)).count() as i64
                } else {
                    runs.len() as i64
                };
                if copies > 0 && left.fetch_sub(copies, Ordering::Relaxed) < copies {
                    return Err(());
                }
                let was = (!runs.is_empty() && crate::host::upcheck::on()).then(|| held.to_vec());
                let mut bytes = 0u64;
                for &(r, m) in &runs {
                    held[r..r + m].copy_from_slice(&title[r..r + m]);
                    bytes += m as u64;
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at, &was, held);
                }
                return Ok(Some((runs, bytes)));
            }
            let runs = changed_runs(title, held);
            let mut bytes = 0u64;
            for &(r, m) in &runs {
                // SAFETY: inside the copy's mapping. The card may be
                // writing the copy beside these bytes; they are
                // written here and nothing around them.
                unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
                bytes += m as u64;
            }
            Ok(Some((runs, bytes)))
        })
    }

    /// `VICTORY_WATCH_FAST=1` version of [`Shadow::merge_under_writes`]:
    /// - Single-pass `watch::writes_stale_parts` (no full `written` clone, no
    ///   binary searches) extracting exact 4 KiB dirty sub-page masks (`u16`).
    /// - Reads and compares only dirty 4 KiB sub-pages (whole page if never
    ///   copied before, `taken == 0`).
    /// - Fused single-pass AVX2 compare + in-place `held` update + direct
    ///   shadow-offset run emission (strictly differing dwords only in
    ///   `card.dirty`).
    /// - Bulk `dirty.extend_from_slice` append per page.
    fn merge_under_writes_fast(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            note_stale(0);
            return true;
        }
        let busy = if crate::watch::light() { joined(busy) } else { busy };
        let base = start / PAGE;
        for (a, e) in busy {
            // Fast path: covered by the standing asking (`j.ahead`) or
            // `published` (same lock order `copied` -> `journal` as
            // `check_unchanged`).
            let fast = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                crate::watch::writes_stale_parts(a, e, base, &copied)
            };
            let (now, stale): (u64, Vec<(usize, u16)>) = match fast {
                Some(pair) => pair,
                None => {
                    let Some((now, written)) = crate::watch::writes(a, e, true) else {
                        note_stale(1);
                        return true;
                    };
                    let stale_with_taken: Vec<(usize, u64)> = {
                        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                        stale_pages_in(base, &copied, a, e, &written)
                            .into_iter()
                            .map(|p| (p, copied.get(p - base).copied().unwrap_or(0)))
                            .collect()
                    };
                    if stale_with_taken.is_empty() {
                        continue;
                    }
                    let again: Vec<(usize, u64)> = stale_with_taken.iter().copied().filter(|&(_, t)| t > 0).collect();
                    let again_parts = if again.is_empty() { Vec::new() } else { crate::watch::parts_written(&again) };
                    let mut idx = 0usize;
                    let stale = stale_with_taken
                        .into_iter()
                        .filter_map(|(p, t)| {
                            let mask = if t == 0 {
                                u16::MAX
                            } else {
                                let m = again_parts[idx];
                                idx += 1;
                                m
                            };
                            (mask != 0).then_some((p, mask))
                        })
                        .collect();
                    (now, stale)
                }
            };
            if stale.is_empty() {
                continue;
            }
            let _mirror = self.mirror_read_guard();
            let merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
            let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let held = if self.card.is_some() {
                if self.mirrorless() { 0 } else { self.data as usize }
            } else {
                before.as_mut().map_or(0, |snapshot| snapshot.as_mut_ptr() as usize)
            };
            if held == 0 {
                note_stale(3);
                return true;
            }
            enum PageMerge {
                Unread,
                Over,
                Merged(Vec<(usize, usize)>, u64),
            }
            struct UnderSlots(Vec<std::cell::UnsafeCell<PageMerge>>);
            // SAFETY: each worker writes exclusively to its own index `i`.
            unsafe impl Sync for UnderSlots {}
            impl UnderSlots {
                unsafe fn write(&self, index: usize, value: PageMerge) {
                    // SAFETY: caller guarantees exclusive access to `index`.
                    unsafe { *self.0[index].get() = value };
                }
            }
            let left = std::sync::atomic::AtomicI64::new(*runs_left as i64);
            let over = std::sync::atomic::AtomicBool::new(false);
            let done = UnderSlots((0..stale.len()).map(|_| std::cell::UnsafeCell::new(PageMerge::Unread)).collect());
            let one = |i: usize| {
                let (page, mask) = stale[i];
                let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                if lo < hi && !over.load(Ordering::Relaxed) {
                    // SAFETY: `held` spans the copy's length, `merging` +
                    // `before` locks are held, and each `i` is a distinct page.
                    let outcome = match unsafe { self.merge_page_under_writes_fast(page, lo, hi, mask, held as *mut u8, &left) } {
                        Ok(Some((runs, bytes))) => PageMerge::Merged(runs, bytes),
                        Ok(None) => PageMerge::Unread,
                        Err(()) => {
                            over.store(true, Ordering::Relaxed);
                            PageMerge::Over
                        }
                    };
                    // SAFETY: index `i` is written exclusively by this worker.
                    unsafe { done.write(i, outcome) };
                }
            };
            if stale.len() > 2 && under_wide() {
                crate::land::each_under(stale.len(), &one);
            } else {
                (0..stale.len()).for_each(one);
            }
            *runs_left = left.into_inner().max(0) as usize;
            let done: Vec<PageMerge> = done.0.into_iter().map(std::cell::UnsafeCell::into_inner).collect();
            let mut total_runs = 0usize;
            for entry in &done {
                if let PageMerge::Merged(runs, _) = entry {
                    total_runs += runs.len();
                }
            }
            if total_runs > 0
                && let Some(card) = &self.card
            {
                let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
                dirty.reserve(total_runs);
                for entry in &done {
                    let PageMerge::Merged(runs, _) = entry else {
                        continue;
                    };
                    if runs.is_empty() {
                        continue;
                    }
                    // `runs` is already sorted, disjoint, non-empty, and in
                    // shadow-relative `(from, to)` coordinates: only `runs[0]`
                    // can coalesce with `dirty.last()`.
                    let first = runs[0];
                    match dirty.last_mut() {
                        Some(last) if first.0 <= last.1 && first.1 >= last.0 => {
                            *last = (last.0.min(first.0), last.1.max(first.1));
                        }
                        _ => dirty.push(first),
                    }
                    if runs.len() > 1 {
                        dirty.extend_from_slice(&runs[1..]);
                    }
                }
                if !card.touched.swap(true, Ordering::AcqRel)
                    && let Some(me) = card.me.get()
                {
                    TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).push(me.clone());
                }
            }
            drop(before);
            drop(merging);
            let mut pages_read = 0u64;
            let mut total_bytes = 0u64;
            {
                let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                for (i, entry) in done.iter().enumerate() {
                    match entry {
                        PageMerge::Unread => continue,
                        PageMerge::Over => {
                            pages_read += 1;
                            continue;
                        }
                        PageMerge::Merged(_, bytes) => {
                            pages_read += 1;
                            total_bytes += *bytes;
                        }
                    }
                    let page = stale[i].0;
                    let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                    if lo < hi
                        && (page * PAGE).max(start) >= a
                        && ((page + 1) * PAGE).min(end) <= e
                        && let Some(at) = copied.get_mut(page - base)
                    {
                        *at = now;
                        if let Some(cf) = &self.copied_fast {
                            cf[page - base].store(now, Ordering::Release);
                        }
                    }
                }
            }
            if pages_read > 0 {
                MERGED[0].fetch_add(pages_read, Ordering::Relaxed);
            }
            if total_runs > 0 {
                MERGED[1].fetch_add(total_runs as u64, Ordering::Relaxed);
            }
            if total_bytes > 0 {
                MERGED[2].fetch_add(total_bytes, Ordering::Relaxed);
                if crate::card_owner::on() && self.card.is_some() {
                    crate::card_owner::note_upload(self.owner.class().bucket(), total_bytes);
                    if self.written() {
                        self.owner.note_cpu_write_after_gpu(crate::card_owner::DemoteReason::InteriorCpuWrite);
                    }
                }
            }
            drop(done);
            if over.into_inner() {
                note_stale(2);
                return true;
            }
        }
        false
    }

    /// Per-page worker for [`Shadow::merge_under_writes_fast`]: reads only the
    /// dirty 4 KiB sub-pages indicated by `mask`, compares read-only with
    /// branchless AVX2, atomically reserves exact `copies` from `left` (zero
    /// speculative reserve, zero leak on failure), and copies strictly the
    /// differing bytes into `held` (`card.staging`).
    ///
    /// # Safety
    /// Same as [`Shadow::merge_page_under_writes`].
    unsafe fn merge_page_under_writes_fast(
        &self,
        page: usize,
        lo: usize,
        hi: usize,
        mask: u16,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
    ) -> Result<Option<(Vec<(usize, usize)>, u64)>, ()> {
        let (subs, sub_count) = dirty_subranges(page, lo, hi, mask);
        if sub_count == 0 {
            return Ok(Some((Vec::new(), 0)));
        }
        thread_local! {
            static TITLE_FAST: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        TITLE_FAST.with_borrow_mut(|title| {
            let total_sub_bytes: usize = subs[..sub_count].iter().map(|&(a, b)| b - a).sum();
            if title.len() < total_sub_bytes {
                title.resize(PAGE, 0);
            }
            // Atomic read of all dirty subranges before any mutation of `held`.
            let mut offsets = [0usize; 8];
            let mut pos = 0usize;
            for k in 0..sub_count {
                let (sub_lo, sub_hi) = subs[k];
                let sub_len = sub_hi - sub_lo;
                offsets[k] = pos;
                if !crate::host::read_into(sub_lo as *const u8, &mut title[pos..pos + sub_len]) {
                    return Ok(None);
                }
                pos += sub_len;
            }
            if self.card.is_some() {
                let words_under = crate::host::words_under();
                let upcheck = crate::host::upcheck::on();
                // Phase 1: read-only compare across all dirty subranges (never
                // mutates `held`, and `subs` are separated by >= 4 KiB so runs
                // from distinct subranges never coalesce across `sub_run_end`).
                let mut runs: Vec<(usize, usize)> = Vec::new();
                let mut sub_run_end = [0usize; 8];
                for k in 0..sub_count {
                    let (sub_lo, sub_hi) = subs[k];
                    let sub_len = sub_hi - sub_lo;
                    let base_off = sub_lo - start;
                    let t_slice = &title[offsets[k]..offsets[k] + sub_len];
                    // SAFETY: `held` spans the copy, exclusive page access.
                    let h_slice = unsafe { std::slice::from_raw_parts(held.add(base_off), sub_len) };
                    if words_under {
                        find_word_runs_into(sub_lo, t_slice, h_slice, base_off, &mut runs);
                    } else {
                        for (r, m) in changed_runs(t_slice, h_slice) {
                            let r_lo = base_off + r;
                            let r_hi = r_lo + m;
                            match runs.last_mut() {
                                Some((_, prev_hi)) if *prev_hi == r_lo => *prev_hi = r_hi,
                                _ => runs.push((r_lo, r_hi)),
                            }
                        }
                    }
                    sub_run_end[k] = runs.len();
                }
                // Phase 2: exact atomic budget check (zero speculative reserve,
                // zero leak on failure, `held` untouched on `Err(())`).
                let copies = if words_under {
                    runs.iter().filter(|&&(r_lo, r_hi)| !crate::host::goes_as_words(r_lo, r_hi - r_lo)).count() as i64
                } else {
                    runs.len() as i64
                };
                if !reserve_long_runs(left, copies) {
                    return Err(());
                }
                // Phase 3: write strictly differing runs into `held` (`card.staging`),
                // never touching any unchanged neighbour dword.
                let at = lo - start;
                let page_len = hi - lo;
                let was = (!runs.is_empty() && upcheck).then(|| {
                    // SAFETY: `held` spans the copy, exclusive page access.
                    unsafe { std::slice::from_raw_parts(held.add(at), page_len) }.to_vec()
                });
                let mut bytes = 0u64;
                let mut run_start = 0usize;
                for k in 0..sub_count {
                    let run_end = sub_run_end[k];
                    if run_start < run_end {
                        let (sub_lo, sub_hi) = subs[k];
                        let sub_len = sub_hi - sub_lo;
                        let base_off = sub_lo - start;
                        let t_slice = &title[offsets[k]..offsets[k] + sub_len];
                        // SAFETY: `held` spans the copy, exclusive page access.
                        let h_slice = unsafe { std::slice::from_raw_parts_mut(held.add(base_off), sub_len) };
                        bytes += apply_runs_exact(t_slice, h_slice, base_off, &runs[run_start..run_end]);
                    }
                    run_start = run_end;
                }
                if let Some(was) = was {
                    // SAFETY: `held` spans the copy, exclusive page access.
                    let full_held = unsafe { std::slice::from_raw_parts(held.add(at), page_len) };
                    crate::host::upcheck::note(self.id, at, &was, full_held);
                }
                return Ok(Some((runs, bytes)));
            }
            // Non-card copy: write strictly differing bytes into `self.data` and `held`.
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let mut bytes = 0u64;
            for k in 0..sub_count {
                let (sub_lo, sub_hi) = subs[k];
                let sub_len = sub_hi - sub_lo;
                let base_off = sub_lo - start;
                let t_slice = &title[offsets[k]..offsets[k] + sub_len];
                // SAFETY: `held` spans the copy, exclusive page access.
                let h_slice = unsafe { std::slice::from_raw_parts_mut(held.add(base_off), sub_len) };
                for (r, m) in changed_runs(t_slice, h_slice) {
                    // SAFETY: inside the copy's mapping; only differing bytes written.
                    unsafe { std::ptr::copy_nonoverlapping(t_slice.as_ptr().add(r), self.data.add(base_off + r), m) };
                    h_slice[r..r + m].copy_from_slice(&t_slice[r..r + m]);
                    bytes += m as u64;
                    let r_lo = base_off + r;
                    let r_hi = r_lo + m;
                    match runs.last_mut() {
                        Some((_, prev_hi)) if *prev_hi == r_lo => *prev_hi = r_hi,
                        _ => runs.push((r_lo, r_hi)),
                    }
                }
            }
            Ok(Some((runs, bytes)))
        })
    }

    /// `VICTORY_SUBMIT_HOTPATH_V2=1` version of [`Shadow::merge_under_writes`]:
    /// combines 4 KiB dirty sub-page masks (`writes_stale_parts` +
    /// `dirty_subranges`), zero-allocation reusable per-page run buffers
    /// (`MergeUnderScratch`), inline long-run tracking in AVX2 compare
    /// (`find_word_runs_into_v2`, skipping the 114k-run `goes_as_words` scan
    /// when all runs fit in scatter pairs), exact short-run updates
    /// (`apply_runs_exact`), and bulk `dirty.extend_from_slice`.
    fn merge_under_writes_v2(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            note_stale(0);
            return true;
        }
        let busy = if crate::watch::light() { joined_fast(busy) } else { busy };
        let base = start / PAGE;
        for (a, e) in busy {
            // Same lock order `copied` -> `journal` as `check_unchanged`.
            let fast = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                crate::watch::writes_stale_parts(a, e, base, &copied)
            };
            let (now, stale): (u64, Vec<(usize, u16)>) = match fast {
                Some(pair) => pair,
                None => {
                    let Some((now, written)) = crate::watch::writes(a, e, true) else {
                        note_stale(1);
                        return true;
                    };
                    let stale_with_taken: Vec<(usize, u64)> = {
                        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                        stale_pages_in(base, &copied, a, e, &written)
                            .into_iter()
                            .map(|p| (p, copied.get(p - base).copied().unwrap_or(0)))
                            .collect()
                    };
                    if stale_with_taken.is_empty() {
                        continue;
                    }
                    let again: Vec<(usize, u64)> = stale_with_taken.iter().copied().filter(|&(_, t)| t > 0).collect();
                    let again_parts = if again.is_empty() { Vec::new() } else { crate::watch::parts_written(&again) };
                    let mut idx = 0usize;
                    let stale = stale_with_taken
                        .into_iter()
                        .filter_map(|(p, t)| {
                            let mask = if t == 0 {
                                u16::MAX
                            } else {
                                let m = again_parts[idx];
                                idx += 1;
                                m
                            };
                            (mask != 0).then_some((p, mask))
                        })
                        .collect();
                    (now, stale)
                }
            };
            if stale.is_empty() {
                continue;
            }
            let _mirror = self.mirror_read_guard();
            let merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
            let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let held = if self.card.is_some() {
                if self.mirrorless() { 0 } else { self.data as usize }
            } else {
                before.as_mut().map_or(0, |snapshot| snapshot.as_mut_ptr() as usize)
            };
            if held == 0 {
                note_stale(3);
                return true;
            }

            #[derive(Clone, Copy)]
            enum SlotState {
                Unread,
                Over,
                Merged(u64),
            }
            struct PageSlot {
                state: SlotState,
                runs: Vec<(usize, usize)>,
            }
            #[derive(Default)]
            struct MergeScratch {
                slots: Vec<std::cell::UnsafeCell<PageSlot>>,
            }
            // SAFETY: accessed exclusively by the submitting thread; during
            // `each_under`, each worker writes strictly to its unique index `i`.
            unsafe impl Sync for MergeScratch {}
            thread_local! {
                static MERGE_SCRATCH: std::cell::Cell<MergeScratch> = const { std::cell::Cell::new(MergeScratch { slots: Vec::new() }) };
            }
            struct ScratchGuard {
                scratch: MergeScratch,
                used: usize,
            }
            impl ScratchGuard {
                fn take(n: usize) -> Self {
                    let mut scratch = MERGE_SCRATCH.with(|c| c.take());
                    if scratch.slots.len() < n {
                        scratch.slots.reserve(n - scratch.slots.len());
                        for _ in scratch.slots.len()..n {
                            scratch.slots.push(std::cell::UnsafeCell::new(PageSlot {
                                state: SlotState::Unread,
                                runs: Vec::new(),
                            }));
                        }
                    }
                    for slot in &mut scratch.slots[..n] {
                        slot.get_mut().state = SlotState::Unread;
                    }
                    Self { scratch, used: n }
                }
            }
            impl Drop for ScratchGuard {
                fn drop(&mut self) {
                    const MAX_SLOTS: usize = 1024;
                    const MAX_RUNS_CAP: usize = 4096;
                    let mut scratch = std::mem::take(&mut self.scratch);
                    let limit = self.used.min(scratch.slots.len());
                    for slot in &mut scratch.slots[..limit] {
                        let s = slot.get_mut();
                        s.runs.clear();
                        if s.runs.capacity() > MAX_RUNS_CAP {
                            s.runs = Vec::new();
                        }
                    }
                    if scratch.slots.len() > MAX_SLOTS {
                        scratch.slots.truncate(MAX_SLOTS);
                    }
                    if scratch.slots.capacity() > MAX_SLOTS * 2 {
                        scratch.slots.shrink_to(MAX_SLOTS);
                    }
                    MERGE_SCRATCH.with(|c| c.set(scratch));
                }
            }

            let left = std::sync::atomic::AtomicI64::new(*runs_left as i64);
            let over = std::sync::atomic::AtomicBool::new(false);
            let mut guard = ScratchGuard::take(stale.len());
            {
                let scratch = &guard.scratch;
                let one = |i: usize| {
                    let (page, mask) = stale[i];
                    let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                    if lo < hi && !over.load(Ordering::Relaxed) {
                        // SAFETY: index `i` is unique to this worker; `held`
                        // spans the copy and `merging` + `before` are held.
                        let slot = unsafe { &mut *scratch.slots[i].get() };
                        slot.runs.clear();
                        match unsafe {
                            self.merge_page_under_writes_v2(page, lo, hi, mask, held as *mut u8, &left, &mut slot.runs)
                        } {
                            Ok(Some(bytes)) => slot.state = SlotState::Merged(bytes),
                            Ok(None) => slot.state = SlotState::Unread,
                            Err(()) => {
                                over.store(true, Ordering::Relaxed);
                                slot.runs.clear();
                                slot.state = SlotState::Over;
                            }
                        }
                    }
                };
                if stale.len() > 2 && under_wide() {
                    crate::land::each_under(stale.len(), &one);
                } else {
                    (0..stale.len()).for_each(one);
                }
            }
            *runs_left = left.into_inner().max(0) as usize;
            let slots = &mut guard.scratch.slots[..stale.len()];
            let mut total_runs = 0usize;
            for slot in slots.iter_mut() {
                let s = slot.get_mut();
                if matches!(s.state, SlotState::Merged(_)) {
                    total_runs += s.runs.len();
                }
            }
            if total_runs > 0
                && let Some(card) = &self.card
            {
                let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
                dirty.reserve(total_runs);
                for slot in slots.iter_mut() {
                    let s = slot.get_mut();
                    if !matches!(s.state, SlotState::Merged(_)) || s.runs.is_empty() {
                        continue;
                    }
                    let first = s.runs[0];
                    match dirty.last_mut() {
                        Some(last) if first.0 <= last.1 && first.1 >= last.0 => {
                            *last = (last.0.min(first.0), last.1.max(first.1));
                        }
                        _ => dirty.push(first),
                    }
                    if s.runs.len() > 1 {
                        dirty.extend_from_slice(&s.runs[1..]);
                    }
                }
                if !card.touched.swap(true, Ordering::AcqRel)
                    && let Some(me) = card.me.get()
                {
                    TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).push(me.clone());
                }
            }
            drop(before);
            drop(merging);
            let mut pages_read = 0u64;
            let mut total_bytes = 0u64;
            {
                let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                for (i, slot) in slots.iter_mut().enumerate() {
                    match slot.get_mut().state {
                        SlotState::Unread => continue,
                        SlotState::Over => {
                            pages_read += 1;
                            continue;
                        }
                        SlotState::Merged(bytes) => {
                            pages_read += 1;
                            total_bytes += bytes;
                        }
                    }
                    let page = stale[i].0;
                    let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                    if lo < hi
                        && (page * PAGE).max(start) >= a
                        && ((page + 1) * PAGE).min(end) <= e
                        && let Some(at) = copied.get_mut(page - base)
                    {
                        *at = now;
                        if let Some(cf) = &self.copied_fast {
                            cf[page - base].store(now, Ordering::Release);
                        }
                    }
                }
            }
            if pages_read > 0 {
                MERGED[0].fetch_add(pages_read, Ordering::Relaxed);
            }
            if total_runs > 0 {
                MERGED[1].fetch_add(total_runs as u64, Ordering::Relaxed);
            }
            if total_bytes > 0 {
                MERGED[2].fetch_add(total_bytes, Ordering::Relaxed);
                if crate::card_owner::on() && self.card.is_some() {
                    crate::card_owner::note_upload(self.owner.class().bucket(), total_bytes);
                    if self.written() {
                        self.owner.note_cpu_write_after_gpu(crate::card_owner::DemoteReason::InteriorCpuWrite);
                    }
                }
            }
            drop(guard);
            if over.into_inner() {
                note_stale(2);
                return true;
            }
        }
        false
    }

    /// Per-page worker for [`Shadow::merge_under_writes_v2`]: writes into the
    /// caller's reusable `runs` buffer (zero per-page allocation) and skips
    /// the per-run `goes_as_words` scan + atomic budget CAS whenever
    /// [`find_word_runs_into_v2`] reports no long or unaligned runs.
    ///
    /// # Safety
    /// Same as [`Shadow::merge_page_under_writes`].
    unsafe fn merge_page_under_writes_v2(
        &self,
        page: usize,
        lo: usize,
        hi: usize,
        mask: u16,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
        runs: &mut Vec<(usize, usize)>,
    ) -> Result<Option<u64>, ()> {
        let (subs, sub_count) = dirty_subranges(page, lo, hi, mask);
        if sub_count == 0 {
            return Ok(Some(0));
        }
        thread_local! {
            static TITLE_V2: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        TITLE_V2.with_borrow_mut(|title| {
            let total_sub_bytes: usize = subs[..sub_count].iter().map(|&(a, b)| b - a).sum();
            if title.len() < total_sub_bytes {
                title.resize(PAGE, 0);
            }
            let mut offsets = [0usize; 8];
            let mut pos = 0usize;
            for k in 0..sub_count {
                let (sub_lo, sub_hi) = subs[k];
                let sub_len = sub_hi - sub_lo;
                offsets[k] = pos;
                if !crate::host::read_into(sub_lo as *const u8, &mut title[pos..pos + sub_len]) {
                    return Ok(None);
                }
                pos += sub_len;
            }
            if self.card.is_some() {
                let words_under = crate::host::words_under();
                let upcheck = crate::host::upcheck::on();
                let mut sub_run_end = [0usize; 8];
                let mut any_long = false;
                for k in 0..sub_count {
                    let (sub_lo, sub_hi) = subs[k];
                    let sub_len = sub_hi - sub_lo;
                    let base_off = sub_lo - start;
                    let t_slice = &title[offsets[k]..offsets[k] + sub_len];
                    // SAFETY: `held` spans the copy, exclusive page access.
                    let h_slice = unsafe { std::slice::from_raw_parts(held.add(base_off), sub_len) };
                    if words_under {
                        any_long |= find_word_runs_into_v2(sub_lo, t_slice, h_slice, base_off, runs);
                    } else {
                        for (r, m) in changed_runs(t_slice, h_slice) {
                            let r_lo = base_off + r;
                            let r_hi = r_lo + m;
                            match runs.last_mut() {
                                Some((_, prev_hi)) if *prev_hi == r_lo => *prev_hi = r_hi,
                                _ => runs.push((r_lo, r_hi)),
                            }
                        }
                    }
                    sub_run_end[k] = runs.len();
                }
                let copies = if words_under {
                    if !any_long && crate::host::goes_as_words(0, 4) {
                        0i64
                    } else {
                        runs.iter()
                            .filter(|&&(r_lo, r_hi)| !crate::host::goes_as_words(r_lo, r_hi - r_lo))
                            .count() as i64
                    }
                } else {
                    runs.len() as i64
                };
                if !reserve_long_runs(left, copies) {
                    return Err(());
                }
                let at = lo - start;
                let page_len = hi - lo;
                let was = (!runs.is_empty() && upcheck).then(|| {
                    // SAFETY: `held` spans the copy, exclusive page access.
                    unsafe { std::slice::from_raw_parts(held.add(at), page_len) }.to_vec()
                });
                let mut bytes = 0u64;
                let mut run_start = 0usize;
                for k in 0..sub_count {
                    let run_end = sub_run_end[k];
                    if run_start < run_end {
                        let (sub_lo, sub_hi) = subs[k];
                        let sub_len = sub_hi - sub_lo;
                        let base_off = sub_lo - start;
                        let t_slice = &title[offsets[k]..offsets[k] + sub_len];
                        // SAFETY: `held` spans the copy, exclusive page access.
                        let h_slice = unsafe { std::slice::from_raw_parts_mut(held.add(base_off), sub_len) };
                        bytes += apply_runs_exact(t_slice, h_slice, base_off, &runs[run_start..run_end]);
                    }
                    run_start = run_end;
                }
                if let Some(was) = was {
                    // SAFETY: `held` spans the copy, exclusive page access.
                    let full_held = unsafe { std::slice::from_raw_parts(held.add(at), page_len) };
                    crate::host::upcheck::note(self.id, at, &was, full_held);
                }
                return Ok(Some(bytes));
            }
            let mut bytes = 0u64;
            for k in 0..sub_count {
                let (sub_lo, sub_hi) = subs[k];
                let sub_len = sub_hi - sub_lo;
                let base_off = sub_lo - start;
                let t_slice = &title[offsets[k]..offsets[k] + sub_len];
                // SAFETY: `held` spans the copy, exclusive page access.
                let h_slice = unsafe { std::slice::from_raw_parts_mut(held.add(base_off), sub_len) };
                for (r, m) in changed_runs(t_slice, h_slice) {
                    // SAFETY: inside the copy's mapping; only differing bytes written.
                    unsafe { std::ptr::copy_nonoverlapping(t_slice.as_ptr().add(r), self.data.add(base_off + r), m) };
                    h_slice[r..r + m].copy_from_slice(&t_slice[r..r + m]);
                    bytes += m as u64;
                    let r_lo = base_off + r;
                    let r_hi = r_lo + m;
                    match runs.last_mut() {
                        Some((_, prev_hi)) if *prev_hi == r_lo => *prev_hi = r_hi,
                        _ => runs.push((r_lo, r_hi)),
                    }
                }
            }
            Ok(Some(bytes))
        })
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            return 0;
        }
        let _mirror = self.mirror_read_guard();
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        if crate::card_owner::on() && self.card.is_some() && self.owner.is_gpu_only() {
            crate::card_owner::note_skip_upload((to - from) as u64);
            return 0;
        }
        let owner_timing = (crate::card_owner::on() && self.card.is_some()).then(std::time::Instant::now);
        let hot = shadow_hot();
        // (`has_pending` is stored under `pending`'s lock: seeing it unset
        // is seeing the list as one would have before a writer took it.)
        if hot && !self.has_pending.load(Ordering::Acquire) {
            let bytes = self.update_free(from, to, hot);
            if let Some(t0) = owner_timing {
                crate::card_owner::note_active_upload_ns(t0.elapsed().as_nanos() as u64);
                if bytes > 0 {
                    crate::card_owner::note_upload(self.owner.class().bucket(), bytes as u64);
                }
            }
            return bytes;
        }
        let mut busy: Vec<(usize, usize)> = probe::measure(Phase::Pending, 0, || self
            .pending
            .lock())
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a, hot);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to, hot);
            }
            if let Some(t0) = owner_timing {
                crate::card_owner::note_active_upload_ns(t0.elapsed().as_nanos() as u64);
                if bytes > 0 {
                    crate::card_owner::note_upload(self.owner.class().bucket(), bytes as u64);
                }
            }
            return bytes;
        }
        let bytes = self.update_free(from, to, hot);
        if let Some(t0) = owner_timing {
            crate::card_owner::note_active_upload_ns(t0.elapsed().as_nanos() as u64);
            if bytes > 0 {
                crate::card_owner::note_upload(self.owner.class().bucket(), bytes as u64);
            }
        }
        bytes
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would copy
    /// nothing, and knows it without asking anything
    /// (`crate::watch::nothing_new`). `false` if it would have to ask.
    pub(crate) fn nothing_new(&self, address: usize, len: usize) -> bool {
        if !crate::cpu_counts::enabled() {
            return self.check_unchanged(address, len);
        }
        let start = std::time::Instant::now();
        let same = self.check_unchanged(address, len);
        crate::cpu_counts::CHECK_NS.elapsed(start);
        crate::cpu_counts::CHECKS.add(1);
        if !same {
            crate::cpu_counts::DIRTY.add(1);
        }
        same
    }

    fn check_unchanged(&self, address: usize, len: usize) -> bool {
        if self.place.is_some() {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        if crate::card_owner::on() && self.card.is_some() && self.owner.is_gpu_only() {
            return true;
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return false;
        }
        // Around ranges shaders are writing the refresh asks gap by gap.
        if self.has_pending.load(Ordering::Acquire)
            && self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
        {
            return false;
        }
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let same = crate::watch::nothing_new(from, to, start / PAGE, &copied, self.ranged(from, to));
        #[cfg(feature = "diagnostics")]
        if same {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        same
    }

    /// The latest asking after which a range that holds `[from, to)` was
    /// taken whole (0: none is known). The caller holds `copied`'s lock.
    fn ranged(&self, from: usize, to: usize) -> u64 {
        let ranged = probe::measure(Phase::Ranged, 0, || self.ranged.lock()).unwrap_or_else(|e| e.into_inner());
        ranged.iter().filter(|r| r.0 <= from && to <= r.1).map(|r| r.2).max().unwrap_or(0)
    }

    /// Lock-free Boehm seqlock read of `self.ranged` (`VICTORY_REFRESH_FAST=1`).
    /// Returns `None` if a writer is concurrently updating `ranged` (caller falls
    /// back to locked [`Shadow::check_unchanged`]).
    #[inline]
    fn ranged_fast(&self, from: usize, to: usize) -> Option<u64> {
        let s1 = self.ranged_seq.load(Ordering::Acquire);
        if s1 == 0 {
            return Some(0);
        }
        if s1 & 1 != 0 {
            return None;
        }
        let r0_0 = self.ranged_snap[0].load(Ordering::Relaxed) as usize;
        let r0_1 = self.ranged_snap[1].load(Ordering::Relaxed) as usize;
        let r0_2 = self.ranged_snap[2].load(Ordering::Relaxed);
        let r1_0 = self.ranged_snap[3].load(Ordering::Relaxed) as usize;
        let r1_1 = self.ranged_snap[4].load(Ordering::Relaxed) as usize;
        let r1_2 = self.ranged_snap[5].load(Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Acquire);
        if self.ranged_seq.load(Ordering::Relaxed) != s1 {
            return None;
        }
        let mut max = 0u64;
        if r0_0 <= from && to <= r0_1 && r0_2 > max {
            max = r0_2;
        }
        if r1_0 <= from && to <= r1_1 && r1_2 > max {
            max = r1_2;
        }
        Some(max)
    }

    /// Lock-free equivalent of [`Shadow::nothing_new`] (`VICTORY_REFRESH_FAST=1`),
    /// using `self.copied_fast`, seqlock `self.ranged_snap`, and the per-flush
    /// [`crate::watch::AheadSnapshot`] + `WRITTEN_RADIX` with zero mutexes and
    /// zero `JOURNAL.read()` locks on the hot path.
    #[inline]
    pub(crate) fn nothing_new_fast(
        &self,
        address: usize,
        len: usize,
        snap: &crate::watch::AheadSnapshot,
    ) -> bool {
        if self.place.is_some() {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        if crate::card_owner::on() && self.card.is_some() && self.owner.is_gpu_only() {
            return true;
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return false;
        }
        if self.has_pending.load(Ordering::Acquire) {
            return self.check_unchanged(address, len);
        }
        let Some(copied_fast) = self.copied_fast.as_deref() else {
            return self.check_unchanged(address, len);
        };
        let Some(ranged) = self.ranged_fast(from, to) else {
            return self.check_unchanged(address, len);
        };
        let Some(same) = crate::watch::nothing_new_fast_atomic(
            from,
            to,
            start / PAGE,
            copied_fast,
            ranged,
            snap,
        ) else {
            return self.check_unchanged(address, len);
        };
        #[cfg(feature = "diagnostics")]
        if same {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        same
    }

    /// [`Shadow::update`] fast path (`VICTORY_REFRESH_FAST=1`): uses lock-free
    /// `watch::writes_into_fast` + TLS scratch buffer when covered by `snap` or
    /// `published`, falling back to [`Shadow::update`] otherwise.
    pub(crate) fn update_fast(
        &self,
        address: usize,
        len: usize,
        snap: &crate::watch::AheadSnapshot,
    ) -> usize {
        if self.place.is_some() {
            return 0;
        }
        let _mirror = self.mirror_read_guard();
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        if crate::card_owner::on() && self.card.is_some() && self.owner.is_gpu_only() {
            crate::card_owner::note_skip_upload((to - from) as u64);
            return 0;
        }
        let owner_timing = (crate::card_owner::on() && self.card.is_some()).then(std::time::Instant::now);
        let hot = shadow_hot();
        if !self.has_pending.load(Ordering::Acquire) {
            let bytes = self.update_free_fast(from, to, hot, snap);
            if let Some(t0) = owner_timing {
                crate::card_owner::note_active_upload_ns(t0.elapsed().as_nanos() as u64);
                if bytes > 0 {
                    crate::card_owner::note_upload(self.owner.class().bucket(), bytes as u64);
                }
            }
            return bytes;
        }
        let mut busy: Vec<(usize, usize)> = probe::measure(Phase::Pending, 0, || self.pending.lock())
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        if !busy.is_empty() {
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free_fast(at, a, hot, snap);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free_fast(at, to, hot, snap);
            }
            if let Some(t0) = owner_timing {
                crate::card_owner::note_active_upload_ns(t0.elapsed().as_nanos() as u64);
                if bytes > 0 {
                    crate::card_owner::note_upload(self.owner.class().bucket(), bytes as u64);
                }
            }
            return bytes;
        }
        let bytes = self.update_free_fast(from, to, hot, snap);
        if let Some(t0) = owner_timing {
            crate::card_owner::note_active_upload_ns(t0.elapsed().as_nanos() as u64);
            if bytes > 0 {
                crate::card_owner::note_upload(self.owner.class().bucket(), bytes as u64);
            }
        }
        bytes
    }

    fn update_free_fast(
        &self,
        from: usize,
        to: usize,
        hot: bool,
        snap: &crate::watch::AheadSnapshot,
    ) -> usize {
        thread_local! {
            static WRITTEN_SCRATCH: std::cell::Cell<Vec<(usize, u64)>> = const { std::cell::Cell::new(Vec::new()) };
        }
        let prev = self.watched.load(Ordering::Relaxed);
        if prev != NOT_WATCHED {
            let split = crate::refresh_split::clock();
            let mut written = WRITTEN_SCRATCH.with(|c| c.take());
            let fast_now = probe::measure(Phase::Watch, to - from, || {
                crate::watch::writes_into_fast(from, to, snap, &mut written)
            });
            if let Some(now) = fast_now {
                let asked = split.map(|began| (began, began.elapsed()));
                let next = if prev == GUARDED || crate::watch::guarded(from, to) { GUARDED } else { 1 };
                if next != prev {
                    self.watched.store(next, Ordering::Relaxed);
                }
                let copied = self.copy_stale(from, to, now, &written, hot);
                written.clear();
                if written.capacity() > 4096 {
                    written.shrink_to(1024);
                }
                WRITTEN_SCRATCH.with(|c| c.set(written));
                if let Some((began, asked)) = asked {
                    let memory = if self.watched.load(Ordering::Relaxed) == GUARDED {
                        crate::refresh_split::Memory::View
                    } else {
                        crate::refresh_split::Memory::Watched
                    };
                    let copying = began.elapsed().saturating_sub(asked);
                    crate::refresh_split::copy_item(
                        asked.as_nanos() as u64,
                        copying.as_nanos() as u64,
                        copied,
                        self.card.is_some(),
                        self.window,
                        memory,
                    );
                }
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            written.clear();
            if written.capacity() > 4096 {
                written.shrink_to(1024);
            }
            WRITTEN_SCRATCH.with(|c| c.set(written));
        }
        self.update_free(from, to, hot)
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize, hot: bool) -> usize {
        let split = crate::refresh_split::clock();
        let prev = self.watched.load(Ordering::Relaxed);
        if prev != NOT_WATCHED {
            if let Some((now, written)) = probe::measure(Phase::Watch, to-from, || crate::watch::writes(from, to, true)) {
                let asked = split.map(|began| (began, began.elapsed()));
                // (A range whose blocks rest after a write has no guard now.)
                if hot {
                    // ([`shadow_hot`]: the store only when it changes.)
                    let next = if prev == GUARDED || crate::watch::guarded(from, to) { GUARDED } else { 1 };
                    if next != prev {
                        self.watched.store(next, Ordering::Relaxed);
                    }
                } else {
                    let guarded = crate::watch::guarded(from, to) || self.watched.load(Ordering::Relaxed) == GUARDED;
                    self.watched.store(if guarded { GUARDED } else { 1 }, Ordering::Relaxed);
                }
                let copied = self.copy_stale(from, to, now, &written, hot);
                if let Some((began, asked)) = asked {
                    let memory = if self.watched.load(Ordering::Relaxed) == GUARDED {
                        crate::refresh_split::Memory::View
                    } else {
                        crate::refresh_split::Memory::Watched
                    };
                    let copying = began.elapsed().saturating_sub(asked);
                    crate::refresh_split::copy_item(
                        asked.as_nanos() as u64,
                        copying.as_nanos() as u64,
                        copied,
                        self.card.is_some(),
                        self.window,
                        memory,
                    );
                }
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let asked = split.map(|began| (began, began.elapsed()));
        if skin_order_on() && self.card.is_some() && self.written.load(Ordering::Acquire) {
            probe::measure(Phase::Untracked, to - from, || self.take(from, to, true, hot));
            if crate::card_owner::on() {
                self.owner.note_first_upload();
            }
        } else {
            probe::measure(Phase::Untracked, to-from, || self.copy(from, to));
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        if let Some((began, asked)) = asked {
            crate::refresh_split::copy_item(
                asked.as_nanos() as u64,
                began.elapsed().saturating_sub(asked).as_nanos() as u64,
                to - from,
                self.card.is_some(),
                self.window,
                crate::refresh_split::Memory::Whole,
            );
        }
        to - from
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1")) {
            return;
        }
        if self.mirrorless() {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n) };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)], hot: bool) -> usize {
        let base = self.start as usize / PAGE;
        let mut copied = probe::measure(Phase::Copied, 0, || self.copied.lock()).unwrap_or_else(|e| e.into_inner());
        let mut writes = written.iter().peekable();
        // Pages the range holds in part are never noted in `copied`, and
        // were copied again at every refresh of the range, written or not:
        // of the heap's buffer views alone two ends for each of 4,400
        // copies, every frame. A range that was taken whole, and not written
        // since, is as it was.
        let ranged = if crate::watch::light() { self.ranged(from, to) } else { 0 };
        let (mut runs, mut run) = (Vec::new(), None::<(usize, bool)>);
        // Pages taken before and written since: in the order of their runs.
        let mut again_at: Vec<(usize, u64)> = Vec::new();
        let last = (to - 1) / PAGE;
        // `VICTORY_REFRESH_SPLIT`: the frame, the pages' stamps, and pages
        // taken again in it and their bytes in the range.
        let split = if crate::refresh_split::on() {
            let stamps = self.stamps.get_or_init(|| copied.iter().map(|_| AtomicU64::new(0)).collect());
            Some((crate::frame::current(), stamps))
        } else {
            None
        };
        let (mut again_pages, mut again_bytes) = (0u64, 0u64);
        for page in from / PAGE..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let at = &mut copied[page - base];
            let taken = (*at).max(ranged);
            if taken == 0 || write > taken {
                if let Some((frame, stamps)) = split
                    && crate::refresh_split::again(&stamps[page - base], frame)
                {
                    again_pages += 1;
                    again_bytes += (((page + 1) * PAGE).min(to) - (page * PAGE).max(from)) as u64;
                }
                // A page only partly in the range is copied in part: it
                // stays stale for the rest.
                let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                    *at = now;
                }
                // Cut where pages taken before meet pages never taken.
                let again = taken != 0;
                if again {
                    again_at.push((page, taken));
                }
                if let Some((first, known)) = run
                    && known != again
                {
                    runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                    run = None;
                }
                run.get_or_insert((page, again));
            } else if let Some((first, known)) = run.take() {
                runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
            }
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some((first, known)) = run {
            runs.push(((first * PAGE).max(from), ((last + 1) * PAGE).min(to), known));
        }
        if split.is_some() {
            crate::refresh_split::again_taken(again_pages, again_bytes);
        }
        let final_runs = if !hot {
            by_parts(runs, &again_at, &probe::measure(Phase::Parts, 0, || crate::watch::parts_written(&again_at)))
        } else if runs.is_empty() || again_at.is_empty() {
            runs
        } else {
            let parts = probe::measure(Phase::Parts, 0, || crate::watch::parts_written(&again_at));
            by_parts(runs, &again_at, &parts)
        };
        let owner_cpu_write = crate::card_owner::on()
            && self.card.is_some()
            && !self.window
            && self.written()
            && self.owner.first_upload_done()
            && (self.owner.is_gpu_only_probe()
                || (!self.owner.cpu_written_after_gpu() && !self.landing.load(Ordering::Acquire)))
            && {
                let start_in = (self.start as usize).next_multiple_of(KERNEL_PAGE);
                let end_in = ((self.start + self.len) as usize) & !(KERNEL_PAGE - 1);
                start_in < end_in
                    && final_runs
                        .iter()
                        .any(|&(r_from, r_to, known)| known && r_from < r_to && r_from >= start_in && r_to <= end_in)
            };
        let bytes = if final_runs.is_empty() {
            0
        } else {
            probe::measure(Phase::Take, 0, || self.take_all(final_runs, hot))
        };
        if crate::card_owner::on() && self.card.is_some() {
            self.owner.note_first_upload();
            if owner_cpu_write {
                self.owner
                    .note_cpu_write_after_gpu(crate::card_owner::DemoteReason::InteriorCpuWrite);
            }
        }
        // Mirror updated page epochs into `copied_fast` strictly AFTER `take_all`
        // finishes copying so no lock-free reader can observe a page clean before
        // its bytes are in `self.data`.
        if let Some(cf) = &self.copied_fast {
            for page in from / PAGE..=last {
                let idx = page - base;
                let v = copied[idx];
                if cf[idx].load(Ordering::Relaxed) != v {
                    cf[idx].store(v, Ordering::Release);
                }
            }
        }
        if crate::watch::light() {
            // All of the range is in the copy as of this asking.
            let mut ranged = probe::measure(Phase::Ranged, 0, || self.ranged.lock()).unwrap_or_else(|e| e.into_inner());
            ranged[0] = (from, to, now);
            if to - from >= ranged[1].1 - ranged[1].0 {
                ranged[1] = (from, to, now);
            }
            if crate::watch::refresh_fast() {
                let seq = self.ranged_seq.load(Ordering::Relaxed);
                self.ranged_seq.store(seq + 1, Ordering::Relaxed);
                std::sync::atomic::fence(Ordering::Release);
                self.ranged_snap[0].store(ranged[0].0 as u64, Ordering::Relaxed);
                self.ranged_snap[1].store(ranged[0].1 as u64, Ordering::Relaxed);
                self.ranged_snap[2].store(ranged[0].2, Ordering::Relaxed);
                self.ranged_snap[3].store(ranged[1].0 as u64, Ordering::Relaxed);
                self.ranged_snap[4].store(ranged[1].1 as u64, Ordering::Relaxed);
                self.ranged_snap[5].store(ranged[1].2, Ordering::Relaxed);
                self.ranged_seq.store(seq + 2, Ordering::Release);
            }
        }
        bytes
    }

    /// [`Shadow::take`] of `runs` (from, to, known), on several threads if
    /// they are long: the big heap's copy has some 4 MB of them in each of
    /// 14 refreshes a frame, on one thread while the others had nothing.
    fn take_all(&self, runs: Vec<(usize, usize, bool)>, hot: bool) -> usize {
        let mt = crate::safecopy::copies_mt();
        let long = if mt { 256 << 10 } else { LONG_REFRESH };
        let bytes = runs.iter().map(|r| r.1 - r.0).sum();
        if bytes < long || !crate::watch::light() {
            for (from, to, known) in runs {
                probe::measure(if known { Phase::Known } else { Phase::Untracked }, to-from, || self.take(from, to, known, hot));
            }
            return bytes;
        }
        let part_bytes = if mt {
            (bytes / (wide_threads().max(1) * 4)).clamp(PAGE, 256 << 10).next_multiple_of(PAGE)
        } else {
            256 << 10
        };
        let mut parts = Vec::with_capacity(bytes / part_bytes + runs.len());
        for (from, to, known) in runs {
            let mut at = from;
            while at < to {
                // Whole pages to a part.
                let next = ((at / PAGE) * PAGE + part_bytes).min(to);
                parts.push((at, next, known));
                at = next;
            }
        }
        let this = std::ptr::from_ref(self) as usize;
        let n = parts.len();
        let totals = probe::active().then(|| Arc::new(Mutex::new(probe::Stats::default())));
        let worker = totals.clone();
        let part = move |i: usize| {
            // SAFETY: `wide_each` and `wide_long` return when every part is
            // done, before the borrow of `self` ends. The parts lie apart.
            let this = unsafe { &*(this as *const Shadow) };
            let (from, to, known) = parts[i];
            if let Some(totals) = &worker {
                let (_, stats) = probe::collect(|| probe::measure(if known { Phase::Known } else { Phase::Untracked }, to-from, || this.take(from, to, known, hot)));
                totals.lock().unwrap().merge(stats);
            } else { this.take(from, to, known, hot); }
        };
        // (`VICTORY_REFRESH_SPLIT_LONG`: the same parts, where every kept
        // thread looks between two pieces of its own work.)
        if split_long() {
            #[cfg(test)]
            LONG_COPIES.lock().unwrap_or_else(|e| e.into_inner()).push(self.id);
            wide_long(n, part);
        } else {
            wide_each(n, part);
        }
        if let Some(totals) = totals { totals.lock().unwrap().include(); }
        bytes
    }

    /// What shaders wrote in `[from, to)` (offsets) was put into title memory.
    fn note_landing(&self, from: usize, to: usize) {
        let first = self.start as usize / KERNEL_PAGE;
        let pages = (self.start as usize + from) / KERNEL_PAGE - first..(self.start as usize + to).div_ceil(KERNEL_PAGE) - first;
        let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
        if bits.is_empty() {
            let all = (self.start + self.len).div_ceil(KERNEL_PAGE as u64) as usize - first;
            bits.resize(all.div_ceil(64), 0);
        }
        for page in pages {
            bits[page / 64] |= 1 << (page % 64);
        }
        self.landing.store(true, Ordering::Release);
    }

    /// [`Shadow::take`] of `[from, to)`, which the copy held before and which
    /// is written since: where it may be only the landing that wrote it, the
    /// 4 KiB that title memory and the CPU's side have alike are left as they
    /// are, and nothing of them is sent ([`land_echo`]).
    fn take_landed(&self, from: usize, to: usize, hot: bool) -> usize {
        if self.mirrorless() {
            return self.copy(from, to);
        }
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let first = start / KERNEL_PAGE;
        // Runs of pages noted, and not noted (any more).
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        {
            let mut bits = probe::measure(Phase::LandingLock, 0, || self.landings.lock()).unwrap_or_else(|e| e.into_inner());
            let mut at = from;
            while at < to {
                let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                let page = at / KERNEL_PAGE - first;
                let noted = bits.get(page / 64).is_some_and(|word| word >> (page % 64) & 1 != 0);
                // (A page looked at in part is looked at again.)
                if noted && next - at == KERNEL_PAGE {
                    bits[page / 64] &= !(1 << (page % 64));
                }
                match runs.last_mut() {
                    Some(last) if last.2 == noted && next - last.0 <= PAGE => last.1 = next,
                    _ => runs.push((at, next, noted)),
                }
                at = next;
            }
        }
        // ([`shadow_hot`]: what changed, and the counts, noted once.)
        let mut dirty_runs: Vec<(usize, usize)> = Vec::new();
        let (mut echo_same, mut echo_diff) = (0u64, 0u64);
        let batch_notes = hot || crate::safecopy::fast_copies() || crate::safecopy::copies_mt();
        let subpage = skin_order_on();
        TITLE.with_borrow_mut(|title| {
            thread_local! {
                static LAND_RUNS: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            for (from, to, noted) in runs {
                if !noted {
                    self.copy(from, to);
                    continue;
                }
                title.resize(to - from, 0);
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, to - from, false);
                let mut at = from;
                while at < to {
                    let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                    let title = &title[at - from..next - from];
                    // SAFETY: inside the mapping of the copy's CPU side, which
                    // nothing else reads or writes there: no shader's range
                    // holds it, and the parts of a refresh lie apart.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), next - at) };
                    if subpage {
                        // `VICTORY_SKIN_ORDER=1`: send ONLY exact differing 4-byte
                        // word runs (`word_runs_into`), never the whole 4 KiB page
                        // (which would clobber neighbouring GPU-written skinning
                        // bytes in the same 4 KiB page).
                        LAND_RUNS.with_borrow_mut(|word_runs| {
                            word_runs_into(at, held, title, word_runs);
                            if word_runs.is_empty() {
                                echo_same += (next - at) as u64;
                            } else {
                                let base = at - start;
                                let mut diff_bytes = 0u64;
                                for &(a, len) in word_runs.iter() {
                                    held[a..a + len].copy_from_slice(&title[a..a + len]);
                                    diff_bytes += len as u64;
                                    let (lo, hi) = (base + a, base + a + len);
                                    match dirty_runs.last_mut() {
                                        Some((_, end)) if *end == lo => *end = hi,
                                        _ => dirty_runs.push((lo, hi)),
                                    }
                                }
                                echo_diff += diff_bytes;
                                echo_same += ((next - at) as u64).saturating_sub(diff_bytes);
                            }
                        });
                    } else if batch_notes {
                        if title == held {
                            echo_same += (next - at) as u64;
                        } else {
                            echo_diff += (next - at) as u64;
                            held.copy_from_slice(title);
                            let (lo, hi) = (at - start, next - start);
                            match dirty_runs.last_mut() {
                                Some((_, end)) if *end == lo => *end = hi,
                                _ => dirty_runs.push((lo, hi)),
                            }
                        }
                    } else if title == held {
                        ECHO[0].fetch_add((next - at) as u64, Ordering::Relaxed);
                    } else {
                        ECHO[1].fetch_add((next - at) as u64, Ordering::Relaxed);
                        echo_diff += (next - at) as u64;
                        held.copy_from_slice(title);
                        self.changed(at - start, next - start);
                        self.card_changed(at - start, next - start);
                    }
                    at = next;
                }
            }
        });
        if echo_same != 0 {
            ECHO[0].fetch_add(echo_same, Ordering::Relaxed);
        }
        if echo_diff != 0 {
            if subpage || batch_notes {
                ECHO[1].fetch_add(echo_diff, Ordering::Relaxed);
            }
            if crate::card_owner::on() && self.card.is_some() && self.written() {
                self.owner
                    .note_cpu_write_after_gpu(crate::card_owner::DemoteReason::InteriorCpuWrite);
            }
        }
        if !dirty_runs.is_empty() {
            self.changed_runs(dirty_runs.iter().copied());
            self.card_changed_runs(dirty_runs.into_iter());
        }
        to - from
    }

    /// Copies title memory `[from, to)` (inside the buffer) into the copy;
    /// `known`: the copy held it before ([`send_changed`]).
    fn take(&self, from: usize, to: usize, known: bool, hot: bool) -> usize {
        if self.mirrorless() {
            return self.copy(from, to);
        }
        thread_local! {
            /// A page of title memory, as read.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let written_card = skin_order_on() && self.written.load(Ordering::Acquire);
        let Some(card) = self
            .card
            .as_ref()
            .filter(|_| self.changes_only.load(Ordering::Relaxed) || send_changed() || written_card)
        else {
            if known && self.card.is_some() && self.landing.load(Ordering::Acquire) && land_echo() && !crate::host::upcheck::on() {
                return self.take_landed(from, to, hot);
            }
            return self.copy(from, to);
        };
        let whole = !known && card.before.get().is_none() && !written_card;
        let start = self.start as usize;
        if hot || crate::safecopy::fast_copies() || crate::safecopy::copies_mt() {
            return self.take_hot(from, to, whole);
        }
        let fast = crate::host::fast_alloc();
        TITLE.with_borrow_mut(|title| {
            thread_local! {
                static RUNS: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            title.resize(PAGE, 0);
            let mut at = from;
            while at < to {
                let n = (PAGE - at % PAGE).min(to - at);
                let title = &mut title[..n];
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                // SAFETY: inside the mapping of the copy's CPU side, which
                // nothing else reads or writes there (the card copies from
                // it): no shader's range holds it, and the parts of a
                // refresh lie apart.
                let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), n) };
                let was = crate::host::upcheck::on().then(|| held.to_vec());
                let apply = |held: &mut [u8], runs: &[(usize, usize)]| {
                    for &(a, len) in runs {
                        held[a..a + len].copy_from_slice(&title[a..a + len]);
                        self.changed(at - start + a, at - start + a + len);
                    }
                    self.card_changed_runs(runs.iter().map(|&(a, len)| (at - start + a, at - start + a + len)));
                    if let Some(was) = was {
                        crate::host::upcheck::note(self.id, at - start, &was, held);
                    }
                    SEND[0].fetch_add(n as u64, Ordering::Relaxed);
                    if runs.is_empty() {
                        SEND[1].fetch_add(n as u64, Ordering::Relaxed);
                    }
                    SEND[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
                    SEND[3].fetch_add(runs.len() as u64, Ordering::Relaxed);
                };
                if fast {
                    RUNS.with_borrow_mut(|runs| {
                        if whole {
                            runs.clear();
                            runs.push((0, n));
                        } else {
                            word_runs_into(at, held, title, runs);
                        }
                        apply(held, runs);
                    });
                } else {
                    let runs = if whole { vec![(0, n)] } else { word_runs(at, held, title) };
                    apply(held, &runs);
                }
                at += n;
            }
        });
        to - from
    }

    /// [`Shadow::take`] past its choice of how, with [`shadow_hot`] on
    /// (`whole`: all of it goes up): the same bytes copied and the same
    /// ranges noted, but what changed is marked, and `SEND` counted, once for
    /// the call (one `kept` and one `dirty` lock) and not once a page.
    fn take_hot(&self, from: usize, to: usize, whole: bool) -> usize {
        if self.mirrorless() {
            return self.copy(from, to);
        }
        thread_local! {
            /// A page of title memory, as read.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let upcheck = crate::host::upcheck::on();
        let (mut send_total, mut send_unchanged, mut send_bytes, mut send_runs) = (0u64, 0u64, 0u64, 0u64);
        let mut all_runs: Vec<(usize, usize)> = Vec::new();
        let fast = crate::host::fast_alloc();
        TITLE.with_borrow_mut(|title| {
            thread_local! {
                static RUNS: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            title.resize(PAGE, 0);
            let mut at = from;
            while at < to {
                let n = (PAGE - at % PAGE).min(to - at);
                let title = &mut title[..n];
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                // SAFETY: as in `take`: inside the mapping of the copy's CPU
                // side, which nothing else reads or writes there (the card
                // copies from it): no shader's range holds it, and the parts
                // of a refresh lie apart.
                let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), n) };
                let was = upcheck.then(|| held.to_vec());
                if whole {
                    held.copy_from_slice(title);
                    send_bytes += n as u64;
                    send_runs += 1;
                } else if fast {
                    RUNS.with_borrow_mut(|runs| {
                        word_runs_into(at, held, title, runs);
                        if runs.is_empty() {
                            send_unchanged += n as u64;
                        } else {
                            send_runs += runs.len() as u64;
                            let base = at - start;
                            for &(a, len) in runs.iter() {
                                held[a..a + len].copy_from_slice(&title[a..a + len]);
                                send_bytes += len as u64;
                                all_runs.push((base + a, base + a + len));
                            }
                        }
                    });
                } else {
                    let runs = word_runs(at, held, title);
                    if runs.is_empty() {
                        send_unchanged += n as u64;
                    } else {
                        send_runs += runs.len() as u64;
                        let base = at - start;
                        for (a, len) in runs {
                            held[a..a + len].copy_from_slice(&title[a..a + len]);
                            send_bytes += len as u64;
                            all_runs.push((base + a, base + a + len));
                        }
                    }
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at - start, &was, held);
                }
                send_total += n as u64;
                at += n;
            }
        });
        if whole {
            self.changed(from - start, to - start);
            self.card_changed(from - start, to - start);
        } else if !all_runs.is_empty() {
            self.changed_runs(all_runs.iter().copied());
            self.card_changed_runs(all_runs.into_iter());
        }
        for (i, add) in [send_total, send_unchanged, send_bytes, send_runs].into_iter().enumerate() {
            if add != 0 {
                SEND[i].fetch_add(add, Ordering::Relaxed);
            }
        }
        to - from
    }

    /// [`Shadow::changed`] of each of `runs` (in order, as they come), the
    /// lock of the kept snapshot taken once ([`shadow_hot`]).
    fn changed_runs(&self, runs: impl IntoIterator<Item = (usize, usize)>) {
        if !keeps() {
            return;
        }
        let mut runs = runs.into_iter().filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for (from, to) in runs {
            for piece in self.pieces(from, to) {
                kept.0[piece] = false;
            }
        }
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if self.mirrorless() {
            // [`no_mirror`]: no committed CPU mirror; `host::send::take` reads
            // `[from, to)` directly from title memory into the send upload buffer.
            self.changed(from - start, to - start);
            self.card_changed(from - start, to - start);
            return to - from;
        }
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        if self.card.is_some() && from < to && crate::host::upcheck::on() {
            for_pieces_of(from - start, to - start, |a, b| {
                let was = self.card_held(a, b - a);
                // SAFETY: inside the mapping, as above.
                crate::host::copy_mapped(unsafe { self.data.add(a) }, (start + a) as *const u8, b - a, false);
                crate::host::upcheck::note(self.id, a, &was, &self.card_held(a, b - a));
            });
        } else {
            // `VICTORY_REFRESH_SPLIT`: a sample of the blocks read aside
            // before the copy, compared after it; only read.
            // SAFETY: `[from, to)` of the copy is inside the mapping, as
            // above, and only this thread writes it, by the copy below.
            // Not for a copy in card memory the CPU maps (`mapped`: windows
            // there, `VICTORY_WC_BAR` buffers): reading it aside would cross
            // the bus, milliseconds a copy (review of the split, finding 1).
            // (The switch first: off, it is the one look here.)
            let aside = if !crate::refresh_split::on() || self.mapped {
                None
            } else {
                unsafe { crate::refresh_split::aside(at.cast_const(), from, to) }
            };
            crate::host::copy_mapped(at, from as *const u8, to - from, false);
            if let Some(aside) = aside {
                // SAFETY: as above; the copy is done.
                unsafe { aside.compare() };
            }
        }
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        if crate::card_owner::on() && self.card.is_some() {
            self.owner.note_first_upload();
        }
        to - from
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// [`no_mirror`]: whether this copy's CPU side is [`CardCpu::Lazy`].
    #[inline]
    pub(crate) fn is_lazy_mirror(&self) -> bool {
        self.card.as_ref().is_some_and(|c| c.staging.is_lazy())
    }

    /// [`no_mirror`]: whether the copy currently keeps no committed CPU mirror
    /// (sends read directly from title memory).
    #[inline]
    pub(crate) fn mirrorless(&self) -> bool {
        self.card.as_ref().is_some_and(|c| c.nomirror.off.load(Ordering::Acquire))
    }

    /// [`no_mirror`]: shared guard preventing a concurrent `revive_mirror` or
    /// `release_mirror` from committing/decommitting `self.data` while a
    /// refresh, send, merge, or landing reads it. Zero overhead when
    /// `VICTORY_NO_MIRROR` is unset.
    #[inline]
    pub(crate) fn mirror_read_guard(&self) -> Option<std::sync::RwLockReadGuard<'_, ()>> {
        if self.card.as_ref().is_some_and(|c| c.staging.is_lazy()) {
            Some(self.mirror_lock.read().unwrap_or_else(|e| e.into_inner()))
        } else {
            None
        }
    }

    /// Reads `[at, at + n)` of the CPU side into `to`: directly from title
    /// memory if mirrorless (`VICTORY_NO_MIRROR=1`), else from `self.data`.
    ///
    /// # Safety
    /// `[at, at + n)` lies inside the copy, `to` has room for `n` bytes, and
    /// if the copy uses [`CardCpu::Lazy`] the caller holds [`Self::mirror_read_guard`].
    pub(crate) unsafe fn read_side(&self, at: usize, to: *mut u8, n: usize) {
        if self.mirrorless() {
            crate::host::copy_mapped(to, (self.start as usize + at) as *const u8, n, false);
        } else {
            // SAFETY: the caller's.
            unsafe { std::ptr::copy_nonoverlapping(self.data.add(at).cast_const(), to, n) };
        }
    }

    /// Shaders were declared to write this copy (or a placed copy / store-keeping
    /// needs its CPU mirror). With `VICTORY_NO_MIRROR=1`, notes the frame and
    /// commits/populates the lazy CPU mirror if it is currently off.
    pub(crate) fn note_shader_write(&self) {
        let Some(card) = &self.card else {
            return;
        };
        if !card.staging.is_lazy() {
            return;
        }
        let cur = crate::frame::current().max(1);
        // Fast read-only path: when already recorded for this frame and committed,
        // skip `SeqCst` atomic writes to avoid cross-core cacheline bouncing across
        // 12 recording workers. Monotonic `fetch_max` preserves linearizability with
        // `release_mirror_lazy`'s `wrote != old_wrote` check.
        if card.nomirror.wrote.load(Ordering::Acquire) >= cur && !card.nomirror.off.load(Ordering::Acquire) {
            return;
        }
        card.nomirror.wrote.fetch_max(cur, Ordering::SeqCst);
        if card.nomirror.off.load(Ordering::SeqCst) {
            self.revive_mirror();
        }
    }

    /// Commits a lazy CPU mirror on demand, populates it from title memory,
    /// forgets stale page stamps, clears `nomirror.off`, and marks `[0, len)`
    /// dirty so the card side receives the baseline before the writing
    /// submission runs. Reclaims spares and retries once on commit OOM; fails
    /// loudly rather than silently dropping GPU shader writebacks.
    fn revive_mirror(&self) {
        let Some(card) = &self.card else {
            return;
        };
        if !card.staging.is_lazy() {
            return;
        }
        let _lock = self.mirror_lock.write().unwrap_or_else(|e| e.into_inner());
        if !card.nomirror.off.load(Ordering::SeqCst) {
            return;
        }
        if !card.staging.commit() {
            let _ = crate::host::reclaim_for_commit();
            if !card.staging.commit() {
                crate::host::fail(format_args!(
                    "VICTORY_NO_MIRROR: failed to commit lazy CPU mirror ({:#x}+{}, {} bytes) after reclaiming spares",
                    self.start, self.len, card.size
                ));
            }
        }
        let len = self.len as usize;
        crate::host::copy_mapped(self.data, self.start as *const u8, len, false);
        self.forget_taken();
        card.nomirror.off.store(false, Ordering::SeqCst);
        NO_MIRROR_NOW.fetch_sub(card.size, Ordering::Relaxed);
        NO_MIRROR_STATS[2].fetch_add(1, Ordering::Relaxed);
        NO_MIRROR_STATS[3].fetch_add(card.size, Ordering::Relaxed);
        card.nomirror.revived.fetch_add(1, Ordering::Relaxed);
        self.changed(0, len);
        self.card_changed(0, len);
    }

    /// Decommits a lazy CPU mirror once no shader has written it for
    /// `idle_frames` frames and nothing is pending, merging, or dirty.
    /// Uses non-blocking `mirror_lock.try_write()` so the off-thread sweeper
    /// never blocks `victory-submit` or recording workers on Windows'
    /// writer-preferring SRWLock. Returns `Some(freed_bytes)` on decommit.
    fn release_mirror_lazy(&self, frame: u64, idle_frames: u64) -> Option<u64> {
        let card = self.card.as_ref()?;
        if self.place.is_some()
            || self.mapped
            || !card.staging.is_lazy()
            || card.nomirror.off.load(Ordering::Relaxed)
            || card.nomirror.revived.load(Ordering::Relaxed) >= NO_MIRROR_REVIVALS
            || card.nomirror.unmapped_land.load(Ordering::Acquire)
            || self.changes_only.load(Ordering::Relaxed)
        {
            return None;
        }
        let wrote = card.nomirror.wrote.load(Ordering::SeqCst);
        // Active landings are excluded by `has_pending` + `merging.try_write()`
        // below; `self.landing` is a permanent echo-filter latch, NOT an
        // in-flight indicator, so it must NOT block idle decommit!
        if frame < wrote.saturating_add(idle_frames) || self.has_pending.load(Ordering::Acquire) {
            return None;
        }
        let Ok(_lock) = self.mirror_lock.try_write() else {
            return None;
        };
        if card.nomirror.off.load(Ordering::SeqCst)
            || card.nomirror.unmapped_land.load(Ordering::Acquire)
            || self.has_pending.load(Ordering::Acquire)
            || self.changes_only.load(Ordering::Relaxed)
        {
            return None;
        }
        // Non-blocking check that no landing or merge is active on `self.data`.
        let Ok(_merging) = self.merging.try_write() else {
            return None;
        };
        // Skip if dirty ranges are queued to be sent from `self.data`.
        if let Ok(dirty) = card.dirty.try_lock() {
            if !dirty.is_empty() {
                return None;
            }
        } else {
            return None;
        }
        card.nomirror.off.store(true, Ordering::SeqCst);
        // A concurrent shader write either saw `off == true` and waits on
        // `mirror_lock`, or stored a newer `wrote` before we stored `off`.
        if card.nomirror.wrote.load(Ordering::SeqCst) != wrote {
            card.nomirror.off.store(false, Ordering::SeqCst);
            return None;
        }
        self.forget_taken();
        // Reset stale landing echo bits so a future revival starts clean.
        if let Ok(mut bits) = self.landings.try_lock() {
            bits.clear();
            self.landing.store(false, Ordering::Release);
        }
        card.staging.decommit();
        NO_MIRROR_NOW.fetch_add(card.size, Ordering::Relaxed);
        NO_MIRROR_STATS[0].fetch_add(1, Ordering::Relaxed);
        NO_MIRROR_STATS[1].fetch_add(card.size, Ordering::Relaxed);
        Some(card.size)
    }

    /// Resets per-page and whole-range copy stamps so the next refresh copies
    /// (and sends) every accessed range again. Caller holds `mirror_lock.write()`.
    fn forget_taken(&self) {
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        copied.fill(0);
        let mut ranged = self.ranged.lock().unwrap_or_else(|e| e.into_inner());
        *ranged = Default::default();
    }

    /// Shaders store in it what is not declared: from here on only the dwords
    /// the title changes go up ([`by_address`]).
    pub(crate) fn keep_stores(&self) {
        self.changes_only.store(true, Ordering::Relaxed);
        if self.mirrorless() {
            self.revive_mirror();
        }
    }

    /// Offsets `[from, to)` go up again whole, as the CPU's side has them.
    pub(crate) fn resend(&self, from: usize, to: usize) {
        self.card_changed(from, to);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        self.card_changed_runs(std::iter::once((from, to)));
    }

    /// [`Shadow::card_changed`] of each of `runs`.
    fn card_changed_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        let Some(card) = &self.card else {
            return;
        };
        let mut runs = runs.filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut dirty = probe::measure(Phase::DirtyLock, 0, || card.dirty.lock()).unwrap_or_else(|e| e.into_inner());
        push_dirty_runs(&mut dirty, runs);
        // (Under the lock: what takes the list sees it or finds it set.)
        if !card.touched.swap(true, Ordering::AcqRel)
            && let Some(me) = card.me.get()
        {
            probe::measure(Phase::TouchedLock, 0, || TOUCHED.lock()).unwrap_or_else(|e| e.into_inner()).push(me.clone());
        }
    }

    /// Whether shaders were ever declared to write it.
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// `bytes` were put into title memory at `address`, and the submission
    /// being prepared copies the same to the copy at that copy's place in its
    /// list: the reference (the CPU's side of a copy in the card's memory, the
    /// snapshot) takes them and nothing is sent. What the card makes of them
    /// is then what differs from them when the submission has run. The range
    /// is declared written by it, and its sends are taken.
    pub(crate) fn placed_copy(&self, address: usize, bytes: &[u8]) {
        let (from, to) = self.inside(address, bytes.len());
        if from >= to || self.place.is_some() {
            return;
        }
        if crate::card_owner::on() && self.card.is_some() && self.owner.is_gpu_only_or_probe() {
            return;
        }
        if self.card.is_some() && self.mirrorless() {
            // Normally revived before `card_take` in `Host::submit`; guard
            // standalone/test callers too.
            self.note_shader_write();
        }
        let bytes = &bytes[self.start as usize + from - address..][..to - from];
        let _mirror = self.mirror_read_guard();
        let _merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
        if self.card.is_some() {
            if self.mirrorless() {
                return;
            }
            // SAFETY: inside the mapping of the CPU's side, in a range no
            // refresh writes; the locks keep landing and decommit out.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(from), bytes.len()) };
        } else if let Some(snapshot) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            // SAFETY: the snapshot's allocation holds the copy's length.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), snapshot.as_mut_ptr().add(from), bytes.len()) };
        }
        self.changed(from, to);
    }

    /// Of a copy in the card's memory: where its CPU side is.
    pub(crate) fn card_data(&self) -> *const u8 {
        self.data
    }

    /// Diagnostics: of a copy in the card's memory, what its CPU side holds
    /// at offsets `[at, at + len)` (cut to the copy).
    pub(crate) fn card_held(&self, at: usize, len: usize) -> Vec<u8> {
        let to = (at + len).min(self.len as usize);
        if self.card.is_none() || at >= to {
            return Vec::new();
        }
        let _mirror = self.mirror_read_guard();
        if self.mirrorless() {
            let mut out = vec![0u8; to - at];
            crate::host::copy_mapped(out.as_mut_ptr(), (self.start as usize + at) as *const u8, to - at, false);
            return out;
        }
        // SAFETY: inside the mapping; the caller holds the submission lock,
        // under which it is written but for what is being landed.
        unsafe { std::slice::from_raw_parts(self.data.add(at).cast_const(), to - at) }.to_vec()
    }

    /// Diagnostics: the offsets whose bytes have not gone to the card's side
    /// yet.
    pub(crate) fn card_dirty_now(&self) -> Vec<(usize, usize)> {
        self.card.as_ref().map_or_else(Vec::new, |c| c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// Of a copy in the card's memory: the CPU's side D3D12 resource if shared
    /// (`None` for [`CardCpu::Lazy`]), the card side's hashes from before if
    /// made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(Option<&ID3D12Resource>, Option<&ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.get().map(|(b, _)| b);
        Some((card.staging.shared(), before, card.size))
    }

    /// Lock-free check for whether this card copy has its hash-comparison
    /// `before` buffer created.
    #[inline]
    pub(crate) fn card_has_before(&self) -> bool {
        self.card.as_ref().is_some_and(|c| c.before.get().is_some())
    }

    /// Lock-free cached GPU virtual address of this card copy's `before`
    /// hash buffer, if created.
    #[inline]
    pub(crate) fn card_before_gpu(&self) -> Option<u64> {
        self.card.as_ref()?.before.get().map(|&(_, gpu)| gpu)
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    ///
    /// `apart` is called when the twin is made and before it is the copy's,
    /// and what it gives is kept until it is: the caller's lock against
    /// whoever asks [`Shadow::card_has_before`] or [`Shadow::card_before_gpu`]
    /// more than once and must get one answer (a record of what goes up to
    /// the card, `host::sender::hashes_apart`). Not called for a copy that
    /// has its twin, nor while the twin is being made.
    pub(crate) fn card_make_before<G>(&self, apart: impl FnOnce() -> G, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        // Normally revived before `card_dirty` in `Host::card_take`; guard
        // direct/test callers too.
        self.note_shader_write();
        if card.before.get().is_some() {
            return false;
        }
        let _lock = card.before_lock.lock().unwrap_or_else(|e| e.into_inner());
        if card.before.get().is_some() {
            return false;
        }
        let Some(buf) = make(card.size) else {
            return false;
        };
        // SAFETY: `buf` is a live D3D12 buffer created by `make`.
        let gpu = unsafe { buf.GetGPUVirtualAddress() };
        let _apart = apart();
        let _ = card.before.set((buf, gpu));
        CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        true
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The piece that holds offset `at`.
    pub(crate) fn card_piece_of(&self, at: usize) -> u32 {
        self.pieces(at, at + 1).start as u32
    }

    /// The offsets the compare on the card hashes of a piece: what lies of
    /// it in the card's buffer (which may be longer than the copy), widened
    /// to 16 bytes.
    pub(crate) fn card_hashed(&self, piece: u32) -> (usize, usize) {
        let size = self.card_hash_size() as usize;
        card_hashed_of(self.start as usize, size, piece as usize)
    }

    /// The bytes of the copy the card's hashes cover: the title buffer's own,
    /// rounded up to the hash's 16-byte step. The card's buffer is the title
    /// buffer rounded up to 64 KiB, of which a title buffer of 288 bytes can
    /// give nothing back but those (after fxceless c36971b2).
    /// `VICTORY_CARD_HASH_LEN=0`: the whole buffer.
    pub(crate) fn card_hash_size(&self) -> u64 {
        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref().map_or(self.len, |c| c.size);
        if *OWN.get_or_init(|| std::env::var_os("VICTORY_CARD_HASH_LEN").is_none_or(|v| v != "0")) {
            self.len.next_multiple_of(16).min(size)
        } else {
            size
        }
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let owner_t0 = crate::card_owner::on().then(std::time::Instant::now);
        let _mirror = self.mirror_read_guard();
        if self.mirrorless() {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            // Fetched (the compare found the piece differing, or it was not
            // compared) and the same as the CPU's side: the CPU's side was
            // given these bytes another way (a placed copy puts them in title
            // memory and the CPU's side while the card's copy is written by
            // the title's own list), and the card's hashes may still be of the
            // bytes before. They are hashed anew on the card ahead of the next
            // submission's lists, nothing sent up (`same_rehash`); else a
            // shader that writes the old bytes back compares equal to those
            // hashes and title memory keeps these.
            // Only pieces whose hashed bytes all lie in this stretch: of a
            // piece fetched in part, the rest may hold a shader write not yet
            // landed, which a new hash would hide (such a piece keeps its
            // hash, as before).
            if same_rehash()
                && let Some(me) = self.card.as_ref().and_then(|card| card.me.get())
            {
                let (end, len) = (at + gpu.len(), self.len as usize);
                let span = self.card_run(at, end);
                let whole: Vec<(usize, usize)> = (span.first..span.first + span.pieces)
                    .map(|piece| self.card_hashed(piece))
                    .map(|(lo, hi)| (lo, hi.min(len)))
                    .filter(|&(lo, hi)| lo >= at && hi <= end && lo < hi)
                    .collect();
                if !whole.is_empty() {
                    SAME_REHASHED.fetch_add(whole.len() as u64, Ordering::Relaxed);
                    let mut queue = REHASH_ONLY.lock().unwrap_or_else(|e| e.into_inner());
                    queue.extend(whole.into_iter().map(|(lo, hi)| (me.clone(), lo, hi)));
                }
            }
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        if crate::card_owner::on() && self.owner.is_ro_probe() {
            self.owner.note_ro_dirty();
        }
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's. (Title wins,
            // `VICTORY_LAND_TITLE_WINS=1`: and only where the title left the
            // byte as it was before the submission, as `copy_back` does.)
            let was = title.clone();
            crate::land_clash::look(crate::land_clash::Path::CardMerge, start + at, gpu, old, title, (self.start, self.len));
            if card_merge_bytes_with_wins(gpu, old, title, self.title_wins_at(start + at, n)) {
                written = put_changed(start + at, &was, title);
                if written > 0 {
                    self.check_gpu_ro_merge(start + at, was.len(), "card_merge");
                }
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
            card.nomirror.unmapped_land.store(true, Ordering::Release);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        if let Some(t0) = owner_t0 {
            crate::card_owner::note_active_land_ns(t0.elapsed().as_nanos() as u64, written as u64);
        }
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let owner_t0 = crate::card_owner::on().then(std::time::Instant::now);
        let _mirror = self.mirror_read_guard();
        if self.mirrorless() {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        if crate::card_owner::on() && self.owner.is_ro_probe() {
            self.owner.note_ro_dirty();
        }
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < at + n && b > at).collect();
            sent.near(fetched_after, at, at + n, &mut skip);
            skip
        };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::remap_wait::read_title((start + at) as *const u8, title);
        let was = title.clone();
        let mut changed = false;
        let mut kept: Vec<(usize, usize)> = Vec::new();
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            if mapped {
                crate::land_clash::look(crate::land_clash::Path::CardMergeRelay, start + at + a, &gpu[a..b], &held[a..b], &title[a..b], (self.start, self.len));
            }
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then (so the
            // CPU's side keeps title bytes only where it is mapped).
            let wins = self.title_wins_at(start + at + a, b - a);
            let (part_changed, part_kept) = merge_piece_keep_with_wins(&gpu[a..b], &mut held[a..b], &mut title[a..b], mapped, wins);
            changed |= part_changed;
            if part_kept {
                // Push ONLY exact differing runs (`held != gpu`), never the whole
                // slice (which would overwrite later flights' GPU writes in VRAM).
                let (g_part, h_part) = (&gpu[a..b], &held[a..b]);
                let mut idx = 0usize;
                while idx < g_part.len() {
                    if h_part[idx] == g_part[idx] {
                        idx += 1;
                        continue;
                    }
                    let start_run = idx;
                    idx += 1;
                    while idx < g_part.len() && h_part[idx] != g_part[idx] {
                        idx += 1;
                    }
                    kept.push((at + a + start_run, at + a + idx));
                }
            }
        }
        if !mapped {
            card.nomirror.unmapped_land.store(true, Ordering::Release);
        }
        // Title wins: the CPU's side took the title's bytes where they were
        // kept; they go up to the card, as card_merge's do (and later merges
        // leave them out while they are to go up).
        self.card_changed_runs(kept.into_iter());
        if !mapped || !changed {
            return 0;
        }
        let put = put_changed(start + at, &was, title);
        if put > 0 {
            self.check_gpu_ro_merge(start + at, was.len(), "card_merge_relay");
        }
        if let Some(t0) = owner_t0 {
            crate::card_owner::note_active_land_ns(t0.elapsed().as_nanos() as u64, put as u64);
        }
        put
    }
}

/// For tests: copies with no host buffer behind them.
#[cfg(test)]
impl Shadow {
    /// A copy at `data` of title memory `[start, start + len)`, with a card
    /// side if `card`. It is never let go: there is no buffer to release.
    pub(crate) fn unbacked(start: u64, data: *mut u8, len: u64, card: bool) -> Arc<Shadow> {
        // SAFETY: an interface pointer nothing calls.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = Shadow::new(none(), data, 0, start, len);
        if card {
            let size = len.next_multiple_of(PIECE as u64);
            shadow.card = Some(Card {
                staging: CardCpu::Shared { buffer: none(), size },
                before: std::sync::OnceLock::new(),
                before_lock: Mutex::new(()),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                me: std::sync::OnceLock::new(),
                size,
                nomirror: NoMirror::default(),
            });
            shadow.owner.init_card(len, false, 0);
        }
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    /// What shaders wrote goes into title memory ([`put_changed`]).
    pub(crate) fn put(at: usize, title: &[u8], merged: &[u8]) {
        put_changed(at, title, merged);
    }

    /// What is to go up to the card, noted as sent with `number`, as
    /// [`card_dirty`] does; notes of sends up to `merged` go.
    pub(crate) fn send_up(&self, number: u64, merged: u64) -> Vec<(usize, usize)> {
        let card = self.card.as_ref().unwrap();
        let mut dirty = card.dirty.lock().unwrap();
        let ranges = std::mem::take(&mut *dirty);
        let mut sent = card.sent.lock().unwrap();
        sent.forget(merged);
        sent.note(number, ranges.clone());
        ranges
    }

    /// What is to go up to the card, taken.
    pub(crate) fn take_dirty(&self) -> Vec<(usize, usize)> {
        std::mem::take(&mut *self.card.as_ref().unwrap().dirty.lock().unwrap())
    }
}

impl Shadow {
    /// [`Shadow::card_merge_relay`] of several pieces, each within one
    /// 64 KiB block of title memory: from and to (offsets in the copy), and
    /// where the fetched bytes are. On any thread: several may land pieces
    /// of one copy, no two the same bytes. Returns the bytes put into title
    /// memory.
    ///
    /// What is left out is as there, asked once for all of them: the notes
    /// of bytes that went up (or are to go up) behind the fetch only move
    /// from `dirty` to `sent`, with a later number, and grow only by
    /// [`Shadow::merge_under_writes`], which the lock held here keeps out.
    ///
    /// # Safety
    /// The third of each piece is the address of its bytes, which stay as
    /// they are during the call.
    pub(crate) unsafe fn land_card(&self, pieces: &[(usize, usize, usize)], fetched_after: u64, notes: &mut crate::land::Notes) -> u64 {
        let Some(card) = &self.card else {
            return 0;
        };
        let owner_t0 = crate::card_owner::on().then(std::time::Instant::now);
        let waiting = std::time::Instant::now();
        let _mirror = self.mirror_read_guard();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        if self.mirrorless() {
            return 0;
        }
        let (from, to) = pieces.iter().fold((usize::MAX, 0), |(a, b), p| (a.min(p.0), b.max(p.1)));
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < to && b > from).collect();
            sent.near(fetched_after, from, to, &mut skip);
            skip
        };
        let skip = if skip.is_empty() {
            skip
        } else if crate::host::compare_fetch_fast() {
            joined_fast(skip)
        } else {
            joined(skip)
        };
        let mut parts: Vec<(usize, usize)> = Vec::new();
        let mut put = 0;
        for &(lo, hi, now) in pieces {
            if lo >= hi || hi > self.len as usize {
                continue;
            }
            let slice: &[(usize, usize)] = if skip.is_empty() {
                &[(0, hi - lo)]
            } else {
                outside_sorted_into(lo, hi, &skip, &mut parts);
                &parts
            };
            // SAFETY: inside the mapping (checked above), in a range
            // declared and not done with, which no refresh writes; the
            // title's bytes are kept out by the lock; the caller's.
            // Where title memory is not mapped the CPU's side keeps what
            // the card wrote, as before.
            let merged =
                unsafe { crate::land::piece(self.start as usize + lo, now as *const u8, self.data.add(lo), slice, true, notes, self) };
            if notes.unmapped_taken {
                notes.unmapped_taken = false;
                card.nomirror.unmapped_land.store(true, Ordering::Release);
            }
            self.walls_merged(hi - lo, merged as usize);
            if !notes.kept.is_empty() {
                // Title wins: the CPU's side took the title's bytes where they
                // were kept; they go up to the card, as card_merge's do (and
                // later merges leave them out while they are to go up).
                let start = self.start as usize;
                self.card_changed_runs(notes.kept.drain(..).map(|(at, n)| (at - start, at - start + n)));
            }
            if merged > 0 {
                if crate::card_owner::on() && self.owner.is_ro_probe() {
                    self.owner.note_ro_dirty();
                }
                self.check_gpu_ro_merge(self.start as usize + lo, hi - lo, "land_card");
                self.note_landing(lo, hi);
            }
            put += merged;
        }
        if let Some(t0) = owner_t0 {
            crate::card_owner::note_active_land_ns(t0.elapsed().as_nanos() as u64, put);
        }
        put
    }

    /// [`Shadow::relay_merge`] of a piece `[at, at + n)` (within one 64 KiB
    /// block of title memory) of a copy in the PC's memory; on any thread,
    /// as [`Shadow::land_card`]. The copy is read once and never written.
    /// Returns the bytes put into title memory.
    pub(crate) fn land_back(&self, at: usize, n: usize, notes: &mut crate::land::Notes) -> u64 {
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        // The snapshot's memory stays where it is until the range is done
        // with (`copy_back_done`), which comes after this.
        let Some(held) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(Vec::as_mut_ptr) else {
            return 0;
        };
        // SAFETY: inside the copy's mapping (checked above), which only the
        // card writes there, and inside the snapshot's allocation, which
        // holds the copy's length (`writing`): these offsets are in a range
        // declared and not done with, whose bytes it holds, and the lock
        // keeps out what else writes them. Title memory that is not there
        // is looked at again when the next flight that declared the range
        // lands.
        let merged =
            unsafe { crate::land::piece(self.start as usize + at, self.data.add(at), held.add(at), &[(0, n)], false, notes, self) };
        if merged > 0 {
            self.check_gpu_ro_merge(self.start as usize + at, n, "land_back");
        }
        merged
    }

    /// What shaders wrote in 64 KiB block `block` (of title memory) of this
    /// copy was put into title memory beside the guard, which was noted as a
    /// write with number `now`, `before` the number of the block's last write
    /// before. If the copy held title memory's bytes of the block ahead of
    /// that it holds them still, and is noted to ([`crate::land`] says why);
    /// whether it was.
    ///
    /// That it did: it took the whole block after that write, and no other
    /// came that is not noted yet. Looked at after the note, whatever comes
    /// later has a number above it: a write of the title's takes the block's
    /// bit, until an asking has noted it.
    pub(crate) fn landed(&self, block: usize, before: u64, now: u64) -> bool {
        let Some(page) = block.checked_sub(self.start as usize / PAGE) else {
            return false;
        };
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let Some(at) = copied.get_mut(page) else {
            return false;
        };
        let held = *at != 0 && *at >= before && crate::watch::block_published(block);
        if held {
            *at = (*at).max(now);
            if let Some(cf) = &self.copied_fast {
                cf[page].store(*at, Ordering::Release);
            }
        }
        held
    }
}

#[cfg(test)]
mod land_tests {
    use super::{Card, CardCpu, NoMirror, PIECE, Shadow};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// A copy in the card's memory of title memory at `title` (its card side
    /// is never looked at here), all bytes 0 on the CPU's side.
    fn copy_of(title: usize, len: usize) -> Option<Shadow> {
        let (buffer, data) = crate::host::host()?.shared_buffer(len as u64)?;
        // SAFETY: the mapping, `len` bytes.
        unsafe { std::ptr::write_bytes(data, 0, len) };
        let mut shadow = Shadow::new(buffer.clone(), data, 0, title as u64, len as u64);
        shadow.card = Some(Card {
            staging: CardCpu::from_shared(buffer, len as u64),
            before: std::sync::OnceLock::new(),
            before_lock: Mutex::new(()),
            dirty: Mutex::default(),
            sent: Mutex::default(),
                touched: Default::default(),
                me: std::sync::OnceLock::new(),
            size: len as u64,
            nomirror: NoMirror::default(),
        });
        Some(shadow)
    }

    /// Memory that stays (`crate::watch` knows its addresses): private, or a
    /// view noted as the runtime notes the title's.
    fn memory(len: usize, view: bool) -> usize {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: plain allocations of our own.
        unsafe {
            if !view {
                return mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
            }
            let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
            crate::inplace::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::inplace::title_memory_view(at, len, section as usize, 0);
            at
        }
    }

    fn random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 8) as usize
    }

    /// [`Shadow::land_card`] leaves title memory and the CPU's side as
    /// [`Shadow::card_merge_relay`] does, with title bytes that went up
    /// behind the fetch, or have not gone up, left out.
    #[test]
    fn pieces_land_as_the_merge_one_by_one_lands_them() {
        assert!(crate::safecopy::on());
        const LEN: usize = 3 * PIECE;
        let mut seed = 0x1234_5678_9abcu64;
        for view in [false, true] {
            let (a, b) = (memory(LEN, view), memory(LEN, view));
            let (Some(one), Some(many)) = (copy_of(a, LEN), copy_of(b, LEN)) else {
                return; // no host GPU
            };
            // SAFETY: the two memories and the two mappings.
            let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
            for round in 0..40u32 {
                let base: Vec<u8> = (0..LEN).map(|_| random(&mut seed) as u8).collect();
                let (mut held, mut title, mut now) = (base.clone(), base.clone(), base);
                let (mut dirty, mut sent) = (Vec::new(), Vec::new());
                for k in 0..120 {
                    let at = random(&mut seed) % LEN / 4 * 4;
                    let n = (random(&mut seed) % 900 / 4 * 4).min(LEN - at);
                    match k % 4 {
                        0 | 1 => now[at..at + n].fill(random(&mut seed) as u8),
                        2 => title[at..at + n].fill(random(&mut seed) as u8),
                        // Title bytes put into the CPU's side meanwhile.
                        _ => {
                            let byte = random(&mut seed) as u8;
                            held[at..at + n].fill(byte);
                            title[at..at + n].fill(byte);
                            if k % 8 == 3 {
                                dirty.push((at, at + n));
                            } else {
                                sent.push((at, at + n, u64::from(round % 3) + (k as u64 / 16)));
                            }
                        }
                    }
                }
                let after = 4u64;
                for (shadow, at) in [(&one, a), (&many, b)] {
                    crate::watch::writing(at, LEN);
                    bytes(at).copy_from_slice(&title);
                    bytes(shadow.data as usize).copy_from_slice(&held);
                    let card = shadow.card.as_ref().expect("made with one");
                    *card.dirty.lock().unwrap() = dirty.clone();
                    *card.sent.lock().unwrap() = super::SentRuns::of(&sent);
                }
                let pieces: Vec<(usize, usize)> = (0..3).map(|p| (p * PIECE + 16, (p + 1) * PIECE - 4)).collect();
                let mut scratch = Vec::new();
                for &(lo, hi) in &pieces {
                    one.card_merge_relay(lo, &now[lo..hi], after, &mut scratch);
                }
                let addressed: Vec<(usize, usize, usize)> =
                    pieces.iter().map(|&(lo, hi)| (lo, hi, now.as_ptr() as usize + lo)).collect();
                let mut notes = crate::land::Notes::default();
                // SAFETY: the fetched bytes are `now`'s.
                unsafe { many.land_card(&addressed, after, &mut notes) };
                notes.flush();
                assert!(bytes(a) == bytes(b), "title memory, round {round}");
                assert!(bytes(one.data as usize) == bytes(many.data as usize), "the CPU's side, round {round}");
            }
        }
    }

    /// Landings of one copy on several threads, the title writing dwords of
    /// the same blocks, and the title's bytes put into the CPU's side under
    /// the shaders' writes ([`Shadow::merge_under_writes`]), all at once. The
    /// card has never received the title's bytes: what is fetched holds older
    /// ones there, which must not be taken for shaders' writes.
    #[test]
    fn landings_and_title_bytes_going_in_keep_each_others_bytes() {
        assert!(crate::safecopy::on());
        const BLOCKS: usize = 16;
        const LEN: usize = BLOCKS * PIECE;
        let title = memory(LEN, true);
        let Some(shadow) = copy_of(title, LEN) else {
            return; // no host GPU
        };
        shadow.pending.lock().unwrap().push((title, title + LEN));
        shadow.has_pending.store(true, Ordering::Release);
        // SAFETY: committed, aligned; touched as atomics or by the landing's
        // stores of whole dwords.
        let dword = |i: usize| unsafe { &*((title + i * 4) as *const AtomicU32) };
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let writer = s.spawn(|| {
                let mut value = 1u32;
                while !stop.load(Ordering::Relaxed) {
                    for i in (1..LEN / 4).step_by(4 * 331) {
                        assert_eq!(dword(i).swap(value, Ordering::Relaxed), value - 1, "dword {i}: undone");
                    }
                    value += 1;
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                value - 1
            });
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let mut runs = usize::MAX;
                    assert!(!shadow.merge_under_writes(title, LEN, &mut runs));
                    // Sent up, as the preparing of a submission would: noted
                    // with a number behind the fetches'.
                    let card = shadow.card.as_ref().expect("made with one");
                    let mut dirty = card.dirty.lock().unwrap();
                    let mut sent = card.sent.lock().unwrap();
                    sent.note(9, std::mem::take(&mut *dirty));
                }
            });
            let mut now = vec![0u8; LEN];
            for round in 1..200u32 {
                for block in (0..BLOCKS).filter(|b| !(*b as u32 * 5 + round).is_multiple_of(3)) {
                    for i in (block * PIECE / 4 + 3..(block + 1) * PIECE / 4).step_by(4) {
                        now[i * 4..i * 4 + 4].copy_from_slice(&(round << 20 | i as u32).to_le_bytes());
                    }
                }
                let at = now.as_ptr() as usize;
                crate::land::each(BLOCKS, &|b| {
                    let mut notes = crate::land::Notes::default();
                    let (lo, hi) = (b * PIECE, (b + 1) * PIECE);
                    // SAFETY: the fetched bytes are `now`'s; each block once.
                    unsafe { shadow.land_card(&[(lo, hi, at + lo)], 8, &mut notes) };
                    notes.flush();
                });
                for i in (3..LEN / 4).step_by(4 * 53) {
                    let expect = u32::from_le_bytes(now[i * 4..i * 4 + 4].try_into().expect("four"));
                    assert_eq!(dword(i).load(Ordering::Relaxed), expect, "round {round} dword {i}");
                }
            }
            stop.store(true, Ordering::Relaxed);
            let last = writer.join().expect("nothing undone");
            assert!((1..LEN / 4).step_by(4 * 331).all(|i| dword(i).load(Ordering::Relaxed) == last));
        });
    }
}

struct Entry<V = Arc<Shadow>> {
    end: u64,
    generation: u64,
    shadow: Option<V>,
    hints: AtomicU8,
}

/// Monotonic buffer registration generation (`VICTORY_RESIDENCY_UNLOCK=1`),
/// so two registrations at the same `(start, resource)` never collide in
/// `BUFFERS_IN_FLIGHT` even across unregister/recreate or resize races.
static BUFFER_GEN: AtomicU64 = AtomicU64::new(1);

/// Title buffers by (start address, resource), with their copy once made.
///
/// Read by every view a draw names, on all recording threads at once, and
/// written when a buffer comes, goes or gets its copy: readers share it.
static BUFFERS: std::sync::RwLock<BTreeMap<(u64, usize), Entry>> = std::sync::RwLock::new(BTreeMap::new());

fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    let map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    // What threads remember of it ([`FOUND`]) is of before.
    BUFFERS_CHANGED.fetch_add(1, Ordering::SeqCst);
    map
}

/// How often [`BUFFERS`] was taken to be changed.
static BUFFERS_CHANGED: AtomicU64 = AtomicU64::new(1);

/// How often [`LOOSE`] was modified via [`loose_insert`] / [`loose_remove`].
static LOOSE_CHANGED: AtomicU64 = AtomicU64::new(1);

/// `VICTORY_LIST_FAST_V2=1` (off by default):
/// - Range-containment TLS caches for both `BUFFERS` (64-entry MRU) and `LOOSE`
///   (32-entry MRU) eliminating the ~31.7k/f collision misses on sub-slices of
///   hot buffers and loose windows.
/// - 32-stripe cache-line-aligned `VIEWS` reader lock (`descriptor.rs`).
/// - Stack-allocated 64-entry `CopyBatch` with contiguous run coalescing +
///   single-lookup `make_listed_v2` (`descriptor/host.rs`, `draw.rs`).
/// - O(1) 512-slot `SameEntryCache` (`draw.rs`).
/// - Continuation-first `READY` priority + chunk-drain `KeepRefScope`
///   amortization across the existing 12 list workers (`list/thin.rs`).
/// - Bounded capacity reuse in `HostList::reset` (`host.rs`).
pub(crate) fn list_fast_v2() -> bool {
    #[cfg(test)]
    match TEST_LIST_FAST_V2.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_LIST_FAST_V2").is_some_and(|v| v == "1");
        if on {
            tracing::info!("list translation v2 fast paths on (VICTORY_LIST_FAST_V2=1)");
        }
        on
    })
}

#[cfg(test)]
static TEST_LIST_FAST_V2: AtomicU8 = AtomicU8::new(0);

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn set_test_list_fast_v2(mode: Option<bool>) {
    let val = match mode {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    TEST_LIST_FAST_V2.store(val, Ordering::Release);
}

/// Combined monotonic generation of `BUFFERS` and `LOOSE`, used by
/// `descriptor::host` `ListView::buf_copy` caching under `VICTORY_LIST_FAST_V2=1`.
#[inline]
pub(crate) fn shadow_changes() -> u64 {
    BUFFERS_CHANGED
        .load(Ordering::Acquire)
        .wrapping_add(LOOSE_CHANGED.load(Ordering::Acquire))
}

const RANGE_CACHE_CAP: usize = 64;
const LOOSE_CACHE_CAP: usize = 32;

/// Exact maximal safe interval for a cached `BUFFERS` entry: any query
/// `(address, end)` with `safe_lo <= address < next_start && end > min_end && end <= buf_end`
/// is mathematically guaranteed to resolve to the exact same `BUFFERS` entry
/// as `map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end)`.
#[derive(Clone, Copy, Default)]
struct BufRangeTag {
    safe_lo: u64,
    next_start: u64,
    min_end: u64,
    buf_end: u64,
}

struct BufRangeCache {
    epoch: u64,
    len: usize,
    next_evict: usize,
    tags: [BufRangeTag; RANGE_CACHE_CAP],
    weaks: [std::sync::Weak<Shadow>; RANGE_CACHE_CAP],
}

impl BufRangeCache {
    fn new() -> Self {
        Self {
            epoch: 0,
            len: 0,
            next_evict: 0,
            tags: [BufRangeTag::default(); RANGE_CACHE_CAP],
            weaks: std::array::from_fn(|_| std::sync::Weak::new()),
        }
    }

    #[inline]
    fn get(&mut self, address: u64, end: u64, changed: u64) -> Result<Arc<Shadow>, crate::cpu_counts::Probe> {
        use crate::cpu_counts::Probe;
        if self.epoch != changed {
            return Err(if self.len > 0 { Probe::Stale } else { Probe::Empty });
        }
        let n = self.len;
        for i in 0..n {
            let t = self.tags[i];
            if address >= t.safe_lo && address < t.next_start && end > t.min_end && end <= t.buf_end {
                if let Some(shadow) = self.weaks[i].upgrade() {
                    if i >= 4 {
                        let dst = i >> 1;
                        self.tags.swap(dst, i);
                        self.weaks.swap(dst, i);
                    }
                    return Ok(shadow);
                }
                return Err(Probe::Dead);
            }
        }
        Err(if n > 0 { Probe::Collision } else { Probe::Empty })
    }

    #[inline]
    fn insert(&mut self, tag: BufRangeTag, changed: u64, shadow: &Arc<Shadow>) {
        if self.epoch != changed {
            self.epoch = changed;
            self.len = 0;
            self.next_evict = 0;
        }
        for i in 0..self.len {
            let t = self.tags[i];
            if t.safe_lo == tag.safe_lo
                && t.next_start == tag.next_start
                && t.min_end == tag.min_end
                && t.buf_end == tag.buf_end
            {
                self.weaks[i] = Arc::downgrade(shadow);
                return;
            }
        }
        let slot = if self.len < RANGE_CACHE_CAP {
            let s = self.len;
            self.len += 1;
            s
        } else {
            // Preserve the top 8 MRU hot slots; evict round-robin in 8..64.
            let s = 8 + (self.next_evict % (RANGE_CACHE_CAP - 8));
            self.next_evict = self.next_evict.wrapping_add(1);
            s
        };
        self.tags[slot] = tag;
        self.weaks[slot] = Arc::downgrade(shadow);
    }
}

/// Exact cached interval for a `BUFFERS`-miss + `LOOSE`-hit entry.
/// `mode`:
/// - `0`: `!unsized_ask && !any` (sized `named_window` exact match)
/// - `1`: `unsized_ask && tails()` (cell-wide minimum tail match)
/// - `2`: `!unsized_ask && any && fine()` (`holder` maximal-len safe sub-interval)
#[derive(Clone, Copy, Default)]
struct LooseRangeTag {
    safe_lo: u64,
    safe_hi: u64,
    win_start: u64,
    win_len: u64,
    mode: u8,
}

struct LooseRangeCache {
    b_epoch: u64,
    l_epoch: u64,
    len: usize,
    next_evict: usize,
    tags: [LooseRangeTag; LOOSE_CACHE_CAP],
    weaks: [std::sync::Weak<Shadow>; LOOSE_CACHE_CAP],
}

impl LooseRangeCache {
    fn new() -> Self {
        Self {
            b_epoch: 0,
            l_epoch: 0,
            len: 0,
            next_evict: 0,
            tags: [LooseRangeTag::default(); LOOSE_CACHE_CAP],
            weaks: std::array::from_fn(|_| std::sync::Weak::new()),
        }
    }

    #[inline]
    fn get(
        &mut self,
        address: u64,
        end: u64,
        unsized_ask: bool,
        any: bool,
        b_changed: u64,
        l_changed: u64,
    ) -> Option<Arc<Shadow>> {
        if self.b_epoch != b_changed || self.l_epoch != l_changed {
            return None;
        }
        let want_mode = if !unsized_ask && !any {
            0u8
        } else if unsized_ask && tails() {
            1u8
        } else if !unsized_ask && any && fine() {
            2u8
        } else {
            return None;
        };
        let n = self.len;
        let (grid, reach_bytes) = if want_mode == 0 { (window(), reach()) } else { (0, 0) };
        for i in 0..n {
            let t = self.tags[i];
            if t.mode != want_mode || address < t.safe_lo || address >= t.safe_hi {
                continue;
            }
            let win_end = t.win_start.saturating_add(t.win_len);
            if end > win_end {
                continue;
            }
            if want_mode == 0 && named_window(address, end, false, grid, reach_bytes) != (t.win_start, t.win_len) {
                continue;
            }
            if let Some(shadow) = self.weaks[i].upgrade() {
                if i >= 4 {
                    let dst = i >> 1;
                    self.tags.swap(dst, i);
                    self.weaks.swap(dst, i);
                }
                return Some(shadow);
            }
            return None;
        }
        None
    }

    #[inline]
    fn insert(&mut self, tag: LooseRangeTag, b_changed: u64, l_changed: u64, shadow: &Arc<Shadow>) {
        if self.b_epoch != b_changed || self.l_epoch != l_changed {
            self.b_epoch = b_changed;
            self.l_epoch = l_changed;
            self.len = 0;
            self.next_evict = 0;
        }
        for i in 0..self.len {
            let t = self.tags[i];
            if t.mode == tag.mode && t.safe_lo == tag.safe_lo && t.safe_hi == tag.safe_hi && t.win_start == tag.win_start && t.win_len == tag.win_len {
                self.weaks[i] = Arc::downgrade(shadow);
                return;
            }
        }
        let slot = if self.len < LOOSE_CACHE_CAP {
            let s = self.len;
            self.len += 1;
            s
        } else {
            let s = 4 + (self.next_evict % (LOOSE_CACHE_CAP - 4));
            self.next_evict = self.next_evict.wrapping_add(1);
            s
        };
        self.tags[slot] = tag;
        self.weaks[slot] = Arc::downgrade(shadow);
    }
}

thread_local! {
    static FOUND_RANGE_V2: std::cell::RefCell<BufRangeCache> = std::cell::RefCell::new(BufRangeCache::new());
    static LOOSE_RANGE_V2: std::cell::RefCell<LooseRangeCache> = std::cell::RefCell::new(LooseRangeCache::new());
}

#[inline]
fn note_loose_hit(shadow: &Shadow, address: u64, end: u64, unsized_ask: bool) {
    let now = crate::host::moment();
    if shadow.used.load(Ordering::Relaxed) != now {
        shadow.used.store(now, Ordering::Relaxed);
    }
    if shadow.asked[0].load(Ordering::Relaxed) > address {
        shadow.asked[0].fetch_min(address, Ordering::Relaxed);
    }
    if shadow.asked[1].load(Ordering::Relaxed) < end {
        shadow.asked[1].fetch_max(end, Ordering::Relaxed);
    }
    if unsized_ask {
        shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
    }
}

fn found_v2(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<Arc<Shadow>> {
    let count = crate::cpu_counts::enabled();
    let b_changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
    let buf_res = FOUND_RANGE_V2
        .with_borrow_mut(|c| c.get(address, end, b_changed))
        .and_then(|shadow| {
            std::sync::atomic::fence(Ordering::SeqCst);
            (BUFFERS_CHANGED.load(Ordering::SeqCst) == b_changed)
                .then_some(shadow)
                .ok_or(crate::cpu_counts::Probe::Stale)
        });
    if let Ok(shadow) = buf_res {
        if count {
            crate::cpu_counts::probe(crate::cpu_counts::Probe::Hit);
        }
        return Some(shadow);
    }
    let l_changed = LOOSE_CHANGED.load(Ordering::SeqCst);
    if let Some(shadow) = LOOSE_RANGE_V2.with_borrow_mut(|c| c.get(address, end, unsized_ask, any, b_changed, l_changed)) {
        std::sync::atomic::fence(Ordering::SeqCst);
        if BUFFERS_CHANGED.load(Ordering::SeqCst) == b_changed
            && LOOSE_CHANGED.load(Ordering::SeqCst) == l_changed
        {
            note_loose_hit(&shadow, address, end, unsized_ask);
            if count {
                crate::cpu_counts::probe(crate::cpu_counts::Probe::Hit);
            }
            return Some(shadow);
        }
    }
    if count {
        crate::cpu_counts::probe(buf_res.err().unwrap_or(crate::cpu_counts::Probe::Collision));
    }
    None
}

/// Computes the exact `BufRangeTag` for `lookup` hit `E = (e_start, e_end)` given
/// `max_skipped_end` and `next_start`. Pure helper shared with differential tests.
#[inline]
fn build_buf_range_tag(
    address: u64,
    e_start: u64,
    e_end: u64,
    max_skipped_end: u64,
    next_start: u64,
) -> BufRangeTag {
    let safe_lo = e_start.max(max_skipped_end);
    if safe_lo <= address {
        BufRangeTag {
            safe_lo,
            next_start,
            min_end: 0,
            buf_end: e_end,
        }
    } else {
        BufRangeTag {
            safe_lo: e_start,
            next_start,
            min_end: max_skipped_end,
            buf_end: e_end,
        }
    }
}

/// Answers a thread remembers.
const FOUND_MOST: usize = 1024;

/// An ask (address, bytes), the count of changes it was answered at, and the
/// answer.
type Found = (u64, u64, u64, std::sync::Weak<Shadow>);

thread_local! {
    /// The last answers of [`lookup`] out of [`BUFFERS`], by a hash of the
    /// ask: the same buffers are asked about draw after draw, from five
    /// threads, each time through the map's lock and a dozen of its nodes
    /// (7 % of the recording threads' time, profile waits-1).
    static FOUND: std::cell::RefCell<Vec<Found>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether [`FOUND`] is kept (`VICTORY_QUICK_FIND=0`: not).
fn quick_find() -> bool {
    crate::toggled!("VICTORY_QUICK_FIND")
}

fn found_at(address: u64, len: u64) -> usize {
    let h = (address ^ len.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 54) as usize % FOUND_MOST
}

/// What this thread remembers of an ask, if nothing changed since.
fn found(address: u64, len: u64) -> Option<Arc<Shadow>> {
    if crate::cpu_counts::enabled() {
        use crate::cpu_counts::{probe, Probe};
        let changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
        let answer = FOUND.with_borrow(|f| {
            let Some((a, n, generation, weak)) = f.get(found_at(address, len)) else { return Err(Probe::Empty) };
            if *generation == 0 { return Err(Probe::Empty); }
            if (*a, *n) != (address, len) { return Err(Probe::Collision); }
            if *generation != changed { return Err(Probe::Stale); }
            weak.upgrade().ok_or(Probe::Dead)
        }).and_then(|shadow| {
            std::sync::atomic::fence(Ordering::SeqCst);
            (BUFFERS_CHANGED.load(Ordering::SeqCst) == changed).then_some(shadow).ok_or(Probe::Stale)
        });
        return match answer {
            Ok(shadow) => { probe(Probe::Hit); Some(shadow) }
            Err(cause) => { probe(cause); None }
        };
    }
    let changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
    let shadow = FOUND.with(|f| {
        let f = f.borrow();
        let (a, n, at, shadow) = f.get(found_at(address, len))?;
        ((*a, *n, *at) == (address, len, changed)).then(|| shadow.upgrade()).flatten()
    })?;
    // Whoever takes the map to let a copy go that nobody holds finds it held
    // now, or had counted before: then it is not handed out.
    std::sync::atomic::fence(Ordering::SeqCst);
    (BUFFERS_CHANGED.load(Ordering::SeqCst) == changed).then_some(shadow)
}

/// Remembers an answer given while `changed` was the count.
fn remember(address: u64, len: u64, changed: u64, shadow: &Arc<Shadow>) {
    FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if f.is_empty() {
            f.resize_with(FOUND_MOST, || (0, 0, 0, std::sync::Weak::new()));
        }
        f[found_at(address, len)] = (address, len, changed, Arc::downgrade(shadow));
    });
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    register_with_hints(resource, start, len, 0);
}

/// A title buffer exists at `start` (`len` bytes) with D3D12 creation hints
/// (`crate::card_owner::hints`).
pub(crate) fn register_with_hints(resource: usize, start: u64, len: u64, hints: u8) {
    let generation = if crate::host::residency_unlock() {
        BUFFER_GEN.fetch_add(1, Ordering::Relaxed)
    } else {
        0
    };
    buffers().insert(
        (start, resource),
        Entry {
            end: start + len,
            generation,
            shadow: None,
            hints: AtomicU8::new(hints),
        },
    );
}

/// `ID3D12Resource::Map` with a read range on a registered buffer (`VICTORY_CARD_OWNER=1`):
/// records the hint on `Entry` and immediately demotes any existing `GpuOnly` / `GpuOnlyProbe`
/// copy to `Shared` so GPU writes land back to title memory.
pub(crate) fn note_buffer_cpu_read(resource: usize, start: u64) {
    let map = buffers_read();
    if let Some(entry) = map.get(&(start, resource)) {
        entry.hints.fetch_or(crate::card_owner::hints::CPU_READ_MAP, Ordering::AcqRel);
        if let Some(shadow) = &entry.shadow {
            shadow.owner.note_cpu_read_map();
        }
    }
}

/// `ID3D12Resource::Map` (write-only) or `Unmap` (non-empty written range) on a
/// registered buffer (`VICTORY_CARD_OWNER=1`): if the GPU has already written it,
/// demotes `GpuOnly` / `GpuOnlyProbe` to `Shared` so CPU writes are uploaded.
pub(crate) fn note_buffer_cpu_write(resource: usize, start: u64) {
    let map = buffers_read();
    if let Some(entry) = map.get(&(start, resource)) {
        entry.hints.fetch_or(crate::card_owner::hints::CPU_WRITE_MAP, Ordering::AcqRel);
        if let Some(shadow) = &entry.shadow
            && shadow.written()
        {
            shadow.owner.note_cpu_write_after_gpu(crate::card_owner::DemoteReason::WriteMap);
        }
    }
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    buffers().remove(&(start, resource));
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        IN_PLACE_GEN.fetch_add(1, Ordering::Release);
        let max_reach = if vehicle_stream_safe() { reach().max(WINDOW) } else { reach() };
        let keys: Vec<(u64, u64)> = map
            .range((at.saturating_sub(WINDOW + max_reach), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && key.0 + key.1 > at)
            .map(|(key, _)| *key)
            .collect();
        gone.extend(keys.into_iter().filter_map(|key| loose_remove(&mut map, &key)));
    }
    {
        // As `lookup` finds a buffer: among the 256 that start below.
        let mut map = buffers();
        IN_PLACE_GEN.fetch_add(1, Ordering::Release);
        for (_, entry) in map.range_mut(..(end, 0)).rev().take(256) {
            if entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some()) {
                gone.extend(entry.shadow.take());
            }
        }
    }
    let n = gone.len() as u64;
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers_read().iter().map(|(key, entry)| (key.0, entry.end - key.0, false)).collect();
    with_loose_read(|loose| {
        spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    });
    spans
}

/// `VICTORY_STREAM_BOUND=1` (off): a root shader resource view a mesh program
/// reads its vertex stream through ([`find_stream`]) is bounded by the next
/// texture in use that starts within its 4 MiB cell (64 KiB at least, never
/// past the cell), instead of taking the whole cell or tail. Pays only with a
/// grid finer than the cell (`VICTORY_WINDOW_KB` < 4096 with
/// `VICTORY_WINDOW_TAILS=1`). The live texture index
/// ([`crate::texture::next_texture_after`]) is maintained only while this
/// switch is on, and drops entries on texture release and title memory free,
/// decommit, remap or unmap.
///
/// Risk: if the title reuses a live texture's address for vertex data past its
/// start without freeing/unmapping it first, the stream window ends early and
/// reads zeros (collapsed/broken meshes). Hand-ported from FoxHound `0aab0c5`,
/// `9210cdf`, `ee4c714` (`readmet3xt-lab`, after `VIctory-SandBar` `e4142045`
/// by `SandBar-developer`, GPL-3.0). Read once.
pub(crate) fn stream_bound() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STREAM_BOUND").is_some_and(|v| v == "1"))
}

/// `VICTORY_STREAM_BOUND_SAFE=1` (off by default, legacy — superseded by
/// `VICTORY_VEHICLE_STREAM_SAFE=1`): excludes placed textures from `LIVE` and
/// widens default reach to 4 MiB. Keep OFF on RT-TESTER-6 (use
/// `VICTORY_VEHICLE_STREAM_SAFE=1` instead for zero-bloat coverage).
pub(crate) fn stream_bound_safe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STREAM_BOUND_SAFE").is_some_and(|v| v == "1"))
}
/// `VICTORY_VEHICLE_STREAM_SAFE=1` (off by default): prevents cut-off large
/// (>2 MiB, up to 4 MiB) vehicle vertex blocks under `VICTORY_STREAM_BOUND=1`
/// without disabling `STREAM_BOUND` or globally widening `VICTORY_WINDOW_REACH_KB=4096`:
/// 1. Keeps active uploaded textures in `LIVE` (`texture::unstage` never
///    evicts `LIVE`), while removing genuinely evicted (`resource::let_go_idle`),
///    unmapped (`texture_slot_gone_state`), and slot-cleared placed textures
///    (`Spans::forget`/`note`, with instant dormant restore on slot move).
/// 2. Searches `LIVE` across the 4 MiB cell boundary up to `address + 4 MiB`
///    for geometry (`vertex`/`mesh`) stages and `min(cell_end + reach, address + 4 MiB)`
///    for non-geometry stages, deduplicating cross-cell bounded streams via `find_any`.
/// 3. For upper-half geometry-stage asks (`address - cell > reach`) with no
///    live texture within 4 MiB ahead, widens tail reach to 1 MiB-quantized
///    `vehicle_reach` (3 or 4 MiB) and merges per-cell tails via
///    [`longest_tail_covering`] / [`merged_tail_of`]. Lower-half and
///    non-geometry asks add 0 bytes. Read once.
pub(crate) fn vehicle_stream_safe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_VEHICLE_STREAM_SAFE").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                stream_bound = stream_bound(),
                reach_kb = reach() >> 10,
                "vehicle vertex-stream safety on (VICTORY_VEHICLE_STREAM_SAFE=1): cross-cell live-texture \
                 lookahead + upper-half 4 MiB geometry reach + stale placed-texture eviction"
            );
        }
        on
    })
}

/// `VICTORY_VEHICLE_STREAM_SAFE=1` counters: `[cross_cell_bounded, vehicle_reach_extended]`.
static VEHICLE_STREAM_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn vehicle_stream_stats() -> [u64; 2] {
    [
        VEHICLE_STREAM_STATS[0].load(Ordering::Relaxed),
        VEHICLE_STREAM_STATS[1].load(Ordering::Relaxed),
    ]
}

/// Minimum reach past the 4 MiB cell end needed so a vertex block starting at
/// `address` has at least `WINDOW` (4 MiB) of readable span, quantized to
/// 1 MiB steps (at most `WINDOW` = 4 MiB) and never below `base_reach`.
fn vehicle_reach(address: u64, base_reach: u64) -> u64 {
    let offset_in_cell = address & (WINDOW - 1);
    let needed = offset_in_cell.next_multiple_of(1 << 20).min(WINDOW);
    base_reach.max(needed)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamPlan {
    Bounded { len: u64, any: bool, cross_cell: bool },
    Unsized { eff_reach: u64, extended: bool },
}

/// Pure stream-windowing decision for [`find_stream_for`].
fn plan_stream(
    address: u64,
    vehicle_stage: bool,
    stream_bound_on: bool,
    vehicle_safe_on: bool,
    base_reach: u64,
    next: impl Fn(u64, u64) -> Option<u64>,
) -> StreamPlan {
    if !vehicle_safe_on {
        if !stream_bound_on {
            return StreamPlan::Unsized { eff_reach: base_reach, extended: false };
        }
        return match stream_len(address, next) {
            Some(len) => StreamPlan::Bounded { len, any: false, cross_cell: false },
            None => StreamPlan::Unsized { eff_reach: base_reach, extended: false },
        };
    }
    let cell = address & !(WINDOW - 1);
    let cell_end = cell.checked_add(WINDOW);
    if stream_bound_on {
        let span_limit = address.saturating_add(WINDOW);
        let limit = if vehicle_stage {
            span_limit
        } else {
            cell_end
                .map_or(span_limit, |ce| ce.saturating_add(base_reach))
                .min(span_limit)
        };
        if let Some(tex_start) = next(address, limit)
            && tex_start > address
        {
            let cross_cell = cell_end.is_some_and(|ce| tex_start >= ce);
            let len = if cross_cell {
                (tex_start - address).max(64 << 10).min(WINDOW)
            } else {
                let ce = cell_end.unwrap_or(limit);
                (tex_start - address).max(64 << 10).min(ce - address)
            };
            return StreamPlan::Bounded { len, any: true, cross_cell };
        }
    }
    let eff_reach = if vehicle_stage {
        vehicle_reach(address, base_reach)
    } else {
        base_reach
    };
    StreamPlan::Unsized { eff_reach, extended: eff_reach > base_reach }
}

/// [`find`] for a root shader resource view at `address`, which gives no
/// length: with [`stream_bound`], reaches up to the next live texture; with
/// [`vehicle_stream_safe`], extends lookahead across the 4 MiB cell boundary
/// and guarantees a full 4 MiB span for geometry (`vertex`/`mesh`) stages.
pub(crate) fn find_stream_for(address: u64, vehicle_stage: bool) -> Option<Arc<Shadow>> {
    let safe = vehicle_stream_safe();
    if !safe {
        if !stream_bound() {
            return find(address, 1);
        }
        return match stream_len(address, |a, limit| {
            crate::texture::next_texture_after(a as usize, limit as usize).map(|n| n as u64)
        }) {
            Some(len) => find(address, len),
            None => find(address, 1),
        };
    }
    match plan_stream(address, vehicle_stage, stream_bound(), true, reach(), |a, limit| {
        let next = if vehicle_stage {
            crate::texture::next_committed_texture_after(a as usize, limit as usize)
        } else {
            crate::texture::next_texture_after(a as usize, limit as usize)
        };
        next.map(|n| n as u64)
    }) {
        StreamPlan::Bounded { len, any, cross_cell } => {
            if cross_cell {
                VEHICLE_STREAM_STATS[0].fetch_add(1, Ordering::Relaxed);
            }
            if any { find_any(address, len) } else { find(address, len) }
        }
        StreamPlan::Unsized { eff_reach, extended } => {
            if extended {
                VEHICLE_STREAM_STATS[1].fetch_add(1, Ordering::Relaxed);
            }
            lookup_inner(address, 1, false, Some(eff_reach))
        }
    }
}

/// The length [`find_stream_for`] uses at `address` on the legacy path: to the
/// next texture `next(address, limit)` finds below the end of the ask's 4 MiB
/// cell, at least 64 KiB and never past that cell end; `None` if no texture
/// starts there.
fn stream_len(address: u64, next: impl Fn(u64, u64) -> Option<u64>) -> Option<u64> {
    let limit = (address & !(WINDOW - 1)).checked_add(WINDOW)?;
    let next = next(address, limit)?;
    Some((next - address).max(64 << 10).min(limit - address))
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup_inner(address, len, false, None)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    if !fine() && !take_longer() {
        return find(address, len);
    }
    lookup_inner(address, len, true, None)
}

/// `VICTORY_WINDOW_TAKE=1` (off by default, upstream b520c0f4): on the
/// 4 MiB grid a sized draw may use a longer window starting in its cell.
/// The local census found 5,034 MiB of windows over 3,978 MiB of title
/// addresses. Only part of that overlap is from windows in the same cell.
fn take_longer() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAKE").is_some_and(|v| v == "1"))
}

/// The copy [`find`] gives for a range inside a title buffer, if it was made.
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    buffers_read().range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end).and_then(|(_, e)| e.shadow.clone())
}

/// Builds the host copy of title buffer `key` (`len` bytes). Called either
/// under `BUFFERS.write()` (default) or outside all locks when
/// `VICTORY_RESIDENCY_UNLOCK=1`.
fn make_buffer_shadow(key: (u64, usize), len: u64) -> Option<Arc<Shadow>> {
    // Rounded up so that views ending in the buffer's last 256 bytes fit.
    // Shaders write some buffers (unordered access), so not upload memory.
    let size = len.next_multiple_of(1 << 16);
    // In place, if asked for and the memory can be opened
    // (`crate::inplace::place_for`): the buffer is the title's own
    // memory. Not the big ones `cards` puts in the card's memory: those
    // are read too often to stay in the PC's.
    let big = cards() && (size >= card_limits().0 || card_all());
    // Renderer port 1 (`crate::port`, `VICTORY_PORT_CONSTANTS=1`): the
    // title's 32-bit graphics heap in place, big or not.
    if let Some(placed) = crate::port::place_for(key.0, len, false) {
        return Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
    }
    if !big && let Some(placed) = crate::inplace::place_for(key.0, len, false) {
        return Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
    }
    // Write-combined memory with `VICTORY_WC_BAR`: one buffer in the card's
    // memory that the CPU maps, no CPU's side, nothing sent, and what
    // shaders write stays there ([`wc_bar`]).
    if wc_bar()
        && is_write_combined(key.0, len)
        && let Some((buffer, data)) = wc_mapped_for(size)
    {
        crate::host::name(&buffer, || {
            format!("title buffer {:#x}+{len:#x} mapped on the card", key.0)
        });
        tracing::info!(
            start = format_args!("{:#x}", key.0),
            len,
            "a write-combined buffer's host copy is in card memory the CPU maps"
        );
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
        shadow.mapped = true;
        *shadow.wc.get_mut() = 2;
        return Some(Arc::new(shadow));
    }
    // With `VICTORY_NO_MIRROR=1`: allocate the card buffer first and pair it
    // with a `MEM_RESERVE`-only `CardCpu::Lazy` mirror (0 Private Bytes,
    // 0 DXGI Shared, 0 `MakeResident` until a shader writes it; 4 KiB-aligned
    // commit on revival). Works cleanly with or without `VICTORY_RESIDENCY_UNLOCK=1`.
    let (buffer, data, card) = if no_mirror_active()
        && let Some(on_card) = card_for(size)
    {
        crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", key.0));
        tracing::info!(
            start = format_args!("{:#x}", key.0),
            len,
            "a buffer's host copy is in the card's memory (lazy mirror)"
        );
        if let Some((lazy, data)) = CardCpu::lazy(size, len) {
            NO_MIRROR_NOW.fetch_add(size, Ordering::Relaxed);
            let card = Card {
                staging: lazy,
                before: std::sync::OnceLock::new(),
                before_lock: Mutex::new(()),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                me: std::sync::OnceLock::new(),
                size,
                nomirror: NoMirror {
                    off: std::sync::atomic::AtomicBool::new(true),
                    wrote: AtomicU64::new(0),
                    revived: std::sync::atomic::AtomicU32::new(0),
                    unmapped_land: std::sync::atomic::AtomicBool::new(false),
                },
            };
            (on_card, data, Some(card))
        } else {
            let Some((staging, data)) = host()?.shared_buffer(size) else {
                CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
                return None;
            };
            crate::host::name(&staging, || format!("title buffer {:#x}+{len:#x}", key.0));
            let card = Card {
                staging: CardCpu::from_shared(staging, size),
                before: std::sync::OnceLock::new(),
                before_lock: Mutex::new(()),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                me: std::sync::OnceLock::new(),
                size,
                nomirror: NoMirror::default(),
            };
            (on_card, data, Some(card))
        }
    } else {
        // When `VICTORY_NO_MIRROR=1` is inactive and `VICTORY_RESIDENT_FAST=1`
        // is active, batch the `(shared, card)` pair into one `MakeResident(2)`
        // + one `mapped()` wait.
        let (buffer, data, on_card) =
            if use_pair_batch(crate::host::resident_fast(), no_mirror_active())
                && size != crate::ahead::SIZE
                && size > (4 << 20)
            {
                let host = host()?;
                if try_reserve_card_room(host, size) {
                    if let Some(((shared, data), card)) = host.shared_and_uav_own(size) {
                        (shared, data, Some(card))
                    } else {
                        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
                        let (shared, data) = host.shared_buffer(size)?;
                        (shared, data, None)
                    }
                } else {
                    let (shared, data) = host.shared_buffer(size)?;
                    (shared, data, card_for(size))
                }
            } else {
                let (buffer, data) = host()?.shared_buffer(size)?;
                let on_card = if !no_mirror_active() { card_for(size) } else { None };
                (buffer, data, on_card)
            };
        crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", key.0));
        // A big one, with `cards`: shaders get a buffer in the card's own
        // memory, and the one just made is the CPU's side.
        let (buffer, card) = match on_card {
            Some(on_card) => {
                crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", key.0));
                tracing::info!(
                    start = format_args!("{:#x}", key.0),
                    len,
                    "a buffer's host copy is in the card's memory"
                );
                let card = Card {
                    staging: CardCpu::from_shared(buffer, size),
                    before: std::sync::OnceLock::new(),
                    before_lock: Mutex::new(()),
                    dirty: Mutex::default(),
                    sent: Mutex::default(),
                    touched: Default::default(),
                    me: std::sync::OnceLock::new(),
                    size,
                    nomirror: NoMirror::default(),
                };
                (on_card, Some(card))
            }
            None => (buffer, None),
        };
        (buffer, data, card)
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    if len >= 16 << 20 {
        tracing::info!(
            start = format_args!("{:#x}", key.0),
            len,
            "large buffer copied to the host"
        );
    } else {
        tracing::debug!(
            start = format_args!("{:#x}", key.0),
            len,
            "buffer copied to the host"
        );
    }
    let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
    shadow.card = card;
    if shadow.card.is_some() {
        shadow.owner.init_card(len, false, 0);
    }
    let shadow = Arc::new(shadow);
    if shadow.card.is_some() {
        carded(&shadow);
    }
    Some(shadow)
}

fn lookup_inner(address: u64, len: u64, any: bool, override_reach: Option<u64>) -> Option<Arc<Shadow>> {
    let quick = quick_find();
    let v2 = list_fast_v2();
    if v2 {
        let end = address.checked_add(len.max(1))?;
        let unsized_ask = len <= 1;
        if quick && override_reach.is_none() && let Some(shadow) = found_v2(address, end, unsized_ask, any) {
            return Some(shadow);
        }
        {
            let map = buffers_read();
            let mut scanned = 0usize;
            let mut max_skipped_end = 0u64;
            let mut matched: Option<(u64, u64, Option<Arc<Shadow>>)> = None;
            for (&k, e) in map.range(..=(address, usize::MAX)).rev().take(64) {
                scanned += 1;
                if e.end >= end {
                    matched = Some((k.0, e.end, e.shadow.clone()));
                    break;
                }
                if e.end > max_skipped_end {
                    max_skipped_end = e.end;
                }
            }
            match matched {
                Some((e_start, e_end, Some(shadow))) => {
                    if quick {
                        let next_start = if address == u64::MAX {
                            u64::MAX
                        } else {
                            map.range((address + 1, 0)..).next().map_or(u64::MAX, |(k, _)| k.0)
                        };
                        let tag = build_buf_range_tag(address, e_start, e_end, max_skipped_end, next_start);
                        let b_changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
                        FOUND_RANGE_V2.with_borrow_mut(|c| c.insert(tag, b_changed, &shadow));
                    }
                    return Some(shadow);
                }
                Some((_, _, None)) => {}
                None => {
                    let info = if quick && max_skipped_end <= address {
                        let no_buf_lo = if scanned < 64 { max_skipped_end } else { address };
                        let no_buf_hi = if address == u64::MAX {
                            u64::MAX
                        } else {
                            map.range((address + 1, 0)..).next().map_or(u64::MAX, |(k, _)| k.0)
                        };
                        let b_changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
                        Some((b_changed, no_buf_lo, no_buf_hi))
                    } else {
                        None
                    };
                    drop(map);
                    let no_buf = if override_reach.is_none() { info } else { None };
                    return loose_with_reach_and_cache(address, end, unsized_ask, any, override_reach, no_buf);
                }
            }
        }
    } else if quick && let Some(shadow) = found(address, len) {
        return Some(shadow);
    }
    let end = address.checked_add(len.max(1))?;
    if !v2 {
        let map = buffers_read();
        match map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end) {
            // The copy is made already (nearly always).
            Some((_, Entry { shadow: Some(shadow), .. })) => {
                if quick {
                    // (Nobody changes the map while this lock is held.)
                    remember(address, len, BUFFERS_CHANGED.load(Ordering::SeqCst), shadow);
                }
                return Some(shadow.clone());
            }
            Some(_) => {}
            None => {
                drop(map);
                return loose_with_reach(address, end, len <= 1, any, override_reach);
            }
        }
    }
    if crate::host::residency_unlock() {
        let mut newly_made = false;
        return match resolve_buffer_outside(
            &BUFFERS,
            buffers,
            &BUFFERS_IN_FLIGHT,
            &IN_PLACE_GEN,
            address,
            end,
            make_buffer_shadow,
            |s| s.place.is_some(),
            crate::host::retire,
            || {
                newly_made = true;
                OUTSIDE_STATS[2].fetch_add(1, Ordering::Relaxed);
            },
            || {
                OUTSIDE_STATS[3].fetch_add(1, Ordering::Relaxed);
            },
        ) {
            BufferLookupResult::Found(shadow) => {
                if newly_made && crate::card_owner::on() && shadow.card.is_some() {
                    let map = buffers_read();
                    if let Some((_, entry)) = map
                        .range(..=(shadow.start, usize::MAX))
                        .rev()
                        .take(64)
                        .find(|(_, e)| e.shadow.as_ref().is_some_and(|s| Arc::ptr_eq(s, &shadow)))
                    {
                        shadow.owner.apply_hints(entry.hints.load(Ordering::Acquire), shadow.written());
                    }
                }
                Some(shadow)
            }
            BufferLookupResult::NotInBuffers => loose_with_reach(address, end, len <= 1, any, override_reach),
            BufferLookupResult::Failed => None,
        };
    }
    let mut map = buffers();
    let key = map
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k);
    let Some(key) = key else {
        drop(map);
        return loose_with_reach(address, end, len <= 1, any, override_reach);
    };
    let entry = map.get_mut(&key)?;
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        let shadow = make_buffer_shadow(key, len)?;
        if crate::card_owner::on() && shadow.card.is_some() {
            shadow.owner.apply_hints(entry.hints.load(Ordering::Acquire), shadow.written());
        }
        entry.shadow = Some(shadow);
    }
    entry.shadow.clone()
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end ([`reach`] past the cell), and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// What an ask without a length can read past the end of its 4 MiB cell,
/// in bytes: 2 MiB unless `VICTORY_WINDOW_REACH_KB` says otherwise (a
/// multiple of 64, 4096 at the most; 0: nothing, as before).
/// A root view has no length: the console reads from its address as far as
/// the program goes. The title binds each mesh's vertex block that way, and
/// the block's streams lie megabytes apart (positions, then normals, texture
/// coordinates, part numbers). A window that ended with the cell cut off
/// every block that began near the cell's end: what lay past it read zeros,
/// so a vehicle's body came out with triangles drawn to its origin and no
/// normals or texture coordinates. (One captured frame: 3,613 such views, 4
/// with a stream that began past its window; a van's block of 1.1 MB began
/// 128 KiB below the line.)
/// shortcut: a block longer than this that begins nearer than its length to
/// the line is still cut off; the longest stream offset seen is 2.4 MB. The
/// whole next cell would hold them all and makes every such window 8 MiB:
/// `VICTORY_WINDOW_REACH_KB=4096` (F1: WHOLE VEHICLE MESHES). A van drawn as one
/// flat, unlit colour among lit vehicles (owner's picture, 2 Dec 2026) is what
/// a block cut off after its positions gives: normals and texture coordinates
/// of zero.
/// `VICTORY_HW_RT_WHOLE_VEHICLES` (OFF when unset on non-RT; ON by default
/// under `VICTORY_HW_RT=1` unless `=0`): raises the default unsized root-SRV
/// window reach from 2 MiB to 4 MiB when `VICTORY_WINDOW_REACH_KB` is unset so
/// large vehicle vertex blocks (stream offsets up to 2.4+ MiB) are never cut
/// off into flat unlit green cars (`S\v198\cars.md`).
fn hw_rt_whole_vehicles() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::flicker_diag::parse_rt_default_flag(
            std::env::var("VICTORY_HW_RT_WHOLE_VEHICLES").ok().as_deref(),
            crate::hwrt::requested(),
        )
    })
}

fn reach() -> u64 {
    static REACH: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *REACH.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_REACH_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        let reach = reach_of_for(kb, hw_rt_whole_vehicles() || stream_bound_safe());
        tracing::info!(
            reach_kb = reach >> 10,
            "an ask without a length (a root view: a mesh's vertex block) reads so far past its 4 MiB cell; a block \
             of up to reach_kb is whole wherever it begins in the cell (VICTORY_WINDOW_REACH_KB; 4096: the whole \
             next cell, every such window 8 MiB instead of 6)"
        );
        reach
    })
}

/// Of `windows` (bytes, whether an ask without a length named it): how many
/// and their bytes, then those asked for without a length and their bytes.
fn census(windows: impl Iterator<Item = (u64, bool)>) -> [u64; 4] {
    let mut out = [0u64; 4];
    for (bytes, unsized_ask) in windows {
        out[0] += 1;
        out[1] += bytes;
        if unsized_ask {
            out[2] += 1;
            out[3] += bytes;
        }
    }
    out
}

/// For the frame line in every build: the windows outside buffers alive and
/// their bytes, and of them those asked for without a length (root views),
/// which [`reach`] makes longer, and their bytes; then the reach in bytes and
/// the bytes of windows' sides in the card's memory ([`window_card_most`]);
/// last the bytes of title memory the windows lie over, each byte once
/// ([`cover`]: the windows' bytes less this is memory held twice).
/// Under the read lock (the diagnostics' memory line takes the writer lock).
pub(crate) fn window_census() -> [u64; 7] {
    let ([n, bytes, unsized_n, unsized_bytes], covered) = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let counted = census(
            loose
                .values()
                .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
                .map(|s| (s.len, s.unsized_asks.load(Ordering::Relaxed) > 0)),
        );
        (counted, cover(loose.keys().copied()))
    };
    [n, bytes, unsized_n, unsized_bytes, reach(), WINDOW_CARD_BYTES.load(Ordering::Relaxed), covered]
}

/// The reach in bytes for a setting in KiB: a multiple of 64 KiB up to
/// 4 MiB; otherwise 2 MiB (or 4 MiB when `whole_vehicles` is true).
fn reach_of_for(kb: Option<u64>, whole_vehicles: bool) -> u64 {
    match kb {
        Some(kb) if kb % 64 == 0 && kb <= 4096 => kb << 10,
        None if whole_vehicles => 4 << 20,
        _ => 2 << 20,
    }
}

/// [`reach_of`] with `stream_bound_safe`: when `VICTORY_STREAM_BOUND_SAFE=1`
/// and `VICTORY_WINDOW_REACH_KB` is unset, defaults to 4 MiB (full next cell)
/// so large vehicle vertex blocks (2.4–4 MiB) are never cut off after positions.
#[cfg_attr(not(test), allow(dead_code))]
fn reach_of_with(kb: Option<u64>, stream_bound_safe: bool) -> u64 {
    reach_of_for(kb, stream_bound_safe)
}

/// The reach in bytes for a setting in KiB: a multiple of 64 KiB up to
/// 4 MiB, 2 MiB for anything else.
#[cfg_attr(not(test), allow(dead_code))]
fn reach_of(kb: Option<u64>) -> u64 {
    reach_of_for(kb, false)
}

/// The window (start, bytes) of an ask without a length at `address`: its
/// 4 MiB cell and `reach` bytes of the next ([`reach`]).
fn unsized_window(address: u64, reach: u64) -> (u64, u64) {
    (address & !(WINDOW - 1), WINDOW + reach)
}

/// The window an ask names. An ask without a length names its cell's long
/// window ([`unsized_window`]); so does an ask with a length whose window on
/// `grid` is that very cell, so that a cell's memory is held once whoever
/// asks (two windows of one cell are two copies of its memory). Other asks
/// with a length (cut finer than a cell, or over more than one) name the
/// window they did.
fn named_window(address: u64, end: u64, unsized_ask: bool, grid: u64, reach: u64) -> (u64, u64) {
    let long = unsized_window(address, reach);
    if unsized_ask {
        return long;
    }
    let sized = window_of(address, end, grid);
    if sized == (long.0, WINDOW) { long } else { sized }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell and [`reach`] on; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell and `reach` bytes on
/// ([`reach`]).
fn tail_of(address: u64, end: u64, reach: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len + reach - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    with_loose_read(|loose| cover(loose.keys().copied()))
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64, reach: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len + reach)
        .min()
}

/// As [`longest_tail`], for `VICTORY_VEHICLE_STREAM_SAFE=1` adaptive tail reach:
/// accepts any existing tail in `cell` starting at or below `step` whose end
/// reaches AT LEAST `cell + len + reach` (preferring lowest start, then longest
/// span so asks upgrade cleanly onto a merged wider tail).
fn longest_tail_covering(
    windows: impl Iterator<Item = (u64, u64)>,
    address: u64,
    end: u64,
    reach: u64,
) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    let min_end = cell + len + reach;
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes >= min_end)
        .min_by_key(|&(start, bytes)| (start, std::cmp::Reverse(bytes)))
}

/// Tail window created on a miss under `VICTORY_VEHICLE_STREAM_SAFE=1`:
/// merges with any existing unsized tail windows in the same 4 MiB cell
/// (preserving their lowest start and furthest end, while ignoring small sized
/// windows contained within the cell) so multiple asks in one cell converge to
/// a single host window regardless of arrival order.
fn merged_tail_of(
    cell_windows: impl Iterator<Item = (u64, u64)>,
    address: u64,
    end: u64,
    base_reach: u64,
    eff_reach: u64,
) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let cell_end = cell + len;
    let min_tail_end = cell_end + base_reach.max(1);
    let mut start = address & !(TAIL_STEP - 1);
    let mut tail_end = cell_end + eff_reach;
    for (w_start, w_bytes) in cell_windows {
        let w_end = w_start + w_bytes;
        if w_start >= cell && w_start < cell_end && w_end >= min_tail_end {
            if w_start < start {
                start = w_start;
            }
            if w_end > tail_end {
                tail_end = w_end;
            }
        }
    }
    (start, tail_end - start)
}

/// Whether `[address, address + len)` lies in one title buffer.
pub(crate) fn in_buffer(address: u64, len: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(len)?;
    let map = buffers_read();
    let found = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end);
    found.map(|(k, e)| (k.0, e.end - k.0))
}

/// Whether a title buffer of at most `most` bytes lies in `[address, address
/// + len)`, all of it or in part.
pub(crate) fn small_buffer_in(address: u64, len: u64, most: u64) -> bool {
    let map = buffers_read();
    map.range((address.saturating_sub(most), 0)..(address + len, 0))
        .any(|(key, entry)| entry.end > address && entry.end - key.0 <= most)
}

/// A copy of the memory `[start, start + len)` (an arena of
/// [`crate::memory`]'s, its directory, title memory around a small buffer)
/// for the programs that find memory by address, on the card: the structures
/// rays are traced through, read with every step of every ray.
///
/// What shaders write there by address is not brought back, so the copy is
/// the only place that has it. The CPU's side holds the bytes as they were
/// last taken, and only dwords that changed since go up.
pub(crate) fn by_address(start: u64, len: u64) -> Option<Arc<Shadow>> {
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    // At most so much on the card's own memory (4 GiB unless
    // `VICTORY_MEMORY_CARD_MB` says otherwise), and while it has room; past
    // that the side shaders see is in the PC's memory.
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static USED: AtomicU64 = AtomicU64::new(0);
    let most = *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_MEMORY_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mb.unwrap_or(4096) << 20
    });
    let room = host.video_memory().is_none_or(|[budget, used, ..]| used + len < budget / 100 * 97);
    let (staging, data) = if no_mirror_active()
        && let Some((lazy, data)) = CardCpu::lazy_committed(len)
    {
        (lazy, data)
    } else {
        let (staging, data) = host.shared_buffer(len)?;
        crate::host::name(&staging, || format!("title memory {start:#x}+{len:#x} by address, the CPU's side"));
        (CardCpu::from_shared(staging, len), data)
    };
    let on_card = if room && USED.fetch_add(len, Ordering::Relaxed) + len <= most {
        host.uav_buffer(len)
    } else {
        None
    };
    let buffer = match on_card {
        Some(buffer) => buffer,
        None => host.shared_buffer(len)?.0,
    };
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} by address"));
    // (Counted down with the windows' on the card when it goes.)
    WINDOW_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card {
        staging,
        before: std::sync::OnceLock::new(),
        before_lock: Mutex::new(()),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        touched: Default::default(),
        me: std::sync::OnceLock::new(),
        size: len,
        nomirror: NoMirror::default(),
    });
    shadow.owner.init_card(len, true, 0);
    let shadow = Arc::new(shadow);
    carded(&shadow);
    Some(shadow)
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: std::sync::RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> = std::sync::RwLock::new(BTreeMap::new());
/// Total bytes of loose windows currently in [`LOOSE`].
static LOOSE_BYTES: AtomicU64 = AtomicU64::new(0);
/// Incremented under `LOOSE.write()` / `BUFFERS.write()` by [`in_place_let_go`]
/// so an in-place shadow built outside those locks is never installed stale.
static IN_PLACE_GEN: AtomicU64 = AtomicU64::new(0);
/// In-flight loose-window creations when `VICTORY_RESIDENCY_UNLOCK=1`.
/// Lock order: always acquired AFTER `LOOSE`, never before.
static LOOSE_IN_FLIGHT: Mutex<BTreeMap<(u64, u64), Arc<InFlightPending<Arc<Shadow>>>>> =
    Mutex::new(BTreeMap::new());
/// In-flight title-buffer shadow creations when `VICTORY_RESIDENCY_UNLOCK=1`,
/// keyed by `(start, resource, end, gen)` so concurrent unregister/recreate or
/// resize of `(start, resource)` never dedupes into a mismatched shadow.
/// Lock order: always acquired AFTER `BUFFERS`, never before.
type BufferFlightKey = (u64, usize, u64, u64);
static BUFFERS_IN_FLIGHT: Mutex<BTreeMap<BufferFlightKey, Arc<InFlightPending<Arc<Shadow>>>>> =
    Mutex::new(BTreeMap::new());
/// Out-of-lock shadow creation stats (`VICTORY_RESIDENCY_UNLOCK=1`):
/// `[loose_made, loose_waited, buf_made, buf_waited]`.
static OUTSIDE_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

const OUTSIDE_MAX_RETRIES: usize = 8;

fn with_loose_read_for<R>(
    unlock: bool,
    map: &std::sync::RwLock<BTreeMap<(u64, u64), Arc<Shadow>>>,
    f: impl FnOnce(&BTreeMap<(u64, u64), Arc<Shadow>>) -> R,
) -> R {
    if unlock {
        let loose = map.read().unwrap_or_else(|e| e.into_inner());
        f(&loose)
    } else {
        let loose = map.write().unwrap_or_else(|e| e.into_inner());
        f(&loose)
    }
}

fn with_loose_read<R>(f: impl FnOnce(&BTreeMap<(u64, u64), Arc<Shadow>>) -> R) -> R {
    with_loose_read_for(crate::host::residency_unlock(), &LOOSE, f)
}

/// Resolution of an in-flight out-of-lock shadow creation.
#[derive(Clone, Debug, PartialEq, Eq)]
enum PendingOutcome<V> {
    /// Installed in the map and valid to return.
    Ready(V),
    /// Invalidated by an `IN_PLACE_GEN` / resize / unregister / unwind race;
    /// creator and waiters must retry lookup instead of using a stale/orphaned copy.
    Retry,
    /// Allocation itself failed (`None`).
    Failed,
}

/// One in-flight shadow creation shared with concurrent askers of the same key
/// (`VICTORY_RESIDENCY_UNLOCK=1`). Leaf lock: never acquires `LOOSE`, `BUFFERS`,
/// or `*_IN_FLIGHT`.
struct InFlightPending<V> {
    done: Mutex<Option<PendingOutcome<V>>>,
    cv: std::sync::Condvar,
}

impl<V: Clone> InFlightPending<V> {
    const fn new() -> Self {
        Self {
            done: Mutex::new(None),
            cv: std::sync::Condvar::new(),
        }
    }

    fn finish(&self, outcome: PendingOutcome<V>) {
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        *done = Some(outcome);
        self.cv.notify_all();
    }

    fn wait(&self) -> PendingOutcome<V> {
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(result) = done.as_ref() {
                return result.clone();
            }
            done = self.cv.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Ensures an in-flight key is removed from `table` and waiters are woken with
/// [`PendingOutcome::Retry`] if the creator panics or exits early before committing.
struct InFlightGuard<'a, K: Ord + Copy, V: Clone> {
    table: &'a Mutex<BTreeMap<K, Arc<InFlightPending<V>>>>,
    key: K,
    pending: Arc<InFlightPending<V>>,
    armed: bool,
}

impl<'a, K: Ord + Copy, V: Clone> InFlightGuard<'a, K, V> {
    fn new(
        table: &'a Mutex<BTreeMap<K, Arc<InFlightPending<V>>>>,
        key: K,
        pending: Arc<InFlightPending<V>>,
    ) -> Self {
        Self {
            table,
            key,
            pending,
            armed: true,
        }
    }

    /// Disarms the drop guard once the caller has removed `key` from `table`
    /// under the map write lock, returning the `Arc<InFlightPending<V>>` to
    /// notify waiters outside the map lock.
    fn disarm(mut self) -> Arc<InFlightPending<V>> {
        self.armed = false;
        self.pending.clone()
    }
}

impl<K: Ord + Copy, V: Clone> Drop for InFlightGuard<'_, K, V> {
    fn drop(&mut self) {
        if self.armed {
            let mut table = self.table.lock().unwrap_or_else(|e| e.into_inner());
            if table.get(&self.key).is_some_and(|p| Arc::ptr_eq(p, &self.pending)) {
                table.remove(&self.key);
            }
            drop(table);
            self.pending.finish(PendingOutcome::Retry);
        }
    }
}

enum BufferLookupResult<V> {
    Found(V),
    NotInBuffers,
    Failed,
}

#[allow(clippy::too_many_arguments)]
fn resolve_buffer_outside<'a, V: Clone>(
    buffers_lock: &'a std::sync::RwLock<BTreeMap<(u64, usize), Entry<V>>>,
    mut write_lock: impl FnMut() -> std::sync::RwLockWriteGuard<'a, BTreeMap<(u64, usize), Entry<V>>>,
    in_flight_lock: &Mutex<BTreeMap<BufferFlightKey, Arc<InFlightPending<V>>>>,
    in_place_gen_atomic: &AtomicU64,
    address: u64,
    end: u64,
    mut make: impl FnMut((u64, usize), u64) -> Option<V>,
    is_in_place: impl Fn(&V) -> bool,
    mut retire: impl FnMut(V),
    mut on_made: impl FnMut(),
    mut on_waited: impl FnMut(),
) -> BufferLookupResult<V> {
    for _ in 0..OUTSIDE_MAX_RETRIES {
        let (key, buf_end, buf_gen, flight_key, pending, in_place_gen) = {
            let map = buffers_lock.read().unwrap_or_else(|e| e.into_inner());
            let mut in_flight = in_flight_lock.lock().unwrap_or_else(|e| e.into_inner());
            let found_entry = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end);
            match found_entry {
                None => {
                    return BufferLookupResult::NotInBuffers;
                }
                Some((_, Entry { shadow: Some(shadow), .. })) => {
                    return BufferLookupResult::Found(shadow.clone());
                }
                Some((&key, Entry { end: buf_end, generation: buf_gen, shadow: None, .. })) => {
                    let flight_key = (key.0, key.1, *buf_end, *buf_gen);
                    if let Some(wait_on) = in_flight.get(&flight_key).cloned() {
                        drop(in_flight);
                        drop(map);
                        on_waited();
                        match wait_on.wait() {
                            PendingOutcome::Ready(v) => return BufferLookupResult::Found(v),
                            PendingOutcome::Failed => return BufferLookupResult::Failed,
                            PendingOutcome::Retry => continue,
                        }
                    }
                    let pending = Arc::new(InFlightPending::new());
                    in_flight.insert(flight_key, pending.clone());
                    (key, *buf_end, *buf_gen, flight_key, pending, in_place_gen_atomic.load(Ordering::Acquire))
                }
            }
        };
        let guard = InFlightGuard::new(in_flight_lock, flight_key, pending);
        let made = make(key, buf_end - key.0);
        let (pending, outcome, to_retire, retry_self) = {
            let mut map = write_lock();
            let mut in_flight = in_flight_lock.lock().unwrap_or_else(|e| e.into_inner());
            in_flight.remove(&flight_key);
            let (outcome, to_retire, retry_self) = match made {
                None => (PendingOutcome::Failed, None, false),
                Some(shadow) => {
                    if is_in_place(&shadow) && in_place_gen_atomic.load(Ordering::Acquire) != in_place_gen {
                        (PendingOutcome::Retry, Some(shadow), true)
                    } else if let Some(entry) = map.get_mut(&key)
                        && entry.end == buf_end
                        && entry.generation == buf_gen
                    {
                        if let Some(existing) = &entry.shadow {
                            (PendingOutcome::Ready(existing.clone()), Some(shadow), false)
                        } else {
                            entry.shadow = Some(shadow.clone());
                            on_made();
                            (PendingOutcome::Ready(shadow), None, false)
                        }
                    } else {
                        // Entry was unregistered, resized, or recreated while `make` ran.
                        (PendingOutcome::Retry, Some(shadow), true)
                    }
                }
            };
            (guard.disarm(), outcome, to_retire, retry_self)
        };
        if let Some(stale) = to_retire {
            retire(stale);
        }
        pending.finish(outcome.clone());
        if retry_self {
            continue;
        }
        return match outcome {
            PendingOutcome::Ready(v) => BufferLookupResult::Found(v),
            PendingOutcome::Failed => BufferLookupResult::Failed,
            PendingOutcome::Retry => continue,
        };
    }
    BufferLookupResult::Failed
}

fn loose_insert(map: &mut BTreeMap<(u64, u64), Arc<Shadow>>, key: (u64, u64), shadow: Arc<Shadow>) {
    let len = shadow.len;
    if let Some(old) = map.insert(key, shadow) {
        LOOSE_BYTES.fetch_sub(old.len, Ordering::Relaxed);
    }
    LOOSE_BYTES.fetch_add(len, Ordering::Relaxed);
    LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
}

fn loose_remove(map: &mut BTreeMap<(u64, u64), Arc<Shadow>>, key: &(u64, u64)) -> Option<Arc<Shadow>> {
    let removed = map.remove(key)?;
    LOOSE_BYTES.fetch_sub(removed.len, Ordering::Relaxed);
    LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
    Some(removed)
}

/// `VICTORY_WINDOW_IDLE_PACE=1` (off by default): during loading RAM spikes
/// (when available physical RAM is tight and loose windows exceed steady-play
/// levels), let go of unreferenced idle loose windows after 500 ms (and wake
/// the off-thread sweeper every 500 ms) instead of 2,000 ms / 1,000 ms.
/// Leaves gameplay/spin untouched and never lowers texture quality.
fn window_idle_pace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_WINDOW_IDLE_PACE").is_some_and(|v| v == "1");
        if on {
            tracing::info!("window idle pacing on for loading RAM peaks (VICTORY_WINDOW_IDLE_PACE=1)");
        }
        on
    })
}

fn window_idle_pace_for(pace_on: bool, avail_phys: Option<u64>, loose_bytes: u64) -> bool {
    if !pace_on {
        return false;
    }
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    match avail_phys {
        Some(avail) if avail < GIB => loose_bytes > 1800 * MIB,
        Some(avail) if avail < 2 * GIB => loose_bytes > 2450 * MIB,
        _ => false,
    }
}

fn window_idle_ms_for(base_ms: u64, pace_on: bool, avail_phys: Option<u64>, loose_bytes: u64) -> u64 {
    if window_idle_pace_for(pace_on, avail_phys, loose_bytes) {
        base_ms.min(500)
    } else {
        base_ms
    }
}

/// Cached check for [`crate::host::sweep`] (refreshed at most every 250 ms)
/// so the off-thread sweeper can run every 500 ms during loading RAM peaks.
pub(crate) fn window_idle_pace_active() -> bool {
    if !window_idle_pace() {
        return false;
    }
    const MIB: u64 = 1 << 20;
    let loose = LOOSE_BYTES.load(Ordering::Relaxed);
    if loose <= 1800 * MIB {
        return false;
    }
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static CACHED_AVAIL: AtomicU64 = AtomicU64::new(u64::MAX);
    let now = crate::host::coarse_ms();
    let last = LAST_MS.load(Ordering::Relaxed);
    let cached = CACHED_AVAIL.load(Ordering::Relaxed);
    let avail = if cached != u64::MAX && now.saturating_sub(last) < 250 {
        Some(cached)
    } else {
        let fresh = crate::host::available_physical_ram();
        if let Some(a) = fresh {
            CACHED_AVAIL.store(a.min(u64::MAX - 1), Ordering::Relaxed);
            LAST_MS.store(now, Ordering::Relaxed);
        }
        fresh
    };
    window_idle_pace_for(true, avail, loose)
}

/// `VICTORY_LOOSE_READ=1` (off): with `VICTORY_WINDOW_TAILS` or a grid finer
/// than the 4 MiB cell, unsized tail asks and fine-grid `any` asks previously
/// bypassed the read lock and took `LOOSE` for writing on every lookup,
/// serializing recording threads. With this switch on, the chosen window key
/// is looked up under the read lock first and only a miss takes the write
/// lock, where the same choice is repeated. Hand-ported from FoxHound
/// `c9d1c41` (`readmet3xt-lab`, after `VIctory-SandBar` `d0132b24` by
/// `SandBar-developer`, GPL-3.0). Read once.
fn loose_read() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LOOSE_READ").is_some_and(|v| v == "1"))
}

/// Window key chosen for a tail ask (`unsized_ask && tails_on`) or a fine-grid
/// `any` ask (otherwise) among existing keys `there` in the same cell. Matches
/// the write-lock selection in [`loose_with_reach`].
#[cfg_attr(not(test), allow(dead_code))]
fn choose_loose_key(
    there: impl Iterator<Item = (u64, u64)>,
    address: u64,
    end: u64,
    unsized_ask: bool,
    tails_on: bool,
    reach_bytes: u64,
    named: (u64, u64),
) -> (u64, u64) {
    choose_loose_key_with(there, address, end, unsized_ask, tails_on, reach_bytes, false, named)
}

#[allow(clippy::too_many_arguments)]
fn choose_loose_key_with(
    there: impl Iterator<Item = (u64, u64)>,
    address: u64,
    end: u64,
    unsized_ask: bool,
    tails_on: bool,
    reach_bytes: u64,
    cover_tails: bool,
    named: (u64, u64),
) -> (u64, u64) {
    if unsized_ask && tails_on {
        if cover_tails {
            longest_tail_covering(there, address, end, reach_bytes)
                .unwrap_or_else(|| tail_of(address, end, reach_bytes))
        } else {
            longest_tail(there, address, end, reach_bytes)
                .unwrap_or_else(|| tail_of(address, end, reach_bytes))
        }
    } else {
        holder(there, address, end).unwrap_or(named)
    }
}

fn loose_with_reach(
    address: u64,
    end: u64,
    unsized_ask: bool,
    any: bool,
    override_reach: Option<u64>,
) -> Option<Arc<Shadow>> {
    loose_with_reach_and_cache(address, end, unsized_ask, any, override_reach, None)
}

fn loose_with_reach_and_cache(
    address: u64,
    end: u64,
    unsized_ask: bool,
    any: bool,
    override_reach: Option<u64>,
    no_buf: Option<(u64, u64, u64)>,
) -> Option<Arc<Shadow>> {
    let (cell, _) = window_of(address, end, WINDOW);
    let base_reach = reach();
    let (eff_reach, cover_tails) = match override_reach {
        Some(r) => (r, true),
        None => (base_reach, false),
    };
    let named = named_window(address, end, unsized_ask, window(), eff_reach);
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        // (Read first: the lines are shared by all recording threads.)
        let now = crate::host::moment();
        if shadow.used.load(Ordering::Relaxed) != now {
            shadow.used.store(now, Ordering::Relaxed);
        }
        if shadow.asked[0].load(Ordering::Relaxed) > address {
            shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        }
        if shadow.asked[1].load(Ordering::Relaxed) < end {
            shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        }
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    // The window is there already (nearly always): readers share the lock.
    if !(unsized_ask && tails()) && !(any && fine() && !unsized_ask) {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let mut chosen_key = named;
        let shadow = map.get(&named).or_else(|| {
            if any && !unsized_ask {
                let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
                let taken = holder(there, address, end).and_then(|key| {
                    chosen_key = key;
                    map.get(&key)
                });
                // (The named window is not there: what is taken is another.)
                if taken.is_some() {
                    TAKEN[0].fetch_add(1, Ordering::Relaxed);
                    TAKEN[1].fetch_add(named.1, Ordering::Relaxed);
                }
                taken
            } else if cover_tails && unsized_ask {
                let need_end = named.0 + named.1;
                let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
                holder(there, address, need_end).and_then(|key| map.get(&key))
            } else {
                None
            }
        });
        if let Some(shadow) = shadow {
            if !unsized_ask && !any && let Some((b_gen, no_buf_lo, no_buf_hi)) = no_buf {
                let (win_start, win_len) = chosen_key;
                let win_end = win_start.saturating_add(win_len);
                let safe_lo = no_buf_lo.max(win_start);
                let safe_hi = no_buf_hi.min(win_end);
                if safe_lo <= address && address < safe_hi {
                    let l_gen = LOOSE_CHANGED.load(Ordering::SeqCst);
                    LOOSE_RANGE_V2.with_borrow_mut(|c| {
                        c.insert(
                            LooseRangeTag { safe_lo, safe_hi, win_start, win_len, mode: 0 },
                            b_gen,
                            l_gen,
                            shadow,
                        );
                    });
                }
            }
            note(shadow);
            return Some(shadow.clone());
        }
    } else if loose_read() {
        // (`VICTORY_LOOSE_READ`: check the window this tail or fine-grid ask
        // would take under the read lock first; only a miss falls through to
        // the write lock below, where the same choice is repeated.)
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        let key = choose_loose_key_with(there, address, end, unsized_ask, tails(), eff_reach, cover_tails, named);
        if let Some(shadow) = map.get(&key) {
            if let Some((b_gen, no_buf_lo, no_buf_hi)) = no_buf {
                let (win_start, win_len) = key;
                let win_end = win_start.saturating_add(win_len);
                let cell_end = cell.saturating_add(WINDOW);
                let l_gen = LOOSE_CHANGED.load(Ordering::SeqCst);
                if unsized_ask && tails() {
                    let expected_end = cell.saturating_add(WINDOW).saturating_add(reach());
                    if win_start >= cell
                        && win_start % TAIL_STEP == 0
                        && win_end == expected_end
                    {
                        let safe_lo = no_buf_lo.max(win_start);
                        let safe_hi = no_buf_hi.min(cell_end).min(win_end);
                        if safe_lo <= address && address < safe_hi {
                            LOOSE_RANGE_V2.with_borrow_mut(|c| {
                                c.insert(
                                    LooseRangeTag { safe_lo, safe_hi, win_start, win_len, mode: 1 },
                                    b_gen,
                                    l_gen,
                                    shadow,
                                );
                            });
                        }
                    }
                } else if !unsized_ask && any && fine() {
                    let next_loose = if address == u64::MAX {
                        u64::MAX
                    } else {
                        map.range((address + 1, 0)..).next().map_or(u64::MAX, |(k, _)| k.0)
                    };
                    let mut safe_lo = no_buf_lo.max(win_start).max(cell);
                    for (&(ks, kl), _) in map.range((cell, 0)..=(address, u64::MAX)) {
                        if (ks, kl) != (win_start, win_len)
                            && (kl > win_len || (kl == win_len && ks < win_start))
                        {
                            safe_lo = safe_lo.max(ks.saturating_add(kl));
                        }
                    }
                    let safe_hi = no_buf_hi.min(next_loose).min(cell_end).min(win_end);
                    if safe_lo <= address && address < safe_hi {
                        LOOSE_RANGE_V2.with_borrow_mut(|c| {
                            c.insert(
                                LooseRangeTag { safe_lo, safe_hi, win_start, win_len, mode: 2 },
                                b_gen,
                                l_gen,
                                shadow,
                            );
                        });
                    }
                }
            }
            note(shadow);
            return Some(shadow.clone());
        }
    }
    if crate::host::residency_unlock() {
        return loose_outside_with(cell, address, end, unsized_ask, any, base_reach, eff_reach, cover_tails, named, &note);
    }
    let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    let (start, len) = if unsized_ask && tails() {
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        if cover_tails {
            longest_tail_covering(there, address, end, eff_reach).unwrap_or_else(|| {
                let cell_win = map.range((cell, 0)..(cell + WINDOW, 0)).map(|(key, _)| *key);
                merged_tail_of(cell_win, address, end, base_reach, eff_reach)
            })
        } else {
            longest_tail(there, address, end, eff_reach).unwrap_or_else(|| tail_of(address, end, eff_reach))
        }
    } else if any && (fine() || take_longer()) && !unsized_ask {
        // The windows that begin in the ask's cell at or below the ask (one
        // that begins in a cell below and reaches this far is passed over:
        // the ask then makes its own).
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        let held = holder(there, address, end);
        if !fine()
            && let Some(held) = held
            && held != named
            && !map.contains_key(&named)
        {
            TAKEN[0].fetch_add(1, Ordering::Relaxed);
            TAKEN[1].fetch_add(named.1, Ordering::Relaxed);
        }
        held.unwrap_or(named)
    } else if cover_tails && unsized_ask {
        let need_end = named.0 + named.1;
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        holder(there, address, need_end).unwrap_or(named)
    } else {
        named
    };
    if let Some(shadow) = map.get(&(start, len)) {
        note(shadow);
        return Some(shadow.clone());
    }
    loose_insert_default(&mut map, start, len, &note)
}

/// Builds the host copy of loose window `(start, len)`. Called either under
/// `LOOSE.write()` (default) or outside all locks when
/// `VICTORY_RESIDENCY_UNLOCK=1`.
fn make_loose_shadow(start: u64, len: u64) -> Option<Arc<Shadow>> {
    // In place, if asked for and the window's memory can be opened: the
    // window is the title's own memory, with nothing to copy.
    if let Some(placed) = crate::port::place_for(start, len, true).or_else(|| crate::inplace::place_for(start, len, true)) {
        return Some(Arc::new(Shadow::placed(placed, start, len, true)));
    }
    // One buffer in the card's memory, filled by the CPU through the bus.
    if let Some((buffer, data)) = window_mapped_for(len) {
        crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} mapped on the card"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.window = true;
        shadow.mapped = true;
        return Some(Arc::new(shadow));
    }
    // With `VICTORY_NO_MIRROR=1`: allocate the window's card side first and pair
    // it with a `MEM_RESERVE`-only `CardCpu::Lazy` mirror (0 Private Bytes,
    // 0 DXGI Shared, 0 `MakeResident` until a shader writes the window).
    // Works cleanly with or without `VICTORY_RESIDENCY_UNLOCK=1`.
    let (buffer, data, card) = if no_mirror_active()
        && let Some(on_card) = window_card_for(len)
    {
        crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
        if let Some((lazy, data)) = CardCpu::lazy(len, len) {
            NO_MIRROR_NOW.fetch_add(len, Ordering::Relaxed);
            let card = Card {
                staging: lazy,
                before: std::sync::OnceLock::new(),
                before_lock: Mutex::new(()),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                me: std::sync::OnceLock::new(),
                size: len,
                nomirror: NoMirror {
                    off: std::sync::atomic::AtomicBool::new(true),
                    wrote: AtomicU64::new(0),
                    revived: std::sync::atomic::AtomicU32::new(0),
                    unmapped_land: std::sync::atomic::AtomicBool::new(false),
                },
            };
            (on_card, data, Some(card))
        } else {
            let made = if windows_unpooled() { host()?.shared_buffer_own(len) } else { host()?.shared_buffer(len) };
            let Some((staging, data)) = made else {
                WINDOW_CARD_BYTES.fetch_sub(len, Ordering::Relaxed);
                return None;
            };
            crate::host::name(&staging, || format!("title memory {start:#x}+{len:#x}"));
            let card = Card {
                staging: CardCpu::from_shared(staging, len),
                before: std::sync::OnceLock::new(),
                before_lock: Mutex::new(()),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                me: std::sync::OnceLock::new(),
                size: len,
                nomirror: NoMirror::default(),
            };
            (on_card, data, Some(card))
        }
    } else {
        let (buffer, data, on_card) =
            if use_pair_batch(crate::host::resident_fast(), no_mirror_active()) && windows_unpooled() {
                let host = host()?;
                if try_reserve_window_room(host, len) {
                    if let Some(((shared, data), card)) = host.shared_and_uav_own(len) {
                        (shared, data, Some(card))
                    } else {
                        WINDOW_CARD_BYTES.fetch_sub(len, Ordering::Relaxed);
                        let (shared, data) = host.shared_buffer_own(len)?;
                        (shared, data, None)
                    }
                } else if windows_own() && cards() && host.card_ready() {
                    if let Some(((shared, data), card)) = host.shared_and_shared_own(len) {
                        WINDOW_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
                        (shared, data, Some(card))
                    } else {
                        let (shared, data) = host.shared_buffer_own(len)?;
                        (shared, data, None)
                    }
                } else {
                    let (shared, data) = host.shared_buffer_own(len)?;
                    (shared, data, None)
                }
            } else {
                let (buffer, data) =
                    if windows_unpooled() { host()?.shared_buffer_own(len)? } else { host()?.shared_buffer(len)? };
                let on_card = if !no_mirror_active() { window_card_for(len) } else { None };
                (buffer, data, on_card)
            };
        crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
        // With room for windows on the card (`window_card_most`): shaders get a
        // buffer there, and the one just made is the CPU's side.
        let (buffer, card) = match on_card {
            Some(on_card) => {
                crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
                let card = Card {
                    staging: CardCpu::from_shared(buffer, len),
                    before: std::sync::OnceLock::new(),
                    before_lock: Mutex::new(()),
                    dirty: Mutex::default(),
                    sent: Mutex::default(),
                    touched: Default::default(),
                    me: std::sync::OnceLock::new(),
                    size: len,
                    nomirror: NoMirror::default(),
                };
                (on_card, Some(card))
            }
            None => (buffer, None),
        };
        (buffer, data, card)
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.card = card;
    if shadow.card.is_some() {
        shadow.owner.init_card(len, true, 0);
    }
    let shadow = Arc::new(shadow);
    if shadow.card.is_some() {
        carded(&shadow);
    }
    Some(shadow)
}

/// Resolves a loose-window key against both ready (`map`) and currently
/// building (`in_flight`) tables without holding `LOOSE.write()` across buffer
/// creation (`VICTORY_RESIDENCY_UNLOCK=1`).
enum LooseSlot<V> {
    Ready(V),
    Wait((u64, u64), Arc<InFlightPending<V>>),
    Make((u64, u64), Arc<InFlightPending<V>>),
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
fn claim_loose_slot<V: Clone>(
    map: &BTreeMap<(u64, u64), V>,
    in_flight: &mut BTreeMap<(u64, u64), Arc<InFlightPending<V>>>,
    cell: u64,
    address: u64,
    end: u64,
    unsized_ask: bool,
    any: bool,
    tails_on: bool,
    fine_on: bool,
    take_longer_on: bool,
    reach_bytes: u64,
    named: (u64, u64),
    allow_larger_in_flight: bool,
) -> (LooseSlot<V>, bool) {
    claim_loose_slot_with(
        map,
        in_flight,
        cell,
        address,
        end,
        unsized_ask,
        any,
        tails_on,
        fine_on,
        take_longer_on,
        reach_bytes,
        reach_bytes,
        false,
        named,
        allow_larger_in_flight,
    )
}

#[allow(clippy::too_many_arguments)]
fn claim_loose_slot_with<V: Clone>(
    map: &BTreeMap<(u64, u64), V>,
    in_flight: &mut BTreeMap<(u64, u64), Arc<InFlightPending<V>>>,
    cell: u64,
    address: u64,
    end: u64,
    unsized_ask: bool,
    any: bool,
    tails_on: bool,
    fine_on: bool,
    take_longer_on: bool,
    base_reach: u64,
    reach_bytes: u64,
    cover_tails: bool,
    named: (u64, u64),
    allow_larger_in_flight: bool,
) -> (LooseSlot<V>, bool) {
    let mut took_other = false;
    let key = if unsized_ask && tails_on {
        let extra = in_flight
            .range((cell, 0)..=(address, u64::MAX))
            .map(|(k, _)| *k)
            .filter(|&k| allow_larger_in_flight || k == named);
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(k, _)| *k).chain(extra);
        if cover_tails {
            longest_tail_covering(there, address, end, reach_bytes).unwrap_or_else(|| {
                let extra_cell = in_flight
                    .range((cell, 0)..(cell + WINDOW, 0))
                    .map(|(k, _)| *k)
                    .filter(|&k| allow_larger_in_flight || k == named);
                let cell_win = map.range((cell, 0)..(cell + WINDOW, 0)).map(|(k, _)| *k).chain(extra_cell);
                merged_tail_of(cell_win, address, end, base_reach, reach_bytes)
            })
        } else {
            longest_tail(there, address, end, reach_bytes).unwrap_or_else(|| tail_of(address, end, reach_bytes))
        }
    } else if any && (fine_on || take_longer_on) && !unsized_ask {
        let extra = in_flight
            .range((cell, 0)..=(address, u64::MAX))
            .map(|(k, _)| *k)
            .filter(|&k| allow_larger_in_flight || k == named);
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(k, _)| *k).chain(extra);
        let held = holder(there, address, end);
        if !fine_on
            && let Some(held) = held
            && held != named
            && !map.contains_key(&named)
            && !in_flight.contains_key(&named)
        {
            took_other = true;
        }
        held.unwrap_or(named)
    } else if cover_tails && unsized_ask {
        let need_end = named.0 + named.1;
        let extra = in_flight
            .range((cell, 0)..=(address, u64::MAX))
            .map(|(k, _)| *k)
            .filter(|&k| allow_larger_in_flight || k == named);
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(k, _)| *k).chain(extra);
        holder(there, address, need_end).unwrap_or(named)
    } else {
        named
    };
    if let Some(existing) = map.get(&key) {
        return (LooseSlot::Ready(existing.clone()), took_other);
    }
    if let Some(pending) = in_flight.get(&key) {
        return (LooseSlot::Wait(key, pending.clone()), took_other);
    }
    let pending = Arc::new(InFlightPending::new());
    in_flight.insert(key, pending.clone());
    (LooseSlot::Make(key, pending), took_other)
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
fn resolve_loose_outside<V: Clone>(
    loose_lock: &std::sync::RwLock<BTreeMap<(u64, u64), V>>,
    in_flight_lock: &Mutex<BTreeMap<(u64, u64), Arc<InFlightPending<V>>>>,
    in_place_gen_atomic: &AtomicU64,
    cell: u64,
    address: u64,
    end: u64,
    unsized_ask: bool,
    any: bool,
    tails_on: bool,
    fine_on: bool,
    take_longer_on: bool,
    reach_bytes: u64,
    named: (u64, u64),
    note: &impl Fn(&V),
    insert_fn: impl FnMut(&mut BTreeMap<(u64, u64), V>, (u64, u64), V),
    make: impl FnMut(u64, u64) -> Option<V>,
    is_in_place: impl Fn(&V) -> bool,
    retire: impl FnMut(V),
    on_took_other: impl FnMut(),
    on_made: impl FnMut() -> Option<(u64, u64, u64, u64)>,
    on_waited: impl FnMut(),
) -> Option<V> {
    resolve_loose_outside_with(
        loose_lock,
        in_flight_lock,
        in_place_gen_atomic,
        cell,
        address,
        end,
        unsized_ask,
        any,
        tails_on,
        fine_on,
        take_longer_on,
        reach_bytes,
        reach_bytes,
        false,
        named,
        note,
        insert_fn,
        make,
        is_in_place,
        retire,
        on_took_other,
        on_made,
        on_waited,
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve_loose_outside_with<V: Clone>(
    loose_lock: &std::sync::RwLock<BTreeMap<(u64, u64), V>>,
    in_flight_lock: &Mutex<BTreeMap<(u64, u64), Arc<InFlightPending<V>>>>,
    in_place_gen_atomic: &AtomicU64,
    cell: u64,
    address: u64,
    end: u64,
    unsized_ask: bool,
    any: bool,
    tails_on: bool,
    fine_on: bool,
    take_longer_on: bool,
    base_reach: u64,
    reach_bytes: u64,
    cover_tails: bool,
    named: (u64, u64),
    note: &impl Fn(&V),
    mut insert_fn: impl FnMut(&mut BTreeMap<(u64, u64), V>, (u64, u64), V),
    mut make: impl FnMut(u64, u64) -> Option<V>,
    is_in_place: impl Fn(&V) -> bool,
    mut retire: impl FnMut(V),
    mut on_took_other: impl FnMut(),
    mut on_made: impl FnMut() -> Option<(u64, u64, u64, u64)>,
    mut on_waited: impl FnMut(),
) -> Option<V> {
    let mut avoid_larger = false;
    for _ in 0..OUTSIDE_MAX_RETRIES {
        let (slot, in_place_gen) = {
            let map = loose_lock.read().unwrap_or_else(|e| e.into_inner());
            let mut in_flight = in_flight_lock.lock().unwrap_or_else(|e| e.into_inner());
            let (slot, took_other) = claim_loose_slot_with(
                &map,
                &mut in_flight,
                cell,
                address,
                end,
                unsized_ask,
                any,
                tails_on,
                fine_on,
                take_longer_on,
                base_reach,
                reach_bytes,
                cover_tails,
                named,
                !avoid_larger,
            );
            if took_other {
                on_took_other();
            }
            if let LooseSlot::Ready(shadow) = &slot {
                note(shadow);
            }
            (slot, in_place_gen_atomic.load(Ordering::Acquire))
        };
        let ((start, len), pending) = match slot {
            LooseSlot::Ready(shadow) => return Some(shadow),
            LooseSlot::Wait(waited_key, pending) => {
                on_waited();
                match pending.wait() {
                    PendingOutcome::Ready(shadow) => {
                        note(&shadow);
                        return Some(shadow);
                    }
                    PendingOutcome::Retry => continue,
                    PendingOutcome::Failed => {
                        // If we piggybacked on a larger in-flight window that failed
                        // allocation, retry targeting our own smaller `named` window.
                        if waited_key != named && !avoid_larger {
                            avoid_larger = true;
                            continue;
                        }
                        return None;
                    }
                }
            }
            LooseSlot::Make(key, pending) => (key, pending),
        };
        let guard = InFlightGuard::new(in_flight_lock, (start, len), pending);
        let made = make(start, len);
        let (pending, outcome, to_retire, retry_self, logged) = {
            let mut map = loose_lock.write().unwrap_or_else(|e| e.into_inner());
            let mut in_flight = in_flight_lock.lock().unwrap_or_else(|e| e.into_inner());
            in_flight.remove(&(start, len));
            let mut log_count = None;
            let (outcome, to_retire, retry_self) = match made {
                None => (PendingOutcome::Failed, None, false),
                Some(shadow) => {
                    if is_in_place(&shadow) && in_place_gen_atomic.load(Ordering::Acquire) != in_place_gen {
                        (PendingOutcome::Retry, Some(shadow), true)
                    } else if let Some(existing) = map.get(&(start, len)) {
                        note(existing);
                        (PendingOutcome::Ready(existing.clone()), Some(shadow), false)
                    } else {
                        note(&shadow);
                        insert_fn(&mut map, (start, len), shadow.clone());
                        log_count = on_made();
                        (PendingOutcome::Ready(shadow), None, false)
                    }
                }
            };
            (guard.disarm(), outcome, to_retire, retry_self, log_count)
        };
        if let Some(stale) = to_retire {
            retire(stale);
        }
        pending.finish(outcome.clone());
        if let Some((lm, lw, bm, bw)) = logged {
            tracing::info!(
                "residency unlock (VICTORY_RESIDENCY_UNLOCK=1), since the start: loose {lm} made ({lw} waited on same window), buffers {bm} made ({bw} waited on same buffer)"
            );
        }
        if retry_self {
            continue;
        }
        return match outcome {
            PendingOutcome::Ready(shadow) => Some(shadow),
            PendingOutcome::Failed => None,
            PendingOutcome::Retry => continue,
        };
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn loose_outside_with(
    cell: u64,
    address: u64,
    end: u64,
    unsized_ask: bool,
    any: bool,
    base_reach: u64,
    eff_reach: u64,
    cover_tails: bool,
    named: (u64, u64),
    note: &impl Fn(&Shadow),
) -> Option<Arc<Shadow>> {
    resolve_loose_outside_with(
        &LOOSE,
        &LOOSE_IN_FLIGHT,
        &IN_PLACE_GEN,
        cell,
        address,
        end,
        unsized_ask,
        any,
        tails(),
        fine(),
        take_longer(),
        base_reach,
        eff_reach,
        cover_tails,
        named,
        &|s: &Arc<Shadow>| note(s),
        loose_insert,
        make_loose_shadow,
        |s| s.place.is_some(),
        crate::host::retire,
        || {
            TAKEN[0].fetch_add(1, Ordering::Relaxed);
            TAKEN[1].fetch_add(named.1, Ordering::Relaxed);
        },
        || {
            let n = OUTSIDE_STATS[0].fetch_add(1, Ordering::Relaxed) + 1;
            if n == 1 || n.is_multiple_of(500) {
                Some((
                    n,
                    OUTSIDE_STATS[1].load(Ordering::Relaxed),
                    OUTSIDE_STATS[2].load(Ordering::Relaxed),
                    OUTSIDE_STATS[3].load(Ordering::Relaxed),
                ))
            } else {
                None
            }
        },
        || {
            OUTSIDE_STATS[1].fetch_add(1, Ordering::Relaxed);
        },
    )
}

fn loose_insert_default(
    map: &mut BTreeMap<(u64, u64), Arc<Shadow>>,
    start: u64,
    len: u64,
    note: &impl Fn(&Shadow),
) -> Option<Arc<Shadow>> {
    let shadow = make_loose_shadow(start, len)?;
    note(&shadow);
    loose_insert(map, (start, len), shadow.clone());
    Some(shadow)
}

/// Minimum bucket size for recycled [`exact`] buffers: D3D12 committed
/// resources already align to 64 KiB in virtual and physical memory, so
/// rounding small views up lets all views up to 64 KiB share one bucket at no
/// extra RAM cost.
const EXACT_MIN_ALLOC: u64 = 64 << 10;
/// Largest view length [`exact`] accepts.
const EXACT_MOST: u64 = 64 << 20;
/// Cached exact views before throttled pruning begins.
const EXACT_MANY: usize = 256;
/// Frames an unreferenced exact view stays cached before moving to quarantine.
const EXACT_IDLE_FRAMES: u64 = 2;
/// Additional frames an evicted exact buffer stays in quarantine before reuse
/// (on top of waiting for all GPU submissions started or queued at eviction).
const EXACT_QUARANTINE_FRAMES: u64 = 2;

/// Power-of-two host allocation size for a pooled [`exact`] view of `len` bytes.
fn exact_bucket(len: u64) -> u64 {
    len.max(EXACT_MIN_ALLOC).next_power_of_two().min(EXACT_MOST)
}

/// Host allocation size [`exact`] uses for `len` bytes under the current
/// pooling policy (`exact_bucket(len)` when pooled, `len.next_multiple_of(256)`
/// when `VICTORY_EXACT_POOL_MB=0`).
#[cfg(test)]
pub(crate) fn exact_alloc_size(len: u64) -> u64 {
    if exact_pool_limit() > 0 {
        exact_bucket(len)
    } else {
        len.next_multiple_of(256)
    }
}

/// Byte budget for quarantined + ready recycled buffers in [`exact`]
/// (`VICTORY_EXACT_POOL_MB`; `0` disables pooling and bucket rounding; unset
/// defaults to 256 MiB under limited host RAM, else 320 MiB).
fn exact_pool_limit_from(limited_ram: bool, override_mb: Option<u64>) -> u64 {
    match override_mb {
        Some(mb) => mb.saturating_mul(1 << 20),
        None if limited_ram => 256 << 20,
        None => 320 << 20,
    }
}

fn exact_pool_limit() -> u64 {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let asked = std::env::var("VICTORY_EXACT_POOL_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok());
        exact_pool_limit_from(crate::residency::limited_host_ram(), asked)
    })
}

/// An evicted buffer waiting for both frame lag and GPU submission retirement
/// before re-entering the ready pool.
struct Quarantined<B> {
    evicted_frame: u64,
    retired_sub: u64,
    bucket: u64,
    item: B,
}

/// Quarantined and ready-to-reuse buffers for [`exact`], bounded by a byte
/// budget across both stages.
struct ExactPool<B> {
    quarantine: std::collections::VecDeque<Quarantined<B>>,
    ready: BTreeMap<u64, Vec<B>>,
    bytes: u64,
}

impl<B> ExactPool<B> {
    const fn new() -> Self {
        Self {
            quarantine: std::collections::VecDeque::new(),
            ready: BTreeMap::new(),
            bytes: 0,
        }
    }

    /// Moves quarantined buffers whose frame quarantine AND GPU submissions
    /// have both completed into the ready pool.
    fn graduate(&mut self, now_frame: u64, finished_sub: u64) {
        while let Some(front) = self.quarantine.front() {
            if now_frame < front.evicted_frame.saturating_add(EXACT_QUARANTINE_FRAMES)
                || finished_sub < front.retired_sub
            {
                break;
            }
            if let Some(done) = self.quarantine.pop_front() {
                self.ready.entry(done.bucket).or_default().push(done.item);
            }
        }
    }

    /// Places a newly evicted buffer into quarantine if `limit` allows; returns
    /// `Err(item)` if the pool is at capacity (caller must retire it).
    fn push_quarantine(
        &mut self,
        evicted_frame: u64,
        retired_sub: u64,
        bucket: u64,
        item: B,
        limit: u64,
    ) -> Result<(), B> {
        if self.bytes.saturating_add(bucket) > limit {
            return Err(item);
        }
        self.bytes += bucket;
        self.quarantine.push_back(Quarantined {
            evicted_frame,
            retired_sub,
            bucket,
            item,
        });
        Ok(())
    }

    /// Returns a buffer that was never exposed to any GPU command (e.g. lost an
    /// insert race) directly to the ready pool if `limit` allows.
    fn push_ready(&mut self, bucket: u64, item: B, limit: u64) -> Result<(), B> {
        if self.bytes.saturating_add(bucket) > limit {
            return Err(item);
        }
        self.bytes += bucket;
        self.ready.entry(bucket).or_default().push(item);
        Ok(())
    }

    /// Pops a ready buffer of exact `bucket` bytes after graduating eligible
    /// quarantined entries.
    fn pop_ready(&mut self, bucket: u64, now_frame: u64, finished_sub: u64) -> Option<B> {
        self.graduate(now_frame, finished_sub);
        let item = self.ready.get_mut(&bucket).and_then(Vec::pop)?;
        self.bytes = self.bytes.saturating_sub(bucket);
        Some(item)
    }

    /// Drains all already-retired ready buffers (used under host memory
    /// pressure), leaving still-quarantined entries safely untouched.
    fn drain_ready(&mut self) -> Vec<B> {
        let mut drained = Vec::new();
        for (bucket, items) in std::mem::take(&mut self.ready) {
            self.bytes = self.bytes.saturating_sub(bucket.saturating_mul(items.len() as u64));
            drained.extend(items);
        }
        drained
    }

    /// Drains already-retired ready buffers (largest buckets first) until ready
    /// bytes are at most `floor` OR `max_drop` buffers have been drained,
    /// leaving quarantined entries untouched.
    fn drain_ready_to_capped(&mut self, floor: u64, max_drop: usize) -> Vec<B> {
        let mut drained = Vec::new();
        if max_drop == 0 {
            return drained;
        }
        let mut ready_bytes: u64 = self
            .ready
            .iter()
            .map(|(&bucket, items)| bucket.saturating_mul(items.len() as u64))
            .sum();
        if ready_bytes <= floor {
            return drained;
        }
        let buckets: Vec<u64> = self.ready.keys().rev().copied().collect();
        for bucket in buckets {
            if ready_bytes <= floor || drained.len() >= max_drop {
                break;
            }
            let empty = if let Some(items) = self.ready.get_mut(&bucket) {
                while ready_bytes > floor && drained.len() < max_drop {
                    let Some(item) = items.pop() else { break };
                    ready_bytes = ready_bytes.saturating_sub(bucket);
                    self.bytes = self.bytes.saturating_sub(bucket);
                    drained.push(item);
                }
                items.is_empty()
            } else {
                false
            };
            if empty {
                self.ready.remove(&bucket);
            }
        }
        drained
    }

    /// Drains already-retired ready buffers (largest buckets first) until ready
    /// bytes are at most `floor`, leaving quarantined entries untouched.
    #[cfg(test)]
    fn drain_ready_to(&mut self, floor: u64) -> Vec<B> {
        if floor == 0 {
            return self.drain_ready();
        }
        self.drain_ready_to_capped(floor, usize::MAX)
    }

    fn quarantined_count(&self) -> usize {
        self.quarantine.len()
    }
}

/// Persistently mapped host buffer held inside [`ExactPool`].
struct RecycledBuffer {
    buffer: ID3D12Resource,
    /// Persistent CPU write-back mapping of `buffer`, valid while `buffer` lives.
    data: usize,
    /// Upper bound of bytes previously touched in this buffer (`<= bucket`),
    /// zeroed before the buffer is handed out for a new view.
    dirty_len: u64,
}

/// Resets `pruning` to `false` even if a sweep unwinds.
struct PruneGuard<'a>(&'a std::sync::atomic::AtomicBool);

impl Drop for PruneGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Tuning knobs for an [`ExactStore`] lookup.
#[derive(Clone, Copy)]
struct ExactPolicy {
    many: usize,
    pool_limit: u64,
    count_global: bool,
}

/// Lock-stratified cache and quarantined buffer pool for [`exact`]:
/// - Read hits take only `map.read()` (no serialization across list threads).
/// - `map` and `pool` are never held simultaneously (deadlock-free).
/// - D3D12 buffer creation (`shared_buffer`) and overflow retirement run
///   outside every lock.
/// - GPU retirement watermarks are sampled after evicting entries from `map`,
///   so submissions started before eviction cannot race past quarantine.
struct ExactStore {
    map: RwLock<BTreeMap<(u64, u64), (Arc<Shadow>, AtomicU64)>>,
    pool: Mutex<ExactPool<RecycledBuffer>>,
    count: std::sync::atomic::AtomicUsize,
    tick: AtomicU64,
    next_prune: AtomicU64,
    pruning: std::sync::atomic::AtomicBool,
    /// `[asked, newly_allocated, recycled_from_pool]` since the last frame line.
    stats: [AtomicU64; 3],
}

impl ExactStore {
    const fn new() -> Self {
        Self {
            map: RwLock::new(BTreeMap::new()),
            pool: Mutex::new(ExactPool::new()),
            count: std::sync::atomic::AtomicUsize::new(0),
            tick: AtomicU64::new(0),
            next_prune: AtomicU64::new(0),
            pruning: std::sync::atomic::AtomicBool::new(false),
            stats: [const { AtomicU64::new(0) }; 3],
        }
    }

    /// Evicts idle, unreferenced entries from `map` (at most one thread at a
    /// time, throttled by `next_prune`), sampling the GPU retirement watermark
    /// after removal so submissions begun before eviction are covered, then
    /// moving entries into quarantine up to `policy.pool_limit` and retiring
    /// any overflow outside all locks.
    fn maybe_prune(
        &self,
        now_tick: u64,
        now_frame: u64,
        policy: ExactPolicy,
        sample_retired: impl FnOnce() -> u64,
    ) {
        if self.count.load(Ordering::Relaxed) < policy.many
            || now_tick < self.next_prune.load(Ordering::Relaxed)
            || self
                .pruning
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        let _guard = PruneGuard(&self.pruning);
        let dead: Vec<Arc<Shadow>> = {
            let mut map = self.map.write().unwrap_or_else(|e| e.into_inner());
            if map.len() < policy.many {
                self.count.store(map.len(), Ordering::Relaxed);
                return;
            }
            let keys: Vec<(u64, u64)> = map
                .iter()
                .filter_map(|(&key, (shadow, last_frame))| {
                    let idle = now_frame
                        >= last_frame.load(Ordering::Relaxed).saturating_add(EXACT_IDLE_FRAMES);
                    (idle
                        && Arc::strong_count(shadow) == 1
                        && crate::host::references(&shadow.buffer) == 1)
                        .then_some(key)
                })
                .collect();
            let mut removed = Vec::with_capacity(keys.len());
            for key in keys {
                if let Some((shadow, _)) = map.remove(&key) {
                    removed.push(shadow);
                }
            }
            let remaining = map.len();
            self.count.store(remaining, Ordering::Relaxed);
            let step = (remaining as u64 / 2).max(policy.many as u64);
            self.next_prune.store(now_tick.saturating_add(step), Ordering::Relaxed);
            removed
        };
        if dead.is_empty() {
            return;
        }
        // Sample after `map.remove` + write-lock release so no lookup can hand
        // out any entry in `dead` again and any submission begun in between is
        // included in `retired_sub`.
        let retired_sub = sample_retired();
        let mut to_retire: Vec<Arc<Shadow>> = Vec::new();
        if policy.pool_limit > 0 {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            for shadow in dead {
                let bucket = exact_bucket(shadow.len);
                let dirty_len = shadow.len.next_multiple_of(256).min(bucket);
                if pool.bytes.saturating_add(bucket) <= policy.pool_limit {
                    let recycled = RecycledBuffer {
                        buffer: shadow.buffer.clone(),
                        data: shadow.data as usize,
                        dirty_len,
                    };
                    drop(shadow);
                    let _ = pool.push_quarantine(
                        now_frame,
                        retired_sub,
                        bucket,
                        recycled,
                        policy.pool_limit,
                    );
                } else {
                    to_retire.push(shadow);
                }
            }
        } else {
            to_retire = dead;
        }
        for shadow in to_retire {
            crate::host::retire(shadow);
        }
    }

    fn get_or_create(
        &self,
        address: u64,
        len: u64,
        now_frame: u64,
        policy: ExactPolicy,
        sample_retired: impl FnOnce() -> u64,
        finished_sub: impl FnOnce() -> u64,
    ) -> Option<Arc<Shadow>> {
        if len == 0 || len > EXACT_MOST || !address.is_multiple_of(4) {
            return None;
        }
        self.stats[0].fetch_add(1, Ordering::Relaxed);

        // Fast path: concurrent read hits take only the shared lock.
        {
            let map = self.map.read().unwrap_or_else(|e| e.into_inner());
            if let Some((shadow, last_frame)) = map.get(&(address, len)) {
                last_frame.store(now_frame, Ordering::Relaxed);
                shadow.used.store(crate::host::moment(), Ordering::Relaxed);
                return Some(shadow.clone());
            }
        }

        let alloc_size = if policy.pool_limit > 0 {
            exact_bucket(len)
        } else {
            len.next_multiple_of(256)
        };
        let now_tick = self.tick.fetch_add(1, Ordering::Relaxed) + 1;
        self.maybe_prune(now_tick, now_frame, policy, sample_retired);

        let pooled = if policy.pool_limit > 0 {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.pop_ready(alloc_size, now_frame, finished_sub())
        } else {
            None
        };

        let (shadow, from_pool) = if let Some(recycled) = pooled {
            let data = recycled.data as *mut u8;
            if recycled.dirty_len > 0 {
                let clear = (recycled.dirty_len as usize).min(alloc_size as usize);
                // SAFETY: `data` is persistently mapped for `alloc_size` bytes
                // and this buffer graduated past frame quarantine and GPU
                // submission completion with no remaining references.
                unsafe { std::ptr::write_bytes(data, 0, clear) };
            }
            crate::host::name(&recycled.buffer, || format!("title view {address:#x}+{len:#x}"));
            // SAFETY: a live buffer recycled after GPU retirement.
            let gpu = unsafe { recycled.buffer.GetGPUVirtualAddress() };
            (Arc::new(Shadow::new(recycled.buffer, data, gpu, address, len)), true)
        } else {
            // Allocate completely outside all locks so list threads never
            // serialize on D3D12 resource creation.
            let (buffer, data) = host()?.shared_buffer(alloc_size)?;
            crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            (Arc::new(Shadow::new(buffer, data, gpu, address, len)), false)
        };

        let mut lost_race: Option<Arc<Shadow>> = None;
        let out = {
            let mut map = self.map.write().unwrap_or_else(|e| e.into_inner());
            if let Some((existing, last_frame)) = map.get(&(address, len)) {
                last_frame.store(now_frame, Ordering::Relaxed);
                existing.used.store(crate::host::moment(), Ordering::Relaxed);
                lost_race = Some(shadow);
                existing.clone()
            } else {
                map.insert((address, len), (shadow.clone(), AtomicU64::new(now_frame)));
                self.count.store(map.len(), Ordering::Relaxed);
                if from_pool {
                    self.stats[2].fetch_add(1, Ordering::Relaxed);
                } else {
                    self.stats[1].fetch_add(1, Ordering::Relaxed);
                    if policy.count_global {
                        OWN_MADE.fetch_add(1, Ordering::Relaxed);
                    }
                }
                shadow
            }
        };

        if let Some(unused) = lost_race {
            // Never seen by any GPU command: return directly to the ready pool
            // (already zeroed), or drop outside locks if the pool is full.
            if policy.pool_limit > 0 {
                let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                if pool.bytes.saturating_add(alloc_size) <= policy.pool_limit {
                    let recycled = RecycledBuffer {
                        buffer: unused.buffer.clone(),
                        data: unused.data as usize,
                        dirty_len: 0,
                    };
                    drop(unused);
                    let _ = pool.push_ready(alloc_size, recycled, policy.pool_limit);
                } else {
                    drop(pool);
                    drop(unused);
                }
            } else {
                drop(unused);
            }
        }

        Some(out)
    }

    /// Graduates retired entries and, under host memory pressure, drops ready
    /// pooled buffers outside the lock to return RAM to the OS.
    #[cfg(test)]
    fn trim(&self, now_frame: u64, finished_sub: u64, pressured: bool) {
        self.trim_to(now_frame, finished_sub, pressured.then_some(0), usize::MAX);
    }

    /// Graduates retired entries and, when `ready_floor` is `Some(floor)`,
    /// trims at most `max_drop` ready pooled buffers down to `floor` bytes
    /// outside the lock (paced on the sweep thread).
    fn trim_to(&self, now_frame: u64, finished_sub: u64, ready_floor: Option<u64>, max_drop: usize) {
        let drained = {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.graduate(now_frame, finished_sub);
            match ready_floor {
                Some(floor) => pool.drain_ready_to_capped(floor, max_drop),
                None => Vec::new(),
            }
        };
        crate::host::sweeper::drop_paced("the windows", drained, 4);
    }

    fn snapshot(&self) -> (usize, usize, u64) {
        let kept = self.count.load(Ordering::Relaxed);
        let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        (kept, pool.quarantined_count(), pool.bytes)
    }
}

/// Copies of single buffer views' own bytes ([`exact`]), with concurrent read
/// lookup and a GPU-quarantined recycling pool.
static EXACT: ExactStore = ExactStore::new();

/// Warm ready-pool floor kept under normal host memory pressure (dropped to 0
/// on `critical_commit()`): prevents 0% recycling and per-frame `shared_buffer`
/// + `MakeResident` + `mapped()` churn on 16 GiB RAM systems where `pressured()`
/// stays true continuously.
const EXACT_PRESSURE_FLOOR: u64 = 16 << 20;

fn exact_pressure_floor(pressured: bool, critical_commit: bool, pool_limit: u64) -> Option<u64> {
    if !pressured {
        None
    } else if critical_commit {
        Some(0)
    } else {
        Some(EXACT_PRESSURE_FLOOR.min(pool_limit))
    }
}

/// Called by [`let_go_idle`] during the once-per-second submission sweep.
fn trim_exact_pool(pressured: bool) {
    const EXACT_TRIM_MAX_PER_SWEEP: usize = 8;
    let (_, finished_sub) = crate::host::submissions();
    let critical = crate::residency::critical_commit();
    let floor = exact_pressure_floor(
        pressured,
        critical,
        exact_pool_limit(),
    );
    let max_drop = if critical { EXACT_TRIM_MAX_PER_SWEEP * 2 } else { EXACT_TRIM_MAX_PER_SWEEP };
    EXACT.trim_to(crate::frame::current(), finished_sub, floor, max_drop);
}

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `view_home`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; idle entries are
/// pruned periodically into a GPU-quarantined power-of-two pool so ring-buffer
/// turnover reuses host buffers without per-frame D3D12 allocations.
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    EXACT.get_or_create(
        address,
        len,
        crate::frame::current(),
        ExactPolicy {
            many: EXACT_MANY,
            pool_limit: exact_pool_limit(),
            count_global: true,
        },
        || {
            let (started, _) = crate::host::submissions();
            started.saturating_add(crate::queue::queued())
        },
        || crate::host::submissions().1,
    )
}

/// Copies of single views' bytes made since the start.
pub(crate) static OWN_MADE: AtomicU64 = AtomicU64::new(0);

/// For the memory line of the spare pools (`crate::copystat`): the bytes
/// the recycling pool of [`exact`] holds (quarantined and ready), held to
/// `VICTORY_EXACT_POOL_MB`; `None` while its lock is busy (only tried).
pub(crate) fn exact_pooled_bytes() -> Option<u64> {
    EXACT.pool.try_lock().ok().map(|pool| pool.bytes)
}

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept/pooled now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made, reused] = [0, 1, 2].map(|i| EXACT.stats[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let (kept, quarantined, pooled_bytes) = EXACT.snapshot();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_BYTES=0 refuses them again): \
         {:.1} asked for per frame, {:.1} new + {:.1} recycled copies per frame, {kept} kept ({quarantined} quarantined, {} MiB pooled)",
        asked as f64 / frames,
        made as f64 / frames,
        reused as f64 / frames,
        pooled_bytes >> 20,
    );
}

#[cfg(test)]
mod write_combined_tests {
    use super::{is_write_combined, title_memory_write_combined, write_combined_freed};

    /// A copy counts as write-combined only inside one such region, and not
    /// after the region is let go (part of it or the whole allocation).
    #[test]
    fn write_combined_regions() {
        // Addresses of their own: other tests share the registry.
        let base = 0x7f00_0000_0000usize;
        title_memory_write_combined(base, 0x100_0000);
        assert!(is_write_combined(base as u64, 0x1000));
        assert!(is_write_combined(base as u64 + 0xff_f000, 0x1000));
        assert!(
            !is_write_combined(base as u64 + 0xff_f000, 0x2000),
            "past its end"
        );
        assert!(
            !is_write_combined(base as u64 - 0x1000, 0x2000),
            "before its start"
        );
        write_combined_freed(base + 0x10_0000, 0x1000);
        assert!(
            !is_write_combined(base as u64, 0x1000),
            "part of it decommitted"
        );
        let other = base + 0x1000_0000;
        title_memory_write_combined(other, 0x10_0000);
        write_combined_freed(other, 0);
        assert!(
            !is_write_combined(other as u64, 0x1000),
            "the allocation released"
        );
    }
}

#[cfg(test)]
mod window_tests {
    use super::{
        WINDOW, census, cover, default_card_limits_mb, grid, holder, longest_tail, resolve_card_limits,
        named_window, reach_of, reach_of_for, tail_of, trim, unsized_window, window_of,
    };

    #[test]
    fn card_limits_scale_with_local_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Unknown (WARP / query failure): the old baseline. <= 12 GiB: 18% of
        // the budget, 512 to 2048 MiB.
        assert_eq!(default_card_limits_mb(None), (16, 512));
        assert_eq!(default_card_limits_mb(Some(2 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(8 * GIB)), (16, 1474));
        assert_eq!(default_card_limits_mb(Some(11229 * MIB)), (16, 2021));
        assert_eq!(default_card_limits_mb(Some(12 * GIB)), (16, 2048));

        // 16 GB tier (> 12 GiB, < 20 GiB), including WDDM budgets around 13.5–15 GiB.
        assert_eq!(default_card_limits_mb(Some(13 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(14 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(15 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(16 * GIB)), (4, 2048));

        // 24–32+ GB tier (>= 20 GiB): 1 MiB min, 25% of budget capped at 8192 MiB.
        assert_eq!(default_card_limits_mb(Some(20 * GIB)), (1, 5120));
        assert_eq!(default_card_limits_mb(Some(24 * GIB)), (1, 6144));
        assert_eq!(default_card_limits_mb(Some(32 * GIB)), (1, 8192));
        assert_eq!(default_card_limits_mb(Some(48 * GIB)), (1, 8192));

        // Explicit env overrides always win, clamp min to >= 1 MiB, and saturate on overflow.
        assert_eq!(resolve_card_limits(Some(32 * GIB), Some(8), Some(4096)), (8 * MIB, 4096 * MIB));
        assert_eq!(resolve_card_limits(Some(12 * GIB), Some(0), Some(1024)), (MIB, 1024 * MIB));
        assert_eq!(resolve_card_limits(None, Some(u64::MAX), Some(u64::MAX)), (u64::MAX, u64::MAX));
        assert_eq!(resolve_card_limits(None, None, None), (16 * MIB, 512 * MIB));
    }

    #[test]
    fn window_room_follows_the_budget() {
        const GIB: u64 = 1 << 30;
        assert_eq!(super::default_window_card_mb(None), 0);
        assert_eq!(super::default_window_card_mb(Some(6 * GIB)), 0);
        assert_eq!(super::default_window_card_mb(Some(8 * GIB)), 737);
        assert_eq!(super::default_window_card_mb(Some(11229 << 20)), 1010);
        assert_eq!(super::default_window_card_mb(Some(24 * GIB)), 1024);
    }

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// What cut windows would not hold: below the lowest ask's step in every
    /// window, above the highest ask's 1 MiB line only where every ask gave
    /// a length; a window nothing asked for counts nothing (upstream
    /// b520c0f4).
    #[test]
    fn trim_counts_what_nothing_asked_for() {
        let cell = 0xd_1200_0000u64;
        // A root view 2.25 MiB into its cell: that much below, nothing above.
        let root = (cell, WINDOW, [cell + 0x24_0000, cell + 0x24_0001], true);
        assert_eq!(trim([root].into_iter()), [0x24_0000, 0x24_0000, 0]);
        // Asks with a length from 1.1 MiB to 1.5 MiB: 1 MiB below, 2 MiB
        // above the 2 MiB line.
        let sized = (cell, WINDOW, [cell + 0x11_0000, cell + 0x18_0000], false);
        assert_eq!(trim([sized].into_iter()), [0x10_0000, 0, 0x20_0000]);
        // All of it asked for, and never asked for.
        let whole = (cell, WINDOW, [cell, cell + WINDOW], false);
        let none = (cell, WINDOW, [u64::MAX, 0], false);
        assert_eq!(trim([whole, none].into_iter()), [0; 3]);
        assert_eq!(trim([root, sized].into_iter()), [0x34_0000, 0x24_0000, 0x20_0000]);
    }

    /// On whole windows (`VICTORY_WINDOW_TAKE=1`) a sized ask that crosses
    /// its cell's end by less than the reach names a window of two cells,
    /// and takes the cell's long window when that is there; one that crosses
    /// by more than the reach takes none; a one-cell ask takes a window of
    /// two cells there is; a window of the cell below is passed over.
    #[test]
    fn whole_grid_take_holds_the_ask() {
        let cell = 0xd_1200_0000u64;
        let reach = 2 << 20;
        let long = unsized_window(cell, reach);
        assert_eq!(long, (cell, WINDOW + reach));
        // 3.5 MiB to 4.5 MiB into the cell.
        let (ask, end) = (cell + 0x38_0000, cell + 0x48_0000);
        assert_eq!(named_window(ask, end, false, WINDOW, reach), (cell, 2 * WINDOW));
        assert_eq!(holder([long].into_iter(), ask, end), Some(long));
        // 3.5 MiB to 6.5 MiB: past the reach.
        assert_eq!(holder([long].into_iter(), ask, cell + 0x68_0000), None);
        // A one-cell ask names the long window and takes two cells there are.
        let two = (cell, 2 * WINDOW);
        assert_eq!(named_window(cell + 0x10_0000, cell + 0x20_0000, false, WINDOW, reach), long);
        assert_eq!(holder([two].into_iter(), cell + 0x10_0000, cell + 0x20_0000), Some(two));
        // Both there: the longer.
        assert_eq!(holder([long, two].into_iter(), ask, end), Some(two));
        // The cell below's long window reaches 2 MiB into this cell, but
        // `loose` looks only at windows beginning in the ask's cell.
        let below = unsized_window(cell - WINDOW, reach);
        let there = [below, long].into_iter().filter(|&(start, _)| start >= cell);
        assert_eq!(holder(there, cell + 0x10_0000, cell + 0x18_0000), Some(long));
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1, 0), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000, 0), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1, 0), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1, 0), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1, 0), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1, 0), Some((cell, WINDOW)));
    }

    /// An ask without a length reads past the end of its 4 MiB cell: a mesh's
    /// vertex block that begins 128 KiB below the line and is 1.1 MB long
    /// (a van's, in a captured frame) lies whole in its window.
    #[test]
    fn an_unsized_ask_reads_past_its_cells_end() {
        let cell = 0xc_9a80_0000u64;
        let (ask, block) = (cell + 0x3e_0040, 1_155_028u64);
        // As it was: the window ends with the cell, 131,008 bytes on.
        let (start, bytes) = unsized_window(ask, 0);
        assert_eq!((start, bytes), (cell, WINDOW));
        assert_eq!(start + bytes - ask, 131_008);
        assert!(start + bytes < ask + block);
        // With the default reach the block is whole, and so is one of the
        // reach's length that begins on the cell's last byte.
        let reach = reach_of(None);
        assert_eq!(reach, 2 << 20);
        let (start, bytes) = unsized_window(ask, reach);
        assert_eq!((start, bytes), (cell, WINDOW + reach));
        assert!(start + bytes >= ask + block);
        let last = cell + WINDOW - 1;
        let (start, bytes) = unsized_window(last, reach);
        assert!(start == cell && start + bytes >= last + reach);
        // Every ask of a cell names the same window.
        assert_eq!(unsized_window(cell, reach), unsized_window(last, reach));
        // An ask with a length inside the cell names the same window, on
        // the 4 MiB grid: the cell's memory is held once. One cut finer, or
        // over two cells, names the window it did.
        let long = unsized_window(ask, reach);
        assert_eq!(named_window(ask, ask + 1, true, WINDOW, reach), long);
        assert_eq!(named_window(cell + 0x1000, cell + 0x9000, false, WINDOW, reach), long);
        assert_eq!(named_window(cell + 0x1000, cell + 0x9000, false, 64 << 10, reach), (cell, 0x1_0000));
        assert_eq!(named_window(last, last + 0x1000, false, WINDOW, reach), (cell, 2 * WINDOW));
        assert_eq!(named_window(cell + 0x1000, cell + 0x9000, false, WINDOW, 0), (cell, WINDOW));
        // A tail reaches as far.
        assert_eq!(tail_of(ask, ask + 1, reach), (cell + 0x3c_0000, 0x4_0000 + reach));
        let tail = tail_of(ask, ask + 1, reach);
        assert_eq!(longest_tail([(cell, WINDOW), tail].into_iter(), ask, ask + 1, reach), Some(tail));
        // The setting: multiples of 64 KiB up to 4 MiB, 0 for none.
        assert_eq!(reach_of(Some(0)), 0);
        assert_eq!(reach_of(Some(1024)), 1 << 20);
        assert_eq!(reach_of(Some(4096)), 4 << 20);
        for bad in [1, 100, 8192] {
            assert_eq!(reach_of(Some(bad)), 2 << 20, "{bad}");
        }
    }

    #[test]
    fn rt_flicker_stream_bound_safe_widens_default_reach_to_full_4_mib_cell() {
        use super::reach_of_with;
        // Legacy unset path: 2 MiB reach.
        assert_eq!(reach_of_with(None, false), 2 << 20);
        // VICTORY_STREAM_BOUND_SAFE=1 with VICTORY_WINDOW_REACH_KB unset: 4 MiB reach
        // so large vehicle vertex blocks (2.4..4 MiB) are never cut off after positions.
        assert_eq!(reach_of_with(None, true), 4 << 20);
        // Explicit VICTORY_WINDOW_REACH_KB always wins even when stream_bound_safe is on.
        assert_eq!(reach_of_with(Some(2048), true), 2 << 20);
        assert_eq!(reach_of_with(Some(0), true), 0);
        assert_eq!(reach_of_with(Some(4096), true), 4 << 20);
    }

    /// A vertex block whose last stream lies 2.4 MB on (the longest offset
    /// seen) is cut off by the default reach when it begins near its cell's
    /// end, and is whole with `VICTORY_WINDOW_REACH_KB=4096` wherever it
    /// begins; so is any block of up to 4 MiB.
    #[test]
    fn the_whole_next_cell_holds_every_block_of_up_to_4_mib() {
        let cell = 0xc_9a80_0000u64;
        let whole = |ask: u64, block: u64, reach: u64| {
            let (start, bytes) = unsized_window(ask, reach);
            start <= ask && start + bytes >= ask + block
        };
        let block = 2_400_000 + 64 * 1024;
        let near_end = cell + WINDOW - 0x1_0000;
        assert!(!whole(near_end, block, reach_of(None)));
        assert!(whole(cell + 0x10_0000, block, reach_of(None)));
        let full = reach_of(Some(4096));
        assert_eq!(unsized_window(near_end, full), (cell, 2 * WINDOW));
        for ask in [cell, cell + 0x3e_0040, near_end, cell + WINDOW - 16] {
            assert!(whole(ask, block, full), "{ask:#x}");
            assert!(whole(ask, WINDOW, full), "{ask:#x}");
        }
    }

    #[test]
    fn rt_stalls_v2_whole_vehicles_reach_defaults_4mib_under_rt_and_2mib_without_rt() {
        assert_eq!(reach_of_for(None, false), 2 << 20);
        assert_eq!(reach_of_for(None, true), 4 << 20);
        assert_eq!(reach_of_for(Some(2048), true), 2 << 20);
        assert_eq!(reach_of_for(Some(4096), false), 4 << 20);
        assert_eq!(reach_of_for(Some(0), true), 0);
    }

    /// The frame line's census: every window, and those asked for without a
    /// length apart.
    #[test]
    fn the_census_counts_windows_and_root_view_windows_apart() {
        assert_eq!(census(std::iter::empty()), [0; 4]);
        let six = WINDOW + (2 << 20);
        let windows = [(six, true), (WINDOW, false), (six, true)];
        assert_eq!(census(windows.into_iter()), [3, 2 * six + WINDOW, 2, 2 * six]);
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }
}

#[cfg(test)]
mod exact_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use windows::core::Interface;

    use super::{
        EXACT_IDLE_FRAMES, EXACT_MIN_ALLOC, EXACT_MOST, EXACT_QUARANTINE_FRAMES, ExactPolicy,
        ExactPool, ExactStore, exact_bucket, exact_pool_limit_from,
    };

    #[test]
    fn exact_buckets_round_to_power_of_two_at_least_64k() {
        assert_eq!(exact_bucket(1), EXACT_MIN_ALLOC);
        assert_eq!(exact_bucket(456), EXACT_MIN_ALLOC);
        assert_eq!(exact_bucket(EXACT_MIN_ALLOC), EXACT_MIN_ALLOC);
        assert_eq!(exact_bucket(EXACT_MIN_ALLOC + 1), 128 << 10);
        assert_eq!(exact_bucket(300 << 10), 512 << 10);
        assert_eq!(exact_bucket(EXACT_MOST), EXACT_MOST);
    }

    #[test]
    fn exact_pool_limit_adapts_to_ram_and_override() {
        const MIB: u64 = 1 << 20;
        assert_eq!(exact_pool_limit_from(false, None), 320 * MIB);
        assert_eq!(exact_pool_limit_from(true, None), 256 * MIB);
        assert_eq!(exact_pool_limit_from(false, Some(0)), 0);
        assert_eq!(exact_pool_limit_from(true, Some(128)), 128 * MIB);
        assert_eq!(exact_pool_limit_from(false, Some(u64::MAX)), u64::MAX);
    }

    #[test]
    fn quarantine_waits_for_both_frames_and_gpu_submissions() {
        let mut pool: ExactPool<u32> = ExactPool::new();
        let b = EXACT_MIN_ALLOC;
        assert!(pool.push_quarantine(10, 50, b, 1, 2 * b).is_ok());
        assert!(pool.push_quarantine(10, 55, b, 2, 2 * b).is_ok());
        // Over capacity: rejected and returned to caller for retirement.
        assert_eq!(pool.push_quarantine(10, 60, b, 3, 2 * b), Err(3));
        assert_eq!(pool.bytes, 2 * b);
        assert_eq!(pool.quarantined_count(), 2);

        // Submission finished, but fewer than QUARANTINE_FRAMES elapsed: still held.
        assert_eq!(pool.pop_ready(b, 10 + EXACT_QUARANTINE_FRAMES - 1, 100), None);
        // Enough frames elapsed, but GPU submission 50 still in flight: still held.
        assert_eq!(pool.pop_ready(b, 10 + EXACT_QUARANTINE_FRAMES, 49), None);
        // Submission 50 finished, submission 55 still in flight: only #1 graduates.
        assert_eq!(pool.pop_ready(b, 10 + EXACT_QUARANTINE_FRAMES, 50), Some(1));
        assert_eq!(pool.quarantined_count(), 1);
        assert_eq!(pool.bytes, b);
        // Submission 55 finished: #2 graduates.
        assert_eq!(pool.pop_ready(b, 10 + EXACT_QUARANTINE_FRAMES, 55), Some(2));
        assert_eq!(pool.quarantined_count(), 0);
        assert_eq!(pool.bytes, 0);
    }

    #[test]
    fn drain_ready_frees_retired_buffers_without_touching_quarantine() {
        let mut pool: ExactPool<u32> = ExactPool::new();
        let b = EXACT_MIN_ALLOC;
        assert!(pool.push_ready(b, 10, 3 * b).is_ok());
        assert!(pool.push_quarantine(5, 20, b, 20, 3 * b).is_ok());
        assert_eq!(pool.bytes, 2 * b);

        let drained = pool.drain_ready();
        assert_eq!(drained, vec![10]);
        assert_eq!(pool.quarantined_count(), 1);
        assert_eq!(pool.bytes, b);
    }

    #[test]
    fn drain_ready_to_keeps_warm_floor_under_normal_pressure_and_zeros_on_critical() {
        use super::{EXACT_PRESSURE_FLOOR, exact_pressure_floor};
        assert_eq!(exact_pressure_floor(false, false, 64 << 20), None);
        assert_eq!(exact_pressure_floor(true, false, 64 << 20), Some(EXACT_PRESSURE_FLOOR));
        assert_eq!(exact_pressure_floor(true, false, 4 << 20), Some(4 << 20));
        assert_eq!(exact_pressure_floor(true, true, 64 << 20), Some(0));

        let mut pool: ExactPool<u32> = ExactPool::new();
        let small = EXACT_MIN_ALLOC; // 64 KiB
        let big = 256 << 10; // 256 KiB
        assert!(pool.push_ready(small, 1, 1 << 20).is_ok());
        assert!(pool.push_ready(small, 2, 1 << 20).is_ok());
        assert!(pool.push_ready(big, 3, 1 << 20).is_ok());
        assert!(pool.push_quarantine(5, 20, small, 4, 1 << 20).is_ok());
        // Ready = 384 KiB (2*64 + 256), quarantined = 64 KiB, total = 448 KiB.
        let drained = pool.drain_ready_to(2 * small);
        // Drains the 256 KiB bucket first, leaving 2*64 KiB ready + 64 KiB quarantined.
        assert_eq!(drained, vec![3]);
        assert_eq!(pool.quarantined_count(), 1);
        assert_eq!(pool.bytes, 3 * small);
        // Second call at same floor drains nothing.
        assert!(pool.drain_ready_to(2 * small).is_empty());
        // Critical commit (floor=0) drains remaining ready buffers, keeping quarantine.
        assert_eq!(pool.drain_ready_to(0).len(), 2);
        assert_eq!(pool.quarantined_count(), 1);
        assert_eq!(pool.bytes, small);
    }

    #[test]
    fn exact_recycles_quarantined_gpu_buffer_and_zeroes_stale_bytes() {
        if crate::host::host().is_none() {
            return; // no host GPU
        }
        let store = ExactStore::new();
        let policy = ExactPolicy {
            many: 2,
            pool_limit: 4 * EXACT_MIN_ALLOC,
            count_global: false,
        };

        // Invalid asks are rejected without touching the host.
        assert!(store.get_or_create(0x1000, 0, 1, policy, || 0, || 0).is_none());
        assert!(store.get_or_create(0x1002, 16, 1, policy, || 0, || 0).is_none());
        assert!(store.get_or_create(0x1000, EXACT_MOST + 4, 1, policy, || 0, || 0).is_none());

        // Populate two entries on frame 1 so the map reaches `many = 2`.
        let first = store.get_or_create(0x1_0000, 1024, 1, policy, || 10, || 10).unwrap();
        let hit = store.get_or_create(0x1_0000, 1024, 1, policy, || 10, || 10).unwrap();
        assert!(Arc::ptr_eq(&first, &hit));
        assert_eq!(first.width(), EXACT_MIN_ALLOC);
        drop(hit);

        // Dirty every byte of the first buffer's view so reuse must zero it.
        // SAFETY: `first.data` is mapped for `EXACT_MIN_ALLOC >= 1024` bytes.
        unsafe { std::ptr::write_bytes(first.data, 0xAB, 1024) };
        let first_raw = first.buffer.as_raw() as usize;
        drop(first);

        let second = store.get_or_create(0x2_0000, 512, 1, policy, || 10, || 10).unwrap();
        // Keep `second` held by the caller so pruning skips it and evicts only `first`.
        // Verify `sample_retired` runs only AFTER eviction removes `first` from the map.
        let evict_frame = 1 + EXACT_IDLE_FRAMES;
        let sampled_after_evict = AtomicBool::new(false);
        let third = store
            .get_or_create(
                0x3_0000,
                512,
                evict_frame,
                policy,
                || {
                    sampled_after_evict.store(store.snapshot().0 == 1, Ordering::Relaxed);
                    20
                },
                || 10,
            )
            .unwrap();
        assert!(sampled_after_evict.load(Ordering::Relaxed), "watermark must be sampled after map eviction");
        assert_eq!(store.snapshot().1, 1, "idle unreferenced entry enters quarantine");
        assert_eq!(store.stats[1].load(Ordering::Relaxed), 3);
        assert_eq!(store.stats[2].load(Ordering::Relaxed), 0);

        // Before GPU submission 20 finishes, quarantine does not hand out `first`.
        let ready_frame = evict_frame + EXACT_QUARANTINE_FRAMES;
        let fourth = store.get_or_create(0x4_0000, 256, ready_frame, policy, || 20, || 19).unwrap();
        assert_ne!(fourth.buffer.as_raw() as usize, first_raw);
        assert_eq!(store.stats[2].load(Ordering::Relaxed), 0);

        // Once both frame lag and GPU submission 20 finish, `first` is recycled
        // into the next 64 KiB ask and all previously dirty bytes are zeroed.
        let recycled = store.get_or_create(0x5_0000, 256, ready_frame, policy, || 20, || 20).unwrap();
        assert_eq!(recycled.buffer.as_raw() as usize, first_raw, "expected recycled D3D12 resource");
        assert_eq!(store.stats[2].load(Ordering::Relaxed), 1);
        // SAFETY: `recycled.data` is mapped for `EXACT_MIN_ALLOC >= 1024` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(recycled.data, 1024) };
        assert!(bytes.iter().all(|&b| b == 0), "recycled buffer must not leak stale bytes");

        // Under memory pressure, ready buffers are drained cleanly.
        drop(second);
        drop(third);
        drop(fourth);
        drop(recycled);
        store.trim(ready_frame + 10, 100, true);
        assert_eq!(store.snapshot().2, 0);
    }

    #[test]
    fn exact_pool_disabled_keeps_256_byte_allocation_size() {
        if crate::host::host().is_none() {
            return; // no host GPU
        }
        let store = ExactStore::new();
        let disabled = ExactPolicy {
            many: 64,
            pool_limit: 0,
            count_global: false,
        };
        let s = store.get_or_create(0x20_0000, 128, 1, disabled, || 0, || 0).unwrap();
        assert_eq!(s.width(), 256, "pool_limit=0 must not round small views up to 64 KiB");
    }

    #[test]
    fn exact_concurrent_misses_return_the_same_shadow_and_pool_losers() {
        if crate::host::host().is_none() {
            return; // no host GPU
        }
        let store = Arc::new(ExactStore::new());
        let policy = ExactPolicy {
            many: 64,
            pool_limit: 16 * EXACT_MIN_ALLOC,
            count_global: false,
        };

        let barrier = Arc::new(std::sync::Barrier::new(8));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let store = store.clone();
            let barrier = barrier.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                let mut out = Vec::new();
                for k in 0..8u64 {
                    let s = store
                        .get_or_create(0x10_0000 + k * 0x1000, 456, 1, policy, || 0, || 0)
                        .unwrap();
                    out.push(s);
                }
                out
            }));
        }
        let results: Vec<Vec<Arc<super::Shadow>>> =
            handles.into_iter().map(|h| h.join().unwrap()).collect();
        for k in 0..8 {
            let winner = &results[0][k];
            for thread in &results[1..] {
                assert!(Arc::ptr_eq(winner, &thread[k]), "every thread sees one canonical Shadow");
            }
        }
        assert_eq!(store.snapshot().0, 8);
        assert_eq!(store.stats[1].load(Ordering::Relaxed) + store.stats[2].load(Ordering::Relaxed), 8);
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
mod wide_chunk_tests {
    use super::{claim, shares, wide_each_from};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    /// The long pieces go one at a time, the others by the chunk, each
    /// number once.
    #[test]
    fn numbers_are_claimed_once_each_the_single_ones_first() {
        let next = AtomicUsize::new(0);
        let mut got = Vec::new();
        while let Some(range) = claim(&next, 23, 3, 8) {
            got.push(range);
        }
        assert_eq!(got, [(0, 1), (1, 2), (2, 3), (3, 11), (11, 19), (19, 23)]);
        assert_eq!(shares(23, 3, 8), 6);
        // More single ones named than there are numbers.
        assert_eq!(shares(2, 5, 8), 2);
        assert_eq!(shares(0, 0, 8), 0);
        assert_eq!(shares(7, 0, 8), 1);
        assert!(claim(&AtomicUsize::new(0), 0, 0, 8).is_none());
        assert_eq!(claim(&AtomicUsize::new(0), 2, 5, 8), Some((0, 1)));
    }

    /// Every number is worked once, whatever the chunk and however few.
    #[test]
    fn every_number_is_worked_once_whatever_the_chunk() {
        for (n, single, chunk) in [(0, 0, 8), (1, 0, 8), (7, 0, 8), (100, 0, 8), (1000, 3, 16), (300, 300, 4), (257, 1, 1), (9, 2, 256)] {
            let worked: Arc<Vec<AtomicU32>> = Arc::new((0..n).map(|_| AtomicU32::new(0)).collect());
            let counted = worked.clone();
            wide_each_from(n, single, chunk, move |i| {
                counted[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(worked.iter().all(|w| w.load(Ordering::Relaxed) == 1), "n {n}, single {single}, chunk {chunk}");
        }
    }
}

#[cfg(test)]
mod stream_tests {
    use super::{WINDOW, choose_loose_key, stream_len, tail_of, window_of};
    use std::sync::atomic::AtomicU8;

    /// A stream reaches to the next texture, 64 KiB at least and never past its cell; with no
    /// texture there it is an ask without a length.
    #[test]
    fn a_stream_reaches_to_the_next_texture() {
        let at = 5 * WINDOW + 0x3000;
        let limit = 6 * WINDOW;
        let next = |n: Option<u64>| {
            move |a: u64, l: u64| {
                assert_eq!((a, l), (at, limit));
                n
            }
        };
        assert_eq!(stream_len(at, next(Some(at + 0x2_0000))), Some(0x2_0000));
        assert_eq!(stream_len(at, next(Some(at + 0x100))), Some(64 << 10), "64 KiB at least");
        assert_eq!(stream_len(at, next(None)), None);
        let near = 6 * WINDOW - 0x1000;
        assert_eq!(stream_len(near, |_, l| Some(l - 0x800)), Some(0x1000), "not past the cell");
    }

    /// `VICTORY_LOOSE_READ`'s read-lock key choice matches the write-lock rule for both
    /// tail asks (`longest_tail` / `tail_of`) and fine-grid `any` asks (`holder` / `named`).
    #[test]
    fn loose_read_choice_matches_write_path() {
        let cell = 4 * WINDOW;
        let reach = 2 << 20;
        // Tail ask: reuses an existing longer tail covering the ask's tail, else falls back to `tail_of`.
        let ask = cell + (1 << 20) + 0x1000;
        let want_tail = tail_of(ask, ask + 1, reach);
        let longer_tail = tail_of(cell, cell + 1, reach);
        assert_eq!(
            choose_loose_key([longer_tail].into_iter(), ask, ask + 1, true, true, reach, (cell, WINDOW)),
            longer_tail
        );
        assert_eq!(
            choose_loose_key(std::iter::empty(), ask, ask + 1, true, true, reach, (cell, WINDOW)),
            want_tail
        );
        // Fine-grid `any` ask: reuses an existing holder window covering `[start, end)`, else falls back to `named`.
        let start = cell + 0x2_0000;
        let end = start + 0x1_0000;
        let named = window_of(start, end, 1 << 20);
        let existing_holder = (cell, 2 << 20);
        assert_eq!(
            choose_loose_key([existing_holder].into_iter(), start, end, false, true, reach, named),
            existing_holder
        );
        let too_short = (cell, 0x1_0000);
        assert_eq!(
            choose_loose_key([too_short].into_iter(), start, end, false, true, reach, named),
            named
        );
    }

    #[test]
    fn window_idle_pace_triggers_only_on_loading_spikes() {
        use super::window_idle_ms_for;
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        // Switch off: always keeps base_ms.
        assert_eq!(window_idle_ms_for(2000, false, Some(500 * MIB), 3000 * MIB), 2000);
        // HEAVY gameplay/spin: avail >= 1.5 GiB and loose ~2,100-2,300 MiB -> untouched.
        assert_eq!(window_idle_ms_for(5000, true, Some(2500 * MIB), 2300 * MIB), 5000);
        assert_eq!(window_idle_ms_for(2000, true, Some(1500 * MIB), 2300 * MIB), 2000);
        // BOAT gameplay/spin: loose <= 1,800 MiB even at low avail -> untouched.
        assert_eq!(window_idle_ms_for(2000, true, Some(750 * MIB), 1780 * MIB), 2000);
        // BOAT loading spike: avail < 1 GiB and loose > 1,800 MiB -> 500 ms.
        assert_eq!(window_idle_ms_for(2000, true, Some(400 * MIB), 1920 * MIB), 500);
        // HEAVY loading spike: avail < 2 GiB and loose > 2,450 MiB -> 500 ms.
        assert_eq!(window_idle_ms_for(2000, true, Some(1300 * MIB), 2900 * MIB), 500);
        // Comfortable RAM: untouched regardless of loose bytes.
        assert_eq!(window_idle_ms_for(10_000, true, Some(4 * GIB), 3200 * MIB), 10_000);
    }

    #[test]
    fn claim_loose_slot_deduplicates_same_key_and_overlapping_in_flight_tail() {
        use super::{claim_loose_slot, tail_of, window_of, InFlightPending, LooseSlot, PendingOutcome, WINDOW};
        use std::collections::BTreeMap;
        use std::sync::Arc;
        let mut ready: BTreeMap<(u64, u64), u64> = BTreeMap::new();
        let mut in_flight: BTreeMap<(u64, u64), Arc<InFlightPending<u64>>> = BTreeMap::new();
        let cell = 0x2000_0000u64;
        let reach = 2 << 20;

        // Thread 1 asks for an unsized tail starting at cell + 0x10_0000.
        let ask1 = cell + 0x10_0000;
        let want_tail = tail_of(ask1, ask1 + 1, reach);
        let (slot1, _) = claim_loose_slot(
            &ready,
            &mut in_flight,
            cell,
            ask1,
            ask1 + 1,
            true,
            true,
            true,
            true,
            false,
            reach,
            (cell, WINDOW),
            true,
        );
        let (k1, p1) = match slot1 {
            LooseSlot::Make(k, p) => (k, p),
            _ => panic!("first ask must claim Make"),
        };
        assert_eq!(k1, want_tail);

        // Thread 2 asks for a sized subrange inside that in-flight tail:
        // must reuse the in-flight tail via `Wait` instead of creating a duplicate!
        let sub_start = ask1 + 0x4_0000;
        let sub_end = sub_start + 0x1_0000;
        let sub_named = window_of(sub_start, sub_end, 1 << 20);
        let (slot2, _) = claim_loose_slot(
            &ready,
            &mut in_flight,
            cell,
            sub_start,
            sub_end,
            false,
            true,
            true,
            true,
            false,
            reach,
            sub_named,
            true,
        );
        match slot2 {
            LooseSlot::Wait(wk, p2) => {
                assert_eq!(wk, k1);
                assert!(Arc::ptr_eq(&p1, &p2));
            }
            _ => panic!("overlapping sized ask must wait on in-flight tail"),
        }

        // Thread 3 asks for an unsized tail further inside the same cell:
        // `longest_tail` must see the in-flight tail and wait on it too!
        let ask3 = ask1 + 0x8_0000;
        let (slot3, _) = claim_loose_slot(
            &ready,
            &mut in_flight,
            cell,
            ask3,
            ask3 + 1,
            true,
            true,
            true,
            true,
            false,
            reach,
            (cell, WINDOW),
            true,
        );
        match slot3 {
            LooseSlot::Wait(wk, p3) => {
                assert_eq!(wk, k1);
                assert!(Arc::ptr_eq(&p1, &p3));
            }
            _ => panic!("later tail ask in same cell must wait on longer in-flight tail"),
        }

        // Once committed to `ready` and removed from `in_flight`, next ask hits `Ready`.
        in_flight.remove(&k1);
        ready.insert(k1, 777);
        p1.finish(PendingOutcome::Ready(777));
        assert_eq!(p1.wait(), PendingOutcome::Ready(777));
        let (slot4, _) = claim_loose_slot(
            &ready,
            &mut in_flight,
            cell,
            sub_start,
            sub_end,
            false,
            true,
            true,
            true,
            false,
            reach,
            sub_named,
            true,
        );
        match slot4 {
            LooseSlot::Ready(v) => assert_eq!(v, 777),
            _ => panic!("committed window must return Ready"),
        }
    }

    #[test]
    fn in_flight_guard_wakes_waiters_on_panic_and_allows_parallel_distinct_keys() {
        use super::{InFlightGuard, InFlightPending, PendingOutcome};
        use std::collections::BTreeMap;
        use std::sync::{Arc, Barrier, Mutex};

        let table: Arc<Mutex<BTreeMap<u64, Arc<InFlightPending<u64>>>>> =
            Arc::new(Mutex::new(BTreeMap::new()));

        // 1. Two distinct keys make concurrently without blocking each other.
        let both_making = Arc::new(Barrier::new(2));
        let mut handles = Vec::new();
        for key in [10u64, 20u64] {
            let t = table.clone();
            let b = both_making.clone();
            handles.push(std::thread::spawn(move || {
                let p = Arc::new(InFlightPending::new());
                t.lock().unwrap().insert(key, p.clone());
                let g = InFlightGuard::new(&t, key, p);
                // If locks were held across creation, this barrier would deadlock!
                b.wait();
                let pending = {
                    t.lock().unwrap().remove(&key);
                    g.disarm()
                };
                pending.finish(PendingOutcome::Ready(key * 2));
                pending.wait()
            }));
        }
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(results, vec![PendingOutcome::Ready(20), PendingOutcome::Ready(40)]);
        assert!(table.lock().unwrap().is_empty());

        // 2. If a creator panics, InFlightGuard removes the key and wakes waiters with Retry.
        let p = Arc::new(InFlightPending::new());
        table.lock().unwrap().insert(99, p.clone());
        let waiter = {
            let pw = p.clone();
            std::thread::spawn(move || pw.wait())
        };
        let creator = {
            let t = table.clone();
            let pc = p.clone();
            std::thread::spawn(move || {
                let _guard = InFlightGuard::new(&t, 99, pc);
                panic!("simulated creation panic");
            })
        };
        assert!(creator.join().is_err());
        assert_eq!(waiter.join().unwrap(), PendingOutcome::Retry);
        assert!(table.lock().unwrap().is_empty());
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct MockShadow {
        id: u64,
        len: u64,
        in_place: bool,
    }

    #[test]
    fn buffer_outside_never_dedupes_across_unregister_and_resize_and_never_returns_orphan() {
        use super::{resolve_buffer_outside, BufferFlightKey, BufferLookupResult, Entry, InFlightPending};
        use std::collections::BTreeMap;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::{Arc, Barrier, Condvar, Mutex, RwLock};

        let start = 0x1000_0000u64;
        let res = 0x42usize;
        let l1 = 0x1000u64;
        let l2 = 0x1_0000u64;

        let buffers_lock: Arc<RwLock<BTreeMap<(u64, usize), Entry<MockShadow>>>> =
            Arc::new(RwLock::new(BTreeMap::new()));
        let in_flight: Arc<Mutex<BTreeMap<BufferFlightKey, Arc<InFlightPending<MockShadow>>>>> =
            Arc::new(Mutex::new(BTreeMap::new()));
        let in_place_gen = Arc::new(AtomicU64::new(0));
        let next_id = Arc::new(AtomicU64::new(1));
        let retired: Arc<Mutex<Vec<MockShadow>>> = Arc::new(Mutex::new(Vec::new()));

        // Register initial buffer (start, res) of length L1, gen 1.
        buffers_lock.write().unwrap().insert(
            (start, res),
            Entry {
                end: start + l1,
                generation: 1,
                shadow: None,
                hints: AtomicU8::new(0),
            },
        );

        let t1_in_make = Arc::new(Barrier::new(2));
        let release_t1 = Arc::new((Mutex::new(false), Condvar::new()));

        let t1 = {
            let b = buffers_lock.clone();
            let f = in_flight.clone();
            let ipg = in_place_gen.clone();
            let nid = next_id.clone();
            let ret = retired.clone();
            let bar = t1_in_make.clone();
            let gate = release_t1.clone();
            std::thread::spawn(move || {
                resolve_buffer_outside(
                    &b,
                    || b.write().unwrap(),
                    &f,
                    &ipg,
                    start,
                    start + l1,
                    |_, len| {
                        let id = nid.fetch_add(1, Ordering::Relaxed);
                        if len == l1 {
                            bar.wait();
                            let (lk, cv) = &*gate;
                            let mut open = lk.lock().unwrap();
                            while !*open {
                                open = cv.wait(open).unwrap();
                            }
                        }
                        Some(MockShadow { id, len, in_place: false })
                    },
                    |s| s.in_place,
                    |s| ret.lock().unwrap().push(s),
                    || {},
                    || {},
                )
            })
        };

        // Wait until T1 is building L1 outside locks.
        t1_in_make.wait();

        // Concurrently unregister L1 and register L2 at the EXACT same (start, res)!
        {
            let mut m = buffers_lock.write().unwrap();
            m.remove(&(start, res));
            m.insert(
                (start, res),
                Entry {
                    end: start + l2,
                    generation: 2,
                    shadow: None,
                    hints: AtomicU8::new(0),
                },
            );
        }

        // T2 looks up the new L2 buffer while T1 is STILL blocked building L1:
        // On old 4ffed8c85, T2 deduped onto T1's (start, res) key and received L1's tiny shadow!
        let t2_res = resolve_buffer_outside(
            &buffers_lock,
            || buffers_lock.write().unwrap(),
            &in_flight,
            &in_place_gen,
            start,
            start + l2,
            |_, len| {
                let id = next_id.fetch_add(1, Ordering::Relaxed);
                Some(MockShadow { id, len, in_place: false })
            },
            |s| s.in_place,
            |s| retired.lock().unwrap().push(s),
            || {},
            || {},
        );
        let s2 = match t2_res {
            BufferLookupResult::Found(s) => s,
            _ => panic!("T2 must build and receive L2 shadow without waiting on L1"),
        };
        assert_eq!(s2.len, l2);

        // Now release T1: T1 must NOT return its orphaned L1 shadow; it must retire L1 and retry to return s2!
        {
            let (lk, cv) = &*release_t1;
            *lk.lock().unwrap() = true;
            cv.notify_all();
        }
        let s1 = match t1.join().unwrap() {
            BufferLookupResult::Found(s) => s,
            _ => panic!("T1 must retry and receive the live L2 shadow"),
        };
        assert_eq!(s1, s2, "T1 must receive the live installed L2 shadow, never its orphaned L1 shadow");
        let ret = retired.lock().unwrap();
        assert_eq!(ret.len(), 1);
        assert_eq!(ret[0].len, l1, "orphaned L1 shadow must be retired");
        assert!(in_flight.lock().unwrap().is_empty());
    }

    #[test]
    fn outside_in_place_gen_race_retires_stale_shadow_and_retries_creator_and_waiters() {
        use super::{
            resolve_buffer_outside, resolve_loose_outside, BufferFlightKey, BufferLookupResult, Entry, InFlightPending,
            WINDOW,
        };
        use std::collections::BTreeMap;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::{Arc, Barrier, Condvar, Mutex, RwLock};

        // --- Part 1: resolve_buffer_outside IN_PLACE_GEN invalidation ---
        {
            let start = 0x3000_0000u64;
            let res = 7usize;
            let len = 0x2000u64;
            let buffers_lock: Arc<RwLock<BTreeMap<(u64, usize), Entry<MockShadow>>>> =
                Arc::new(RwLock::new(BTreeMap::new()));
            buffers_lock.write().unwrap().insert(
                (start, res),
                Entry {
                    end: start + len,
                    generation: 1,
                    shadow: None,
                    hints: AtomicU8::new(0),
                },
            );
            let in_flight: Arc<Mutex<BTreeMap<BufferFlightKey, Arc<InFlightPending<MockShadow>>>>> =
                Arc::new(Mutex::new(BTreeMap::new()));
            let in_place_gen = Arc::new(AtomicU64::new(10));
            let next_id = Arc::new(AtomicU64::new(1));
            let retired: Arc<Mutex<Vec<MockShadow>>> = Arc::new(Mutex::new(Vec::new()));
            let in_make = Arc::new(Barrier::new(2));
            let gate = Arc::new((Mutex::new(false), Condvar::new()));

            let t1 = {
                let b = buffers_lock.clone();
                let f = in_flight.clone();
                let ipg = in_place_gen.clone();
                let nid = next_id.clone();
                let ret = retired.clone();
                let bar = in_make.clone();
                let g = gate.clone();
                std::thread::spawn(move || {
                    resolve_buffer_outside(
                        &b,
                        || b.write().unwrap(),
                        &f,
                        &ipg,
                        start,
                        start + len,
                        |_, l| {
                            let id = nid.fetch_add(1, Ordering::Relaxed);
                            if id == 1 {
                                bar.wait();
                                let (lk, cv) = &*g;
                                let mut open = lk.lock().unwrap();
                                while !*open {
                                    open = cv.wait(open).unwrap();
                                }
                            }
                            Some(MockShadow { id, len: l, in_place: true })
                        },
                        |s| s.in_place,
                        |s| ret.lock().unwrap().push(s),
                        || {},
                        || {},
                    )
                })
            };

            in_make.wait();

            // Waiter T2 joins the same in-flight buffer key.
            let waited = Arc::new(AtomicU64::new(0));
            let t2 = {
                let b = buffers_lock.clone();
                let f = in_flight.clone();
                let ipg = in_place_gen.clone();
                let nid = next_id.clone();
                let ret = retired.clone();
                let w = waited.clone();
                std::thread::spawn(move || {
                    resolve_buffer_outside(
                        &b,
                        || b.write().unwrap(),
                        &f,
                        &ipg,
                        start,
                        start + len,
                        |_, l| {
                            let id = nid.fetch_add(1, Ordering::Relaxed);
                            Some(MockShadow { id, len: l, in_place: true })
                        },
                        |s| s.in_place,
                        |s| ret.lock().unwrap().push(s),
                        || {},
                        || {
                            w.fetch_add(1, Ordering::Relaxed);
                        },
                    )
                })
            };
            while waited.load(Ordering::Relaxed) == 0 {
                std::thread::yield_now();
            }

            // Simulate `in_place_let_go` bumping IN_PLACE_GEN before T1 commits.
            in_place_gen.fetch_add(1, Ordering::Release);
            {
                let (lk, cv) = &*gate;
                *lk.lock().unwrap() = true;
                cv.notify_all();
            }

            let s1 = match t1.join().unwrap() {
                BufferLookupResult::Found(s) => s,
                _ => panic!("T1 must retry and return fresh in-place shadow"),
            };
            let s2 = match t2.join().unwrap() {
                BufferLookupResult::Found(s) => s,
                _ => panic!("T2 must retry and return fresh in-place shadow"),
            };
            assert_ne!(s1.id, 1, "stale in-place shadow id=1 must NEVER be returned to creator");
            assert_ne!(s2.id, 1, "stale in-place shadow id=1 must NEVER be returned to waiter");
            assert_eq!(s1, s2, "creator and waiter must converge on the same installed fresh shadow");
            let ret = retired.lock().unwrap();
            assert!(ret.iter().any(|s| s.id == 1), "stale in-place shadow id=1 must be retired");
            assert_eq!(buffers_lock.read().unwrap().get(&(start, res)).unwrap().shadow, Some(s1));
            assert!(in_flight.lock().unwrap().is_empty());
        }

        // --- Part 2: resolve_loose_outside IN_PLACE_GEN invalidation ---
        {
            let cell = 0x4000_0000u64;
            let named = (cell, 1 << 20);
            let loose_lock: Arc<RwLock<BTreeMap<(u64, u64), MockShadow>>> = Arc::new(RwLock::new(BTreeMap::new()));
            let in_flight: Arc<Mutex<BTreeMap<(u64, u64), Arc<InFlightPending<MockShadow>>>>> =
                Arc::new(Mutex::new(BTreeMap::new()));
            let in_place_gen = Arc::new(AtomicU64::new(20));
            let next_id = Arc::new(AtomicU64::new(1));
            let retired: Arc<Mutex<Vec<MockShadow>>> = Arc::new(Mutex::new(Vec::new()));
            let in_make = Arc::new(Barrier::new(2));
            let gate = Arc::new((Mutex::new(false), Condvar::new()));

            let t1 = {
                let l = loose_lock.clone();
                let f = in_flight.clone();
                let ipg = in_place_gen.clone();
                let nid = next_id.clone();
                let ret = retired.clone();
                let bar = in_make.clone();
                let g = gate.clone();
                std::thread::spawn(move || {
                    resolve_loose_outside(
                        &l,
                        &f,
                        &ipg,
                        cell,
                        cell,
                        cell + 0x1000,
                        false,
                        true,
                        true,
                        true,
                        false,
                        2 << 20,
                        named,
                        &|_| {},
                        |m, k, v| {
                            m.insert(k, v);
                        },
                        |_, len| {
                            let id = nid.fetch_add(1, Ordering::Relaxed);
                            if id == 1 {
                                bar.wait();
                                let (lk, cv) = &*g;
                                let mut open = lk.lock().unwrap();
                                while !*open {
                                    open = cv.wait(open).unwrap();
                                }
                            }
                            Some(MockShadow { id, len, in_place: true })
                        },
                        |s| s.in_place,
                        |s| ret.lock().unwrap().push(s),
                        || {},
                        || None,
                        || {},
                    )
                })
            };

            in_make.wait();

            let waited = Arc::new(AtomicU64::new(0));
            let t2 = {
                let l = loose_lock.clone();
                let f = in_flight.clone();
                let ipg = in_place_gen.clone();
                let nid = next_id.clone();
                let ret = retired.clone();
                let w = waited.clone();
                std::thread::spawn(move || {
                    resolve_loose_outside(
                        &l,
                        &f,
                        &ipg,
                        cell,
                        cell,
                        cell + 0x1000,
                        false,
                        true,
                        true,
                        true,
                        false,
                        2 << 20,
                        named,
                        &|_| {},
                        |m, k, v| {
                            m.insert(k, v);
                        },
                        |_, len| {
                            let id = nid.fetch_add(1, Ordering::Relaxed);
                            Some(MockShadow { id, len, in_place: true })
                        },
                        |s| s.in_place,
                        |s| ret.lock().unwrap().push(s),
                        || {},
                        || None,
                        || {
                            w.fetch_add(1, Ordering::Relaxed);
                        },
                    )
                })
            };
            while waited.load(Ordering::Relaxed) == 0 {
                std::thread::yield_now();
            }

            in_place_gen.fetch_add(1, Ordering::Release);
            {
                let (lk, cv) = &*gate;
                *lk.lock().unwrap() = true;
                cv.notify_all();
            }

            let s1 = t1.join().unwrap().expect("T1 must retry and return fresh loose shadow");
            let s2 = t2.join().unwrap().expect("T2 must retry and return fresh loose shadow");
            assert_ne!(s1.id, 1, "stale loose in-place shadow id=1 must NEVER be returned to creator");
            assert_ne!(s2.id, 1, "stale loose in-place shadow id=1 must NEVER be returned to waiter");
            assert_eq!(s1, s2);
            assert!(retired.lock().unwrap().iter().any(|s| s.id == 1));
            assert_eq!(loose_lock.read().unwrap().get(&named), Some(&s1));
            assert!(in_flight.lock().unwrap().is_empty());
            let _ = WINDOW;
        }
    }

    #[test]
    fn loose_outside_smaller_waiter_retries_own_named_window_when_larger_tail_fails() {
        use super::{resolve_loose_outside, tail_of, window_of, InFlightPending, WINDOW};
        use std::collections::BTreeMap;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::{Arc, Barrier, Condvar, Mutex, RwLock};

        let cell = 0x5000_0000u64;
        let reach = 2 << 20;
        let ask1 = cell + 0x10_0000;
        let tail_key = tail_of(ask1, ask1 + 1, reach);
        let sub_start = ask1 + 0x4_0000;
        let sub_end = sub_start + 0x1_0000;
        let sub_named = window_of(sub_start, sub_end, 1 << 20);
        assert!(tail_key.1 > sub_named.1);

        let loose_lock: Arc<RwLock<BTreeMap<(u64, u64), MockShadow>>> = Arc::new(RwLock::new(BTreeMap::new()));
        let in_flight: Arc<Mutex<BTreeMap<(u64, u64), Arc<InFlightPending<MockShadow>>>>> =
            Arc::new(Mutex::new(BTreeMap::new()));
        let in_place_gen = Arc::new(AtomicU64::new(0));
        let in_make = Arc::new(Barrier::new(2));
        let gate = Arc::new((Mutex::new(false), Condvar::new()));

        // Thread 1 tries the large tail, pauses, then fails allocation (None).
        let t1 = {
            let l = loose_lock.clone();
            let f = in_flight.clone();
            let ipg = in_place_gen.clone();
            let bar = in_make.clone();
            let g = gate.clone();
            std::thread::spawn(move || {
                resolve_loose_outside(
                    &l,
                    &f,
                    &ipg,
                    cell,
                    ask1,
                    ask1 + 1,
                    true,
                    true,
                    true,
                    true,
                    false,
                    reach,
                    (cell, WINDOW),
                    &|_| {},
                    |m, k, v| {
                        m.insert(k, v);
                    },
                    |_, len| {
                        bar.wait();
                        let (lk, cv) = &*g;
                        let mut open = lk.lock().unwrap();
                        while !*open {
                            open = cv.wait(open).unwrap();
                        }
                        if len > (1 << 20) {
                            None
                        } else {
                            Some(MockShadow { id: 1, len, in_place: false })
                        }
                    },
                    |s| s.in_place,
                    |_| {},
                    || {},
                    || None,
                    || {},
                )
            })
        };

        in_make.wait();

        // Thread 2 (smaller sized ask) piggybacks on Thread 1's large tail.
        let waited = Arc::new(AtomicU64::new(0));
        let t2 = {
            let l = loose_lock.clone();
            let f = in_flight.clone();
            let ipg = in_place_gen.clone();
            let w = waited.clone();
            std::thread::spawn(move || {
                resolve_loose_outside(
                    &l,
                    &f,
                    &ipg,
                    cell,
                    sub_start,
                    sub_end,
                    false,
                    true,
                    true,
                    true,
                    false,
                    reach,
                    sub_named,
                    &|_| {},
                    |m, k, v| {
                        m.insert(k, v);
                    },
                    |_, len| {
                        if len > (1 << 20) {
                            None
                        } else {
                            Some(MockShadow { id: 2, len, in_place: false })
                        }
                    },
                    |s| s.in_place,
                    |_| {},
                    || {},
                    || None,
                    || {
                        w.fetch_add(1, Ordering::Relaxed);
                    },
                )
            })
        };

        while waited.load(Ordering::Relaxed) == 0 {
            std::thread::yield_now();
        }
        {
            let (lk, cv) = &*gate;
            *lk.lock().unwrap() = true;
            cv.notify_all();
        }

        assert_eq!(t1.join().unwrap(), None);
        let s2 = t2
            .join()
            .unwrap()
            .expect("smaller sized waiter must retry its own named window when larger tail fails");
        assert_eq!(s2.len, sub_named.1);
        assert_eq!(loose_lock.read().unwrap().get(&sub_named), Some(&s2));
        assert!(in_flight.lock().unwrap().is_empty());
    }

    #[test]
    fn concurrent_stress_loose_and_buffer_outside_no_orphans_no_wrong_size_no_deadlock() {
        use super::{
            resolve_buffer_outside, resolve_loose_outside, window_of, BufferFlightKey, BufferLookupResult, Entry,
            InFlightPending, WINDOW,
        };
        use std::collections::{BTreeMap, HashSet};
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        use std::sync::{Arc, Mutex, RwLock};

        let buffers_lock: Arc<RwLock<BTreeMap<(u64, usize), Entry<MockShadow>>>> =
            Arc::new(RwLock::new(BTreeMap::new()));
        let buf_flight: Arc<Mutex<BTreeMap<BufferFlightKey, Arc<InFlightPending<MockShadow>>>>> =
            Arc::new(Mutex::new(BTreeMap::new()));
        let loose_lock: Arc<RwLock<BTreeMap<(u64, u64), MockShadow>>> = Arc::new(RwLock::new(BTreeMap::new()));
        let loose_flight: Arc<Mutex<BTreeMap<(u64, u64), Arc<InFlightPending<MockShadow>>>>> =
            Arc::new(Mutex::new(BTreeMap::new()));
        let in_place_gen = Arc::new(AtomicU64::new(1));
        let buf_gen = Arc::new(AtomicU64::new(1));
        let next_id = Arc::new(AtomicU64::new(1));
        let retired_ids: Arc<Mutex<HashSet<u64>>> = Arc::new(Mutex::new(HashSet::new()));
        let stop = Arc::new(AtomicBool::new(false));

        let base = 0x6000_0000u64;
        let sizes = [0x1000u64, 0x4000, 0x1_0000, 0x4_0000];
        for i in 0..4usize {
            let start = base + (i as u64) * 0x10_0000;
            let g = buf_gen.fetch_add(1, Ordering::Relaxed);
            buffers_lock.write().unwrap().insert(
                (start, i),
                Entry {
                    end: start + sizes[i],
                    generation: g,
                    shadow: None,
                    hints: AtomicU8::new(0),
                },
            );
        }

        // Mutator thread: repeatedly resizes/recreates buffers and bumps IN_PLACE_GEN.
        let mutator = {
            let b = buffers_lock.clone();
            let l = loose_lock.clone();
            let ipg = in_place_gen.clone();
            let bg = buf_gen.clone();
            let st = stop.clone();
            std::thread::spawn(move || {
                let mut step = 0usize;
                while !st.load(Ordering::Relaxed) {
                    let i = step % 4;
                    let start = base + (i as u64) * 0x10_0000;
                    let new_len = sizes[(step / 4 + i) % sizes.len()];
                    {
                        let mut m = b.write().unwrap();
                        m.remove(&(start, i));
                        if step % 5 != 0 {
                            let g = bg.fetch_add(1, Ordering::Relaxed);
                            m.insert(
                                (start, i),
                                Entry {
                                    end: start + new_len,
                                    generation: g,
                                    shadow: None,
                                    hints: AtomicU8::new(0),
                                },
                            );
                        }
                    }
                    if step % 3 == 0 {
                        let _w = l.write().unwrap();
                        ipg.fetch_add(1, Ordering::Release);
                    }
                    step += 1;
                    std::thread::yield_now();
                }
            })
        };

        // 6 worker threads hammering both buffer and loose out-of-lock paths.
        let mut workers = Vec::new();
        for tid in 0..6usize {
            let b = buffers_lock.clone();
            let bf = buf_flight.clone();
            let l = loose_lock.clone();
            let lf = loose_flight.clone();
            let ipg = in_place_gen.clone();
            let nid = next_id.clone();
            let ret = retired_ids.clone();
            workers.push(std::thread::spawn(move || {
                for iter in 0..120usize {
                    let i = (tid + iter) % 4;
                    let start = base + (i as u64) * 0x10_0000;
                    let ask_len = sizes[(tid + iter) % sizes.len()];
                    let res = resolve_buffer_outside(
                        &b,
                        || b.write().unwrap(),
                        &bf,
                        &ipg,
                        start,
                        start + ask_len,
                        |_, len| {
                            let id = nid.fetch_add(1, Ordering::Relaxed);
                            std::thread::yield_now();
                            Some(MockShadow {
                                id,
                                len,
                                in_place: id % 2 == 0,
                            })
                        },
                        |s| s.in_place,
                        |s| {
                            ret.lock().unwrap().insert(s.id);
                        },
                        || {},
                        || {},
                    );
                    if let BufferLookupResult::Found(s) = res {
                        assert!(
                            s.len >= ask_len,
                            "buffer shadow len {} smaller than requested {}",
                            s.len,
                            ask_len
                        );
                        assert!(
                            !ret.lock().unwrap().contains(&s.id),
                            "retired shadow id {} was returned to caller",
                            s.id
                        );
                    }

                    let cell = 0x7000_0000u64 + ((iter % 2) as u64) * WINDOW;
                    let addr = cell + (((tid + iter) % 4) as u64) * 0x10_0000;
                    let unsized_ask = (iter + tid) % 3 == 0;
                    let named = if unsized_ask {
                        (cell, WINDOW)
                    } else {
                        window_of(addr, addr + 0x1000, 1 << 20)
                    };
                    if let Some(s) = resolve_loose_outside(
                        &l,
                        &lf,
                        &ipg,
                        cell,
                        addr,
                        addr + 0x1000,
                        unsized_ask,
                        true,
                        true,
                        true,
                        false,
                        2 << 20,
                        named,
                        &|_| {},
                        |m, k, v| {
                            m.insert(k, v);
                        },
                        |_, len| {
                            let id = nid.fetch_add(1, Ordering::Relaxed);
                            std::thread::yield_now();
                            if len > (2 << 20) && id % 5 == 0 {
                                None
                            } else {
                                Some(MockShadow {
                                    id,
                                    len,
                                    in_place: id % 3 == 0,
                                })
                            }
                        },
                        |s| s.in_place,
                        |s| {
                            ret.lock().unwrap().insert(s.id);
                        },
                        || {},
                        || None,
                        || {},
                    ) {
                        assert!(
                            !ret.lock().unwrap().contains(&s.id),
                            "retired loose shadow id {} was returned to caller",
                            s.id
                        );
                    }
                }
            }));
        }

        for w in workers {
            w.join().unwrap();
        }
        stop.store(true, Ordering::Relaxed);
        mutator.join().unwrap();

        assert!(buf_flight.lock().unwrap().is_empty());
        assert!(loose_flight.lock().unwrap().is_empty());
    }

    #[test]
    fn with_loose_read_unset_parity() {
        use super::with_loose_read_for;
        use std::collections::BTreeMap;
        use std::sync::{Arc, RwLock};

        let map: RwLock<BTreeMap<(u64, u64), Arc<super::Shadow>>> = RwLock::new(BTreeMap::new());
        // With unlock=true, takes a shared read lock so a concurrent read lock succeeds without blocking.
        with_loose_read_for(true, &map, |_| {
            assert!(map.try_read().is_ok(), "unlock=true must hold read lock");
        });
        // With unlock=false (unset parity), takes exclusive write lock so try_read fails while inside.
        with_loose_read_for(false, &map, |_| {
            assert!(map.try_read().is_err(), "unlock=false must hold write lock as rel/v2.1-rc2");
        });
    }
}

#[cfg(test)]
mod watch_fast_merge_tests {
    use super::{
        KERNEL_PAGE, PAGE, apply_runs_exact, dirty_subranges, find_word_runs_into, push_dirty_runs, reserve_long_runs,
        word_runs,
    };

    #[test]
    fn dirty_subranges_covers_exact_bits_and_clamps() {
        let page = 10usize;
        let base = page * PAGE;
        let (r, n) = dirty_subranges(page, base, base + PAGE, 0);
        assert_eq!(n, 0);
        let (r, n) = dirty_subranges(page, base, base + PAGE, u16::MAX);
        assert_eq!(&r[..n], &[(base, base + PAGE)]);
        // Contiguous bits 2..=4 merged into one 12 KiB range, plus isolated bit 15.
        let (r, n) = dirty_subranges(page, base, base + PAGE, 0b1000_0000_0001_1100);
        assert_eq!(
            &r[..n],
            &[
                (base + 2 * KERNEL_PAGE, base + 5 * KERNEL_PAGE),
                (base + 15 * KERNEL_PAGE, base + 16 * KERNEL_PAGE),
            ]
        );
        // Alternating bits = maximum 8 runs.
        let (r, n) = dirty_subranges(page, base, base + PAGE, 0b0101_0101_0101_0101);
        assert_eq!(n, 8);
        assert_eq!(r[0], (base, base + KERNEL_PAGE));
        assert_eq!(r[7], (base + 14 * KERNEL_PAGE, base + 15 * KERNEL_PAGE));
        // Partial page clamping [base + 100, base + 3*4096 + 50).
        let (r, n) = dirty_subranges(page, base + 100, base + 3 * KERNEL_PAGE + 50, 0b0000_1111_0000_1011);
        assert_eq!(
            &r[..n],
            &[
                (base + 100, base + 2 * KERNEL_PAGE),
                (base + 3 * KERNEL_PAGE, base + 3 * KERNEL_PAGE + 50),
            ]
        );
        // Clean intersection returns 0 runs.
        let (_, n) = dirty_subranges(page, base + KERNEL_PAGE, base + 2 * KERNEL_PAGE, 0b0001);
        assert_eq!(n, 0);
    }

    /// Differential test: fused `merge_word_runs_into` must produce bit-for-bit
    /// identical `held` bytes AND identical coalesced shadow-offset `dirty` runs
    /// to `word_runs` + `copy_from_slice` + `push_dirty_runs` across aligned,
    /// unaligned, multi-subrange, clean, and fully dirty pages.
    #[test]
    fn merge_word_runs_matches_reference_exact() {
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng
        };

        for round in 0..100 {
            let unaligned = round % 7 == 0;
            let len = if unaligned { 1000 + (next() % 5000) as usize } else { PAGE };
            let title_addr = 0x1000_0000usize + if unaligned { (next() % 4) as usize } else { 0 };
            let base_off = 0x2000usize + if unaligned { (next() % 4) as usize } else { 0 };

            let mut held_ref = vec![0u8; len];
            for b in &mut held_ref {
                *b = (next() >> 56) as u8;
            }
            let mut held_fast = held_ref.clone();
            let mut title = held_ref.clone();

            // Mutate sparse short runs, long runs, and boundary bytes.
            let n_mods = match round % 5 {
                0 => 0,
                1 => 1,
                2 => 40,
                3 => 250,
                _ => 600,
            };
            for _ in 0..n_mods {
                let at = (next() % len as u64) as usize;
                let span = (1 + (next() % 48) as usize).min(len - at);
                for b in &mut title[at..at + span] {
                    *b ^= ((next() >> 56) as u8).max(1);
                }
            }

            // Reference path.
            let ref_runs_local = word_runs(title_addr, &title, &held_ref);
            for &(r, m) in &ref_runs_local {
                held_ref[r..r + m].copy_from_slice(&title[r..r + m]);
            }
            let mut ref_dirty = Vec::new();
            push_dirty_runs(&mut ref_dirty, ref_runs_local.iter().map(|&(r, m)| (base_off + r, base_off + r + m)));

            // Fast exact path (read-only compare + write strictly differing runs).
            let mut fast_dirty = Vec::new();
            find_word_runs_into(title_addr, &title, &held_fast, base_off, &mut fast_dirty);
            let _ = apply_runs_exact(&title, &mut held_fast, base_off, &fast_dirty);

            assert_eq!(held_fast, held_ref, "round {round}: held bytes diverged");
            assert_eq!(fast_dirty, ref_dirty, "round {round}: dirty runs diverged");
            // Verify zero unchanged dwords were emitted into fast_dirty (when aligned).
            if !unaligned {
                for &(lo, hi) in &fast_dirty {
                    assert!(lo < hi && (lo - base_off) % 4 == 0 && (hi - lo) % 4 == 0);
                }
            }
        }
    }

    /// Regression test (fails on `d248e3eed`): exact atomic `reserve_long_runs`
    /// never triggers spurious `Over` under concurrent workers when
    /// `left < workers * 256`, and never leaks `copies` on a genuine `Over`.
    #[test]
    fn reserve_long_runs_exact_under_contention_no_spurious_over() {
        use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
        let left = AtomicI64::new(64);
        let overs = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    // Each of 8 workers needs 4 long runs -> total 32 <= 64.
                    // Old speculative 256-run reserve caused spurious Over here.
                    if !reserve_long_runs(&left, 4) {
                        overs.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        assert_eq!(overs.load(Ordering::Relaxed), 0, "spurious Over when total runs fit in budget");
        assert_eq!(left.load(Ordering::Relaxed), 32, "exact remaining budget must be 64 - 32 = 32");

        // Genuine Over: asking for 6 when only 5 remain must fail WITHOUT subtracting.
        let tight = AtomicI64::new(5);
        assert!(!reserve_long_runs(&tight, 6));
        assert_eq!(tight.load(Ordering::Relaxed), 5, "failed reservation must not leak budget");
        assert!(reserve_long_runs(&tight, 5));
        assert_eq!(tight.load(Ordering::Relaxed), 0);
    }

    /// Regression test (fails on `d248e3eed`): hardware `MEM_WRITE_WATCH` proof
    /// that `find_word_runs_into` + `apply_runs_exact` NEVER writes any unchanged
    /// dword into `held` (`card.staging`), even when a 256-byte AVX2 block
    /// straddles a 4 KiB page boundary into an unchanged page.
    #[test]
    fn find_and_apply_runs_never_writes_unchanged_dwords_hardware_proof() {
        use windows_sys::Win32::System::Memory::{
            GetWriteWatch, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const WRITE_WATCH_FLAG_RESET: u32 = 1;

        let bytes = 4 * KERNEL_PAGE;
        // SAFETY: fresh write-watched allocation representing GPU-visible `held`.
        let held_ptr = unsafe {
            VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as *mut u8;
        assert!(!held_ptr.is_null());

        // Initialize held with pattern, then reset write-watch dirty bits.
        let held_all = unsafe { std::slice::from_raw_parts_mut(held_ptr, bytes) };
        for (i, b) in held_all.iter_mut().enumerate() {
            *b = (i.wrapping_mul(13) ^ 0x5A) as u8;
        }
        let mut title = held_all.to_vec();
        let mut dirty_pages = [std::ptr::null_mut(); 16];
        let mut count = dirty_pages.len();
        let mut gran = 0u32;
        assert_eq!(
            unsafe {
                GetWriteWatch(
                    WRITE_WATCH_FLAG_RESET,
                    held_ptr.cast(),
                    bytes,
                    dirty_pages.as_mut_ptr(),
                    &mut count,
                    &mut gran,
                )
            },
            0
        );

        // Slice starting at offset 128 (`len = 2 * KERNEL_PAGE`) so the 256-byte
        // AVX2 chunk `[3968..4224)` straddles the 4 KiB boundary at 4096!
        // Mutate ONLY dwords strictly inside page 0 (`[3968..4096)`); page 1
        // (`[4096..8192)`) is 100% unchanged and must NOT be written.
        let off = 128usize;
        let len = 2 * KERNEL_PAGE;
        for &at in &[3972usize, 4000, 4092] {
            title[at..at + 4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        }

        let mut runs = Vec::new();
        find_word_runs_into(
            held_ptr as usize + off,
            &title[off..off + len],
            &held_all[off..off + len],
            off,
            &mut runs,
        );
        let written = apply_runs_exact(&title[off..off + len], &mut held_all[off..off + len], off, &runs);
        assert_eq!(written, 12);
        assert_eq!(runs, vec![(3972, 3976), (4000, 4004), (4092, 4096)]);
        assert_eq!(&held_all[off..off + len], &title[off..off + len]);

        // Ask the Windows MMU which 4 KiB pages of `held` were actually written.
        count = dirty_pages.len();
        assert_eq!(
            unsafe {
                GetWriteWatch(
                    WRITE_WATCH_FLAG_RESET,
                    held_ptr.cast(),
                    bytes,
                    dirty_pages.as_mut_ptr(),
                    &mut count,
                    &mut gran,
                )
            },
            0
        );
        let written_addrs: Vec<usize> = dirty_pages[..count].iter().map(|&p| p as usize).collect();
        let page0 = held_ptr as usize;
        let page1 = held_ptr as usize + KERNEL_PAGE;
        assert!(written_addrs.contains(&page0), "page 0 with differing dwords must be written");
        assert!(
            !written_addrs.contains(&page1),
            "unchanged 4 KiB page 1 was written by AVX2 over-store! dirty={written_addrs:?}"
        );

        // SAFETY: our allocation.
        unsafe { VirtualFree(held_ptr.cast(), 0, MEM_RELEASE) };
    }

    /// Timing microbenchmark (`-- --ignored --nocapture`):
    /// Realistic HEAVY flight-write merge workload: 450 pages of 64 KiB
    /// (~28.8 MB), 2–3 dirty 4 KiB sub-pages per page (~250 short changed runs
    /// per page, ~2.8 MB changed total), comparing old 64 KiB `word_runs` +
    /// `copy_from_slice` + `push_dirty_runs` vs new `VICTORY_WATCH_FAST=1`
    /// 4 KiB `dirty_subranges` + fused AVX2 `merge_word_runs_into` + bulk
    /// `dirty.extend_from_slice`.
    #[test]
    #[ignore]
    fn merge_under_writes_timing_bench() {
        use std::time::Instant;

        const PAGES: usize = 450;
        let total = PAGES * PAGE;
        let mut title = vec![0x3Au8; total];
        let mut masks = vec![0u16; PAGES];

        let mut rng = 0x1234_5678_9abc_def0_u64;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng
        };

        // Construct realistic HEAVY pattern: 2-3 dirty 4 KiB sub-pages/page,
        // ~250 short runs (16-32 B) per page -> ~112k runs, ~2.8 MB changed.
        for p in 0..PAGES {
            let n_subs = 2 + (p % 2); // avg 2.5 dirty 4 KiB sub-pages/page (~1,125 / 450)
            let mut mask = 0u16;
            for s in 0..n_subs {
                let sub = ((p * 5 + s * 7) % 16) as usize;
                mask |= 1u16 << sub;
                let sub_base = p * PAGE + sub * KERNEL_PAGE;
                // ~100 short 24-byte runs per dirty 4 KiB sub-page (stride 40 B).
                let mut off = 0usize;
                while off + 24 <= KERNEL_PAGE {
                    for b in &mut title[sub_base + off..sub_base + off + 24] {
                        *b = (next() >> 56) as u8 ^ 0xA5;
                    }
                    off += 40;
                }
            }
            masks[p] = mask;
        }

        let frames = 20usize;
        // Arm 1: Old path (full 64 KiB read copy + word_runs + copy_from_slice + push_dirty_runs).
        let mut held_old = vec![0x3Au8; total];
        let mut scratch = vec![0u8; PAGE];
        let mut old_runs_total = 0usize;
        let mut old_ns = 0u128;
        for _ in 0..frames {
            held_old.fill(0x3A);
            let mut dirty: Vec<(usize, usize)> = Vec::new();
            let t0 = Instant::now();
            let mut per_page: Vec<Vec<(usize, usize)>> = Vec::with_capacity(PAGES);
            for p in 0..PAGES {
                let base = p * PAGE;
                scratch.copy_from_slice(&title[base..base + PAGE]);
                let runs = word_runs(0x1_0000_0000 + base, &scratch, &held_old[base..base + PAGE]);
                for &(r, m) in &runs {
                    held_old[base + r..base + r + m].copy_from_slice(&scratch[r..r + m]);
                }
                per_page.push(runs);
            }
            let total_r: usize = per_page.iter().map(|v| v.len()).sum();
            dirty.reserve(total_r);
            for (p, runs) in per_page.iter().enumerate() {
                let base_off = p * PAGE;
                push_dirty_runs(&mut dirty, runs.iter().map(|&(r, m)| (base_off + r, base_off + r + m)));
            }
            old_ns += t0.elapsed().as_nanos();
            old_runs_total = dirty.len();
            drop(per_page);
        }

        // Arm 2: New VICTORY_WATCH_FAST path (4 KiB dirty_subranges + fused AVX2 + bulk extend_from_slice).
        let mut held_new = vec![0x3Au8; total];
        let mut new_runs_total = 0usize;
        let mut new_ns = 0u128;
        for _ in 0..frames {
            held_new.fill(0x3A);
            let mut dirty: Vec<(usize, usize)> = Vec::new();
            let t0 = Instant::now();
            let mut per_page: Vec<Vec<(usize, usize)>> = Vec::with_capacity(PAGES);
            for p in 0..PAGES {
                let lo = 0x1_0000_0000 + p * PAGE;
                let (subs, sub_count) = dirty_subranges(lo / PAGE, lo, lo + PAGE, masks[p]);
                let mut runs = Vec::new();
                for &(sub_lo, sub_hi) in &subs[..sub_count] {
                    let sub_len = sub_hi - sub_lo;
                    let base_off = sub_lo - 0x1_0000_0000;
                    scratch[..sub_len].copy_from_slice(&title[base_off..base_off + sub_len]);
                    let run_start = runs.len();
                    find_word_runs_into(
                        sub_lo,
                        &scratch[..sub_len],
                        &held_new[base_off..base_off + sub_len],
                        base_off,
                        &mut runs,
                    );
                    let _ = apply_runs_exact(
                        &scratch[..sub_len],
                        &mut held_new[base_off..base_off + sub_len],
                        base_off,
                        &runs[run_start..],
                    );
                }
                per_page.push(runs);
            }
            let total_r: usize = per_page.iter().map(|v| v.len()).sum();
            dirty.reserve(total_r);
            for runs in &per_page {
                if runs.is_empty() {
                    continue;
                }
                let first = runs[0];
                match dirty.last_mut() {
                    Some(last) if first.0 <= last.1 && first.1 >= last.0 => {
                        *last = (last.0.min(first.0), last.1.max(first.1));
                    }
                    _ => dirty.push(first),
                }
                if runs.len() > 1 {
                    dirty.extend_from_slice(&runs[1..]);
                }
            }
            new_ns += t0.elapsed().as_nanos();
            new_runs_total = dirty.len();
            drop(per_page);
        }

        assert_eq!(held_new, held_old, "timing bench held bytes diverged");
        assert_eq!(new_runs_total, old_runs_total, "timing bench dirty run count diverged");
        let old_ms = old_ns as f64 / 1e6 / frames as f64;
        let new_ms = new_ns as f64 / 1e6 / frames as f64;
        eprintln!(
            "BENCH merge_under_writes (450 pages, {new_runs_total} runs): old={old_ms:.3} ms/frame, new={new_ms:.3} ms/frame ({:.2}x speedup)",
            old_ms / new_ms.max(1e-9)
        );
    }
}

#[cfg(test)]
pub(crate) mod no_mirror_tests {
    use super::{
        Card, CardCpu, NO_MIRROR_NOW, NO_MIRROR_REVIVALS, NoMirror, PAGE, PIECE, PRIVATE_CPU_BYTES, Shadow,
        trim_snapshot_pool_to,
    };
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery};

    /// Serializes tests that assert on process-global `PRIVATE_CPU_BYTES` or
    /// `shadow::POOL` snapshot pool counters across parallel test threads.
    pub(crate) static LAZY_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Build a card shadow with a real `CardCpu::Lazy` (`MEM_RESERVE`-only) mirror.
    pub(crate) fn make_lazy_shadow(title_start: u64, len: u64) -> (Arc<Shadow>, usize) {
        let size = len.next_multiple_of(PIECE as u64);
        let (lazy, data) = CardCpu::lazy(size, len).expect("MEM_RESERVE lazy mirror");
        let addr = data as usize;
        // SAFETY: dummy interface pointer never called; cleaned up by `cleanup_lazy_shadow`.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = Shadow::new(none(), data, 0, title_start, len);
        NO_MIRROR_NOW.fetch_add(size, Ordering::Relaxed);
        shadow.card = Some(Card {
            staging: lazy,
            before: std::sync::OnceLock::new(),
            before_lock: Mutex::new(()),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(),
            me: std::sync::OnceLock::new(),
            size,
            nomirror: NoMirror {
                off: AtomicBool::new(true),
                wrote: AtomicU64::new(0),
                revived: AtomicU32::new(0),
                unmapped_land: AtomicBool::new(false),
            },
        });
        (Arc::new(shadow), addr)
    }

    pub(crate) fn cleanup_lazy_shadow(shadow: Arc<Shadow>) {
        if let Some(card) = &shadow.card {
            card.staging.decommit();
            if let CardCpu::Lazy { address, .. } = &card.staging {
                use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
                // SAFETY: base of our own `VirtualAlloc(MEM_RESERVE)` region.
                unsafe { VirtualFree(*address as *mut _, 0, MEM_RELEASE) };
            }
            if card.nomirror.off.load(Ordering::Relaxed) {
                NO_MIRROR_NOW.fetch_sub(card.size, Ordering::Relaxed);
            }
        }
        std::mem::forget(shadow);
    }

    fn page_state(addr: usize) -> u32 {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe { VirtualQuery(addr as *const _, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) };
        assert!(got > 0);
        mbi.State
    }

    #[test]
    fn unset_switch_keeps_no_mirror_off() {
        assert!(!super::no_mirror());
        assert!(!super::no_mirror_active());
    }

    #[test]
    fn card_cpu_lazy_commits_4k_aligned_logical_len_and_decommits() {
        const RESERVE: u64 = 64 << 10;
        const LOGICAL: u64 = 8 << 10;
        let before = PRIVATE_CPU_BYTES.load(Ordering::Relaxed);
        let (cpu, ptr) = CardCpu::lazy(RESERVE, LOGICAL).expect("lazy reserve");
        let addr = ptr as usize;

        assert_eq!(page_state(addr), MEM_RESERVE);
        assert_eq!(PRIVATE_CPU_BYTES.load(Ordering::Relaxed), before);
        assert!(cpu.is_lazy());
        assert!(cpu.shared().is_none());

        // Commits only 4 KiB-aligned logical len (8 KiB), leaving the remaining 56 KiB MEM_RESERVE!
        assert!(cpu.commit());
        assert_eq!(page_state(addr), MEM_COMMIT);
        assert_eq!(page_state(addr + 4096), MEM_COMMIT);
        assert_eq!(page_state(addr + 8192), MEM_RESERVE);
        assert_eq!(PRIVATE_CPU_BYTES.load(Ordering::Relaxed), before + LOGICAL);

        unsafe {
            ptr.write(0x5A);
            ptr.add(LOGICAL as usize - 1).write(0xA5);
            assert_eq!(ptr.read(), 0x5A);
            assert_eq!(ptr.add(LOGICAL as usize - 1).read(), 0xA5);
        }

        cpu.decommit();
        assert_eq!(page_state(addr), MEM_RESERVE);
        assert_eq!(PRIVATE_CPU_BYTES.load(Ordering::Relaxed), before);
        drop(cpu);
        assert_eq!(PRIVATE_CPU_BYTES.load(Ordering::Relaxed), before);
    }

    /// Regression test for r3/ram-peak Bug #6: `self.landing` is a permanent
    /// echo-filter latch and must NOT block `release_mirror_lazy` once flights
    /// finish, whereas `unmapped_land` MUST block decommit.
    #[test]
    fn release_decommits_after_landing_latch_and_respects_unmapped_land() {
        const LEN: usize = 2 * PAGE;
        let title = vec![0x42u8; LEN];
        let title_addr = title.as_ptr() as u64;
        let (shadow, mirror_addr) = make_lazy_shadow(title_addr, LEN as u64);

        // Revive mirror, simulate a completed landing setting `self.landing = true`.
        shadow.note_shader_write();
        assert!(!shadow.mirrorless());
        assert_eq!(page_state(mirror_addr), MEM_COMMIT);
        let _ = shadow.take_dirty();
        shadow.note_landing(0, 4096);
        assert!(shadow.landing.load(Ordering::Acquire), "note_landing sets echo latch");

        // After idle_frames, decommit MUST succeed despite `self.landing == true`!
        let wrote = shadow.card.as_ref().unwrap().nomirror.wrote.load(Ordering::SeqCst);
        shadow.release_mirror_lazy(wrote + 100, 100);
        assert!(shadow.mirrorless(), "permanent landing latch must not block idle decommit");
        assert!(!shadow.landing.load(Ordering::Acquire), "stale landing latch cleared on decommit");
        assert_eq!(page_state(mirror_addr), MEM_RESERVE);

        // Revive again, reset revival counter, mark `unmapped_land = true` -> MUST NOT decommit.
        shadow.card.as_ref().unwrap().nomirror.revived.store(0, Ordering::Relaxed);
        shadow.note_shader_write();
        let _ = shadow.take_dirty();
        shadow.card.as_ref().unwrap().nomirror.unmapped_land.store(true, Ordering::Release);
        let wrote2 = shadow.card.as_ref().unwrap().nomirror.wrote.load(Ordering::SeqCst);
        shadow.release_mirror_lazy(wrote2 + 10_000, 100);
        assert!(!shadow.mirrorless(), "copy with unmapped landed bytes stays committed");
        assert_eq!(page_state(mirror_addr), MEM_COMMIT);

        cleanup_lazy_shadow(shadow);
    }

    /// Regression test for r3/ram-peak Bugs #1 & #2: every reader/merger path
    /// (`take_landed`, `take_hot`, `merge_under_writes_fast`, `card_merge`,
    /// `card_merge_relay`, `land_card`, `card_held`) must safely skip or use
    /// title memory without faulting on an uncommitted `MEM_RESERVE` mirror.
    #[test]
    fn mirrorless_readers_and_mergers_never_fault_on_mem_reserve() {
        const LEN: usize = 2 * PAGE;
        let title = vec![0x3Cu8; LEN];
        let title_addr = title.as_ptr() as u64;
        let (shadow, mirror_addr) = make_lazy_shadow(title_addr, LEN as u64);
        assert!(shadow.mirrorless());
        assert_eq!(page_state(mirror_addr), MEM_RESERVE);

        // Direct `take_landed` and `take_hot` must not touch `self.data`.
        assert_eq!(shadow.take_landed(title_addr as usize, title_addr as usize + 4096, true), 4096);
        assert_eq!(shadow.take_hot(title_addr as usize, title_addr as usize + 4096, false), 4096);
        assert_eq!(page_state(mirror_addr), MEM_RESERVE);

        // `card_merge`, `card_merge_relay`, `land_card` safely return 0 while mirrorless.
        let gpu = vec![0x99u8; 4096];
        let mut scratch = Vec::new();
        assert_eq!(shadow.card_merge(0, &gpu, &mut scratch), 0);
        assert_eq!(shadow.card_merge_relay(0, &gpu, 0, &mut scratch), 0);
        let mut notes = crate::land::Notes::default();
        assert_eq!(unsafe { shadow.land_card(&[(0, 4096, gpu.as_ptr() as usize)], 0, &mut notes) }, 0);
        assert_eq!(page_state(mirror_addr), MEM_RESERVE);

        // `card_held` reads directly from title memory without committing `self.data`.
        assert_eq!(shadow.card_held(0, 4096), vec![0x3Cu8; 4096]);
        assert_eq!(page_state(mirror_addr), MEM_RESERVE);

        // `keep_stores` and `placed_copy` revive cleanly.
        let patch = vec![0xCCu8; 256];
        shadow.placed_copy(title_addr as usize + 128, &patch);
        assert!(!shadow.mirrorless());
        assert_eq!(page_state(mirror_addr), MEM_COMMIT);
        let held = shadow.card_held(0, 512);
        assert_eq!(&held[..128], &title[..128]);
        assert_eq!(&held[128..384], &patch[..]);
        assert_eq!(&held[384..512], &title[384..512]);

        cleanup_lazy_shadow(shadow);
    }

    #[test]
    fn concurrent_stress_all_readers_mergers_revive_decommit_no_av_no_deadlock() {
        const LEN: usize = 2 * PAGE;
        let title = Arc::new(vec![0x7Du8; LEN]);
        let title_addr = title.as_ptr() as u64;
        let (shadow, _) = make_lazy_shadow(title_addr, LEN as u64);
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let mut threads = Vec::new();

        // 4 reader/copy threads (simulating concurrent refresh + send::take + card_held).
        for _ in 0..4 {
            let s = shadow.clone();
            let b = barrier.clone();
            let t = title.clone();
            threads.push(std::thread::spawn(move || {
                b.wait();
                let mut buf = vec![0u8; 4096];
                for iter in 0..200 {
                    let off = (iter * 512) % (LEN - 4096);
                    {
                        let _g = s.mirror_read_guard();
                        s.copy(t.as_ptr() as usize + off, t.as_ptr() as usize + off + 4096);
                    }
                    {
                        let _g = s.mirror_read_guard();
                        unsafe { s.read_side(off, buf.as_mut_ptr(), 4096) };
                    }
                    assert!(buf.iter().all(|&x| x == 0x7D));
                    let held = s.card_held(off, 64);
                    assert_eq!(held.len(), 64);
                    let _ = s.take_dirty();
                }
            }));
        }
        // 2 merger threads (simulating concurrent card_merge / card_merge_relay / land_card).
        for _ in 0..2 {
            let s = shadow.clone();
            let b = barrier.clone();
            threads.push(std::thread::spawn(move || {
                b.wait();
                let gpu = vec![0x7Du8; 4096];
                let mut scratch = Vec::new();
                let mut notes = crate::land::Notes::default();
                for iter in 0..100 {
                    let off = (iter * 4096) % LEN;
                    let _ = s.card_merge(off, &gpu, &mut scratch);
                    let _ = s.card_merge_relay(off, &gpu, 0, &mut scratch);
                    let _ = unsafe { s.land_card(&[(off, off + 4096, gpu.as_ptr() as usize)], 0, &mut notes) };
                }
            }));
        }
        // 1 shader-write reviver thread.
        {
            let s = shadow.clone();
            let b = barrier.clone();
            threads.push(std::thread::spawn(move || {
                b.wait();
                for _ in 0..60 {
                    s.note_shader_write();
                    std::thread::yield_now();
                }
            }));
        }
        // 1 sweeper decommit thread.
        {
            let s = shadow.clone();
            let b = barrier.clone();
            threads.push(std::thread::spawn(move || {
                b.wait();
                for step in 0..60u64 {
                    s.card.as_ref().unwrap().nomirror.revived.store(0, Ordering::Relaxed);
                    let wrote = s.card.as_ref().unwrap().nomirror.wrote.load(Ordering::SeqCst);
                    s.release_mirror_lazy(wrote + 200 + step, 100);
                    std::thread::yield_now();
                }
            }));
        }
        for h in threads {
            h.join().expect("stress thread panicked");
        }
        assert!(NO_MIRROR_REVIVALS >= 2);
        cleanup_lazy_shadow(shadow);
    }

    #[test]
    fn trim_snapshot_pool_reclaims_excess_outside_lock() {
        let _ = trim_snapshot_pool_to(0);
        super::give_back(Vec::with_capacity(4 << 20));
        super::give_back(Vec::with_capacity(2 << 20));
        let freed = trim_snapshot_pool_to(2 << 20);
        assert!(freed >= 4 << 20);
        let rest = trim_snapshot_pool_to(0);
        assert!(rest >= 2 << 20);
    }

    #[test]
    fn ram_stack_no_mirror_paced_decommit_nonblocking_and_resident_fast_precedence() {
        let _serial = LAZY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Interaction rule: when BOTH VICTORY_NO_MIRROR=1 and VICTORY_RESIDENT_FAST=1
        // are active, lazy mirrors take precedence over `shared_and_uav_own` pair-batching
        // so committed shared D3D12 mirrors are never allocated.
        assert!(!super::use_pair_batch(false, false));
        assert!(super::use_pair_batch(true, false));
        assert!(!super::use_pair_batch(true, true));
        assert!(!super::use_pair_batch(false, true));
        assert!(!super::no_mirror(), "VICTORY_NO_MIRROR must default off when unset");
        assert!(!super::no_mirror_active(), "VICTORY_NO_MIRROR must be inactive when unset");

        const N: usize = super::DECOMMIT_MAX_PER_TICK + 8;
        const LEN: usize = PAGE;
        let title = vec![0x5Au8; LEN];
        let title_addr = title.as_ptr() as u64;
        let mut shadows = Vec::with_capacity(N);
        let mut addrs = Vec::with_capacity(N);
        for _ in 0..N {
            let (s, addr) = make_lazy_shadow(title_addr, LEN as u64);
            s.note_shader_write();
            // Repeat note_shader_write to exercise the read-only Acquire fast path.
            s.note_shader_write();
            assert!(!s.mirrorless());
            assert_eq!(page_state(addr), MEM_COMMIT);
            let _ = s.take_dirty();
            shadows.push(s);
            addrs.push(addr);
        }

        let wrote = shadows
            .iter()
            .map(|s| s.card.as_ref().unwrap().nomirror.wrote.load(Ordering::SeqCst))
            .max()
            .unwrap_or(1);
        let future_frame = wrote.saturating_add(500);

        // Non-blocking `try_write`: while a reader holds `mirror_read_guard()`,
        // `release_mirror_lazy` must return `None` immediately (never blocking
        // `victory-submit` / list workers via a writer-preferring SRWLock).
        {
            let _reader = shadows[0].mirror_read_guard().expect("lazy mirror guard");
            assert_eq!(shadows[0].release_mirror_lazy(future_frame, 100), None);
            assert!(!shadows[0].mirrorless());
            assert_eq!(page_state(addrs[0]), MEM_COMMIT);
        }

        // Paced tick 1: caps decommits at DECOMMIT_MAX_PER_TICK (16) and advances cursor.
        let mut cursor = 0usize;
        let (done1, bytes1) = super::release_idle_mirrors_paced(&shadows, future_frame, 100, &mut cursor);
        assert!(done1 >= 1 && done1 <= super::DECOMMIT_MAX_PER_TICK, "tick 1 decommitted {done1}");
        assert!(bytes1 <= super::DECOMMIT_MAX_BYTES + PIECE as u64);
        assert!(done1 < N, "tick 1 must leave remaining shadows for subsequent ticks");

        // Remaining ticks drain all N mirrors smoothly back to MEM_RESERVE.
        let mut total_done = done1;
        for _ in 0..N {
            if total_done == N {
                break;
            }
            let (d, _) = super::release_idle_mirrors_paced(&shadows, future_frame, 100, &mut cursor);
            total_done += d;
        }
        assert_eq!(total_done, N, "all N idle lazy mirrors must eventually decommit");
        for (s, addr) in shadows.iter().zip(&addrs) {
            assert!(s.mirrorless());
            assert_eq!(page_state(*addr), MEM_RESERVE);
        }

        for s in shadows {
            cleanup_lazy_shadow(s);
        }
    }

    #[test]
    fn ram_stack_no_mirror_concurrent_stress_suite() {
        let _serial = LAZY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        card_cpu_lazy_commits_4k_aligned_logical_len_and_decommits();
        release_decommits_after_landing_latch_and_respects_unmapped_land();
        mirrorless_readers_and_mergers_never_fault_on_mem_reserve();
        concurrent_stress_all_readers_mergers_revive_decommit_no_av_no_deadlock();
        trim_snapshot_pool_reclaims_excess_outside_lock();
    }
}

#[cfg(test)]
mod vehicle_stream_tests {
    use super::{
        InFlightPending, LooseSlot, StreamPlan, TAIL_STEP, WINDOW, choose_loose_key_with,
        claim_loose_slot_with, holder, longest_tail_covering, merged_tail_of, plan_stream,
        stream_len, tail_of, vehicle_reach, vehicle_stream_safe, window_of,
    };
    use std::collections::BTreeMap;
    use std::sync::Arc;

    /// When `VICTORY_VEHICLE_STREAM_SAFE` is unset, `vehicle_stream_safe()` is
    /// false and `plan_stream` reproduces `rel/v2.2-tester` (`stream_len`)
    /// identically across every offset, stage, and texture placement.
    #[test]
    fn vehicle_stream_unset_matches_rel_v22_tester_identically() {
        if !std::env::var_os("VICTORY_VEHICLE_STREAM_SAFE").is_some_and(|v| v == "1") {
            assert!(!vehicle_stream_safe());
        }
        let cell = 0x2000_0000u64;
        let base_reach = 2 << 20;
        let tex_same_cell = cell + (2 << 20);
        let tex_next_cell = cell + WINDOW + (512 << 10);

        for vehicle_stage in [false, true] {
            // STREAM_BOUND=0, safe=false -> unsized with base_reach.
            assert_eq!(
                plan_stream(cell + (3 << 20), vehicle_stage, false, false, base_reach, |_, _| Some(tex_next_cell)),
                StreamPlan::Unsized { eff_reach: base_reach, extended: false }
            );
            // STREAM_BOUND=1, safe=false, texture in same cell -> exact stream_len, any=false.
            let ask = cell + (1 << 20);
            let legacy = stream_len(ask, |_, _| Some(tex_same_cell)).unwrap();
            assert_eq!(
                plan_stream(ask, vehicle_stage, true, false, base_reach, |_, _| Some(tex_same_cell)),
                StreamPlan::Bounded { len: legacy, any: false, cross_cell: false }
            );
            // STREAM_BOUND=1, safe=false, texture only in next cell -> None -> unsized base_reach.
            let near = cell + WINDOW - (128 << 10);
            assert_eq!(
                plan_stream(near, vehicle_stage, true, false, base_reach, |_, limit| {
                    (tex_next_cell < limit).then_some(tex_next_cell)
                }),
                StreamPlan::Unsized { eff_reach: base_reach, extended: false }
            );
        }
    }

    /// Large 2.4–4.0 MiB vehicle vertex blocks crossing a 4 MiB cell boundary
    /// are NEVER clipped under `VICTORY_VEHICLE_STREAM_SAFE=1`, whether bounded
    /// by a genuine live texture in the next cell or running unsized.
    #[test]
    fn vehicle_stream_holds_2400kb_and_4mib_blocks_across_cell_boundary() {
        let cell = 0xc_9a80_0000u64;
        let base_reach = 2 << 20; // default rel/v2.2-tester reach (2048 KiB)
        let van_block = 2_400_000 + (64 << 10); // longest observed vehicle offset (2.4+ MiB)
        let max_block = WINDOW;                 // full 4.0 MiB block

        // 1. No live texture within 4 MiB: every offset in the 4 MiB cell gets >= 4.0 MiB readable span!
        for off in [
            0u64,
            512 << 10,
            1 << 20,
            2 << 20,
            (2 << 20) + (256 << 10),
            3 << 20,
            WINDOW - (128 << 10),
            WINDOW - 16,
        ] {
            let ask = cell + off;
            let plan = plan_stream(ask, true, true, true, base_reach, |_, _| None);
            let StreamPlan::Unsized { eff_reach, extended } = plan else {
                panic!("expected unsized plan with no live textures at off={off:#x}");
            };
            let (start, len) = tail_of(ask, ask + 1, eff_reach);
            let left = (start + len) - ask;
            assert!(start <= ask, "window must cover ask");
            assert!(left >= van_block, "2.4 MiB van clipped at off={off:#x}: left={left}");
            assert!(left >= max_block, "4.0 MiB vehicle clipped at off={off:#x}: left={left}");
            // Lower half (off <= 2 MiB) MUST NOT extend reach past 2 MiB (0 extra bytes!).
            if off <= base_reach {
                assert_eq!(eff_reach, base_reach, "lower half must not bloat reach at off={off:#x}");
                assert!(!extended);
            } else {
                assert!(extended, "upper half off={off:#x} must extend reach to cover 4 MiB");
                assert_eq!(eff_reach, vehicle_reach(ask, base_reach));
            }
        }

        // 2. Contrast with rel/v2.2-tester: at cell + 3.875 MiB, legacy reach=2 MiB CLIPS the 2.4 MiB van!
        let near_end = cell + WINDOW - (128 << 10);
        let (leg_start, leg_len) = tail_of(near_end, near_end + 1, base_reach);
        assert!((leg_start + leg_len) - near_end < van_block, "baseline 2 MiB reach clips 2.4 MiB van");

        // 3. Genuine live texture in the NEXT cell at +2.625 MiB past near_end (van fits before it!):
        //    cross-cell lookahead bounds tightly on 1 MiB grid while keeping the full 2.4 MiB van whole!
        let next_tex = near_end + (2688 << 10); // 2.625 MiB after near_end (in next cell)
        let plan = plan_stream(near_end, true, true, true, base_reach, |a, limit| {
            assert_eq!(limit, a + WINDOW);
            (next_tex > a && next_tex < limit).then_some(next_tex)
        });
        assert_eq!(
            plan,
            StreamPlan::Bounded { len: 2688 << 10, any: true, cross_cell: true }
        );
        let (w_start, w_len) = window_of(near_end, near_end + (2688 << 10), 1 << 20);
        assert!((w_start + w_len) - near_end >= van_block);
    }

    /// Zero-bloat proof: non-geometry (`pixel`/`compute`) root SRVs never widen
    /// reach past 2 MiB, cross-cell live textures convert unsized tails into
    /// smaller sized windows, and an 82-cell BOAT-like workload stays well
    /// inside the +150 MiB hard budget (unlike +2.08 GiB in rt-off-v3).
    #[test]
    fn vehicle_stream_zero_bloat_budget_and_non_geometry_isolation() {
        let cell = 0x4000_0000u64;
        let base_reach = 2 << 20;
        let grid = 1 << 20;

        // Non-geometry stage (PS/CS) at cell + 3.875 MiB with NO textures:
        // stays at 2 MiB reach (0 extra bytes!).
        let near_end = cell + WINDOW - (128 << 10);
        assert_eq!(
            plan_stream(near_end, false, true, true, base_reach, |_, _| None),
            StreamPlan::Unsized { eff_reach: base_reach, extended: false }
        );

        // Non-geometry stage (PS/CS) with next-cell texture at +512 KiB:
        // bounded to 512 KiB (2 MiB window vs 2.25 MiB unsized tail = SAVES RAM!).
        let close_next = near_end + (512 << 10);
        let plan = plan_stream(near_end, false, true, true, base_reach, |a, limit| {
            // Search limit for non-geometry never exceeds cell_end + base_reach.
            assert_eq!(limit, cell + WINDOW + base_reach);
            (close_next > a && close_next < limit).then_some(close_next)
        });
        assert_eq!(
            plan,
            StreamPlan::Bounded { len: 512 << 10, any: true, cross_cell: true }
        );

        // Simulate 82 BOAT unsized cells (mean tail offset ~2.48 MiB, matching measured
        // v22b-tester-boat 82 windows = 289 MiB): even if ONLY 40% have a live texture
        // within the next cell (and 60% are geometry-stage extended), verify RAM delta <= +150 MiB!
        let mut baseline_bytes = 0u64;
        let mut safe_bytes = 0u64;
        let mut safe_unsized_count = 0u64;
        let mut naive_4096_bytes = 0u64;
        for i in 0..82u64 {
            let c = cell + i * (4 * WINDOW); // distinct cells
            // Distribute offsets across [0.5 MiB .. 3.875 MiB] with mean ~2.48 MiB.
            let off = ((i * 5) % 14 + 2) * TAIL_STEP;
            let ask = c + off.min(WINDOW - TAIL_STEP);
            let (_, b_len) = tail_of(ask, ask + 1, base_reach);
            baseline_bytes += b_len;
            let (_, n_len) = tail_of(ask, ask + 1, WINDOW);
            naive_4096_bytes += n_len;

            // 40% have a genuine live texture in the next cell 0.5..1.5 MiB past cell_end.
            let next_tex = if i % 5 < 2 {
                Some(c + WINDOW + ((i % 3 + 1) * (512 << 10)))
            } else {
                None
            };
            let vehicle_stage = i % 4 != 0; // 75% VS/MS, 25% PS/CS
            match plan_stream(ask, vehicle_stage, true, true, base_reach, |a, limit| {
                next_tex.filter(|&t| t > a && t < limit)
            }) {
                StreamPlan::Bounded { len, .. } => {
                    let (_, w_len) = window_of(ask, ask + len, grid);
                    safe_bytes += w_len;
                }
                StreamPlan::Unsized { eff_reach, .. } => {
                    let (_, w_len) = tail_of(ask, ask + 1, eff_reach);
                    safe_bytes += w_len;
                    safe_unsized_count += 1;
                }
            }
        }
        let delta_mib = (safe_bytes as i64 - baseline_bytes as i64) / (1 << 20);
        let naive_delta_mib = (naive_4096_bytes as i64 - baseline_bytes as i64) / (1 << 20);
        assert!(
            naive_delta_mib >= 160,
            "naive reach=4096 exceeds +150 MiB budget ({naive_delta_mib} MiB)"
        );
        assert!(
            delta_mib <= 150,
            "VICTORY_VEHICLE_STREAM_SAFE=1 must stay <= +150 MiB vs baseline, got {delta_mib} MiB"
        );
        assert!(
            safe_unsized_count <= 82,
            "unsized window count must not explode: got {safe_unsized_count} vs 82 baseline"
        );
    }

    /// Multiple root-SRV asks inside the same 4 MiB cell converge to ONE merged
    /// tail window regardless of arrival order (low-then-high or high-then-low),
    /// ignore small sized 1 MiB windows, and hit the shared read-lock path.
    #[test]
    fn vehicle_stream_tail_merging_converges_to_one_window_per_cell_any_order() {
        let cell = 0x6000_0000u64;
        let base_reach = 2 << 20;
        let low = cell + (1 << 20) + 0x1000;
        let high = cell + WINDOW - (128 << 10);
        let low_reach = vehicle_reach(low, base_reach);   // 2 MiB
        let high_reach = vehicle_reach(high, base_reach); // 4 MiB
        assert_eq!((low_reach, high_reach), (2 << 20, 4 << 20));

        // Existing small 1 MiB sized window at cell + 0 MUST NOT pull the tail down to cell + 0!
        let small_sized = (cell, 1 << 20);
        let high_only = merged_tail_of([small_sized].into_iter(), high, high + 1, base_reach, high_reach);
        assert_eq!(high_only, (cell + WINDOW - TAIL_STEP, TAIL_STEP + high_reach));

        // Order A: low arrives first -> (cell + 1 MiB, 5 MiB), then high arrives -> merges to (cell + 1 MiB, 7 MiB).
        let low_first = merged_tail_of([small_sized].into_iter(), low, low + 1, base_reach, low_reach);
        assert_eq!(low_first, (cell + (1 << 20), 5 << 20));
        let merged_a = merged_tail_of([small_sized, low_first].into_iter(), high, high + 1, base_reach, high_reach);
        assert_eq!(merged_a, (cell + (1 << 20), 7 << 20));

        // Order B: high arrives first -> (cell + 3.75 MiB, 4.25 MiB), then low arrives -> merges to SAME (cell + 1 MiB, 7 MiB)!
        let merged_b = merged_tail_of([small_sized, high_only].into_iter(), low, low + 1, base_reach, low_reach);
        assert_eq!(merged_b, merged_a);

        // Once merged_a is installed alongside the older shorter tail, BOTH low and high
        // select merged_a on the shared read-lock path (`longest_tail_covering` / `choose_loose_key_with`)!
        let both = [small_sized, low_first, merged_a, high_only];
        assert_eq!(longest_tail_covering(both.iter().copied(), low, low + 1, low_reach), Some(merged_a));
        assert_eq!(longest_tail_covering(both.iter().copied(), high, high + 1, high_reach), Some(merged_a));
        assert_eq!(
            choose_loose_key_with(both.iter().copied(), low, low + 1, true, true, low_reach, true, (cell, WINDOW)),
            merged_a
        );
        assert_eq!(
            choose_loose_key_with(both.iter().copied(), high, high + 1, true, true, high_reach, true, (cell, WINDOW)),
            merged_a
        );

        // Cross-cell sized `find_any` deduplication: two nearby asks share one holder window.
        let cross_w = window_of(cell + (2 << 20), cell + WINDOW + (1 << 20), 1 << 20);
        assert_eq!(
            holder([small_sized, cross_w].into_iter(), cell + (3 << 20), cell + WINDOW + (512 << 10)),
            Some(cross_w)
        );

        // Verify `claim_loose_slot_with` (residency_unlock path) also merges cleanly with in-flight tail.
        let ready: BTreeMap<(u64, u64), u64> = [(small_sized, 1)].into();
        let mut in_flight: BTreeMap<(u64, u64), Arc<InFlightPending<u64>>> = BTreeMap::new();
        let (s1, _) = claim_loose_slot_with(
            &ready,
            &mut in_flight,
            cell,
            low,
            low + 1,
            true,
            false,
            true,
            true,
            false,
            base_reach,
            low_reach,
            true,
            (cell, WINDOW + low_reach),
            true,
        );
        assert!(matches!(s1, LooseSlot::Make(k, _) if k == low_first));
        let (s2, _) = claim_loose_slot_with(
            &ready,
            &mut in_flight,
            cell,
            high,
            high + 1,
            true,
            false,
            true,
            true,
            false,
            base_reach,
            high_reach,
            true,
            (cell, WINDOW + high_reach),
            true,
        );
        assert!(matches!(s2, LooseSlot::Make(k, _) if k == merged_a));
    }
}

#[cfg(test)]
mod cpu_list_refresh_shadow {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, RwLock};
    use std::time::Instant;

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s
    }

    #[test]
    fn unset_list_fast_v2_defaults_off() {
        if std::env::var_os("VICTORY_LIST_FAST_V2").is_none_or(|v| v != "1") {
            assert!(!list_fast_v2(), "VICTORY_LIST_FAST_V2 must default to OFF when unset");
        }
    }

    #[test]
    fn buf_range_cache_differential_fuzz() {
        // Build a challenging BTreeMap with arenas, nested buffers, same-start
        // buffers, overlapping spans, and a >70-deep stack to stress `.take(64)`.
        let mut map: BTreeMap<(u64, usize), (u64, usize)> = BTreeMap::new();
        let mut id = 1usize;
        // 32 large 64 MiB arenas
        for a in 0..32u64 {
            let start = 0x1_0000_0000 + a * (128 << 20);
            map.insert((start, id), (start + (64 << 20), id));
            id += 1;
            // Nested sub-buffers inside arena
            for n in 0..4u64 {
                let s = start + n * (8 << 20);
                let l = (1 << 20) + (n * (512 << 10));
                map.insert((s, id), (s + l, id));
                id += 1;
            }
            // Same-start smaller & larger sibling
            map.insert((start, id), (start + (2 << 20), id));
            id += 1;
        }
        // >70-deep overlapping stack at 0x20_0000_0000
        let deep_base = 0x20_0000_0000u64;
        map.insert((deep_base, id), (deep_base + (256 << 20), id));
        id += 1;
        for d in 0..75u64 {
            let s = deep_base + d * 0x1000;
            map.insert((s, id), (s + 0x2000, id));
            id += 1;
        }

        // Pure model of BufRangeCache using the exact production `build_buf_range_tag`
        // and interval predicate from `BufRangeCache::get`.
        let mut tags: Vec<(BufRangeTag, usize)> = Vec::new();
        let mut next_evict = 0usize;
        let mut hits = 0usize;
        let mut misses = 0usize;
        let mut seed = 0xdead_beef_cafe_babeu64;

        for q in 0..100_000usize {
            let (addr, len) = match q % 5 {
                0 => {
                    let a = (lcg(&mut seed) % 32) as u64;
                    let base = 0x1_0000_0000 + a * (128 << 20);
                    let off = lcg(&mut seed) % (70 << 20);
                    let len = 1 + (lcg(&mut seed) % (4 << 20));
                    (base + off, len)
                }
                1 => {
                    let off = lcg(&mut seed) % (128 << 10);
                    let len = 1 + (lcg(&mut seed) % 0x10_0000);
                    (deep_base + off, len)
                }
                2 => {
                    // Exact same-start boundary stress
                    let a = (lcg(&mut seed) % 32) as u64;
                    let base = 0x1_0000_0000 + a * (128 << 20);
                    let len = 1 + (lcg(&mut seed) % (4 << 20));
                    (base, len)
                }
                3 => {
                    // Sub-buffer boundary stress
                    let a = (lcg(&mut seed) % 32) as u64;
                    let n = (lcg(&mut seed) % 4) as u64;
                    let s = 0x1_0000_0000 + a * (128 << 20) + n * (8 << 20);
                    let off = lcg(&mut seed) % (2 << 20);
                    let len = 1 + (lcg(&mut seed) % (4 << 20));
                    (s + off, len)
                }
                _ => {
                    // Gap miss stress
                    let a = (lcg(&mut seed) % 32) as u64;
                    let base = 0x1_0000_0000 + a * (128 << 20) + (64 << 20);
                    let off = lcg(&mut seed) % (64 << 20);
                    (base + off, 256)
                }
            };
            let end = addr.checked_add(len.max(1)).unwrap();

            // Reference lookup (exact `BUFFERS` semantics)
            let expected = map
                .range(..=(addr, usize::MAX))
                .rev()
                .take(64)
                .find(|entry| entry.1.0 >= end)
                .map(|entry| entry.1.1);

            // Cache probe using exact `BufRangeCache::get` condition
            let mut cached = None;
            for i in 0..tags.len() {
                let (t, bid) = tags[i];
                if addr >= t.safe_lo && addr < t.next_start && end > t.min_end && end <= t.buf_end {
                    cached = Some(bid);
                    if i >= 4 {
                        tags.swap(i >> 1, i);
                    }
                    break;
                }
            }
            if let Some(got) = cached {
                hits += 1;
                assert_eq!(Some(got), expected, "query {q} ({addr:#x}+{len:#x}) cache hit diverged");
            } else {
                misses += 1;
                let mut max_skipped_end = 0u64;
                let mut matched = None;
                for (&k, &(e_end, bid)) in map.range(..=(addr, usize::MAX)).rev().take(64) {
                    if e_end >= end {
                        matched = Some((k.0, e_end, bid));
                        break;
                    }
                    if e_end > max_skipped_end {
                        max_skipped_end = e_end;
                    }
                }
                assert_eq!(matched.map(|m| m.2), expected);
                if let Some((e_start, e_end, bid)) = matched {
                    let next_start = map.range((addr + 1, 0)..).next().map_or(u64::MAX, |(k, _)| k.0);
                    let tag = build_buf_range_tag(addr, e_start, e_end, max_skipped_end, next_start);
                    if tags.len() < RANGE_CACHE_CAP {
                        tags.push((tag, bid));
                    } else {
                        let s = 8 + (next_evict % (RANGE_CACHE_CAP - 8));
                        next_evict += 1;
                        tags[s] = (tag, bid);
                    }
                }
            }
        }
        assert!(hits > 20_000, "expected substantial range-cache hit count on 192 uniform sub-intervals + 20% gap misses, got hits={hits}, misses={misses}");
    }

    #[test]
    fn loose_range_cache_differential_fuzz() {
        // Differential test for all 3 LooseRangeTag modes (0: sized named_window,
        // 1: unsized tails longest_tail, 2: fine-grid holder).
        let grid = 256 << 10;
        let reach_bytes = 2 << 20;
        let mut loose_map: BTreeMap<(u64, u64), usize> = BTreeMap::new();
        let mut next_id = 1usize;
        // Populate 8 cells of 4 MiB each with realistic overlapping windows & tails.
        for c in 0..8u64 {
            let cell = 0x40_0000_0000 + c * WINDOW;
            // Full cell tail + shorter tail
            let t1_start = cell + 2 * TAIL_STEP;
            loose_map.insert((t1_start, cell + WINDOW + reach_bytes - t1_start), next_id);
            next_id += 1;
            let t2_start = cell + 6 * TAIL_STEP;
            loose_map.insert((t2_start, cell + WINDOW + reach_bytes - t2_start), next_id);
            next_id += 1;
            // Sized fine-grid windows (some overlapping, different lengths)
            for s in [0u64, 256 << 10, 512 << 10, 1 << 20, 2 << 20] {
                let len = if s == 0 { 1 << 20 } else if s == 512 << 10 { 2 << 20 } else { 256 << 10 };
                loose_map.entry((cell + s, len)).or_insert_with(|| {
                    let id = next_id;
                    next_id += 1;
                    id
                });
            }
        }

        let mut tags: Vec<(LooseRangeTag, usize)> = Vec::new();
        let mut seed = 0x9876_5432_10fe_dcba_u64;
        let mut hits = [0usize; 3];

        for q in 0..45_000usize {
            let mode = (q % 3) as u8;
            let c = (lcg(&mut seed) % 8) as u64;
            let cell = 0x40_0000_0000 + c * WINDOW;
            let off = lcg(&mut seed) % (WINDOW - 4096);
            let address = cell + off;
            let len = if mode == 1 {
                0
            } else {
                1 + (lcg(&mut seed) % (512 << 10))
            };
            let end = address + len.max(1);
            let unsized_ask = mode == 1;
            let any = mode == 2;
            let named = named_window(address, end, unsized_ask, grid, reach_bytes);

            // Reference answer
            let ref_key = match mode {
                0 => named,
                1 => {
                    let there = loose_map.range((cell, 0)..=(address, u64::MAX)).map(|(k, _)| *k);
                    choose_loose_key(there, address, end, true, true, reach_bytes, named)
                }
                _ => {
                    let there = loose_map.range((cell, 0)..=(address, u64::MAX)).map(|(k, _)| *k);
                    choose_loose_key(there, address, end, false, true, reach_bytes, named)
                }
            };
            let expected = loose_map.get(&ref_key).copied();

            // Cache probe
            let mut cached = None;
            for i in 0..tags.len() {
                let (t, id) = tags[i];
                if t.mode != mode || address < t.safe_lo || address >= t.safe_hi {
                    continue;
                }
                if end > t.win_start.saturating_add(t.win_len) {
                    continue;
                }
                if mode == 0 && named_window(address, end, false, grid, reach_bytes) != (t.win_start, t.win_len) {
                    continue;
                }
                cached = Some(id);
                break;
            }
            if let Some(got) = cached {
                hits[mode as usize] += 1;
                assert_eq!(Some(got), expected, "mode {mode} query {q} ({address:#x}+{len:#x}) diverged");
            } else if let Some(id) = expected {
                let (win_start, win_len) = ref_key;
                let win_end = win_start + win_len;
                let cell_end = cell + WINDOW;
                let no_buf_lo = 0u64;
                let no_buf_hi = u64::MAX;
                let tag_opt = match mode {
                    0 => {
                        let safe_lo = no_buf_lo.max(win_start);
                        let safe_hi = no_buf_hi.min(win_end);
                        (safe_lo <= address && address < safe_hi)
                            .then_some(LooseRangeTag { safe_lo, safe_hi, win_start, win_len, mode: 0 })
                    }
                    1 => {
                        let expected_end = cell + WINDOW + reach_bytes;
                        if win_start >= cell && win_start % TAIL_STEP == 0 && win_end == expected_end {
                            let safe_lo = no_buf_lo.max(win_start);
                            let safe_hi = no_buf_hi.min(cell_end).min(win_end);
                            (safe_lo <= address && address < safe_hi)
                                .then_some(LooseRangeTag { safe_lo, safe_hi, win_start, win_len, mode: 1 })
                        } else {
                            None
                        }
                    }
                    _ => {
                        let next_loose = loose_map.range((address + 1, 0)..).next().map_or(u64::MAX, |(k, _)| k.0);
                        let mut safe_lo = no_buf_lo.max(win_start).max(cell);
                        for (&(ks, kl), _) in loose_map.range((cell, 0)..=(address, u64::MAX)) {
                            if (ks, kl) != (win_start, win_len)
                                && (kl > win_len || (kl == win_len && ks < win_start))
                            {
                                safe_lo = safe_lo.max(ks.saturating_add(kl));
                            }
                        }
                        let safe_hi = no_buf_hi.min(next_loose).min(cell_end).min(win_end);
                        (safe_lo <= address && address < safe_hi)
                            .then_some(LooseRangeTag { safe_lo, safe_hi, win_start, win_len, mode: 2 })
                    }
                };
                if let Some(tag) = tag_opt {
                    if tags.len() < LOOSE_CACHE_CAP {
                        tags.push((tag, id));
                    } else {
                        tags[q % LOOSE_CACHE_CAP] = (tag, id);
                    }
                }
            }
            let _ = any;
        }
        assert!(hits[0] > 500 && hits[1] > 5_000 && hits[2] > 5_000, "expected hits in all 3 modes: {hits:?}");
    }

    #[test]
    fn buf_range_cache_vs_found_12w_bench() {
        // Realistic HEAVY lookup profile: 59,000 lookups/f across 12 workers
        // hitting 48 arena buffers at 8,000 distinct sub-offsets (reproducing
        // the 53.7% collision rate of legacy exact-key `FOUND`).
        const LOOKUPS_PER_FRAME: usize = 59_000;
        const WORKERS: usize = 12;
        const FRAMES: usize = 15;

        let mut map: BTreeMap<(u64, usize), (u64, usize)> = BTreeMap::new();
        for a in 0..48usize {
            let start = 0x10_0000_0000 + (a as u64) * (128 << 20);
            map.insert((start, a + 1), (start + (64 << 20), a + 1));
        }
        let map = Arc::new(RwLock::new(map));
        let mut queries = Vec::with_capacity(LOOKUPS_PER_FRAME);
        let mut seed = 0x5555_aaaa_1111_2222u64;
        for i in 0..LOOKUPS_PER_FRAME {
            // Zipf-like hot-set: 80% in 16 hot arenas, 20% across remaining 32 arenas,
            // with 8,000 distinct sub-slice offsets per frame.
            let a = if i % 5 < 4 {
                (lcg(&mut seed) as usize) % 16
            } else {
                16 + ((lcg(&mut seed) as usize) % 32)
            };
            let off = ((lcg(&mut seed) as u64) % 8_000) * 4096;
            let len = 256 + ((lcg(&mut seed) as u64) % 16) * 256;
            let addr = 0x10_0000_0000 + (a as u64) * (128 << 20) + off;
            queries.push((addr, len));
        }
        let queries = Arc::new(queries);

        let old_misses = Arc::new(AtomicU64::new(0));
        let t_old = Instant::now();
        std::thread::scope(|s| {
            for w in 0..WORKERS {
                let map = Arc::clone(&map);
                let queries = Arc::clone(&queries);
                let misses = Arc::clone(&old_misses);
                s.spawn(move || {
                    let lo = w * LOOKUPS_PER_FRAME / WORKERS;
                    let hi = (w + 1) * LOOKUPS_PER_FRAME / WORKERS;
                    let mut cache = vec![(0u64, 0u64, 0usize); FOUND_MOST];
                    let mut local_miss = 0u64;
                    let mut sum = 0usize;
                    for _ in 0..FRAMES {
                        for &(addr, len) in &queries[lo..hi] {
                            let idx = found_at(addr, len);
                            let (a, n, id) = cache[idx];
                            if id != 0 && a == addr && n == len {
                                sum = sum.wrapping_add(id);
                            } else {
                                local_miss += 1;
                                let end = addr + len;
                                let guard = map.read().unwrap();
                                let id = guard
                                    .range(..=(addr, usize::MAX))
                                    .rev()
                                    .take(64)
                                    .find(|entry| entry.1.0 >= end)
                                    .map(|entry| entry.1.1)
                                    .unwrap();
                                cache[idx] = (addr, len, id);
                                sum = sum.wrapping_add(id);
                            }
                        }
                    }
                    std::hint::black_box(sum);
                    misses.fetch_add(local_miss, Ordering::Relaxed);
                });
            }
        });
        let old_ms = t_old.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;

        let new_misses = Arc::new(AtomicU64::new(0));
        let t_new = Instant::now();
        std::thread::scope(|s| {
            for w in 0..WORKERS {
                let map = Arc::clone(&map);
                let queries = Arc::clone(&queries);
                let misses = Arc::clone(&new_misses);
                s.spawn(move || {
                    let lo = w * LOOKUPS_PER_FRAME / WORKERS;
                    let hi = (w + 1) * LOOKUPS_PER_FRAME / WORKERS;
                    let mut tags = [BufRangeTag::default(); RANGE_CACHE_CAP];
                    let mut ids = [0usize; RANGE_CACHE_CAP];
                    let mut len_c = 0usize;
                    let mut evict = 0usize;
                    let mut local_miss = 0u64;
                    let mut sum = 0usize;
                    for _ in 0..FRAMES {
                        for &(addr, len) in &queries[lo..hi] {
                            let end = addr + len;
                            let mut found_id = 0usize;
                            for i in 0..len_c {
                                let t = tags[i];
                                if addr >= t.safe_lo && addr < t.next_start && end > t.min_end && end <= t.buf_end {
                                    found_id = ids[i];
                                    if i >= 4 {
                                        let dst = i >> 1;
                                        tags.swap(dst, i);
                                        ids.swap(dst, i);
                                    }
                                    break;
                                }
                            }
                            if found_id != 0 {
                                sum = sum.wrapping_add(found_id);
                            } else {
                                local_miss += 1;
                                let guard = map.read().unwrap();
                                let mut max_skipped_end = 0u64;
                                let mut matched = None;
                                for (&k, &(e_end, id)) in guard.range(..=(addr, usize::MAX)).rev().take(64) {
                                    if e_end >= end {
                                        matched = Some((k.0, e_end, id));
                                        break;
                                    }
                                    if e_end > max_skipped_end {
                                        max_skipped_end = e_end;
                                    }
                                }
                                let (e_start, e_end, id) = matched.unwrap();
                                let next_start = guard.range((addr + 1, 0)..).next().map_or(u64::MAX, |(k, _)| k.0);
                                let tag = build_buf_range_tag(addr, e_start, e_end, max_skipped_end, next_start);
                                let slot = if len_c < RANGE_CACHE_CAP {
                                    let s = len_c;
                                    len_c += 1;
                                    s
                                } else {
                                    let s = 8 + (evict % (RANGE_CACHE_CAP - 8));
                                    evict += 1;
                                    s
                                };
                                tags[slot] = tag;
                                ids[slot] = id;
                                sum = sum.wrapping_add(id);
                            }
                        }
                    }
                    std::hint::black_box(sum);
                    misses.fetch_add(local_miss, Ordering::Relaxed);
                });
            }
        });
        let new_ms = t_new.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;

        let om = old_misses.load(Ordering::Relaxed) / FRAMES as u64;
        let nm = new_misses.load(Ordering::Relaxed) / FRAMES as u64;
        let speedup = old_ms / new_ms.max(1e-9);
        eprintln!(
            "BENCH cpu_list_refresh shadow_lookup_12w ({LOOKUPS_PER_FRAME}/f): legacy={old_ms:.3} ms/f ({om} misses/f), range_v2={new_ms:.3} ms/f ({nm} misses/f, {speedup:.2}x speedup)"
        );
        assert!(nm * 20 < om, "expected >20x miss reduction, got old={om}/f vs new={nm}/f");
        assert!(new_ms < old_ms, "expected BufRangeCache ({new_ms:.3} ms/f) < legacy ({old_ms:.3} ms/f)");
    }

    #[test]
    fn wide_each_fast_equivalence_reentrancy_and_bench() {
        // 1. Exact once-per-index coverage across diverse sizes and `single` counts.
        for &(n, single) in &[
            (0usize, 0usize),
            (1, 0),
            (1, 1),
            (2, 1),
            (7, 3),
            (16, 0),
            (63, 5),
            (64, 64),
            (257, 17),
            (1_024, 32),
            (7_166, 40),
        ] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            wide_each_fast(n, single, |lo, hi| {
                assert!(lo < hi && hi <= n);
                if lo < single {
                    assert_eq!(hi - lo, 1, "single-phase items must execute 1 at a time");
                }
                for i in lo..hi {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                }
            });
            for (i, h) in hits.iter().enumerate() {
                assert_eq!(h.load(Ordering::Relaxed), 1, "n={n} single={single} index {i} visited != 1");
            }
        }

        // 2. Nested re-entrancy must run inline and never deadlock.
        let nested_sum = AtomicUsize::new(0);
        wide_each_fast(32, 0, |lo, hi| {
            for i in lo..hi {
                wide_each_fast(8, 0, |ilo, ihi| {
                    for j in ilo..ihi {
                        nested_sum.fetch_add(i + j, Ordering::Relaxed);
                    }
                });
            }
        });
        let expected_nested: usize = (0..32).flat_map(|i| (0..8).map(move |j| i + j)).sum();
        assert_eq!(nested_sum.load(Ordering::Relaxed), expected_nested);

        // 3. Multi-flush benchmark: 20 flushes x 360 spans = 7,200 spans/frame
        // comparing legacy `wide_each_from(..., chunk=1)` + per-span atomic
        // vs `wide_each_fast` + chunk-batched atomic.
        const FLUSHES_PER_FRAME: usize = 20;
        const SPANS_PER_FLUSH: usize = 360;
        const FRAMES: usize = 30;
        let data: Arc<Vec<u64>> = Arc::new((0..SPANS_PER_FLUSH).map(|i| (i as u64).wrapping_mul(31) ^ 0x5a5a).collect());
        let counter = Arc::new(AtomicU64::new(0));

        // Warm workers
        wide_each_fast(256, 0, |lo, hi| {
            let mut acc = 0u64;
            for i in lo..hi {
                acc = acc.wrapping_add(i as u64);
            }
            std::hint::black_box(acc);
        });

        let t_old = Instant::now();
        for _ in 0..FRAMES {
            for _ in 0..FLUSHES_PER_FRAME {
                let d = Arc::clone(&data);
                let c = Arc::clone(&counter);
                wide_each_from(SPANS_PER_FLUSH, 0, 1, move |i| {
                    let v = std::hint::black_box(d[i]);
                    if v & 7 != 0 {
                        c.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        }
        let old_ms = t_old.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        let old_count = counter.swap(0, Ordering::Relaxed);

        let t_new = Instant::now();
        for _ in 0..FRAMES {
            for _ in 0..FLUSHES_PER_FRAME {
                let d = &data;
                let c = &counter;
                wide_each_fast(SPANS_PER_FLUSH, 0, |lo, hi| {
                    let mut local = 0u64;
                    for i in lo..hi {
                        let v = std::hint::black_box(d[i]);
                        if v & 7 != 0 {
                            local += 1;
                        }
                    }
                    if local > 0 {
                        c.fetch_add(local, Ordering::Relaxed);
                    }
                });
            }
        }
        let new_ms = t_new.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        let new_count = counter.load(Ordering::Relaxed);

        assert_eq!(old_count, new_count);
        let speedup = old_ms / new_ms.max(1e-9);
        eprintln!(
            "BENCH cpu_list_refresh wide_dispatch (20x360=7200 spans/f): legacy={old_ms:.3} ms/f, fast={new_ms:.3} ms/f ({speedup:.2}x speedup)"
        );
        assert!(new_ms < old_ms, "expected wide_each_fast ({new_ms:.3} ms/f) < legacy ({old_ms:.3} ms/f)");
    }

    #[test]
    fn ranged_seqlock_concurrent_stress() {
        // Stress-test the exact Boehm seqlock protocol used by `Shadow::ranged_fast`.
        struct MiniRanged {
            seq: AtomicU64,
            snap: [AtomicU64; 6],
        }
        let r = Arc::new(MiniRanged {
            seq: AtomicU64::new(0),
            snap: [const { AtomicU64::new(0) }; 6],
        });
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let rw = Arc::clone(&r);
        let dw = Arc::clone(&done);
        let writer = std::thread::spawn(move || {
            for k in 1u64..=200_000 {
                let s = rw.seq.load(Ordering::Relaxed);
                rw.seq.store(s + 1, Ordering::Relaxed);
                std::sync::atomic::fence(Ordering::Release);
                rw.snap[0].store(k * 16, Ordering::Relaxed);
                rw.snap[1].store(k * 16 + 4096, Ordering::Relaxed);
                rw.snap[2].store(k, Ordering::Relaxed);
                rw.snap[3].store(k * 32, Ordering::Relaxed);
                rw.snap[4].store(k * 32 + 8192, Ordering::Relaxed);
                rw.snap[5].store(k, Ordering::Relaxed);
                rw.seq.store(s + 2, Ordering::Release);
            }
            dw.store(true, Ordering::Release);
        });
        let mut readers = Vec::new();
        for _ in 0..6 {
            let rr = Arc::clone(&r);
            let dr = Arc::clone(&done);
            readers.push(std::thread::spawn(move || {
                let mut ok = 0u64;
                while !dr.load(Ordering::Acquire) || ok < 500 {
                    let s1 = rr.seq.load(Ordering::Acquire);
                    if s1 & 1 != 0 {
                        continue;
                    }
                    let f0 = rr.snap[0].load(Ordering::Relaxed);
                    let t0 = rr.snap[1].load(Ordering::Relaxed);
                    let e0 = rr.snap[2].load(Ordering::Relaxed);
                    let f1 = rr.snap[3].load(Ordering::Relaxed);
                    let t1 = rr.snap[4].load(Ordering::Relaxed);
                    let e1 = rr.snap[5].load(Ordering::Relaxed);
                    std::sync::atomic::fence(Ordering::Acquire);
                    if rr.seq.load(Ordering::Relaxed) != s1 {
                        continue;
                    }
                    if e0 != 0 {
                        assert_eq!(f0, e0 * 16, "torn read on slot 0");
                        assert_eq!(t0, e0 * 16 + 4096, "torn read on slot 0");
                        assert_eq!(f1, e1 * 32, "torn read on slot 1");
                        assert_eq!(t1, e1 * 32 + 8192, "torn read on slot 1");
                        assert_eq!(e0, e1, "torn epoch across slots");
                    }
                    ok += 1;
                }
            }));
        }
        writer.join().unwrap();
        for h in readers {
            h.join().unwrap();
        }
    }

    #[test]
    fn unified_wide_each_fast_on_fast_wide_pool_visits_every_index_once() {
        with_wide_fast(true, || {
            let _hot = hot();
            for &(n, single) in &[(0usize, 0usize), (1, 0), (17, 3), (360, 12), (2048, 32)] {
                let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                wide_each_fast(n, single, |from, to| {
                    assert!(from < to && to <= n);
                    for i in from..to {
                        hits[i].fetch_add(1, Ordering::Relaxed);
                    }
                });
                for (i, h) in hits.iter().enumerate() {
                    assert_eq!(h.load(Ordering::Relaxed), 1, "n={n} single={single} index={i}");
                }
            }
            // Re-entrant nested `wide_each_fast` runs inline without deadlock.
            let total = AtomicUsize::new(0);
            wide_each_fast(32, 4, |from, to| {
                for _ in from..to {
                    wide_each_fast(8, 2, |a, b| {
                        total.fetch_add(b - a, Ordering::Relaxed);
                    });
                }
            });
            assert_eq!(total.load(Ordering::Relaxed), 32 * 8);
        });
    }

    #[test]
    fn exact_pool_drain_ready_to_capped_respects_per_sweep_limit() {
        let mut pool: ExactPool<u32> = ExactPool::new();
        let b = EXACT_MIN_ALLOC;
        for i in 0..20u32 {
            assert!(pool.push_ready(b, i, 64 * b).is_ok());
        }
        let d1 = pool.drain_ready_to_capped(0, 8);
        assert_eq!(d1.len(), 8);
        assert_eq!(pool.bytes, 12 * b);
        let d2 = pool.drain_ready_to_capped(0, 8);
        assert_eq!(d2.len(), 8);
        assert_eq!(pool.bytes, 4 * b);
        let d3 = pool.drain_ready_to_capped(0, 8);
        assert_eq!(d3.len(), 4);
        assert_eq!(pool.bytes, 0);
    }

    #[test]
    fn card_owner_gpu_only_skips_uploads_after_first_upload() {
        let _owner = crate::card_owner::test::Guard::enable_with_min(Some(64 << 10));
        const LEN: usize = 128 << 10;
        let mut title_buf = vec![0x11u8; LEN];
        let mut side_buf = vec![0x00u8; LEN];
        let start = title_buf.as_ptr() as u64;
        title_memory_write_combined(start as usize, LEN);

        let shadow = Shadow::unbacked(start, side_buf.as_mut_ptr(), LEN as u64, true);
        assert_eq!(shadow.owner.class(), crate::card_owner::CardOwner::CpuToGpu);

        // First GPU write enters GpuOnlyProbe (skips write-back immediately).
        assert_eq!(
            shadow.owner.on_gpu_write(true, LEN as u64, LEN as u64, true, false, 1),
            crate::card_owner::GpuWriteAction::SkipWriteBackCardOnly
        );
        assert_eq!(shadow.owner.class(), crate::card_owner::CardOwner::GpuOnlyProbe);

        // First upload succeeds during GpuOnlyProbe.
        let uploaded = shadow.update(start as usize, LEN);
        assert_eq!(uploaded, LEN);
        assert!(shadow.owner.first_upload_done());
        let _ = shadow.take_dirty();

        // After GPU_ONLY_PROBE_FRAMES distinct GPU-write frames, promotes to strict GpuOnly.
        for f in 2..=(1 + u64::from(crate::card_owner::GPU_ONLY_PROBE_FRAMES)) {
            assert_eq!(
                shadow.owner.on_gpu_write(true, LEN as u64, LEN as u64, true, false, f),
                crate::card_owner::GpuWriteAction::SkipWriteBackCardOnly
            );
        }
        assert_eq!(shadow.owner.class(), crate::card_owner::CardOwner::GpuOnly);

        // Once strict GpuOnly, mutating title memory never triggers CPU uploads over VRAM.
        title_buf.fill(0x22);
        assert!(shadow.nothing_new(start as usize, LEN));
        assert_eq!(shadow.update(start as usize, LEN), 0);
        assert!(shadow.take_dirty().is_empty());

        // A read Map immediately demotes to Shared.
        shadow.owner.note_cpu_read_map();
        assert_eq!(shadow.owner.class(), crate::card_owner::CardOwner::Shared);
        write_combined_freed(start as usize, LEN);
    }

    #[test]
    fn card_owner_shared_card_wins_for_gpu_written_buffer_and_title_wins_when_cpu_writes() {
        let _owner = crate::card_owner::test::Guard::enable_with_min(Some(64 << 10));
        let _wins = crate::land_clash::TestWins::new();
        const LEN: usize = 64 << 10;
        let mut title_buf = vec![0x10u8; LEN];
        let mut side_buf = vec![0x00u8; LEN];
        let gpu_buf = vec![0x20u8; LEN];
        let start = title_buf.as_ptr() as u64;

        // Non-WC 64 KiB buffer (e.g. cacheable skinning output) stays Shared.
        let shadow = Shadow::unbacked(start, side_buf.as_mut_ptr(), LEN as u64, true);
        assert_eq!(
            shadow.owner.on_gpu_write(true, LEN as u64, LEN as u64, false, false, 1),
            crate::card_owner::GpuWriteAction::DeclareShared
        );
        assert_eq!(shadow.owner.class(), crate::card_owner::CardOwner::Shared);

        // With 0 post-GPU CPU writes, card MUST win on clash (`title=0x10 != held=0x00`, `gpu=0x20 != held=0x00`),
        // and ZERO bytes may be pushed into `card.dirty` over GPU output!
        let mut scratch = Vec::new();
        let put = shadow.card_merge_relay(0, &gpu_buf[..4096], 0, &mut scratch);
        assert!(put > 0);
        assert_eq!(&title_buf[..4096], &gpu_buf[..4096], "card must win on pure GPU-written buffer");
        assert_eq!(&side_buf[..4096], &gpu_buf[..4096], "held must match GPU output");
        assert!(shadow.take_dirty().is_empty(), "must never re-upload stale title bytes over GPU output");

        // Now simulate a genuine post-GPU CPU write on the next page: title wins there and queues exact bytes.
        shadow
            .owner
            .note_cpu_write_after_gpu(crate::card_owner::DemoteReason::InteriorCpuWrite);
        title_buf[4096..8192].fill(0x00);
        title_buf[4096..4112].fill(0x33);
        let _ = shadow.card_merge_relay(4096, &gpu_buf[4096..8192], 0, &mut scratch);
        assert_eq!(&title_buf[4096..4112], &[0x33u8; 16], "title wins on genuinely CPU-written range");
        assert_eq!(&title_buf[4112..8192], &gpu_buf[4112..8192], "unmodified bytes take GPU output");
        assert_eq!(shadow.take_dirty(), vec![(4096, 4112)], "only exact clashed bytes queued");
    }
}
