//! The last-submissions file (`VICTORY_LAST_FILE=1`; off by default): a
//! small file, written straight to the disk, that says what was last given
//! to the card, so that a card stop which hangs the whole PC (no log line of
//! its last second reaches the disk) still leaves the moment readable after
//! the restart.
//!
//! What it holds, as text: the frame; the last submissions (queue, fence
//! value, lists and of them the title's, fills of copies in the card's
//! memory); per fence of ours the last value signalled and the value the
//! card has completed; the pipelines bound for the first time lately
//! (graphics or compute, shader hashes, frame); the present calls in the
//! system; the streaming (DirectStorage) requests in flight.
//!
//! Where: beside the run's log (`VICTORY_LOG_FILE`, `<log>.last.txt`; the
//! launcher puts logs in `%LOCALAPPDATA%\victory\logs`, one per start), or
//! in that folder when the run has no log file.
//!
//! How: a thread of its own (off the frames' cores) wakes every [`period`]
//! (250 ms; `VICTORY_LAST_FILE_MS`, 250 to 1000), makes one record of
//! [`RECORD`] bytes and writes it in place over the oldest of [`SLOTS`]
//! slots, the file opened with `FILE_FLAG_WRITE_THROUGH |
//! FILE_FLAG_NO_BUFFERING` (one aligned 4 KiB write a time; without
//! `NO_BUFFERING` if the volume refuses it, then flushed after each write).
//! A hard hang leaves the last whole record. Each record begins and ends
//! with its number; the newest whose two numbers agree is the last good one.
//!
//! Nothing here touches the card: no command, no wait, no fence. The writer
//! reads fences' completed values (`GetCompletedValue`, a read). On the
//! threads that submit, present and bind, recording is a few atomics (see
//! the measuring test `recording_costs_nanoseconds`); nothing waits.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
use windows::core::Interface;

/// Bytes of one record, and records in the file.
pub(super) const RECORD: usize = 4096;
pub(super) const SLOTS: usize = 4;
/// First binds and submissions kept, and how many of each a record shows.
const BINDS: usize = 32;
const SENDS: usize = 32;
const BINDS_SHOWN: usize = 16;
const SENDS_SHOWN: usize = 12;

/// Whether the file is written (read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_LAST_FILE"))
}

fn recording() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| on() || super::stall::on())
}

/// Time between two records.
fn period() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| period_ms(std::env::var("VICTORY_LAST_FILE_MS").ok().as_deref())))
}

fn period_ms(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(250).clamp(250, 1000)
}

static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

fn now_ms() -> u64 {
    EPOCH.elapsed().as_millis() as u64
}

/// A ring of the last `N` records of `W` words, written by any thread
/// without a lock. Each slot carries a sequence word: 0 while it is written,
/// else the record's number + 1; a reader keeps a record only if the word
/// was the same before and after it read the words (a record overwritten
/// meanwhile is left out, never read torn). Each slot also carries a check
/// word over the record's number and words ([`check`]), and a reader keeps
/// only a record whose words agree with it: a pusher preempted in the middle
/// of its write for `N` pushes of others shares its slot with a later one,
/// and the earlier can publish its number over words the later mixed in
/// (seen in a test, 2 Dec 2026); that mix fails the check and is left out.
pub(super) struct Ring<const N: usize, const W: usize> {
    next: AtomicU64,
    seq: [AtomicU64; N],
    check: [AtomicU64; N],
    words: [[AtomicU64; W]; N],
}

/// The check word of record `seq` (its number + 1) holding `words`: a 64-bit
/// mix (SplitMix64's finaliser after each word), so a slot whose words come
/// from two records agrees with neither's check.
fn check(seq: u64, words: &[u64]) -> u64 {
    let mix = |mut z: u64| {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    words.iter().fold(mix(seq ^ 0x9E37_79B9_7F4A_7C15), |h, &w| mix(h.wrapping_add(0x9E37_79B9_7F4A_7C15) ^ w))
}

impl<const N: usize, const W: usize> Ring<N, W> {
    pub(super) const fn new() -> Self {
        Ring {
            next: AtomicU64::new(0),
            seq: [const { AtomicU64::new(0) }; N],
            check: [const { AtomicU64::new(0) }; N],
            words: [const { [const { AtomicU64::new(0) }; W] }; N],
        }
    }

    pub(super) fn push(&self, words: [u64; W]) {
        let n = self.next.fetch_add(1, Ordering::Relaxed);
        let i = (n % N as u64) as usize;
        self.seq[i].store(0, Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Release);
        for (slot, word) in self.words[i].iter().zip(words) {
            slot.store(word, Ordering::Relaxed);
        }
        self.check[i].store(check(n + 1, &words), Ordering::Relaxed);
        self.seq[i].store(n + 1, Ordering::Release);
    }

    /// The records still in the ring, oldest first.
    pub(super) fn read(&self) -> Vec<[u64; W]> {
        let mut out: Vec<(u64, [u64; W])> = Vec::with_capacity(N);
        for i in 0..N {
            let before = self.seq[i].load(Ordering::Acquire);
            if before == 0 {
                continue;
            }
            let words: [u64; W] = std::array::from_fn(|w| self.words[i][w].load(Ordering::Relaxed));
            let checked = self.check[i].load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            if self.seq[i].load(Ordering::Relaxed) == before && checked == check(before, &words) {
                out.push((before, words));
            }
        }
        out.sort_by_key(|&(n, _)| n);
        out.into_iter().map(|(_, words)| words).collect()
    }
}

/// The fences of ours whose values the file shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Fence {
    /// The host's fence, behind submissions on the drawing queue.
    Host = 0,
    /// The card clock's, behind each send on the drawing queue.
    CardClock = 1,
    /// The fetches of what shaders wrote to copies in the card's memory.
    RelayFetch = 2,
    /// The upload copy queue's (`VICTORY_UPLOAD_QUEUE`).
    Upload = 3,
    /// The queue that maps new card memory aside.
    Aside = 4,
    /// The keep-awake worker's queue.
    Awake = 5,
}
const FENCES: usize = 6;
const FENCE_NAMES: [&str; FENCES] = ["host", "card-clock", "relay-fetch", "upload", "aside", "keep-awake"];

/// The queue a submission went to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Queue {
    Direct = 0,
    Copy = 1,
}

/// What a submission held.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Held {
    /// Command lists given to the queue (ours with the title's).
    pub(crate) lists: usize,
    /// Of them the title's.
    pub(crate) title: usize,
    /// Ranges of copies in the card's memory sent up with it (fills).
    pub(crate) fills: usize,
}

/// What a submission of `lists` lists, `title` of them the title's, held,
/// with the plan for copies in the card's memory that went with it.
pub(super) fn held(lists: usize, title: usize, card: Option<&super::CardPlan>) -> Held {
    Held { lists, title, fills: card.map_or(0, |c| c.ranges.len()) }
}

struct Kept(ID3D12Fence);
// SAFETY: D3D12 objects are free-threaded; the fence is only read
// (`GetCompletedValue`).
unsafe impl Send for Kept {}
unsafe impl Sync for Kept {}

/// Per fence: the last value signalled, the raw pointer of the fence it was
/// signalled on, and that fence (changed only when another fence takes the
/// place, as a restarted worker's). A kept fence holds its device until a
/// fence of the same kind takes its place (the host's device is made once a
/// process; at most a finished replay's device is kept to the end).
static SIGNALLED: [AtomicU64; FENCES] = [const { AtomicU64::new(0) }; FENCES];
static RAW: [AtomicUsize; FENCES] = [const { AtomicUsize::new(0) }; FENCES];
static KEPT: [Mutex<Option<Kept>>; FENCES] = [const { Mutex::new(None) }; FENCES];

static SUBMISSIONS: Ring<SENDS, 4> = Ring::new();
static FIRST_BINDS: Ring<BINDS, 5> = Ring::new();

/// Present calls in the system now (the present thread and the submitting
/// one can both present); when the latest began; presents called; when the
/// last returned (milliseconds from [`EPOCH`]).
static PRESENTS_IN: AtomicU64 = AtomicU64::new(0);
static PRESENT_SINCE: AtomicU64 = AtomicU64::new(0);
static PRESENTS: AtomicU64 = AtomicU64::new(0);
static PRESENT_RETURNED: AtomicU64 = AtomicU64::new(0);

/// What the streaming module says of its requests in flight (registered by
/// it, [`streaming`]).
static STREAMING: OnceLock<fn() -> String> = OnceLock::new();

/// `value` was signalled on `fence`, ours of kind `which`.
pub(crate) fn signalled(which: Fence, fence: &ID3D12Fence, value: u64) {
    if !recording() {
        return;
    }
    let i = which as usize;
    record_fence(&RAW[i], &SIGNALLED[i], fence.as_raw() as usize, value, || {
        // First use, or a fence made anew: kept for the writer's reads.
        // Never waited for: while the writer reads the kept one, this
        // record is left out (the next signal makes it).
        let Ok(mut kept) = KEPT[i].try_lock() else {
            return false;
        };
        *kept = Some(Kept(fence.clone()));
        true
    });
}

/// [`signalled`]'s bookkeeping for one kind of fence: `value` on the fence
/// at `raw`. The same fence as before: the most signalled is kept. Another
/// fence: `keep` keeps it and its value starts the count anew; if `keep`
/// could not (its lock busy), nothing is recorded.
fn record_fence(kept_raw: &AtomicUsize, signalled: &AtomicU64, raw: usize, value: u64, keep: impl FnOnce() -> bool) {
    if kept_raw.load(Ordering::Relaxed) == raw {
        signalled.fetch_max(value, Ordering::Relaxed);
    } else if keep() {
        kept_raw.store(raw, Ordering::Relaxed);
        signalled.store(value, Ordering::Relaxed);
    }
}

/// A submission went to `queue`, followed by `value` on `fence` (call it
/// only once the signal succeeded).
pub(crate) fn sent(queue: Queue, which: Fence, fence: &ID3D12Fence, value: u64, held: Held) {
    if !recording() {
        return;
    }
    signalled(which, fence, value);
    push_sent(now_ms(), queue, which, value, held);
}

fn push_sent(at: u64, queue: Queue, which: Fence, value: u64, held: Held) {
    SUBMISSIONS.push(pack_sent(at, queue, which, value, held));
}

const MASK20: u64 = (1 << 20) - 1;

fn pack_sent(at: u64, queue: Queue, which: Fence, value: u64, held: Held) -> [u64; 4] {
    let n = |v: usize| (v as u64).min(MASK20);
    [at, value, n(held.lists) << 40 | n(held.title) << 20 | n(held.fills), queue as u64 | (which as u64) << 8]
}

/// A submission as the writer reads it back.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Sent {
    pub(super) at: u64,
    pub(super) queue: Queue,
    pub(super) fence: Fence,
    pub(super) value: u64,
    pub(super) held: Held,
}

fn unpack_sent(w: [u64; 4]) -> Sent {
    let fences = [Fence::Host, Fence::CardClock, Fence::RelayFetch, Fence::Upload, Fence::Aside, Fence::Awake];
    Sent {
        at: w[0],
        value: w[1],
        held: Held {
            lists: (w[2] >> 40 & MASK20) as usize,
            title: (w[2] >> 20 & MASK20) as usize,
            fills: (w[2] & MASK20) as usize,
        },
        queue: if w[3] & 0xff == 1 { Queue::Copy } else { Queue::Direct },
        fence: fences.get((w[3] >> 8 & 0xff) as usize).copied().unwrap_or(Fence::Host),
    }
}

/// A pipeline was bound for the first time: compute or graphics, its
/// shaders' hashes (as logged, 16 hex digits), in stage order. Once per
/// pipeline.
pub(crate) fn first_bind<'a>(compute: bool, hashes: impl IntoIterator<Item = &'a str>) {
    if !recording() {
        return;
    }
    let parsed: Vec<u64> = hashes.into_iter().map(|h| u64::from_str_radix(h, 16).unwrap_or(0)).collect();
    let hash = |i: usize| parsed.get(i).copied().unwrap_or(0);
    FIRST_BINDS.push([now_ms(), crate::frame::current(), hash(0), hash(1), compute as u64 | (parsed.len() as u64) << 8]);
}

/// A first bind as the writer reads it back.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Bind {
    pub(super) at: u64,
    pub(super) frame: u64,
    pub(super) compute: bool,
    /// The first two shaders' hashes (0: none), and how many shaders.
    pub(super) hashes: [u64; 2],
    pub(super) stages: u64,
}

fn unpack_bind(w: [u64; 5]) -> Bind {
    Bind { at: w[0], frame: w[1], hashes: [w[2], w[3]], compute: w[4] & 1 == 1, stages: w[4] >> 8 }
}

/// A present call begins (`true`) or has returned (`false`).
pub(crate) fn presenting(begins: bool) {
    if !recording() {
        return;
    }
    note_present(begins, now_ms());
}

fn note_present(begins: bool, now: u64) {
    if begins {
        PRESENTS.fetch_add(1, Ordering::Relaxed);
        PRESENT_SINCE.store(now, Ordering::Relaxed);
        PRESENTS_IN.fetch_add(1, Ordering::Relaxed);
    } else {
        PRESENT_RETURNED.store(now, Ordering::Relaxed);
        let _ = PRESENTS_IN.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
    }
}

/// Registers what the streaming module says of its requests in flight (one
/// line; it must not wait for anything).
pub fn streaming(describe: fn() -> String) {
    let _ = STREAMING.set(describe);
}

pub(super) fn stall_details() -> String {
    let mut t = String::new();
    details(&snapshot(0), &mut t, true);
    t
}

fn details(s: &Snapshot, t: &mut String, stall: bool) {
    let _ = writeln!(t, "frame {}", s.frame);
    let name = |t: &Sent| {
        format!(
            "{} {}={} lists {} (title {}) fills {} {} ago",
            match t.queue {
                Queue::Direct => "direct",
                Queue::Copy => "copy",
            },
            FENCE_NAMES[t.fence as usize],
            t.value,
            t.held.lists,
            t.held.title,
            t.held.fills,
            ago(s.now, t.at)
        )
    };
    match s.sends.last() {
        Some(last) => {
            let _ = writeln!(t, "last submission: {}", name(last));
        }
        None => t.push_str("last submission: none yet\n"),
    }
    t.push_str("fences (signalled / completed):");
    if s.fences.is_empty() {
        t.push_str(" none yet");
    }
    for (name, signalled, completed) in &s.fences {
        let _ = match *completed {
            Some(u64::MAX) => write!(t, " {name} {signalled}/lost;"),
            Some(c) if c < *signalled => write!(t, " {name} {signalled}/{c} ({} behind);", signalled - c),
            Some(c) => write!(t, " {name} {signalled}/{c};"),
            None => write!(t, " {name} {signalled}/?;"),
        };
    }
    t.push('\n');
    let (inside, since, presents, returned) = s.present;
    let _ = match inside {
        0 if presents == 0 => writeln!(t, "present: none called yet"),
        0 => writeln!(t, "present: none in the system; last returned {} ago; {presents} called", ago(s.now, returned)),
        n => writeln!(t, "present: {n} in the system, the latest since {} ago; {presents} called", ago(s.now, since)),
    };
    let _ = writeln!(t, "streaming: {}", s.streaming.as_deref().unwrap_or("not started"));
    let _ = writeln!(t, "submissions, newest first ({} kept):", s.sends.len());
    for sent in s.sends.iter().rev().take(if stall { SENDS } else { SENDS_SHOWN }) {
        let _ = writeln!(t, "  {}", name(sent));
    }
    let _ = writeln!(t, "first binds, newest first ({} kept):", s.binds.len());
    for b in s.binds.iter().rev().filter(|b| !stall || s.now.saturating_sub(b.at) <= 30_000).take(if stall { BINDS } else { BINDS_SHOWN }) {
        let _ = write!(
            t,
            "  {} {:016x}{} frame {} {} ago",
            if b.compute { "compute" } else { "graphics" },
            b.hashes[0],
            if b.hashes[1] != 0 { format!("+{:016x}", b.hashes[1]) } else { String::new() },
            b.frame,
            ago(s.now, b.at)
        );
        if b.stages > 2 {
            let _ = write!(t, " ({} shaders)", b.stages);
        }
        t.push('\n');
    }
}

/// Everything one record says.
pub(super) struct Snapshot {
    pub(super) seq: u64,
    pub(super) local: String,
    pub(super) now: u64,
    pub(super) pid: u32,
    pub(super) frame: u64,
    /// Per fence of ours that was signalled: name, signalled, completed.
    pub(super) fences: Vec<(&'static str, u64, Option<u64>)>,
    /// Present calls in the system, when the latest began, presents
    /// called, when the last returned.
    pub(super) present: (u64, u64, u64, u64),
    pub(super) binds: Vec<Bind>,
    pub(super) sends: Vec<Sent>,
    pub(super) streaming: Option<String>,
}

fn ago(now: u64, at: u64) -> String {
    format!("{:.2}s", now.saturating_sub(at) as f64 / 1000.0)
}

/// The end line of record `seq` whose bytes before it sum to `sum`
/// ([`checksum`]); a record whose last line is not its own end line, with
/// the sum of its own bytes, was not written whole (a write torn at either
/// end or in the middle).
fn end_line(seq: u64, sum: u64) -> String {
    format!("end seq={seq} sum={sum:016x}\n")
}

/// FNV-1a over `bytes`: the record's checksum. To check a record by hand,
/// sum the 4096-byte record up to the `e` of its end line (the newline
/// before it included) with 64-bit FNV-1a and compare with `sum=`.
pub(super) fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
}

/// Record `s` as [`RECORD`] bytes of text: its lines, blanks, its end line.
/// Lines that do not fit are cut (the newest entries come first in each
/// list, so what is cut is the oldest).
pub(super) fn format(s: &Snapshot) -> [u8; RECORD] {
    let mut t = String::with_capacity(RECORD);
    let _ = writeln!(
        t,
        "victory last-submissions v1 seq={} local={} ms={} pid={} every={}ms",
        s.seq,
        s.local,
        s.now,
        s.pid,
        period().as_millis()
    );
    details(s, &mut t, false);
    // (The end line's length does not depend on the sum: 16 hex digits.)
    let end_len = end_line(s.seq, 0).len();
    let mut out = [b' '; RECORD];
    let room = RECORD - end_len - 1;
    let mut body = t.as_bytes();
    if body.len() > room {
        // Cut at the last whole line that fits.
        let cut = body[..room].iter().rposition(|&b| b == b'\n').map_or(room, |i| i + 1);
        body = &body[..cut];
    }
    out[..body.len()].copy_from_slice(body);
    out[RECORD - end_len - 1] = b'\n';
    let end = end_line(s.seq, checksum(&out[..RECORD - end_len]));
    out[RECORD - end_len..].copy_from_slice(end.as_bytes());
    out
}

/// The number of the newest record of `file` written whole, and its slot
/// (how the file is read after a stop; the tests use it): the highest
/// `seq=` of a record whose last line is `end seq=<the same> sum=<the
/// checksum of its bytes before that line>`.
#[cfg(test)]
pub(super) fn newest(file: &[u8]) -> Option<(u64, usize)> {
    file.chunks_exact(RECORD)
        .enumerate()
        .filter_map(|(slot, r)| {
            let head = std::str::from_utf8(&r[..r.iter().position(|&b| b == b'\n')?]).ok()?;
            let seq: u64 = head.split(' ').find_map(|w| w.strip_prefix("seq="))?.parse().ok()?;
            let body = RECORD.checked_sub(end_line(seq, 0).len())?;
            r.ends_with(end_line(seq, checksum(&r[..body])).as_bytes()).then_some((seq, slot))
        })
        .max()
}

/// The time of day, as the log writes it.
fn local_time() -> String {
    use windows_sys::Win32::Foundation::SYSTEMTIME;
    // SAFETY: SYSTEMTIME is plain data the call fills.
    let mut t: SYSTEMTIME = unsafe { std::mem::zeroed() };
    unsafe { windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut t) };
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:03}",
        t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond, t.wMilliseconds
    )
}

/// One record of now.
fn snapshot(seq: u64) -> Snapshot {
    let fences = (0..FENCES)
        .filter_map(|i| {
            // Not to wait on a signal that is keeping a new fence; the
            // fence is read after the lock is let go (should a read ever
            // block, no lock stays held).
            let fence = KEPT[i].try_lock().ok()?.as_ref()?.0.clone();
            // SAFETY: a plain read of a live fence (our reference).
            let completed = Some(unsafe { fence.GetCompletedValue() });
            Some((FENCE_NAMES[i], SIGNALLED[i].load(Ordering::Relaxed), completed))
        })
        .collect();
    Snapshot {
        seq,
        local: local_time(),
        now: now_ms(),
        pid: std::process::id(),
        frame: crate::frame::current(),
        fences,
        present: (
            PRESENTS_IN.load(Ordering::Relaxed),
            PRESENT_SINCE.load(Ordering::Relaxed),
            PRESENTS.load(Ordering::Relaxed),
            PRESENT_RETURNED.load(Ordering::Relaxed),
        ),
        binds: FIRST_BINDS.read().into_iter().map(unpack_bind).collect(),
        sends: SUBMISSIONS.read().into_iter().map(unpack_sent).collect(),
        // (No line of flights: its lock is one the submitting threads wait
        // for, and a writer preempted while holding it would hold them up.
        // The host fence's signalled and completed values say the backlog.)
        streaming: STREAMING.get().map(|describe| describe()),
    }
}

/// One record, aligned for a write that bypasses the file cache.
#[repr(C, align(4096))]
struct Page([u8; RECORD]);

/// Where records go.
pub(super) trait Sink {
    /// Writes `record` at byte `at`, through to the disk.
    fn put(&mut self, at: u64, record: &[u8; RECORD]) -> std::io::Result<()>;
}

/// The file on the disk.
struct Disk {
    file: std::fs::File,
    /// Opened without `NO_BUFFERING`: each write is followed by a flush.
    flush: bool,
    page: Box<Page>,
}

impl Sink for Disk {
    fn put(&mut self, at: u64, record: &[u8; RECORD]) -> std::io::Result<()> {
        use std::os::windows::fs::FileExt;
        self.page.0.copy_from_slice(record);
        let written = self.file.seek_write(&self.page.0, at)?;
        if written != RECORD {
            return Err(std::io::Error::other(format!("{written} of {RECORD} bytes written")));
        }
        if self.flush {
            self.file.sync_data()?;
        }
        Ok(())
    }
}

const FILE_FLAG_WRITE_THROUGH: u32 = 0x8000_0000;
const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;

/// Opens `path` (made anew) for records written through to the disk, the
/// file's [`SLOTS`] records already in place so that no later write grows
/// it.
fn open(path: &std::path::Path) -> std::io::Result<Disk> {
    use std::os::windows::fs::OpenOptionsExt;
    let with = |flags: u32| {
        std::fs::OpenOptions::new().write(true).create(true).truncate(true).custom_flags(flags).open(path)
    };
    let (file, flush) = match with(FILE_FLAG_WRITE_THROUGH | FILE_FLAG_NO_BUFFERING) {
        Ok(file) => (file, false),
        Err(_) => (with(FILE_FLAG_WRITE_THROUGH)?, true),
    };
    let mut disk = Disk { file, flush, page: Box::new(Page([0; RECORD])) };
    let blank = [b' '; RECORD];
    for slot in 0..SLOTS {
        disk.put((slot * RECORD) as u64, &blank)?;
    }
    disk.file.sync_all()?;
    Ok(disk)
}

/// The writer's state: records written so far.
pub(super) struct Writer<S: Sink> {
    sink: S,
    pub(super) written: u64,
}

impl<S: Sink> Writer<S> {
    pub(super) fn new(sink: S) -> Self {
        Writer { sink, written: 0 }
    }

    /// Writes the next record over the oldest slot.
    pub(super) fn write(&mut self, make: impl FnOnce(u64) -> [u8; RECORD]) -> std::io::Result<()> {
        let seq = self.written + 1;
        let at = (self.written % SLOTS as u64) * RECORD as u64;
        self.sink.put(at, &make(seq))?;
        self.written = seq;
        Ok(())
    }
}

/// The file's path: beside the run's log, else in the launcher's log folder.
fn path() -> Option<std::path::PathBuf> {
    if let Some(log) = std::env::var_os("VICTORY_LOG_FILE").filter(|p| !p.is_empty()) {
        let log = std::path::PathBuf::from(log);
        let mut name = log.file_stem()?.to_os_string();
        name.push(".last.txt");
        return Some(log.with_file_name(name));
    }
    let dir = std::path::PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join("victory").join("logs");
    std::fs::create_dir_all(&dir).ok()?;
    let stamp: String = local_time().chars().filter(char::is_ascii_digit).take(14).collect();
    Some(dir.join(format!("victory-last-{stamp}-{}.txt", std::process::id())))
}

/// Starts the writer, once (from the host's creation), if the switch is on.
pub(crate) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    if !on() {
        return;
    }
    STARTED.call_once(|| {
        let _ = EPOCH.elapsed();
        let Some(path) = path() else {
            tracing::warn!("VICTORY_LAST_FILE=1: no place for the last-submissions file (no log file, no %LOCALAPPDATA%)");
            return;
        };
        let spawned = std::thread::Builder::new().name("victory-last-file".into()).spawn(move || {
            crate::cores::keep_off_the_frames_cores("victory-last-file");
            let disk = match open(&path) {
                Ok(disk) => disk,
                Err(e) => {
                    tracing::warn!(path = %path.display(), error = %e, "VICTORY_LAST_FILE=1: the last-submissions file could not be made");
                    return;
                }
            };
            tracing::info!(
                path = %path.display(),
                ms = period().as_millis() as u64,
                cache_bypassed = !disk.flush,
                "the last-submissions file (VICTORY_LAST_FILE=1): {SLOTS} records of {RECORD} bytes, written through to the disk"
            );
            let mut writer = Writer::new(disk);
            let mut failed = false;
            loop {
                std::thread::sleep(period());
                if let Err(e) = writer.write(|seq| format(&snapshot(seq))) {
                    if !std::mem::replace(&mut failed, true) {
                        tracing::warn!(error = %e, "the last-submissions file: a write failed (said once; writing goes on)");
                    }
                }
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "VICTORY_LAST_FILE=1: no thread for the last-submissions file");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn the_ring_keeps_the_last_records_oldest_first() {
        let ring: Ring<4, 2> = Ring::new();
        assert!(ring.read().is_empty());
        for n in 1..=3 {
            ring.push([n, n * 10]);
        }
        assert_eq!(ring.read(), vec![[1, 10], [2, 20], [3, 30]]);
        for n in 4..=9 {
            ring.push([n, n * 10]);
        }
        assert_eq!(ring.read(), vec![[6, 60], [7, 70], [8, 80], [9, 90]]);
    }

    #[test]
    fn the_ring_is_never_read_torn_while_threads_write() {
        let ring: &'static Ring<8, 3> = Box::leak(Box::new(Ring::new()));
        let stop: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
        let writers: Vec<_> = (0..3u64)
            .map(|t| {
                std::thread::spawn(move || {
                    let mut n = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        n += 1;
                        let v = t << 32 | n;
                        ring.push([v, v ^ 0x5555, v.wrapping_mul(3)]);
                    }
                })
            })
            .collect();
        for _ in 0..2000 {
            for [a, b, c] in ring.read() {
                assert_eq!((b, c), (a ^ 0x5555, a.wrapping_mul(3)), "a record read whole");
            }
        }
        stop.store(true, Ordering::Relaxed);
        writers.into_iter().for_each(|w| w.join().unwrap());
        // (A slot whose last two writes crossed holds a mix, left out: the ring is full again
        // once one thread has written a round.)
        for n in 1..=8u64 {
            ring.push([n, n ^ 0x5555, n.wrapping_mul(3)]);
        }
        assert_eq!(ring.read(), (1..=8u64).map(|n| [n, n ^ 0x5555, n.wrapping_mul(3)]).collect::<Vec<_>>());
    }

    /// The corner the check word closes, step by step: pusher A is preempted after its first word,
    /// B writes the same slot whole, A writes the rest and publishes its number last. The slot
    /// then holds B's first word and A's others under A's number: left out, not read torn.
    #[test]
    fn a_record_mixed_by_two_pushers_is_left_out() {
        let ring: Ring<1, 3> = Ring::new();
        let a = [1, 2, 3];
        // A, as `push`, up to its first word.
        let n = ring.next.fetch_add(1, Ordering::Relaxed);
        ring.seq[0].store(0, Ordering::Relaxed);
        ring.words[0][0].store(a[0], Ordering::Relaxed);
        // B, whole.
        ring.push([7, 8, 9]);
        assert_eq!(ring.read(), vec![[7, 8, 9]]);
        // A, the rest: the slot is now [7, 2, 3] (B's first word, A's others).
        ring.words[0][1].store(a[1], Ordering::Relaxed);
        ring.words[0][2].store(a[2], Ordering::Relaxed);
        ring.check[0].store(check(n + 1, &a), Ordering::Relaxed);
        ring.seq[0].store(n + 1, Ordering::Release);
        assert!(ring.read().is_empty(), "{:?}", ring.read());
        // A record written whole reads back.
        ring.push([4, 5, 6]);
        assert_eq!(ring.read(), vec![[4, 5, 6]]);
        assert_ne!(check(1, &[1, 2, 3]), check(2, &[1, 2, 3]));
        assert_ne!(check(1, &[1, 2, 3]), check(1, &[1, 2, 4]));
    }

    #[test]
    fn a_submission_and_a_bind_read_back_as_written() {
        let held = Held { lists: 37, title: 31, fills: 2_000_000 };
        let sent = unpack_sent(pack_sent(1234, Queue::Copy, Fence::RelayFetch, 45_901, held));
        assert_eq!(
            sent,
            Sent {
                at: 1234,
                queue: Queue::Copy,
                fence: Fence::RelayFetch,
                value: 45_901,
                held: Held { fills: MASK20 as usize, ..held },
            }
        );
        let bind = unpack_bind([5, 15_482, 0x149c_b350_0000_0001, 0, 1 | 1 << 8]);
        assert_eq!(bind, Bind { at: 5, frame: 15_482, compute: true, hashes: [0x149c_b350_0000_0001, 0], stages: 1 });
    }

    #[test]
    fn a_fence_value_is_kept_per_fence_and_starts_anew_with_another_fence() {
        let (raw, signalled) = (AtomicUsize::new(0), AtomicU64::new(0));
        record_fence(&raw, &signalled, 0x100, 5, || true);
        record_fence(&raw, &signalled, 0x100, 9, || unreachable!());
        record_fence(&raw, &signalled, 0x100, 7, || unreachable!());
        assert_eq!((raw.load(Ordering::Relaxed), signalled.load(Ordering::Relaxed)), (0x100, 9));
        record_fence(&raw, &signalled, 0x200, 2, || true);
        assert_eq!((raw.load(Ordering::Relaxed), signalled.load(Ordering::Relaxed)), (0x200, 2));
        // Its lock busy: nothing recorded.
        record_fence(&raw, &signalled, 0x300, 1, || false);
        assert_eq!((raw.load(Ordering::Relaxed), signalled.load(Ordering::Relaxed)), (0x200, 2));
    }

    fn example(seq: u64) -> Snapshot {
        Snapshot {
            seq,
            local: "2026-12-01 20:49:58.905".to_string(),
            now: 100_000,
            pid: 4242,
            frame: 15_482,
            fences: vec![
                ("host", 45_906, Some(45_900)),
                ("card-clock", 45_913, Some(45_913)),
                ("relay-fetch", 12, Some(u64::MAX)),
                ("upload", 3, None),
            ],
            present: (1, 99_980, 9_000, 99_950),
            binds: vec![
                Bind { at: 99_790, frame: 15_480, compute: true, hashes: [0x149c_b350_aaaa_bbbb, 0], stages: 1 },
                Bind { at: 99_800, frame: 15_481, compute: false, hashes: [0xa, 0xb], stages: 3 },
            ],
            sends: vec![
                Sent { at: 99_800, queue: Queue::Copy, fence: Fence::RelayFetch, value: 12, held: Held { lists: 1, title: 0, fills: 0 } },
                Sent { at: 99_900, queue: Queue::Direct, fence: Fence::Host, value: 45_906, held: Held { lists: 12, title: 9, fills: 3 } },
            ],
            streaming: Some("37 in flight (12 running, 25 waiting to start), 0 not submitted, 18 MB staged".to_string()),
        }
    }

    #[test]
    fn stalled_snapshot_includes_fence_loss_and_only_recent_first_binds() {
        let mut s = example(0);
        s.binds[0].at = s.now - 30_001;
        s.binds[1].at = s.now - 30_000;
        let mut text = String::new();
        details(&s, &mut text, true);
        assert!(text.contains("relay-fetch 12/lost"));
        assert!(text.contains("host 45906/45900"));
        assert!(text.contains("direct host=45906"));
        assert!(text.contains("graphics 000000000000000a"));
        assert!(!text.contains("149cb350aaaabbbb"));
    }

    #[test]
    fn a_record_says_what_was_last_given_to_the_card() {
        let record = format(&example(7));
        assert_eq!(record.len(), RECORD);
        let text = std::str::from_utf8(&record).unwrap();
        let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
        assert!(lines[0].starts_with("victory last-submissions v1 seq=7 local=2026-12-01 20:49:58.905 ms=100000 pid=4242 every="));
        assert_eq!(lines[1], "frame 15482");
        assert_eq!(lines[2], "last submission: direct host=45906 lists 12 (title 9) fills 3 0.10s ago");
        assert_eq!(
            lines[3],
            "fences (signalled / completed): host 45906/45900 (6 behind); card-clock 45913/45913; relay-fetch 12/lost; upload 3/?;"
        );
        assert_eq!(lines[4], "present: 1 in the system, the latest since 0.02s ago; 9000 called");
        assert_eq!(lines[5], "streaming: 37 in flight (12 running, 25 waiting to start), 0 not submitted, 18 MB staged");
        assert_eq!(lines[6], "submissions, newest first (2 kept):");
        assert_eq!(lines[7], "  direct host=45906 lists 12 (title 9) fills 3 0.10s ago");
        assert_eq!(lines[8], "  copy relay-fetch=12 lists 1 (title 0) fills 0 0.20s ago");
        assert_eq!(lines[9], "first binds, newest first (2 kept):");
        assert_eq!(lines[10], "  graphics 000000000000000a+000000000000000b frame 15481 0.20s ago (3 shaders)");
        assert_eq!(lines[11], "  compute 149cb350aaaabbbb frame 15480 0.21s ago");
        let end = format!("end seq=7 sum={:016x}", checksum(&record[..RECORD - 31]));
        assert_eq!(end.len(), 30);
        assert_eq!(*lines.last().unwrap(), end);
        assert!(record.ends_with(format!("\n{end}\n").as_bytes()));
    }

    #[test]
    fn a_record_with_nothing_yet_and_one_too_long_still_fits() {
        let mut s = example(1);
        s.fences.clear();
        s.sends.clear();
        s.binds.clear();
        s.present = (0, 0, 0, 0);
        s.streaming = None;
        let text = String::from_utf8(format(&s).to_vec()).unwrap();
        for line in [
            "last submission: none yet",
            "fences (signalled / completed): none yet",
            "present: none called yet",
            "streaming: not started",
        ] {
            assert!(text.contains(line), "{line}");
        }
        // Far more than a record holds: cut at a whole line, the end line kept.
        let mut s = example(99);
        s.streaming = Some("x".repeat(5000));
        let record = format(&s);
        assert_eq!(newest(&record), Some((99, 0)), "whole, its sum right");
        let text = std::str::from_utf8(&record).unwrap();
        assert!(text.starts_with("victory last-submissions v1 seq=99"));
        assert!(!text.contains("xxxx"), "the line that does not fit is left out whole");
    }

    /// An in-memory file.
    struct Memory(Vec<u8>, Vec<u64>);
    impl Sink for Memory {
        fn put(&mut self, at: u64, record: &[u8; RECORD]) -> std::io::Result<()> {
            let at = at as usize;
            self.0[at..at + RECORD].copy_from_slice(record);
            self.1.push(at as u64);
            Ok(())
        }
    }

    #[test]
    fn records_go_round_the_slots_and_the_newest_whole_one_is_found() {
        let mut writer = Writer::new(Memory(vec![b' '; SLOTS * RECORD], Vec::new()));
        assert_eq!(newest(&writer.sink.0), None);
        for _ in 0..6 {
            writer.write(|seq| format(&example(seq))).unwrap();
        }
        let r = RECORD as u64;
        assert_eq!(writer.sink.1, vec![0, r, 2 * r, 3 * r, 0, r]);
        assert_eq!(newest(&writer.sink.0), Some((6, 1)));
        // A torn newest record (its end not written): the one before it.
        let file = &mut writer.sink.0;
        file[2 * RECORD - 3] = b'X';
        assert_eq!(newest(file), Some((5, 0)));
        // Torn in the middle (head and end new, a sector between them old):
        // its sum tells, and the one before that is the newest whole.
        file[512 + 7] ^= 0x20;
        assert_eq!(newest(file), Some((4, 3)));
    }

    #[test]
    fn the_period_is_a_quarter_second_to_a_second() {
        assert_eq!(period_ms(None), 250);
        assert_eq!(period_ms(Some("500")), 500);
        assert_eq!(period_ms(Some("10")), 250);
        assert_eq!(period_ms(Some("60000")), 1000);
        assert_eq!(period_ms(Some("soon")), 250);
    }

    /// The real file, written through: records at the writer's cadence (a
    /// thread writing every 50 ms here, for 600 ms), the file never longer
    /// than its slots, its newest record whole.
    #[test]
    fn the_file_on_the_disk_holds_the_newest_record_written_at_the_cadence() {
        let path = std::env::temp_dir().join(format!("victory-last-file-test-{}.txt", std::process::id()));
        let disk = open(&path).expect("the file");
        let began = Instant::now();
        let mut writer = Writer::new(disk);
        let mut slowest = Duration::ZERO;
        while began.elapsed() < Duration::from_millis(600) {
            std::thread::sleep(Duration::from_millis(50));
            let took = Instant::now();
            writer.write(|seq| format(&example(seq))).unwrap();
            slowest = slowest.max(took.elapsed());
        }
        let written = writer.written;
        println!("last file: {written} records in 600 ms, slowest write {slowest:?}, cache bypassed {}", !writer.sink.flush);
        assert!((6..=12).contains(&written), "about one record per 50 ms: {written}");
        drop(writer);
        let file = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(file.len(), SLOTS * RECORD);
        assert_eq!(newest(&file).map(|n| n.0), Some(written));
    }

    /// What recording costs the threads that submit and present: a
    /// submission's record (clock read, ring, fence value) and a present's
    /// begin and return, each timed over many calls.
    #[test]
    fn recording_costs_nanoseconds() {
        const N: u64 = 200_000;
        let (raw, signalled) = (AtomicUsize::new(1), AtomicU64::new(0));
        let began = Instant::now();
        for i in 0..N {
            record_fence(&raw, &signalled, 1, i, || true);
            push_sent(now_ms(), Queue::Direct, Fence::Host, i, Held { lists: 12, title: 9, fills: 3 });
        }
        let per_send = began.elapsed().as_nanos() as f64 / N as f64;
        let began = Instant::now();
        for i in 0..N {
            note_present(true, i);
            note_present(false, i);
        }
        let per_present = began.elapsed().as_nanos() as f64 / N as f64;
        // About 10 submissions and one present a frame.
        let per_frame = 10.0 * per_send + per_present;
        println!("last file recording: {per_send:.0} ns a submission, {per_present:.0} ns a present, ~{per_frame:.0} ns a frame");
        assert!(per_send < 2_000.0 && per_present < 2_000.0, "{per_send} ns, {per_present} ns");
    }
}
