//! Title memory the title asked to be read-only for the card (the console's
//! `PAGE_GRAPHICS_READONLY`, `PAGE_GRAPHICS_EXECUTE` and
//! `PAGE_GRAPHICS_EXECUTE_READ` page protections, without a writable one):
//! the record, and what it would save (`VICTORY_RO_COUNT=1`, off by default).
//!
//! On the console the card's memory unit refuses shader stores to such pages.
//! A title may still place one buffer across neighbouring regions of
//! different protections (a ring of constants its CPU writes, read-only for
//! the card, followed by pools the card writes) and give shaders one view of
//! the whole buffer for writing: we then declare the read-only part written
//! too, and every fill that reads it waits for the flights or is done on the
//! card.
//!
//! This module only counts: nothing here changes what is declared written,
//! what is planned, filled or sent to the card, or in which order. With the
//! switch off nothing is recorded and every function returns at once.

use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// Whether the read-only ranges are recorded and what they would save is
/// counted (`VICTORY_RO_COUNT=1`; off by default). Read once.
pub(crate) fn count_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RO_COUNT").is_some_and(|v| v == "1"))
}

/// Whether shaders' declared writes leave out title memory read-only for the
/// card (`VICTORY_GPU_RO_SKIP=1`; off by default, unlike upstream, where it
/// came from: `62312dfd`, `33a9ee74`, `05750553`). [`check_on`] turns it off.
///
/// What it changes: the bytes left out are not snapshotted, compared or
/// copied back after the submission, and are not in the flights' declared
/// writes, so fills and copies that read them neither wait for the flights
/// nor are done on the card (upstream: about 4,000 card-step fills a frame
/// down to 1,000). What it risks: a range the title marked read-only that a
/// shader writes all the same; on the console the card refuses such stores,
/// here the bytes would stay on the card and the title would read older ones
/// (a stale picture, not a card fault). Copy destinations
/// ([`crate::shadow::Shadow::gpu_writes`] from host-recorded copies) are not
/// clipped.
pub(crate) fn skip_on() -> bool {
    #[cfg(test)]
    if test::on() {
        return true;
    }
    #[cfg(test)]
    if test::plan_on() {
        return skip_from(check_on(), plan_asked(), true);
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| skip_from(check_on(), plan_asked(), std::env::var_os("VICTORY_GPU_RO_SKIP").is_some_and(|v| v == "1")))
}

/// [`skip_on`] from the check, PLAN being in play, and SKIP asked for: the
/// first two turn it off.
fn skip_from(check: bool, plan: bool, asked: bool) -> bool {
    !check && !plan && asked
}

/// `VICTORY_GPU_RO_PLAN=1` (off by default; it turns [`skip_on`] off): the
/// read-only ranges stay in the shaders' declared writes (snapshotted,
/// compared and merged like any other), and only the planner's question
/// "do flights in the air stop this read" ([`plan_clears`], from
/// `host::read_blocked`) leaves them out: a fill or a copy that reads only
/// read-only bytes is done by the processor at once instead of waiting or
/// being done on the card. That is where all of the skip's gain was (6,300
/// card-step fills a frame down to 1,475 on the bed).
///
/// Its guard: the first compare or merge that finds bytes shaders changed in
/// a span overlapping a read-only range ([`check`]) logs one line (address,
/// size, frame) and turns the exclusion off for the rest of the run
/// ([`plan_active`]). Such a write is merged into title memory as with the
/// switch off; what it can cost is reads done by the processor before it
/// (one frame's worth at most) that read the bytes from before it.
///
/// `VICTORY_AB` can turn it on and off while the title runs (`asked_for!`):
/// nothing is clipped, so either way leaves nothing wrong on the card. The
/// table is recorded and SKIP kept off whenever it is in play at all
/// ([`plan_asked`]).
pub(crate) fn plan_on() -> bool {
    #[cfg(test)]
    if test::plan_on() {
        return true;
    }
    crate::asked_for!("VICTORY_GPU_RO_PLAN")
}

/// Whether [`plan_on`] can be on in this run: its variable is `1`, or
/// `VICTORY_AB` names it. Read once.
pub(crate) fn plan_asked() -> bool {
    #[cfg(test)]
    if test::plan_on() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(any(feature = "diagnostics", feature = "ab"))]
        if crate::ab::bit("VICTORY_GPU_RO_PLAN").is_some() {
            return true;
        }
        std::env::var_os("VICTORY_GPU_RO_PLAN").is_some_and(|v| v == "1")
    })
}

/// The exclusion was turned off by a difference found ([`plan_latch`]).
static PLAN_OFF: AtomicBool = AtomicBool::new(false);

fn plan_latched() -> bool {
    #[cfg(test)]
    if test::plan_on() {
        return test::latched();
    }
    PLAN_OFF.load(Ordering::Relaxed)
}

/// Turns the exclusion off; whether this call did (the first).
fn plan_latch() -> bool {
    #[cfg(test)]
    if test::plan_on() {
        return test::latch();
    }
    !PLAN_OFF.swap(true, Ordering::Relaxed)
}

/// [`plan_on`], and no difference found in a read-only range yet.
pub(crate) fn plan_active() -> bool {
    plan_on() && !plan_latched()
}

/// Whether read-only tracking is active and intact for `VICTORY_CARD_OWNER=1`
/// runtime-verified RO skipping (`noting()` is on and no GPU write has tripped
/// the read-only latch).
pub(crate) fn owner_ro_intact() -> bool {
    noting() && !plan_latched()
}

/// Upstream's check (`VICTORY_GPU_RO_CHECK=1`, off by default): nothing is
/// clipped, and a warning is written whenever the compare after a
/// submission, or a merge of what shaders wrote into title memory, finds
/// changed bytes in a span that overlaps a read-only range. No warning is
/// proof that no shader write landed there (within what it sees: not a
/// protection changed while lists that were recorded before are in flight).
/// A warning is not yet proof of a stray write: the span may straddle a
/// range's edge with the changed bytes outside it.
pub(crate) fn check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_RO_CHECK").is_some_and(|v| v == "1"))
}

/// Whether compares and merges are looked at for changed bytes in read-only
/// ranges ([`check`]): the check, the planner's exclusion while active, or
/// `VICTORY_CARD_OWNER=1` while intact.
pub(crate) fn watching() -> bool {
    check_on() || plan_active() || (crate::card_owner::on() && !plan_latched())
}

/// Whether the title's protection calls are recorded at all.
pub fn noting() -> bool {
    #[cfg(test)]
    if test::on() || test::plan_on() {
        return true;
    }
    // (Also kept, for its log alone, with VICTORY_LAND_CLASH on: it tells
    // what lies in these ranges, and with VICTORY_CARD_OWNER=1 for runtime-verified RO.)
    count_on() || skip_on() || check_on() || plan_asked() || crate::land_clash::on() || crate::card_owner::on()
}

/// Reads the switches now, so that no later call (on the title's thread,
/// inside one of its memory calls) reads the environment.
pub fn warm() {
    let _ = (count_on(), skip_on(), check_on(), plan_asked(), plan_on(), crate::land_clash::on(), crate::land_clash::title_wins());
    crate::card_owner::warm();
}

/// Tests: the switches for the calling thread alone, while the guard lives
/// (the environment is read once per process): [`skip`] turns [`skip_on`]
/// and [`noting`] on; [`plan`] turns [`plan_on`] and [`noting`] on, with a
/// latch of the thread's own.
#[cfg(test)]
pub(crate) mod test {
    use std::cell::Cell;

    thread_local! {
        static ON: Cell<bool> = const { Cell::new(false) };
        static PLAN: Cell<bool> = const { Cell::new(false) };
        static LATCHED: Cell<bool> = const { Cell::new(false) };
    }

    pub(crate) fn on() -> bool {
        ON.with(Cell::get)
    }

    pub(crate) fn plan_on() -> bool {
        PLAN.with(Cell::get)
    }

    pub(crate) fn latched() -> bool {
        LATCHED.with(Cell::get)
    }

    pub(crate) fn latch() -> bool {
        !LATCHED.with(|l| l.replace(true))
    }

    pub(crate) struct Skip;

    impl Drop for Skip {
        fn drop(&mut self) {
            ON.with(|on| on.set(false));
            PLAN.with(|on| on.set(false));
            LATCHED.with(|on| on.set(false));
        }
    }

    pub(crate) fn skip() -> Skip {
        ON.with(|on| on.set(true));
        Skip
    }

    pub(crate) fn plan() -> Skip {
        PLAN.with(|on| on.set(true));
        LATCHED.with(|on| on.set(false));
        Skip
    }

    /// Held by the tests that need the table to stay at most
    /// [`super::MIRRORED`] ranges (or that make it larger).
    pub(crate) fn table() -> std::sync::MutexGuard<'static, ()> {
        static TABLE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        TABLE.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The read-only ranges, sorted, disjoint and not touching, `[start, end)`.
static READONLY: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());

/// The lowest start and the highest end of [`READONLY`] (both 0 when empty),
/// to answer most questions without the lock.
static BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of [`READONLY`] the planner reads without a lock ([`plan_clears`]):
/// up to [`MIRRORED`] ranges, and a generation that is odd while a writer
/// (one at a time: under the table's write lock) changes them. More ranges
/// than that: [`MIRROR_N`] is `usize::MAX` and nothing is left out.
const MIRRORED: usize = 16;
static MIRROR: [[AtomicU64; 2]; MIRRORED] = [const { [const { AtomicU64::new(0) }; 2] }; MIRRORED];
static MIRROR_N: AtomicUsize = AtomicUsize::new(0);
static MIRROR_GEN: AtomicU64 = AtomicU64::new(0);

fn set_bounds(all: &[(u64, u64)]) {
    let (lo, hi) = match (all.first(), all.last()) {
        (Some(&(first, _)), Some(&(_, last))) => (first, last),
        _ => (0, 0),
    };
    BOUNDS[0].store(lo, Ordering::Relaxed);
    BOUNDS[1].store(hi, Ordering::Relaxed);
    // (Callers hold the table's write lock: one writer.)
    MIRROR_GEN.fetch_add(1, Ordering::AcqRel);
    std::sync::atomic::fence(Ordering::Release);
    if all.len() > MIRRORED {
        MIRROR_N.store(usize::MAX, Ordering::Relaxed);
    } else {
        for (slot, &(a, b)) in MIRROR.iter().zip(all) {
            slot[0].store(a, Ordering::Relaxed);
            slot[1].store(b, Ordering::Relaxed);
        }
        MIRROR_N.store(all.len(), Ordering::Relaxed);
    }
    MIRROR_GEN.fetch_add(1, Ordering::Release);
}

/// The mirrored ranges, read without a lock; `None` if there are more than
/// [`MIRRORED`] or a writer kept changing them.
fn mirrored() -> Option<([(u64, u64); MIRRORED], usize)> {
    for _ in 0..8 {
        let before = MIRROR_GEN.load(Ordering::Acquire);
        if before % 2 == 1 {
            std::hint::spin_loop();
            continue;
        }
        let n = MIRROR_N.load(Ordering::Relaxed);
        if n > MIRRORED {
            return None;
        }
        let mut out = [(0, 0); MIRRORED];
        for (o, slot) in out.iter_mut().zip(&MIRROR).take(n) {
            *o = (slot[0].load(Ordering::Relaxed), slot[1].load(Ordering::Relaxed));
        }
        std::sync::atomic::fence(Ordering::Acquire);
        if MIRROR_GEN.load(Ordering::Relaxed) == before {
            return Some((out, n));
        }
    }
    None
}

/// Since the last line: reads the planner let through with
/// [`plan_active`] (a read is asked about more than once a submission).
static LET_THROUGH: AtomicU64 = AtomicU64::new(0);

/// With [`plan_active`]: whether a read of `[src, src + len)` that touches
/// flights' declared writes is stopped by none of them outside read-only
/// ranges (`touches(from, to)`: whether `[from, to)` touches a declared
/// write). False when the exclusion is off or latched, when the read
/// touches no read-only range, or when the table cannot be read without a
/// lock: the read is then judged as before.
pub(crate) fn plan_clears(src: usize, len: usize, touches: impl Fn(usize, usize) -> bool) -> bool {
    if !plan_active() || len == 0 {
        return false;
    }
    let (start, end) = (src as u64, (src as u64).saturating_add(len as u64));
    if outside_bounds(start, end) {
        return false;
    }
    let Some((ranges, n)) = mirrored() else {
        return false;
    };
    let clears = clears_in(&ranges[..n], start, end, |a, b| touches(a as usize, b as usize));
    if clears {
        LET_THROUGH.fetch_add(1, Ordering::Relaxed);
    }
    clears
}

/// The title's frame at which [`check`] turned the exclusion off (0: not).
static PLAN_OFF_AT: AtomicU64 = AtomicU64::new(0);

/// Whether `[start, start + len)` overlaps a read-only range, from the
/// mirror (no lock); from the table only when it holds more than
/// [`MIRRORED`] ranges.
pub(crate) fn overlaps_fast(start: u64, len: u64) -> bool {
    overlaps_unlocked(start, len)
}

fn overlaps_unlocked(start: u64, len: u64) -> bool {
    let end = start.saturating_add(len);
    if len == 0 || outside_bounds(start, end) {
        return false;
    }
    match mirrored() {
        Some((ranges, n)) => bytes_in(&ranges[..n], start, len) != 0,
        None => overlaps(start, len),
    }
}

/// Title memory at `pages` (64 KiB each, `size` bytes) shows physical pages
/// that are shown at another address too ([`crate::inplace`]'s census):
/// shaders may write them through the other address, which no read-only
/// range covers, so a read-only range over them would hide writes the
/// card makes. Such ranges are dropped over those pages (the table changes,
/// [`CHANGES`]).
pub(crate) fn aliased(pages: &[usize], size: usize) {
    if pages.is_empty() || !noting() {
        return;
    }
    let mut dropped = 0usize;
    for &page in pages {
        if readonly_bytes(page as u64, size as u64) != 0 {
            title_memory_gpu_writable(page, size);
            dropped += 1;
        }
    }
    if dropped != 0 {
        ALIASED.fetch_add(dropped as u64, Ordering::Relaxed);
        tracing::info!(
            pages = dropped,
            first = format_args!("{:#x}", pages[0]),
            "title memory read-only for the card shows pages shown elsewhere too: no longer held read-only"
        );
    }
}

/// Since the start: pages dropped from the table by [`aliased`].
static ALIASED: AtomicU64 = AtomicU64::new(0);

/// [`plan_clears`] over `all`: `[start, end)` overlaps a range of `all`, and
/// no part of it outside them touches.
fn clears_in(all: &[(u64, u64)], start: u64, end: u64, touches: impl Fn(u64, u64) -> bool) -> bool {
    match writable_in(all, start, end) {
        None => false,
        Some(rest) => rest.iter().all(|&(a, b)| !touches(a, b)),
    }
}
fn outside_bounds(start: u64, end: u64) -> bool {
    BOUNDS[1].load(Ordering::Relaxed) <= start || BOUNDS[0].load(Ordering::Relaxed) >= end
}

/// Merges `[start, end)` into `all` (sorted, disjoint).
fn insert(all: &[(u64, u64)], start: u64, end: u64) -> Vec<(u64, u64)> {
    let mut merged = Vec::with_capacity(all.len() + 1);
    let mut inserted = false;
    let (mut cur_s, mut cur_e) = (start, end);
    for &(a, b) in all {
        if b < cur_s {
            merged.push((a, b));
        } else if a > cur_e {
            if !inserted {
                merged.push((cur_s, cur_e));
                inserted = true;
            }
            merged.push((a, b));
        } else {
            cur_s = cur_s.min(a);
            cur_e = cur_e.max(b);
        }
    }
    if !inserted {
        merged.push((cur_s, cur_e));
    }
    merged
}

/// `all` without `[start, end)` (a range around it is split).
fn remove(all: &[(u64, u64)], start: u64, end: u64) -> Vec<(u64, u64)> {
    let mut next = Vec::with_capacity(all.len() + 1);
    for &(a, b) in all {
        if b <= start || a >= end {
            next.push((a, b));
        } else {
            if a < start {
                next.push((a, start));
            }
            if b > end {
                next.push((end, b));
            }
        }
    }
    next
}

/// Since the start: ranges noted read-only, and their bytes (for the line).
static NOTED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Since the start: calls that changed the table (a range added, cut or
/// dropped). After loading it should stay still: a protection changed in
/// play is the case the check cannot see (lists recorded before it, run
/// after it).
static CHANGES: AtomicU64 = AtomicU64::new(0);

/// The title asked for `[at, at + len)` read-only for the card.
pub fn title_memory_gpu_readonly(at: usize, len: usize) {
    if !noting() || len == 0 {
        return;
    }
    let start = at as u64;
    let Some(end) = start.checked_add(len as u64) else {
        return;
    };
    let mut all = READONLY.write().unwrap_or_else(|e| e.into_inner());
    let next = insert(&all, start, end);
    if next != *all {
        CHANGES.fetch_add(1, Ordering::Relaxed);
    }
    *all = next;
    set_bounds(&all);
    drop(all);
    NOTED[0].fetch_add(1, Ordering::Relaxed);
    NOTED[1].fetch_add(len as u64, Ordering::Relaxed);
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len = format_args!("{len:#x}"),
        "title memory read-only for the card noted (VICTORY_RO_COUNT)"
    );
}

/// `[at, at + len)` is no longer read-only for the card (writable for it, a
/// plain protection, a new reservation there, placeholders joined).
pub fn title_memory_gpu_writable(at: usize, len: usize) {
    if !noting() || len == 0 {
        return;
    }
    let start = at as u64;
    let end = start.saturating_add(len as u64);
    if outside_bounds(start, end) {
        return;
    }
    let mut all = READONLY.write().unwrap_or_else(|e| e.into_inner());
    let next = remove(&all, start, end);
    if next != *all {
        CHANGES.fetch_add(1, Ordering::Relaxed);
        crate::card_owner::bump_ro_epoch();
    }
    *all = next;
    set_bounds(&all);
}

/// Whether any range is held (cheap).
pub(crate) fn any() -> bool {
    BOUNDS[1].load(Ordering::Relaxed) != 0
}

/// Whether a read-only range ends above `at` (cheap; the caller then finds
/// the extent of a release without a length).
pub(crate) fn any_from(at: usize) -> bool {
    BOUNDS[1].load(Ordering::Relaxed) > at as u64
}

/// The title let go of `[at, at + len)`; `len` 0 when its extent could not
/// be found: then only a range that starts at `at` goes.
pub(crate) fn freed(at: usize, len: usize) {
    let start = at as u64;
    if BOUNDS[1].load(Ordering::Relaxed) <= start {
        return;
    }
    if len != 0 {
        title_memory_gpu_writable(at, len);
        return;
    }
    let mut all = READONLY.write().unwrap_or_else(|e| e.into_inner());
    let before = all.len();
    all.retain(|&(a, _)| a != start);
    if all.len() != before {
        CHANGES.fetch_add(1, Ordering::Relaxed);
        crate::card_owner::bump_ro_epoch();
        set_bounds(&all);
    }
}

/// Bytes of `[start, start + len)` that lie in read-only ranges of `all`.
fn bytes_in(all: &[(u64, u64)], start: u64, len: u64) -> u64 {
    let end = start.saturating_add(len);
    let mut i = all.partition_point(|&(_, b)| b <= start);
    let mut n = 0;
    while let Some(&(a, b)) = all.get(i) {
        if a >= end {
            break;
        }
        n += b.min(end) - a.max(start);
        i += 1;
    }
    n
}

/// Bytes of `[start, start + len)` that lie in read-only ranges.
pub(crate) fn readonly_bytes(start: u64, len: u64) -> u64 {
    if len == 0 || outside_bounds(start, start.saturating_add(len)) {
        return 0;
    }
    bytes_in(&READONLY.read().unwrap_or_else(|e| e.into_inner()), start, len)
}

/// Whether `[start, start + len)` overlaps a read-only range.
pub(crate) fn overlaps(start: u64, len: u64) -> bool {
    readonly_bytes(start, len) != 0
}

/// The parts of `[start, end)` outside the read-only ranges of `all`; `None`
/// when no range overlaps it (nothing to clip).
fn writable_in(all: &[(u64, u64)], start: u64, end: u64) -> Option<Vec<(u64, u64)>> {
    let mut i = all.partition_point(|&(_, b)| b <= start);
    if all.get(i).is_none_or(|&(a, _)| a >= end) {
        return None;
    }
    let mut out = Vec::new();
    let mut cursor = start;
    while let Some(&(a, b)) = all.get(i) {
        if a >= end {
            break;
        }
        if a > cursor {
            out.push((cursor, a));
        }
        cursor = cursor.max(b.min(end));
        if cursor >= end {
            break;
        }
        i += 1;
    }
    if cursor < end {
        out.push((cursor, end));
    }
    Some(out)
}

/// The parts of `[start, start + len)` shaders may write (as `[from, to)`),
/// or `None` when nothing of it is read-only.
pub(crate) fn writable_subranges(start: u64, len: u64) -> Option<Vec<(u64, u64)>> {
    let end = start.saturating_add(len);
    if len == 0 || outside_bounds(start, end) {
        return None;
    }
    writable_in(&READONLY.read().unwrap_or_else(|e| e.into_inner()), start, end)
}

/// Bytes of shader writes left out as read-only ([`skip_on`]) since the
/// last line.
static CLIPPED: AtomicU64 = AtomicU64::new(0);

/// A declared shader write `[start, start + len)` was cut to `kept`.
pub(crate) fn clipped(start: u64, len: u64, kept: &[(u64, u64)]) {
    let left: u64 = kept.iter().map(|&(a, b)| b - a).sum();
    CLIPPED.fetch_add(len - left, Ordering::Relaxed);
    // The first 64 different declarations, to see what is cut. (Thousands
    // are clipped a frame on the recording threads: once 64 are logged no
    // lock is taken any more.)
    static FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if FULL.load(Ordering::Relaxed) {
        return;
    }
    // (And after 4,096 clips in all, logged or not: a title that clips the
    // same few declarations again and again would take the lock forever.)
    static CALLS: AtomicU64 = AtomicU64::new(0);
    if CALLS.fetch_add(1, Ordering::Relaxed) >= 4096 {
        FULL.store(true, Ordering::Relaxed);
        return;
    }
    static LOGGED: std::sync::Mutex<Option<std::collections::HashSet<(u64, u64)>>> = std::sync::Mutex::new(None);
    let mut seen = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
    let set = seen.get_or_insert_with(Default::default);
    if set.len() >= 64 {
        FULL.store(true, Ordering::Relaxed);
        return;
    }
    if set.insert((start, len)) {
        drop(seen);
        let kept: Vec<String> = kept.iter().map(|&(a, b)| format!("{a:#x}..{b:#x}")).collect();
        tracing::info!(
            declared = format_args!("{start:#x}..{:#x}", start + len),
            clipped_mb = format_args!("{:.1}", (len - left) as f64 / 1e6),
            kept = kept.join(", "),
            "a shader write declaration left out title memory read-only for the card (VICTORY_GPU_RO_SKIP=1)"
        );
    }
}

/// Warnings of [`check`] since the start.
static WARNED: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_GPU_RO_CHECK=1`: `path` found changed bytes somewhere in
/// `[start, start + len)` (a compared piece, a merged stretch); warned if
/// that span overlaps a read-only range. The changed bytes themselves may lie
/// outside it, when the span straddles a range's edge: a warning is to be
/// compared with the held ranges (`held` lists those that overlap).
pub(crate) fn check(start: u64, len: u64, path: &'static str, shadow: (u64, u64), card: bool) {
    if !watching() || !overlaps_unlocked(start, len) {
        return;
    }
    if (plan_active() || crate::card_owner::on()) && plan_latch() {
        crate::card_owner::bump_ro_epoch();
        PLAN_OFF_AT.store(crate::frames_begun(), Ordering::Relaxed);
        tracing::warn!(
            address = format_args!("{start:#x}"),
            size = format_args!("{len:#x}"),
            frame = crate::frames_begun(),
            path,
            shadow = format_args!("{:#x}+{:#x}", shadow.0, shadow.1),
            card,
            "VICTORY_GPU_RO_PLAN: shaders changed bytes in a span that overlaps title memory read-only for the card; the \
             planner no longer leaves read-only memory out for the rest of the run (what was written is merged as always)"
        );
    }
    if !check_on() {
        return;
    }
    let n = WARNED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        let end = start.saturating_add(len);
        let held: Vec<String> = READONLY
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, b)| a < end && b > start)
            .take(4)
            .map(|&(a, b)| format!("{a:#x}..{b:#x}"))
            .collect();
        tracing::warn!(
            hit = n,
            path,
            span = format_args!("{start:#x}..{end:#x}"),
            held = held.join(", "),
            shadow = format_args!("{:#x}+{:#x}", shadow.0, shadow.1),
            card,
            "VICTORY_GPU_RO_CHECK: a span where shaders changed bytes overlaps title memory read-only for the card \
             (the changed bytes may lie outside the held range: compare the span with it)"
        );
    }
}

/// Since the last line: shader writes declared, their bytes, and the bytes
/// of them in read-only ranges (what a clip would take out).
static DECLARED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Shaders were declared to write `[start, start + len)` (the bytes that go
/// to the list's declared writes, after the copy's own checks).
pub(crate) fn count_declared(start: u64, len: u64) {
    if len == 0 {
        return;
    }
    DECLARED[0].fetch_add(1, Ordering::Relaxed);
    DECLARED[1].fetch_add(len, Ordering::Relaxed);
    let ro = readonly_bytes(start, len);
    if ro != 0 {
        DECLARED[2].fetch_add(ro, Ordering::Relaxed);
    }
}

/// Since the last line: fills planned on the card, those whose bytes all
/// lie in read-only ranges, their bytes, and fills partly in them.
static FILLS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The fills (title address, bytes) one plan of steps on the card does.
pub(crate) fn count_fills(fills: impl Iterator<Item = (usize, usize)>) {
    let (mut total, mut inside, mut bytes, mut partly) = (0u64, 0u64, 0u64, 0u64);
    let all = READONLY.read().unwrap_or_else(|e| e.into_inner());
    for (src, len) in fills {
        total += 1;
        let (start, len) = (src as u64, len as u64);
        if len == 0 || all.is_empty() {
            continue;
        }
        let ro = bytes_in(&all, start, len);
        if ro == len {
            inside += 1;
            bytes += len;
        } else if ro != 0 {
            partly += 1;
        }
    }
    drop(all);
    for (counter, n) in FILLS.iter().zip([total, inside, bytes, partly]) {
        if n != 0 {
            counter.fetch_add(n, Ordering::Relaxed);
        }
    }
}

/// When the last line was written, and the title's frames then.
static LAST: std::sync::Mutex<Option<(std::time::Instant, u64)>> = std::sync::Mutex::new(None);

/// One line about every 5 s, per frame since the last ([`count_on`]).
/// Called with the frame-rate line.
pub(crate) fn line() {
    if !noting() {
        return;
    }
    let now = std::time::Instant::now();
    let frame = crate::frames_begun();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let Some((then, at)) = *last else {
        *last = Some((now, frame));
        return;
    };
    if now.duration_since(then) < std::time::Duration::from_secs(5) {
        return;
    }
    *last = Some((now, frame));
    drop(last);
    let frames = frame.saturating_sub(at).max(1) as f64;
    let [total, inside, bytes, partly] = FILLS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    let [declared, declared_bytes, clipped] = DECLARED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    let ranges = READONLY.read().unwrap_or_else(|e| e.into_inner());
    let (n, held) = (ranges.len(), ranges.iter().map(|&(a, b)| b - a).sum::<u64>());
    drop(ranges);
    let cut = CLIPPED.swap(0, Ordering::Relaxed) as f64 / frames;
    // Changes to the table since the last line, and since the start.
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let changes = CHANGES.load(Ordering::Relaxed);
    let changed = changes - SEEN.swap(changes, Ordering::Relaxed);
    tracing::info!(
        "read-only for the card, per frame over {frames:.0} frames: {:.1} MB of shader write declarations left out \
         (VICTORY_GPU_RO_SKIP={}); {n} ranges held, {:.1} MB; the table changed {changed} times since the last line \
         ({changes} since the start); {} warnings of VICTORY_GPU_RO_CHECK={} since the start",
        cut / 1e6,
        u8::from(skip_on()),
        held as f64 / 1e6,
        WARNED.load(Ordering::Relaxed),
        u8::from(check_on()),
    );
    if plan_asked() {
        let through = LET_THROUGH.swap(0, Ordering::Relaxed) as f64 / frames;
        let off_at = PLAN_OFF_AT.load(Ordering::Relaxed);
        tracing::info!(
            "read-only for the card (VICTORY_GPU_RO_PLAN=1): {through:.1} reads a frame let through by the planner; {}; \
             {} pages dropped as shown elsewhere too, since the start",
            if plan_latched() {
                format!("OFF since frame {off_at} (a difference was found in read-only memory)")
            } else if plan_on() {
                "active".to_string()
            } else {
                "off for now (VICTORY_AB)".to_string()
            },
            ALIASED.load(Ordering::Relaxed),
        );
    }
    if !count_on() {
        return;
    }
    tracing::info!(
        "read-only for the card, per frame over {frames:.0} frames (VICTORY_RO_COUNT=1, counts only): {total:.1} fills planned \
         on the card, {inside:.1} of them wholly in read-only ranges ({:.1} KB), {partly:.1} partly; {declared:.1} shader writes \
         declared, {:.1} MB, {:.1} MB of it read-only (would be clipped); {n} ranges held, {:.1} MB ({} noted since the start, \
         {:.1} MB)",
        bytes / 1024.0,
        declared_bytes / 1e6,
        clipped / 1e6,
        held as f64 / 1e6,
        NOTED[0].load(Ordering::Relaxed),
        NOTED[1].load(Ordering::Relaxed) as f64 / 1e6,
    );
}

#[cfg(test)]
mod tests {
    use super::{bytes_in, insert, remove, writable_in, writable_subranges};
    use super::{plan_active, plan_clears, title_memory_gpu_readonly, title_memory_gpu_writable};

    /// More ranges than the lock-free copy holds: the planner cannot read
    /// them without a lock, so the read counts as stopped (as with the switch
    /// off); with few again, it is let through.
    #[test]
    fn plan_with_more_ranges_than_mirrored_judges_reads_as_before() {
        let _table = super::test::table();
        let _plan = super::test::plan();
        let base = 0x7ea0_0000_0000usize;
        let touches = |from: usize, to: usize| from < base + 0x100_0000 && to > base;
        // Apart from each other, so that they do not join.
        for i in 0..=super::MIRRORED {
            title_memory_gpu_readonly(base + i * 0x2_0000, 0x1_0000);
        }
        assert!(super::mirrored().is_none(), "more than the copy holds");
        assert!(!plan_clears(base + 0x100, 0x100, touches), "judged as before: stopped");
        for i in 1..=super::MIRRORED {
            title_memory_gpu_writable(base + i * 0x2_0000, 0x1_0000);
        }
        assert!(super::mirrored().is_some());
        assert!(plan_clears(base + 0x100, 0x100, touches), "few again: let through");
        title_memory_gpu_writable(base, 0x1_0000);
    }

    /// PLAN in play keeps SKIP off, as the check does; SKIP alone is on.
    #[test]
    fn plan_turns_skip_off() {
        use super::skip_from;
        assert!(skip_from(false, false, true), "SKIP alone");
        assert!(!skip_from(false, true, true), "PLAN in play");
        assert!(!skip_from(true, false, true), "the check");
        assert!(!skip_from(false, false, false), "not asked for");
        // And through `skip_on` with PLAN on for this thread (SKIP taken as asked for).
        let _plan = super::test::plan();
        assert!(!super::skip_on());
    }

    /// `VICTORY_GPU_RO_PLAN` (on for this thread): a read wholly in read-only
    /// memory under a flight's declared write is let through; one that also
    /// reads writable bytes the flight declares is not; off, none is.
    #[test]
    fn plan_lets_through_reads_of_read_only_memory_alone() {
        let _table = super::test::table();
        let base = 0x7e60_0000_0000usize;
        let written = [(base, base + 0x10_0000)];
        let touches = |from: usize, to: usize| written.iter().any(|&(a, b)| a < to && from < b);
        {
            let _plan = super::test::plan();
            title_memory_gpu_readonly(base, 0x4_0000);
            assert!(plan_active());
            assert!(plan_clears(base + 0x1000, 0x100, touches), "wholly read-only");
            assert!(!plan_clears(base + 0x3_ff00, 0x200, touches), "half in writable bytes the flight declares");
            assert!(!plan_clears(base + 0x5_0000, 0x100, touches), "no read-only byte");
            assert!(plan_clears(base + 0x3_ff00, 0x200, |from, to| from < base + 0x4_0000 && to > base), "the rest not declared");
            title_memory_gpu_writable(base, 0x4_0000);
            assert!(!plan_clears(base + 0x1000, 0x100, touches), "no longer read-only");
            title_memory_gpu_readonly(base, 0x4_0000);
        }
        assert!(!plan_clears(base + 0x1000, 0x100, touches), "switch off");
        let _plan = super::test::plan();
        title_memory_gpu_writable(base, 0x4_0000);
    }

    /// The first compare or merge that finds changed bytes in a span
    /// overlapping read-only memory turns the exclusion off for good; one
    /// outside it does not.
    #[test]
    fn plan_turns_off_at_the_first_difference_in_read_only_memory() {
        let _table = super::test::table();
        let base = 0x7e70_0000_0000usize;
        let touches = |from: usize, to: usize| from < base + 0x10_0000 && to > base;
        let _plan = super::test::plan();
        title_memory_gpu_readonly(base, 0x4_0000);
        super::check(base as u64 + 0x8_0000, 0x1_0000, "test", (base as u64, 0x10_0000), true);
        assert!(plan_active(), "a difference in writable memory changes nothing");
        assert!(plan_clears(base, 0x100, touches));
        super::check(base as u64 + 0x3_0000, 0x2_0000, "test", (base as u64, 0x10_0000), true);
        assert!(!plan_active(), "a span over read-only memory turns it off");
        assert!(!plan_clears(base, 0x100, touches), "reads are judged as before");
        super::check(base as u64, 0x1_0000, "test", (base as u64, 0x10_0000), true);
        assert!(!plan_active(), "and it stays off");
        title_memory_gpu_writable(base, 0x4_0000);
    }

    /// The remap gap: pages of read-only memory that a view shows at another
    /// address too (physical pages mapped twice) are no longer held
    /// read-only; read-only memory whose pages are shown nowhere else stays.
    #[test]
    fn pages_shown_at_another_address_are_not_held_read_only() {
        let _table = super::test::table();
        const K64: usize = 64 << 10;
        let base = 0x7e80_0000_0000usize;
        let other = 0x7e81_0000_0000usize;
        let section = 0x5ec0_0001usize;
        let _plan = super::test::plan();
        title_memory_gpu_readonly(base, 4 * K64);
        crate::inplace::title_memory_view(base, 4 * K64, section, 0);
        assert_eq!(writable_subranges(base as u64, 4 * K64 as u64), Some(vec![]), "shown once: still read-only");
        // The section's third page, shown at `other` too.
        crate::inplace::title_memory_view(other, K64, section, 2 * K64 as u64);
        assert_eq!(
            writable_subranges(base as u64, 4 * K64 as u64),
            Some(vec![((base + 2 * K64) as u64, (base + 3 * K64) as u64)]),
            "the page shown twice is dropped, the rest stays"
        );
        crate::inplace::views_gone(other, K64);
        crate::inplace::views_gone(base, 4 * K64);
        title_memory_gpu_writable(base, 4 * K64);
    }

    /// Upstream's `zero_length_release_clears_readonly_range_inside_reservation`
    /// (33a9ee74), with the switch on for this thread: a release with no
    /// length at a reservation's start (`title_memory_freed(base, 0)`, before
    /// the free, as the title's `VirtualFree` does) finds the reservation's
    /// extent and forgets the read-only ranges inside it (one inside and a
    /// split tail), and leaves another reservation's alone.
    #[test]
    fn zero_length_release_clears_readonly_ranges_inside_the_reservation() {
        use super::{title_memory_gpu_readonly, title_memory_gpu_writable};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let _on = super::test::skip();
        let total = 0x4_0000usize;
        // SAFETY: a reservation of our own, released below.
        let base_ptr = unsafe { VirtualAlloc(std::ptr::null(), total, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!base_ptr.is_null());
        let base = base_ptr as usize;
        // A part committed: the reservation is more than one region.
        let inner = base + 0x1_0000;
        // SAFETY: inside the reservation.
        assert!(!unsafe { VirtualAlloc(inner as *const _, 0x1_0000, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        // SAFETY: a second reservation of our own, released below.
        let other_ptr = unsafe { VirtualAlloc(std::ptr::null(), 0x2_0000, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!other_ptr.is_null());
        let other = other_ptr as usize;

        title_memory_gpu_readonly(inner, 0x3_0000);
        // Leaves [inner, +64K) and [base + 0x3_0000, +64K).
        title_memory_gpu_writable(base + 0x2_0000, 0x1_0000);
        title_memory_gpu_readonly(other, 0x1_0000);
        assert_eq!(writable_subranges(inner as u64, 0x1_0000), Some(vec![]));
        assert_eq!(writable_subranges((base + 0x3_0000) as u64, 0x1_0000), Some(vec![]));
        assert_eq!(writable_subranges((base + 0x2_0000) as u64, 0x1_0000), None);
        assert_eq!(writable_subranges(other as u64, 0x1_0000), Some(vec![]));

        crate::watch::title_memory_freed(base, 0);
        // SAFETY: our reservation.
        assert_ne!(unsafe { VirtualFree(base_ptr, 0, MEM_RELEASE) }, 0);
        assert_eq!(writable_subranges(inner as u64, 0x1_0000), None, "the range inside is forgotten");
        assert_eq!(writable_subranges((base + 0x3_0000) as u64, 0x1_0000), None, "the split tail is forgotten");
        assert_eq!(writable_subranges(other as u64, 0x1_0000), Some(vec![]), "the other reservation's stays");

        crate::watch::title_memory_freed(other, 0);
        // SAFETY: our second reservation.
        assert_ne!(unsafe { VirtualFree(other_ptr, 0, MEM_RELEASE) }, 0);
        assert_eq!(writable_subranges(other as u64, 0x1_0000), None);
    }

    /// Upstream's case: one placed buffer over a read-only ring of constants
    /// followed by pools the card writes: only the writable rest is kept.
    #[test]
    fn clip_keeps_the_writable_suffix() {
        let base = 0x7e10_0000_0000u64;
        let ro = 0x0100_0000u64;
        let rw = 0x09e0_0000u64;
        let all = insert(&[], base, base + ro);
        assert_eq!(writable_in(&all, base, base + ro + rw), Some(vec![(base + ro, base + ro + rw)]));
        assert_eq!(writable_in(&all, base + ro, base + ro + rw), None);
        assert_eq!(writable_in(&all, base - 0x1000, base), None);
    }

    /// A hole in the middle splits, wholly read-only keeps nothing, a range
    /// at either side is not touched.
    #[test]
    fn clip_splits_around_a_hole() {
        let base = 0x7e20_0000_0000u64;
        let all = insert(&[], base + 0x2_0000, base + 0x5_0000);
        assert_eq!(writable_in(&all, base + 0x2_0000, base + 0x5_0000), Some(vec![]));
        assert_eq!(writable_in(&all, base + 0x3_0000, base + 0x4_0000), Some(vec![]));
        assert_eq!(
            writable_in(&all, base, base + 0x8_0000),
            Some(vec![(base, base + 0x2_0000), (base + 0x5_0000, base + 0x8_0000)])
        );
        assert_eq!(writable_in(&all, base, base + 0x4_0000), Some(vec![(base, base + 0x2_0000)]));
        assert_eq!(writable_in(&all, base, base + 0x2_0000), None);
        assert_eq!(writable_in(&all, base + 0x5_0000, base + 0x8_0000), None);
        // Two ranges inside one declaration.
        let all = insert(&all, base + 0x6_0000, base + 0x7_0000);
        assert_eq!(
            writable_in(&all, base, base + 0x8_0000),
            Some(vec![(base, base + 0x2_0000), (base + 0x5_0000, base + 0x6_0000), (base + 0x7_0000, base + 0x8_0000)])
        );
    }

    #[test]
    fn insert_merges_adjacent_and_overlapping() {
        let all = insert(&[], 0x2_0000, 0x4_0000);
        let all = insert(&all, 0x4_0000, 0x5_0000); // touching
        let all = insert(&all, 0x8_0000, 0x9_0000);
        let all = insert(&all, 0x4_8000, 0x8_1000); // bridges both
        assert_eq!(all, vec![(0x2_0000, 0x9_0000)]);
        let all = insert(&all, 0x1000, 0x2000);
        assert_eq!(all, vec![(0x1000, 0x2000), (0x2_0000, 0x9_0000)]);
    }

    #[test]
    fn remove_splits_and_clears() {
        let all = vec![(0x1_0000, 0x6_0000), (0x8_0000, 0x9_0000)];
        let all = remove(&all, 0x2_0000, 0x4_0000);
        assert_eq!(all, vec![(0x1_0000, 0x2_0000), (0x4_0000, 0x6_0000), (0x8_0000, 0x9_0000)]);
        let all = remove(&all, 0, 0x8_8000);
        assert_eq!(all, vec![(0x8_8000, 0x9_0000)]);
        assert_eq!(remove(&all, 0x8_0000, 0x10_0000), vec![]);
    }

    /// A buffer over a read-only prefix and a writable rest, and a hole.
    #[test]
    fn bytes_in_readonly() {
        let base = 0x7e10_0000_0000u64;
        let ro = 0x0100_0000u64;
        let all = vec![(base, base + ro), (base + 0x0200_0000, base + 0x0210_0000)];
        assert_eq!(bytes_in(&all, base, 0x0ae0_0000), ro + 0x10_0000);
        assert_eq!(bytes_in(&all, base + 0x100, 0x200), 0x200);
        assert_eq!(bytes_in(&all, base + ro - 0x100, 0x200), 0x100);
        assert_eq!(bytes_in(&all, base + ro, 0x1000), 0);
        assert_eq!(bytes_in(&all, base - 0x1000, 0x1000), 0);
        assert_eq!(bytes_in(&[], base, 0x1000), 0);
    }
}
