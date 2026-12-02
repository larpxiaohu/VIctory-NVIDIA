//! `VICTORY_LAND_CLASH=1` (off by default, read once; log only, nothing the
//! card does or what lands changes): where what shaders wrote is merged
//! into title memory, the bytes of each stretch are counted by class
//! before the merge, from what the card holds (`now`), what it held before
//! the submission (`held`) and title memory as read (`title`):
//! - card only: `now != held` and `title == held`: the card wrote it, the
//!   title did not; the card's byte lands (as it should);
//! - clash: `now != held`, `title != held` and `title != now`: the card and
//!   the title's processor both changed the byte during the flight; the
//!   merges counted here put the card's byte over the title's;
//! - agreed: `now != held` and `title == now`: both wrote the same value.
//!
//! Paths: the relay's merges (`Shadow::relay_merge`,
//! `Shadow::card_merge_relay`, through `merge_piece`), `Shadow::card_merge`,
//! and the landing (`crate::land`'s piece, before `safecopy::merge`).
//! (`put_changed` has no `held`: its callers are counted. `copy_back`'s
//! `back_piece` keeps the title's byte, so it is not counted.)
//!
//! With `VICTORY_LAND_TITLE_WINS=1` ([`title_wins`]) those merges keep the
//! title's byte where both changed it: such bytes are counted as "kept the
//! title's byte" and not as clashes (the card's byte wins none then).
//!
//! Every stretch with a clash is logged (the first [`FIRST`], then at most
//! [`PER_SECOND`] a second): path, title address of the first clash, the
//! stretch, the frame, and whether the copy is the large heap view. Once a
//! second ([`line`]) the counts by path.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the clashes are counted (`VICTORY_LAND_CLASH=1`). Read once.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if TEST_ON.with(std::cell::Cell::get) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_CLASH").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local!(static TEST_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

/// A copy this large or larger is the title's large heap view (for the
/// lines only).
pub(crate) const HEAP_VIEW_BYTES: u64 = 128 << 20;

/// Stretches with a clash logged one by one from the start.
pub(crate) const FIRST: u64 = 64;
/// After those, at most this many a second.
pub(crate) const PER_SECOND: u64 = 8;

/// The merge paths counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Path {
    RelayMerge = 0,
    CardMergeRelay = 1,
    CardMerge = 2,
    Land = 3,
}

const PATHS: usize = 4;
const NAMES: [&str; PATHS] = ["relay_merge", "card_merge_relay", "card_merge", "land"];

/// A stretch's bytes by class.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Classes {
    pub(crate) card_only: u64,
    pub(crate) clash: u64,
    pub(crate) agreed: u64,
    /// The offset of the first clash.
    pub(crate) first_clash: Option<usize>,
}

/// The classes of the bytes of a stretch (the three as long as the
/// shortest).
#[cfg(test)]
pub(crate) fn classify(now: &[u8], held: &[u8], title: &[u8]) -> Classes {
    classify_split(now, held, title, None)[0]
}

/// [`classify`], apart for the bytes outside (0) and inside (1) title
/// memory read-only for the card. `writable`: the offsets of the stretch
/// outside read-only ranges, sorted (`None`: all of it).
pub(crate) fn classify_split(now: &[u8], held: &[u8], title: &[u8], writable: Option<&[(usize, usize)]>) -> [Classes; 2] {
    let mut c = [Classes::default(); 2];
    let mut parts = writable.map(|w| w.iter().peekable());
    for (i, ((&n, &h), &t)) in now.iter().zip(held).zip(title).enumerate() {
        if n == h {
            continue;
        }
        let ro = match parts.as_mut() {
            None => false,
            Some(parts) => {
                while parts.peek().is_some_and(|&&(_, to)| to <= i) {
                    parts.next();
                }
                !parts.peek().is_some_and(|&&(from, _)| from <= i)
            }
        };
        let c = &mut c[usize::from(ro)];
        if t == h {
            c.card_only += 1;
        } else if t == n {
            c.agreed += 1;
        } else {
            c.clash += 1;
            c.first_clash.get_or_insert(i);
        }
    }
    c
}

/// Per path, since the last line: bytes card only outside / inside
/// read-only ranges, clashing outside / inside, agreed, stretches with a
/// clash, and (title wins on) bytes and stretches where the title's byte
/// was kept.
static COUNTS: [[AtomicU64; 8]; PATHS] = [const { [const { AtomicU64::new(0) }; 8] }; PATHS];
/// Since the start: bytes clashing outside / inside read-only ranges,
/// stretches with a clash, and bytes and stretches where title wins kept
/// the title's byte.
static TOTAL: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// `VICTORY_LAND_TITLE_WINS=1` (off by default, read once): where the card
/// and the title both changed a byte during the flight, the merges
/// (`safecopy::merge` on the landing, `merge_piece` of the relay's merges,
/// `Shadow::card_merge`) keep the title's byte, as `copy_back` does; bytes
/// only the card changed land, the rest stays.
pub(crate) fn title_wins() -> bool {
    #[cfg(test)]
    if TEST_WINS.with(std::cell::Cell::get) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_TITLE_WINS").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local!(static TEST_WINS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

/// Tests: [`title_wins`] for the calling thread while the guard lives.
#[cfg(test)]
pub(crate) struct TestWins;

#[cfg(test)]
impl TestWins {
    pub(crate) fn new() -> TestWins {
        TEST_WINS.with(|c| c.set(true));
        TestWins
    }
}

#[cfg(test)]
impl Drop for TestWins {
    fn drop(&mut self) {
        TEST_WINS.with(|c| c.set(false));
    }
}

/// Of a stretch's classes (outside, inside read-only ranges): the bytes
/// where the card's byte goes over the title's (outside, inside), and
/// those where the title's byte is kept. With `wins` ([`title_wins`]) every
/// clash keeps the title's byte; else none does.
pub(crate) fn card_wins_and_kept(out: &Classes, ro: &Classes, wins: bool) -> (u64, u64, u64) {
    if wins { (0, 0, out.clash + ro.clash) } else { (out.clash, ro.clash, 0) }
}

/// The rate of the lines: logged since the start, this second, when the
/// second began, and stretches not logged.
static RATE: Mutex<(u64, u64, Option<std::time::Instant>, u64)> = Mutex::new((0, 0, None, 0));

/// Whether a stretch with a clash is logged now (`logged` since the
/// start, `this_second`).
pub(crate) fn logs(logged: u64, this_second: u64) -> bool {
    logged < FIRST || this_second < PER_SECOND
}

/// 16 bytes of `bytes` from `at` (fewer at the end), as hex.
pub(crate) fn sample(bytes: &[u8], at: usize) -> String {
    bytes.get(at..).unwrap_or(&[]).iter().take(16).map(|b| format!("{b:02x}")).collect()
}

/// Counts a stretch about to be merged at title `address` by `path`
/// (`copy`: start and size in title memory of the copy it is from) and logs
/// it if it holds a clash. Nothing while off. With [`title_wins`] the clash
/// bytes are counted as kept (the title's byte stays), and the stretch is
/// logged as such.
///
/// The read-only ranges are those `crate::gpu_ro` holds: the title's own
/// "read-only for the card" protections, recorded whenever this switch is
/// on (`crate::gpu_ro::noting`), with the read-only skip and its count off
/// too.
pub(crate) fn look(path: Path, address: usize, now: &[u8], held: &[u8], title: &[u8], copy: (u64, u64)) {
    if !on() {
        return;
    }
    let len = now.len().min(held.len()).min(title.len());
    let writable: Option<Vec<(usize, usize)>> = crate::gpu_ro::writable_subranges(address as u64, len as u64)
        .map(|parts| parts.iter().map(|&(a, b)| ((a - address as u64) as usize, (b - address as u64) as usize)).collect());
    let [out, ro] = classify_split(now, held, title, writable.as_deref());
    let (clash_out, clash_ro, kept) = card_wins_and_kept(&out, &ro, title_wins());
    let counts = &COUNTS[path as usize];
    counts[0].fetch_add(out.card_only, Relaxed);
    counts[1].fetch_add(ro.card_only, Relaxed);
    counts[2].fetch_add(clash_out, Relaxed);
    counts[3].fetch_add(clash_ro, Relaxed);
    counts[4].fetch_add(out.agreed + ro.agreed, Relaxed);
    line_if_due();
    if out.clash + ro.clash == 0 {
        return;
    }
    if kept > 0 {
        // Title wins: the merge keeps the title's byte; not a clash.
        counts[6].fetch_add(kept, Relaxed);
        counts[7].fetch_add(1, Relaxed);
        TOTAL[3].fetch_add(kept, Relaxed);
        TOTAL[4].fetch_add(1, Relaxed);
    } else {
        counts[5].fetch_add(1, Relaxed);
        TOTAL[0].fetch_add(clash_out, Relaxed);
        TOTAL[1].fetch_add(clash_ro, Relaxed);
        TOTAL[2].fetch_add(1, Relaxed);
    }
    let first = out.first_clash.unwrap_or(usize::MAX).min(ro.first_clash.unwrap_or(usize::MAX));
    let log = {
        let mut rate = RATE.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        if rate.2.is_none_or(|at| now.duration_since(at).as_secs_f64() >= 1.0) {
            rate.1 = 0;
            rate.2 = Some(now);
        }
        let log = logs(rate.0, rate.1);
        if log {
            rate.0 += 1;
            rate.1 += 1;
        } else {
            rate.3 += 1;
        }
        log
    };
    if log {
        let what = if kept > 0 {
            "kept the title's byte (title wins) where the card and the title both changed it during the flight"
        } else {
            "put the card's byte over one the title changed during the flight"
        };
        tracing::warn!(
            "land clash: {} {what}: first at {:#x} (in the stretch {address:#x}+{len:#x}: {} bytes clash, {} of them read-only \
             for the card; {} card only, {} of them read-only; {} agreed), 16 bytes from there held {} title {} card {}, copy \
             {:#x}+{:#x}, frame {}, heap view: {}, read-only table: {}",
            NAMES[path as usize],
            address + first,
            out.clash + ro.clash,
            ro.clash,
            out.card_only + ro.card_only,
            ro.card_only,
            out.agreed + ro.agreed,
            sample(held, first),
            sample(title, first),
            sample(now, first),
            copy.0,
            copy.1,
            crate::frames_begun(),
            copy.1 >= HEAP_VIEW_BYTES,
            if crate::gpu_ro::noting() { "kept" } else { "not kept" },
        );
    }
}

/// When [`line`] last wrote.
static LINE_AT: Mutex<Option<std::time::Instant>> = Mutex::new(None);

/// [`line`] if a second has gone by since the last.
pub(crate) fn line_if_due() {
    let now = std::time::Instant::now();
    {
        let mut at = LINE_AT.lock().unwrap_or_else(|e| e.into_inner());
        let last = *at.get_or_insert(now);
        if now.duration_since(last).as_secs_f64() < 1.0 {
            return;
        }
        *at = Some(now);
    }
    line();
}

/// The count line, once a second ([`line_if_due`], from every stretch and
/// with the other per-period lines): per path, since the last line, bytes
/// card only (outside+inside read-only ranges) / clashing (outside+inside)
/// / agreed, and stretches with a clash.
fn line() {
    if !on() {
        return;
    }
    let paths = (0..PATHS)
        .map(|p| {
            let [a, b, c, d, e, f, g, h] = [0, 1, 2, 3, 4, 5, 6, 7].map(|k| COUNTS[p][k].swap(0, Relaxed));
            format!("{} {a}+{b}/{c}+{d}/{e} ({f} stretches; kept the title's byte {g} in {h})", NAMES[p])
        })
        .collect::<Vec<_>>()
        .join(", ");
    let quiet = RATE.lock().unwrap_or_else(|e| e.into_inner()).3;
    tracing::info!(
        "land clash (bytes card only/clashing/agreed by path, each 'outside+inside' read-only-for-card ranges, since the last \
         line): {paths}; since the start {}+{} bytes clashing in {} stretches ({quiet} stretches not logged); title wins: {}, \
         kept the title's byte {} bytes in {} stretches since the start",
        TOTAL[0].load(Relaxed),
        TOTAL[1].load(Relaxed),
        TOTAL[2].load(Relaxed),
        title_wins(),
        TOTAL[3].load(Relaxed),
        TOTAL[4].load(Relaxed),
    );
}

/// Tests: [`on`] for the calling thread while the guard lives.
#[cfg(test)]
pub(crate) struct TestOn;

#[cfg(test)]
impl TestOn {
    pub(crate) fn new() -> TestOn {
        TEST_ON.with(|c| c.set(true));
        TestOn
    }
}

#[cfg(test)]
impl Drop for TestOn {
    fn drop(&mut self) {
        TEST_ON.with(|c| c.set(false));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_by_class() {
        //            0  1  2  3  4  5
        let held = [0u8, 0, 0, 0, 5, 7];
        let now = [0u8, 1, 2, 3, 5, 9];
        let title = [4u8, 0, 2, 8, 6, 9];
        // 0: the card did not write it (title's own change: not counted);
        // 1: card only; 2: agreed; 3: clash; 4: title only; 5: agreed.
        let c = classify(&now, &held, &title);
        assert_eq!(c, Classes { card_only: 1, clash: 1, agreed: 2, first_clash: Some(3) });
        // Nothing the card wrote: nothing.
        assert_eq!(classify(&held, &held, &title), Classes::default());
        // Every byte clashing.
        let c = classify(&[1, 1], &[0, 0], &[2, 3]);
        assert_eq!((c.clash, c.first_clash), (2, Some(0)));
    }

    #[test]
    fn the_rate_of_lines() {
        assert!(logs(0, 0));
        assert!(logs(FIRST - 1, 100));
        assert!(logs(FIRST, PER_SECOND - 1));
        assert!(!logs(FIRST, PER_SECOND));
    }

    #[test]
    fn split_by_read_only_ranges() {
        // Card-written bytes 0..8: 0-3 card only, 4-7 clash.
        let held = [0u8; 8];
        let now = [1u8; 8];
        let title = [0u8, 0, 0, 0, 2, 2, 2, 2];
        // Writable: 0..2 and 6..8; read-only: 2..6.
        let [out, ro] = classify_split(&now, &held, &title, Some(&[(0, 2), (6, 8)]));
        assert_eq!((out.card_only, out.clash, out.first_clash), (2, 2, Some(6)));
        assert_eq!((ro.card_only, ro.clash, ro.first_clash), (2, 2, Some(4)));
        // No read-only range there: all outside.
        let [out, ro] = classify_split(&now, &held, &title, None);
        assert_eq!((out.card_only, out.clash, ro), (4, 4, Classes::default()));
        // Wholly read-only (no writable part).
        let [out, ro] = classify_split(&now, &held, &title, Some(&[]));
        assert_eq!((ro.card_only, ro.clash, out), (4, 4, Classes::default()));
        // `look` with the switch on runs through (the read-only table may
        // hold other tests' ranges: nothing is asserted of the counts).
        let _on = TestOn::new();
        look(Path::CardMerge, 0x7ff0_0000_0000, &now, &held, &title, (0x7ff0_0000_0000, 1 << 28));
    }

    #[test]
    fn title_wins_counts_clashes_as_kept() {
        let held = [0u8, 0, 0, 0];
        let now = [1u8, 1, 1, 1];
        let title = [0u8, 2, 2, 1];
        let [out, ro] = classify_split(&now, &held, &title, Some(&[(0, 2)]));
        // Off: the card's byte wins over both clashes (one outside, one
        // inside read-only ranges); none kept.
        assert_eq!(card_wins_and_kept(&out, &ro, false), (1, 1, 0));
        // Title wins: no clash the card wins; both kept.
        assert_eq!(card_wins_and_kept(&out, &ro, true), (0, 0, 2));
        assert_eq!(sample(&title, 1), "020201");
        assert_eq!(sample(&title, 9), "");
        let _on = TestOn::new();
        let _wins = TestWins::new();
        assert!(title_wins());
        look(Path::Land, 0x7ff0_0000_0000, &now, &held, &title, (0x7ff0_0000_0000, 1 << 16));
    }
}
