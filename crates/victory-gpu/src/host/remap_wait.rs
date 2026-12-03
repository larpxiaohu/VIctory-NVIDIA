//! Which landings a page remap waits for ([`super::land_before_remap`]),
//! `VICTORY_REMAP_WAIT_TOUCHING`:
//!
//! - `0` (the default): the rule it always had. The remap waits while any
//!   batch of flights is being landed (`Line::settling`), or while a flight
//!   in the line may write the pages with its shaders or texture read-backs
//!   (`Line::written`); looked at again each time flights have landed, so a
//!   flight sent during the wait that touches the pages makes it longer.
//! - `count`: the same waits, and counters of what the rule of `1` would
//!   have done (no decision changes).
//! - `1`: only for the items in the line, or in the batch being landed, AT
//!   THE CHECK that may write the pages: their shader writes, texture and
//!   buffer read-backs, bottom-of-pipe writes, fence values and copies done
//!   here (the last four were covered by `settling` alone before). "The
//!   pages" are the destination, the pool pages mapped into it, and the
//!   other addresses the title shows those pool pages at ([`other_pages`]).
//!   The relay's reads of title memory then wait out a change of mapping
//!   ([`read_title`]): a landing now runs beside the remap, whose view split
//!   takes pages next to the destination away for a moment.
//!
//! Items sent after the check are not waited for under `1`, unless they may
//! come before the remap: the remap falls back to the old live rule (which
//! sees them join the line) when its OWN queue has submissions the host has
//! not taken in yet (in our line, `VICTORY_THIN=1`: made before the remap,
//! they run before it on the console), or stands at a wait for a fence in our
//! line (or, with our line off, holds submissions behind one): such a wait
//! may order the remap behind another queue's work still in our line. Counted
//! per queue in every mode (`crate::queue::remap_holds`): raised before a
//! submission goes into our line, lowered only after it is among the flights,
//! so one that is not counted at the check is in the line the check reads.
//! Other queues' work in our line with no wait linking it to the remap has no
//! order to it on the console; landing its writes after the remap is as right
//! as before it. Presents are not counted: they write no title memory (a
//! present copies host textures to our window). The same fall-back is taken
//! when a pool page is shown in very many views (its other addresses are not
//! all known, [`other_pages`]) and without the relay. (Submissions a queue
//! holds behind an unmet wait with our line off, `Held::Run`, count as such
//! a wait.) Counted apart: what decided each remap ([`Class`]) and the ms of
//! each; checks that found only other queues' work in our line; an item sent
//! after the check that writes the pages in the line when the wait ended.
//!
//! The relay still lands in order: the remap waits until every item up to
//! the last one that touches the pages has landed (`Line::landed_items`,
//! one comparison per wake). Nothing lands out of order and nothing sent to
//! the card changes. With `VICTORY_AB` naming the switch (diagnostics or
//! `ab` builds) it turns `1` on and off during a run; the other side is
//! `count` when the variable says `count`, else `0`.
//!
//! Locks, in order: the views' lock (`crate::inplace`, for [`other_pages`])
//! taken and let go; then [`super::LINE`] (and its [`super::LINE_LANDED`]
//! wait), from a title thread that holds none of ours; LINE is let go before
//! the caller maps the pages under `MAPPING` (taken after it, never with it).
//! Under LINE nothing else is taken: what a flight's lists read back is kept
//! on the flight when it is sent (`Flight::deferred_back_ranges`), so no
//! list's `deferred()` lock is needed here. [`hand_taken`] works out what a
//! batch writes on the thread that lands flights with no lock, then takes
//! LINE to put it in. The switch is read with no lock.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use super::{Late, Line, card_steps, join_ranges, line, relay, relay_wait, touches};

/// The bytes looked at for a fence value: from the fence object's address.
/// (`crate::fence::set` writes our own record of the value, not title memory
/// there; the remap waits for it anyway, which costs next to nothing.)
const FENCE_BYTES: usize = 8;

/// A page the title maps.
const PAGE: usize = 64 << 10;

/// What `VICTORY_REMAP_WAIT_TOUCHING` says.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    /// `0`: the rule as it was.
    Old,
    /// `count`: as it was, and counted what the new rule would do.
    Count,
    /// `1`: only the items at the check that may write the pages.
    Touching,
}

/// The switch, read at each remap.
pub(crate) fn mode() -> Mode {
    if crate::asked_for!("VICTORY_REMAP_WAIT_TOUCHING") {
        return Mode::Touching;
    }
    static COUNT: OnceLock<bool> = OnceLock::new();
    if *COUNT.get_or_init(|| {
        std::env::var_os("VICTORY_REMAP_WAIT_TOUCHING").is_some_and(|v| v == "count")
    }) {
        Mode::Count
    } else {
        Mode::Old
    }
}

/// What the check looks at, taken from the line.
#[derive(Clone, Copy)]
pub(crate) struct Seen<'a> {
    /// The line's flights' shader writes and texture read-backs, joined
    /// (`Line::written`).
    pub written: &'a [(usize, usize)],
    /// Of all the line's items write, what touches the pages, joined
    /// (empty under [`Mode::Old`], which does not look).
    pub waiting: &'a [(usize, usize)],
    /// What the batch being landed may write, joined; `None` if not worked
    /// out for it (yet, or the switch was `0` when it was taken).
    pub hand: Option<&'a [(usize, usize)]>,
    /// A batch is being landed (`Line::settling`).
    pub settling: bool,
}

/// Whether what `seen` holds may write `[from, to)` under the new rule.
fn hit(seen: &Seen, (from, to): (usize, usize)) -> bool {
    touches(seen.written, from, to)
        || touches(seen.waiting, from, to)
        || (seen.settling && seen.hand.is_none_or(|hand| touches(hand, from, to)))
}

/// Whether a remap of `dest` waits at its check, under `mode`; `more` are
/// the other pages it changes what is shown of (the pool pages mapped in,
/// and where else the title shows them), joined. `Old` and `Count` are the
/// rule as it was, whatever else `seen` and `more` hold.
pub(crate) fn remap_must_wait(
    seen: &Seen,
    dest: (usize, usize),
    more: &[(usize, usize)],
    mode: Mode,
) -> bool {
    match mode {
        Mode::Old | Mode::Count => seen.settling || touches(seen.written, dest.0, dest.1),
        Mode::Touching => std::iter::once(&dest).chain(more).any(|&r| hit(seen, r)),
    }
}

/// Why a remap waits, or would, under the new rule (the first that holds).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Why {
    /// A flight in the line, or in the batch being landed, may write the
    /// destination with its shaders or a texture read-back.
    Line = 0,
    /// Only a bottom-of-pipe write, fence value, buffer read-back or copy in
    /// the line does (the old rule did not wait for these unless a batch
    /// was landing).
    LineWrites = 1,
    /// Only something else the batch being landed writes does.
    Hand = 2,
    /// Not the destination, but the pool pages mapped into it or another
    /// address of theirs is written by the line or the batch in hand.
    Alias = 3,
    /// A batch is being landed and what it writes is not worked out.
    HandUnknown = 4,
    /// A batch that does not touch the pages is being landed: the old rule
    /// waits, the new one does not.
    SettlingOnly = 5,
    /// Neither rule waits.
    Free = 6,
}

/// [`Why`] of a remap of `dest`, with `more` as for [`remap_must_wait`].
pub(crate) fn why(seen: &Seen, dest: (usize, usize), more: &[(usize, usize)]) -> Why {
    let (from, to) = dest;
    // A hand not worked out is named on its own below, not as an alias.
    let known = Seen {
        hand: Some(seen.hand.unwrap_or(&[])),
        ..*seen
    };
    if touches(seen.written, from, to) {
        Why::Line
    } else if touches(seen.waiting, from, to) {
        Why::LineWrites
    } else if seen.settling && seen.hand.is_some_and(|hand| touches(hand, from, to)) {
        Why::Hand
    } else if more.iter().any(|&r| hit(&known, r)) {
        Why::Alias
    } else if !seen.settling {
        Why::Free
    } else if seen.hand.is_none() {
        Why::HandUnknown
    } else {
        Why::SettlingOnly
    }
}

/// Whether `[a, b)` touches `dest` or one of `more`.
fn on_pages(a: usize, b: usize, dest: (usize, usize), more: &[(usize, usize)]) -> bool {
    a < b && ((a < dest.1 && dest.0 < b) || touches(more, a, b))
}

/// Each title-memory write of `items`, numbered from `first` in their order:
/// (number, from, to). A flight's shader writes, texture and buffer
/// read-backs and copies done here; bottom-of-pipe writes; fence values.
/// No allocation, no lock.
fn each_item_write(items: &[Late], first: u64, mut f: impl FnMut(u64, usize, usize)) {
    for (i, item) in items.iter().enumerate() {
        let n = first + i as u64;
        match item {
            Late::Run(flight) => {
                for (_, ranges) in &flight.back {
                    ranges.iter().for_each(|r| f(n, r.from, r.to));
                }
                for &(a, b) in flight
                    .texture_back_ranges
                    .iter()
                    .chain(&flight.deferred_back_ranges)
                {
                    f(n, a, b);
                }
                for taken in &flight.own {
                    card_steps::each_copied(taken, |a, b| f(n, a, b));
                }
            }
            Late::Write(w) => f(n, w.at, w.at + w.bytes),
            Late::Signal(at, _) => f(n, *at, at.saturating_add(FENCE_BYTES)),
        }
    }
}

/// What `items` may write in title memory, joined.
fn item_writes(items: &[Late]) -> Vec<(usize, usize)> {
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    each_item_write(items, 0, |_, a, b| ranges.push((a, b)));
    let mut joined = Vec::new();
    join_ranges(&mut joined, ranges);
    joined
}

/// Under the new rule, at the check: one past the number of the last item
/// that must have landed before the remap (0: none). `writes`: the line's
/// items' writes that touch the pages, numbered ([`each_item_write`] from
/// `Line::taken`); the batch in hand (numbers below `taken`) counts whole
/// if it is being landed and touches the pages, or is not worked out.
pub(crate) fn must_land_upto(
    writes: impl IntoIterator<Item = (u64, usize, usize)>,
    hand: Option<&[(usize, usize)]>,
    settling: bool,
    taken: u64,
    dest: (usize, usize),
    more: &[(usize, usize)],
) -> u64 {
    let mut upto = 0;
    for (n, a, b) in writes {
        if on_pages(a, b, dest, more) {
            upto = upto.max(n + 1);
        }
    }
    let in_hand = |hand: &[(usize, usize)]| {
        std::iter::once(&dest)
            .chain(more)
            .any(|&(a, b)| touches(hand, a, b))
    };
    if settling && hand.is_none_or(in_hand) {
        upto = upto.max(taken);
    }
    upto
}

/// For the thread that lands flights, right after it took `items` out of the
/// line (with `settling` set and `Line::hand_written` `None`): what they may
/// write, worked out with no lock held, then put in under LINE. Nothing
/// under `0`. (A remap checked before it is put in waits for the whole
/// batch.)
pub(super) fn hand_taken(items: &[Late]) {
    if mode() == Mode::Old {
        return;
    }
    let hand = item_writes(items);
    let mut line = line();
    if line.settling && line.hand_written.is_none() {
        line.hand_written = Some(hand);
    }
}

/// The pool pages `sources` mapped into a destination and the other
/// addresses the title shows them at, joined; `None` if one of them is shown
/// in very many views (`crate::watch::MANY_VIEWS`, whose addresses the views
/// table does not give). Takes the views' lock.
fn other_pages(sources: Vec<(usize, usize)>) -> Option<Vec<(usize, usize)>> {
    let mut pages = Vec::new();
    join_ranges(&mut pages, sources);
    let mut elsewhere = Vec::new();
    for &(a, b) in &pages {
        for (_, others) in crate::inplace::shown_elsewhere_all(a, b)? {
            elsewhere.extend(others.into_iter().map(|at| (at, at.saturating_add(PAGE))));
        }
    }
    join_ranges(&mut pages, elsewhere);
    Some(pages)
}

/// What decides a remap under `1` (and would, under `count`): the old rule
/// (a fall-back, for the first of four reasons that holds) or the new one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Class {
    /// The remap's own queue has submissions the host has not taken in yet
    /// (in our line): made before the remap, they come before it.
    OwnRuns = 0,
    /// The remap's own queue stands at a wait for a fence in our line (or
    /// holds submissions behind one): it may order the remap behind another
    /// queue's work still in our line.
    OwnWait = 1,
    /// A pool page mapped in is shown in very many views (its other
    /// addresses are not all known).
    ManyViews = 2,
    /// No relay (the non-relay settle takes the whole line at once).
    NoRelay = 3,
    /// The new rule: it waits for items that touch the pages.
    Touching = 4,
    /// The new rule: nothing to wait for.
    Free = 5,
}

impl Class {
    /// Whether the old rule decides.
    pub(crate) fn falls_back(self) -> bool {
        !matches!(self, Class::Touching | Class::Free)
    }
}

/// [`Class`] of a remap: `own_runs` and `own_wait` as
/// `crate::queue::remap_holds` says of its queue, `many` as [`other_pages`],
/// `relay`, and `new_waits`: whether the new rule waits.
pub(crate) fn class_of(
    own_runs: bool,
    own_wait: bool,
    many: bool,
    relay: bool,
    new_waits: bool,
) -> Class {
    if own_runs {
        Class::OwnRuns
    } else if own_wait {
        Class::OwnWait
    } else if many {
        Class::ManyViews
    } else if !relay {
        Class::NoRelay
    } else if new_waits {
        Class::Touching
    } else {
        Class::Free
    }
}

/// The rule a remap is decided by: under `1`, the old one when `class` falls
/// back; `0` and `count` are always the old rule.
pub(crate) fn rule_for(mode: Mode, class: Class) -> Mode {
    match mode {
        Mode::Touching if class.falls_back() => Mode::Old,
        mode => mode,
    }
}

/// [`Seen`] of the line, with `waiting` as worked out at the check.
fn seen_in<'a>(line: &'a Line, waiting: &'a [(usize, usize)]) -> Seen<'a> {
    Seen {
        written: &line.written,
        waiting,
        hand: line.hand_written.as_deref(),
        settling: line.settling,
    }
}

/// Since the last frame-rate line, by the mode they ran under (the two
/// sides of an in-run A/B apart): remaps looked at; remaps that waited (the
/// relay had not landed what they wait for at the first look); microseconds
/// they waited; [`Why`] of those looked at (seven places, with `count` or
/// `1`); microseconds of the waits after the new rule would have let them go
/// (`count`); microseconds then waited for the mapping lock inside the
/// title's CopyPageMappings, and how many times it was taken; reads of title
/// memory by the relay that failed and were made after a change of mapping
/// (`1`), and those that failed again; waits that ended with an item sent
/// after the check, that writes the pages, in the line; checks where the
/// new rule named a reason the numbered items did not show (then it waits
/// for every item at the check); checks (`count`, `1`) that found only other
/// queues' work in our line (what the new rule gains over a whole-line
/// fall-back); the checks of each [`Class`] (six places), and the
/// microseconds the remaps of each waited (six places).
static STATS: [[AtomicU64; 30]; 3] = [const { [const { AtomicU64::new(0) }; 30] }; 3];
const CHECKED: usize = 0;
const WAITED: usize = 1;
const WAITED_US: usize = 2;
const WHY_AT: usize = 3;
const SKIPPABLE_US: usize = 10;
const MAPPING_US: usize = 11;
const MAPPING_TAKEN: usize = 12;
const READ_AGAIN: usize = 13;
const READ_LOST: usize = 14;
const LATER: usize = 15;
const WIDENED: usize = 16;
const OTHER_ONLY: usize = 17;
const CLASS_AT: usize = 18;
const CLASS_US: usize = 24;

fn stats(mode: Mode) -> &'static [AtomicU64; 30] {
    &STATS[mode as usize]
}

/// The remap of `[from, to)` on `queue` (its address;
/// [`super::land_before_remap`], past its own checks): waits as the switch
/// says, read once here for the whole check, its wait and its counting.
/// `sources`: the pool pages it maps there, asked for under `count` and `1`
/// only.
pub(super) fn before_remap(
    from: usize,
    to: usize,
    queue: usize,
    sources: impl FnOnce() -> Vec<(usize, usize)>,
) {
    let mode = mode();
    REMAP_MODE.set(Some(mode));
    let st = stats(mode);
    st[CHECKED].fetch_add(1, Ordering::Relaxed);
    let dest = (from, to);
    // Before LINE, each taken and let go: the queue's count and our line's
    // lock (`crate::queue::remap_holds`), then the views' lock. The counts
    // are raised before a submission goes into our line and lowered only
    // after it is among the flights: one that is not counted here is in LINE
    // when it is looked at below.
    let (own_runs, own_wait, any) = if mode == Mode::Old {
        (false, false, false)
    } else {
        crate::queue::remap_holds(queue)
    };
    if any && !own_runs && !own_wait {
        st[OTHER_ONLY].fetch_add(1, Ordering::Relaxed);
    }
    let (more, many) = if mode == Mode::Old {
        (Vec::new(), false)
    } else {
        match other_pages(sources()) {
            Some(more) => (more, false),
            None => (Vec::new(), true),
        }
    };
    // Under the new rule: the items that must land (by number), and where
    // the line ended at the check; what decides.
    let (mut upto, mut end) = (0, 0);
    let (mut class, mut rule) = (Class::Free, mode);
    let pending = {
        let line = line();
        if mode == Mode::Old {
            remap_must_wait(&seen_in(&line, &[]), dest, &more, mode)
        } else {
            let mut hits: Vec<(u64, usize, usize)> = Vec::new();
            each_item_write(&line.line, line.taken, |n, a, b| {
                if on_pages(a, b, dest, &more) {
                    hits.push((n, a, b));
                }
            });
            let mut waiting = Vec::new();
            join_ranges(&mut waiting, hits.iter().map(|&(_, a, b)| (a, b)));
            let seen = seen_in(&line, &waiting);
            st[WHY_AT + why(&seen, dest, &more) as usize].fetch_add(1, Ordering::Relaxed);
            end = line.taken + line.line.len() as u64;
            upto = must_land_upto(hits, seen.hand, seen.settling, line.taken, dest, &more);
            if remap_must_wait(&seen, dest, &more, Mode::Touching) && upto <= line.landed_items {
                // Not expected (`written` is the line's and the hand's
                // shader writes): wait for every item at the check.
                st[WIDENED].fetch_add(1, Ordering::Relaxed);
                upto = end;
            }
            class = class_of(own_runs, own_wait, many, relay(), upto > line.landed_items);
            rule = rule_for(mode, class);
            st[CLASS_AT + class as usize].fetch_add(1, Ordering::Relaxed);
            match rule {
                Mode::Touching => upto > line.landed_items,
                _ => remap_must_wait(&seen, dest, &more, rule),
            }
        }
    };
    if !pending {
        return;
    }
    super::LATE_STATS[18].fetch_add(1, Ordering::Relaxed);
    let waiting = Instant::now();
    if relay() {
        // Under `0` and `count`: the rule as it was, looked at each time
        // flights have landed. Under `1`: until the items up to `upto` have
        // landed, one comparison.
        let let_go: Cell<Option<Instant>> = Cell::new(None);
        // (Under `1` decided by the old rule: the old rule, as under `0`.)
        let waited = relay_wait(super::WHY_REMAP, |line| match (mode, rule) {
            (_, Mode::Touching) => line.landed_items >= upto,
            (Mode::Count, _) => {
                if let_go.get().is_none() && line.landed_items >= upto {
                    let_go.set(Some(Instant::now()));
                }
                !remap_must_wait(&seen_in(line, &[]), dest, &[], Mode::Count)
            }
            _ => !remap_must_wait(&seen_in(line, &[]), dest, &[], Mode::Old),
        });
        if !waited {
            return;
        }
        if let Some(at) = let_go.get() {
            st[SKIPPABLE_US].fetch_add(at.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        if mode != Mode::Old {
            // Items sent after the check that write the pages, still in the
            // line: under `0`/`count` they may have made the wait longer;
            // under `1` they land after the remap.
            let line = line();
            let mut later = false;
            each_item_write(&line.line, line.taken, |n, a, b| {
                later |= n >= end && on_pages(a, b, dest, &more)
            });
            if later {
                st[LATER].fetch_add(1, Ordering::Relaxed);
            }
        }
    } else {
        super::settle_now(super::WHY_SYNC);
    }
    let us = waiting.elapsed().as_micros() as u64;
    st[WAITED].fetch_add(1, Ordering::Relaxed);
    st[WAITED_US].fetch_add(us, Ordering::Relaxed);
    if mode != Mode::Old {
        st[CLASS_US + class as usize].fetch_add(us, Ordering::Relaxed);
    }
}

/// The relay's read of title memory (`crate::host::read_into`). Under `1`, a
/// read that fails while a change of mapping is (or was, since just before
/// it) under way is made again when the change is done, as
/// `crate::shadow`'s put of what shaders wrote does: a landing that no remap
/// waits for may read pages the remap's view split takes away for a moment
/// (whole views are unmapped and the parts outside the destination mapped
/// again). Under `0` and `count` it is the read as it was. The retry waits
/// for `MAPPING`'s change with whatever the caller holds (a copy's lock), as
/// the put does; `crate::watch::again_after_change` gives up after a second.
pub(crate) fn read_title(src: *const u8, dst: &mut [u8]) -> bool {
    let mode = mode();
    if mode != Mode::Touching {
        return super::read_into(src, dst);
    }
    let since = crate::watch::changes();
    if super::read_into(src, dst) {
        return true;
    }
    let again = crate::watch::again_after_change(since, || super::read_into(src, dst));
    stats(mode)[if again { READ_AGAIN } else { READ_LOST }].fetch_add(1, Ordering::Relaxed);
    again
}

thread_local! {
    /// This thread is inside the title's CopyPageMappings ([`Inside`]).
    static INSIDE: Cell<u32> = const { Cell::new(0) };
    /// The mode the remap of this CopyPageMappings ran under (its mapping
    /// lock is counted with it), if one has been checked.
    static REMAP_MODE: Cell<Option<Mode>> = const { Cell::new(None) };
}

/// Held for the title's CopyPageMappings: the mapping lock taken meanwhile
/// is timed ([`mapping_waited`]).
pub(crate) struct Inside(());

impl Inside {
    pub(crate) fn enter() -> Inside {
        INSIDE.with(|n| n.set(n.get() + 1));
        Inside(())
    }
}

impl Drop for Inside {
    fn drop(&mut self) {
        INSIDE.with(|n| n.set(n.get().saturating_sub(1)));
        if !inside() {
            REMAP_MODE.set(None);
        }
    }
}

/// Whether this thread is inside the title's CopyPageMappings.
pub(crate) fn inside() -> bool {
    INSIDE.with(|n| n.get() > 0)
}

/// The mapping lock was taken inside CopyPageMappings after waiting since
/// `since`.
pub(crate) fn mapping_waited(since: Instant) {
    let st = stats(REMAP_MODE.get().unwrap_or_else(mode));
    st[MAPPING_US].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    st[MAPPING_TAKEN].fetch_add(1, Ordering::Relaxed);
}

/// For the frame-rate line (once a second): the remaps per frame since the
/// last one, a line for each mode that saw any, and one for the switch's mode
/// now under `count` or `1` even with none; each names the mode most remaps
/// of the second ran under, so the two sides of an in-run A/B split apart.
pub(super) fn log(frames: f64) {
    let modes = [
        (Mode::Old, "0"),
        (Mode::Count, "count"),
        (Mode::Touching, "1"),
    ];
    let all: Vec<Vec<f64>> = modes
        .iter()
        .map(|&(m, _)| {
            stats(m)
                .iter()
                .map(|s| s.swap(0, Ordering::Relaxed) as f64)
                .collect()
        })
        .collect();
    let now = mode();
    let most = (0..modes.len())
        .filter(|&i| all[i][CHECKED] > 0.0)
        .max_by(|&a, &b| all[a][CHECKED].total_cmp(&all[b][CHECKED]))
        .unwrap_or(now as usize);
    let most = modes[most].1;
    for (i, &(m, name)) in modes.iter().enumerate() {
        let s = &all[i];
        if s.iter().all(|&v| v == 0.0) && (m != now || m == Mode::Old) {
            continue;
        }
        let f = |v: f64| v / frames;
        let w = |why: Why| f(s[WHY_AT + why as usize]);
        let n = |c: Class| f(s[CLASS_AT + c as usize]);
        let ms = |c: Class| f(s[CLASS_US + c as usize]) / 1000.0;
        tracing::info!(
            "page remaps per frame (VICTORY_REMAP_WAIT_TOUCHING={name}; most of this second: {most}): {:.2} remaps, {:.2} \
             waited for landings, {:.2} ms; decided (under count: would be, the ms are count's) by the old rule as their own \
             queue had submissions in our line {:.2} ({:.2} ms), as their own queue had a wait for a fence in our line \
             {:.2} ({:.2} ms), as a pool page is in very many views {:.2} ({:.2} ms), as there is no relay {:.2} ({:.2} ms); \
             by the new rule, waiting for flights that touch the pages {:.2} ({:.2} ms), not waiting {:.2} ({:.2} ms); \
             {:.2} checks found only other queues' work in our line (the gain over a fall-back for anything in it); \
             by why: flights in the line or being landed write the destination {:.2}, only the line's bottom-of-pipe \
             writes, fence values, buffer read-backs or copies do {:.2}, only other writes of the batch being landed do \
             {:.2}, the pool pages mapped in (or another address of theirs) are written {:.2}, a batch was being landed and \
             what it writes was not worked out yet {:.2}, a batch that does not touch them was being landed {:.2} (the \
             old rule waits, the new one does not), neither rule waits {:.2}; {:.2} ms of the waits came after the new \
             rule would have let them go (count); {:.2} waits ended with an item sent after the check that writes the \
             pages in the line; {:.2} checks waited for every item (the items did not show the reason); {:.2} ms waiting \
             for the mapping lock in CopyPageMappings ({:.2} times); relay reads of title memory made again after a \
             change of mapping {:.2}, still not there {:.2} (1)",
            f(s[CHECKED]),
            f(s[WAITED]),
            f(s[WAITED_US]) / 1000.0,
            n(Class::OwnRuns),
            ms(Class::OwnRuns),
            n(Class::OwnWait),
            ms(Class::OwnWait),
            n(Class::ManyViews),
            ms(Class::ManyViews),
            n(Class::NoRelay),
            ms(Class::NoRelay),
            n(Class::Touching),
            ms(Class::Touching),
            n(Class::Free),
            ms(Class::Free),
            f(s[OTHER_ONLY]),
            w(Why::Line),
            w(Why::LineWrites),
            w(Why::Hand),
            w(Why::Alias),
            w(Why::HandUnknown),
            w(Why::SettlingOnly),
            w(Why::Free),
            f(s[SKIPPABLE_US]) / 1000.0,
            f(s[LATER]),
            f(s[WIDENED]),
            f(s[MAPPING_US]) / 1000.0,
            f(s[MAPPING_TAKEN]),
            f(s[READ_AGAIN]),
            f(s[READ_LOST]),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::queue::Written;

    const ALL: [Mode; 3] = [Mode::Old, Mode::Count, Mode::Touching];

    fn seen<'a>(
        written: &'a [(usize, usize)],
        waiting: &'a [(usize, usize)],
        hand: Option<&'a [(usize, usize)]>,
        settling: bool,
    ) -> Seen<'a> {
        Seen {
            written,
            waiting,
            hand,
            settling,
        }
    }

    fn empty_line(line: Vec<Late>) -> Line {
        Line {
            target_frame: 0,
            line,
            written: Vec::new(),
            lists: 0,
            target: 0,
            settling: false,
            poke: false,
            landed: Vec::new(),
            in_hand: Vec::new(),
            landing: Vec::new(),
            hand_written: None,
            taken: 0,
            landed_items: 0,
        }
    }

    fn flight(back: (usize, usize), texture: (usize, usize), buffer: (usize, usize)) -> Late {
        let len = 0x1000;
        let data = Box::leak(vec![0u8; len].into_boxed_slice()).as_mut_ptr();
        let shadow = crate::shadow::Shadow::unbacked(back.0 as u64, data, len as u64, false);
        Late::Run(super::super::Flight {
            number: 1,
            fence: 1,
            lists: Vec::new(),
            order: Vec::new(),
            card: None,
            back: vec![(
                shadow,
                vec![super::super::DeclRange::unmarked(back.0, back.1)],
            )],
            own: None,
            texture_back_ranges: vec![texture],
            deferred_back_ranges: vec![buffer],
        })
    }

    /// A small generator for many inputs, the same each run.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self, below: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as usize % below
        }
        fn ranges(&mut self) -> Vec<(usize, usize)> {
            let n = self.next(4);
            let mut out = Vec::new();
            join_ranges(
                &mut out,
                (0..n).map(|_| {
                    let from = self.next(64) * 0x1000;
                    (from, from + (1 + self.next(4)) * 0x1000)
                }),
            );
            out
        }
    }

    /// `0` and `count` decide as the rule always did, `settling ||
    /// touches(written)`, whatever else the line holds; `count` never decides
    /// otherwise than `0`; and `1` waits exactly when [`why`] names a reason
    /// to.
    #[test]
    fn zero_and_count_are_the_old_rule_on_every_case() {
        let mut g = Lcg(7);
        for _ in 0..20_000 {
            let (written, waiting, hand, more) = (g.ranges(), g.ranges(), g.ranges(), g.ranges());
            let hand = (g.next(3) > 0).then_some(hand.as_slice());
            let settling = g.next(2) == 1;
            let from = g.next(70) * 0x1000;
            let dest = (from, from + g.next(5) * 0x1000);
            let s = seen(&written, &waiting, hand, settling);
            let old = settling || touches(&written, dest.0, dest.1);
            assert_eq!(remap_must_wait(&s, dest, &more, Mode::Old), old);
            assert_eq!(remap_must_wait(&s, dest, &more, Mode::Count), old);
            let new = remap_must_wait(&s, dest, &more, Mode::Touching);
            let named = why(&s, dest, &more);
            assert_eq!(
                new,
                !matches!(named, Why::SettlingOnly | Why::Free),
                "{named:?}"
            );
            if new && !old {
                assert!(matches!(named, Why::LineWrites | Why::Alias), "{named:?}");
            }
        }
    }

    /// The items that must land: the last one at the check that writes the
    /// pages, by number; the batch in hand whole when it touches them or is
    /// not worked out; nothing for a landing that writes elsewhere.
    #[test]
    fn what_must_land_is_numbered_at_the_check() {
        let dest = (0x10_000, 0x20_000);
        let more = [(0x80_000, 0x90_000)];
        // Items 10.. in the line; 7..10 in hand.
        let writes = [
            (10, 0x0, 0x100),
            (12, 0x1f_f00, 0x20_100),
            (13, 0x30_000, 0x31_000),
            (15, 0x88_000, 0x88_004),
        ];
        assert_eq!(
            must_land_upto(writes, Some(&[]), false, 10, dest, &more),
            16
        );
        assert_eq!(
            must_land_upto(
                writes[..3].iter().copied(),
                Some(&[]),
                true,
                10,
                dest,
                &more
            ),
            13
        );
        // Nothing in the line: a landing that writes elsewhere holds nothing.
        assert_eq!(
            must_land_upto([], Some(&[(0x40_000, 0x41_000)]), true, 10, dest, &more),
            0
        );
        // A landing that writes the pages (or a page of `more`): all of it.
        assert_eq!(
            must_land_upto([], Some(&[(0x1f_000, 0x1f_001)]), true, 10, dest, &more),
            10
        );
        assert_eq!(
            must_land_upto([], Some(&[(0x8f_000, 0x90_000)]), true, 10, dest, &more),
            10
        );
        // Not worked out: all of it.
        assert_eq!(must_land_upto([], None, true, 10, dest, &more), 10);
        // Not landing: the hand is not looked at.
        assert_eq!(must_land_upto([], None, false, 10, dest, &more), 0);
        // Half open.
        assert_eq!(
            must_land_upto(
                [(11, 0x20_000, 0x21_000), (11, 0x0, 0x10_000)],
                None,
                false,
                10,
                dest,
                &more
            ),
            0
        );
    }

    /// Items sent after the check do not move what the remap waits for:
    /// it goes once the items up to the last touching one at the check have
    /// landed.
    #[test]
    fn items_sent_after_the_check_are_waited_for_only_when_they_may_come_first() {
        // Under `1` the old live rule (which sees later items join) decides
        // when the remap's own queue has submissions in our line, or a wait
        // in it, or a pool page is in very many views, or there is no relay;
        // in that order. `0` and `count` are always the old rule.
        assert_eq!(class_of(true, true, true, false, true), Class::OwnRuns);
        assert_eq!(class_of(false, true, true, false, false), Class::OwnWait);
        assert_eq!(class_of(false, false, true, false, true), Class::ManyViews);
        assert_eq!(class_of(false, false, false, false, true), Class::NoRelay);
        assert_eq!(class_of(false, false, false, true, true), Class::Touching);
        assert_eq!(class_of(false, false, false, true, false), Class::Free);
        for class in [
            Class::OwnRuns,
            Class::OwnWait,
            Class::ManyViews,
            Class::NoRelay,
        ] {
            assert!(class.falls_back());
            assert_eq!(rule_for(Mode::Touching, class), Mode::Old);
        }
        for class in [Class::Touching, Class::Free] {
            assert!(!class.falls_back());
            assert_eq!(rule_for(Mode::Touching, class), Mode::Touching);
        }
        for class in [Class::OwnRuns, Class::Free] {
            assert_eq!(rule_for(Mode::Old, class), Mode::Old);
            assert_eq!(rule_for(Mode::Count, class), Mode::Count);
        }
        // Only other queues' work in our line (no own submission, no own
        // wait), under `1`: items sent after the check do not hold the remap.
        let dest = (0x5000, 0x6000);
        let mut line = empty_line(vec![
            Late::Write(Written::Value(1).record(0x100, 4)),
            Late::Write(Written::Value(2).record(0x5000, 4)),
            Late::Signal(0x9000, 3),
        ]);
        line.taken = 4;
        line.landed_items = 4;
        let mut hits = Vec::new();
        each_item_write(&line.line, line.taken, |n, a, b| {
            if on_pages(a, b, dest, &[]) {
                hits.push((n, a, b));
            }
        });
        assert_eq!(hits, vec![(5, 0x5000, 0x5004)]);
        let upto = must_land_upto(hits, None, false, line.taken, dest, &[]);
        assert_eq!(upto, 6);
        // A touching write joins later; the first two land (items 4 and 5).
        line.line
            .push(Late::Write(Written::Value(4).record(0x5008, 4)));
        line.line.drain(..2).for_each(drop);
        line.taken += 2;
        line.landed_items = line.taken;
        assert!(
            line.landed_items >= upto,
            "the later write does not hold the remap"
        );
    }

    /// A batch being landed that writes elsewhere holds the remap under the
    /// old rule only.
    #[test]
    fn a_landing_that_does_not_touch_the_pages_is_not_waited_for() {
        let hand = [(0x1000, 0x2000)];
        let s = seen(&[], &[], Some(&hand), true);
        let dest = (0x3000, 0x4000);
        assert!(!remap_must_wait(&s, dest, &[], Mode::Touching));
        assert!(remap_must_wait(&s, dest, &[], Mode::Old));
        assert!(remap_must_wait(&s, dest, &[], Mode::Count));
        assert_eq!(why(&s, dest, &[]), Why::SettlingOnly);
    }

    #[test]
    fn a_landing_that_touches_the_pages_is_waited_for() {
        let hand = [(0x1000, 0x2000), (0x8000, 0x9000)];
        let s = seen(&[], &[], Some(&hand), true);
        for mode in ALL {
            assert!(remap_must_wait(&s, (0x1800, 0x2800), &[], mode));
            assert!(remap_must_wait(&s, (0x7000, 0x8001), &[], mode));
        }
        assert_eq!(why(&s, (0x1800, 0x2800), &[]), Why::Hand);
        let s = seen(&[], &[], Some(&hand), false);
        assert!(!remap_must_wait(&s, (0x1800, 0x2800), &[], Mode::Touching));
    }

    #[test]
    fn a_landing_not_worked_out_is_waited_for() {
        let s = seen(&[], &[], None, true);
        assert!(remap_must_wait(&s, (0x3000, 0x4000), &[], Mode::Touching));
        assert_eq!(why(&s, (0x3000, 0x4000), &[]), Why::HandUnknown);
    }

    #[test]
    fn a_flight_in_the_line_that_touches_the_pages_is_waited_for() {
        let written = [(0x1000, 0x3000)];
        for settling in [false, true] {
            let s = seen(&written, &[], Some(&[]), settling);
            for mode in ALL {
                assert!(remap_must_wait(&s, (0x2000, 0x2001), &[], mode));
            }
            assert_eq!(why(&s, (0x2000, 0x2001), &[]), Why::Line);
        }
        let s = seen(&written, &[], Some(&[]), false);
        for mode in ALL {
            assert!(!remap_must_wait(&s, (0x3000, 0x4000), &[], mode));
        }
        assert_eq!(why(&s, (0x3000, 0x4000), &[]), Why::Free);
    }

    /// The pool pages mapped in, or another address of theirs, written by a
    /// flight in the line or the batch in hand: the new rule waits.
    #[test]
    fn writes_to_the_pool_pages_mapped_in_are_waited_for() {
        let dest = (0x10_0000, 0x11_0000);
        let more = [(0x40_0000, 0x41_0000), (0x90_0000, 0x91_0000)];
        let hand = [(0x90_8000, 0x90_8010)];
        let s = seen(&[], &[], Some(&hand), true);
        assert!(remap_must_wait(&s, dest, &more, Mode::Touching));
        assert_eq!(why(&s, dest, &more), Why::Alias);
        assert_eq!(must_land_upto([], Some(&hand), true, 3, dest, &more), 3);
        let written = [(0x40_0000, 0x40_0004)];
        let s = seen(&written, &[], Some(&[]), false);
        assert!(remap_must_wait(&s, dest, &more, Mode::Touching));
        assert!(!remap_must_wait(&s, dest, &more, Mode::Old));
        assert_eq!(why(&s, dest, &more), Why::Alias);
        assert_eq!(
            must_land_upto(
                [(4, 0x40_0000, 0x40_0004)],
                Some(&[]),
                false,
                3,
                dest,
                &more
            ),
            5
        );
        let s = seen(&[], &[], Some(&[]), true);
        assert!(!remap_must_wait(&s, dest, &more, Mode::Touching));
        assert_eq!(why(&s, dest, &more), Why::SettlingOnly);
    }

    /// A bottom-of-pipe write or a fence value in the line, in the pages:
    /// the new rule waits (the old one only while a batch was landing).
    #[test]
    fn a_waiting_write_or_fence_value_in_the_pages_is_waited_for() {
        let items = [
            Late::Write(Written::Value(1).record(0x5004, 4)),
            Late::Signal(0x7ff8, 3),
        ];
        let waiting = item_writes(&items);
        assert_eq!(waiting, vec![(0x5004, 0x5008), (0x7ff8, 0x8000)]);
        let s = seen(&[], &waiting, Some(&[]), false);
        assert!(remap_must_wait(&s, (0x5000, 0x6000), &[], Mode::Touching));
        assert!(remap_must_wait(&s, (0x7000, 0x8000), &[], Mode::Touching));
        assert!(!remap_must_wait(&s, (0x8000, 0x9000), &[], Mode::Touching));
        assert_eq!(why(&s, (0x5000, 0x6000), &[]), Why::LineWrites);
        assert!(!remap_must_wait(&s, (0x5000, 0x6000), &[], Mode::Old));
        assert!(!remap_must_wait(&s, (0x5000, 0x6000), &[], Mode::Count));
    }

    /// Ranges are half open: pages next to a write do not touch it.
    #[test]
    fn neighbouring_ranges_do_not_touch() {
        let r = [(0x2000, 0x3000)];
        let s = seen(&r, &r, Some(&r), true);
        assert!(!remap_must_wait(&s, (0x1000, 0x2000), &[], Mode::Touching));
        assert!(!remap_must_wait(&s, (0x3000, 0x4000), &[], Mode::Touching));
        assert!(remap_must_wait(&s, (0x2fff, 0x3000), &[], Mode::Touching));
        assert!(remap_must_wait(&s, (0x1000, 0x2001), &[], Mode::Touching));
        assert!(!remap_must_wait(&s, (0x2800, 0x2800), &[], Mode::Touching));
        assert!(!on_pages(
            0x3000,
            0x4000,
            (0x2000, 0x3000),
            &[(0x4000, 0x5000)]
        ));
        assert!(on_pages(
            0x3000,
            0x4001,
            (0x2000, 0x3000),
            &[(0x4000, 0x5000)]
        ));
    }

    /// What a batch writes, from mixed items, joined where they meet.
    #[test]
    fn what_a_batch_writes_is_joined_from_its_items() {
        let items = [
            Late::Signal(0x100, 1),
            Late::Write(Written::Value(2).record(0x108, 8)),
            Late::Write(Written::Value(3).record(0x400, 4)),
            Late::Signal(0x402, 2),
        ];
        assert_eq!(item_writes(&items), vec![(0x100, 0x110), (0x400, 0x40a)]);
        assert!(item_writes(&[]).is_empty());
    }

    /// A flight's shader writes, texture read-backs and buffer read-backs
    /// (kept on the flight, no list lock) are what it writes, under its
    /// number.
    #[test]
    fn what_a_flight_writes_is_numbered_with_it() {
        let items = [
            flight(
                (0x20_0100, 0x20_0200),
                (0x30_0000, 0x30_0040),
                (0x50_0000, 0x50_0100),
            ),
            Late::Write(Written::Value(5).record(0x20_0200, 4)),
        ];
        assert_eq!(
            item_writes(&items),
            vec![
                (0x20_0100, 0x20_0204),
                (0x30_0000, 0x30_0040),
                (0x50_0000, 0x50_0100)
            ]
        );
        let mut seen_writes = Vec::new();
        each_item_write(&items, 7, |n, a, b| seen_writes.push((n, a, b)));
        assert_eq!(
            seen_writes,
            vec![
                (7, 0x20_0100, 0x20_0200),
                (7, 0x30_0000, 0x30_0040),
                (7, 0x50_0000, 0x50_0100),
                (8, 0x20_0200, 0x20_0204)
            ]
        );
        // A buffer read-back alone on the pages holds the remap to the flight.
        assert_eq!(
            must_land_upto(
                seen_writes,
                Some(&[]),
                false,
                7,
                (0x50_0000, 0x51_0000),
                &[]
            ),
            8
        );
    }

    #[test]
    fn inside_counts_nested_entries() {
        assert!(!inside());
        {
            let _a = Inside::enter();
            let _b = Inside::enter();
            assert!(inside());
        }
        assert!(!inside());
    }
}
