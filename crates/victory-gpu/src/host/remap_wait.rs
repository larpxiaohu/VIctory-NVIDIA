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

use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use super::{
    Late, Line, card_steps, join_ranges, join_ranges_in_place, line, line_busy, relay, relay_wait,
    touches,
};

/// Whether the fast page-remap settle path is enabled (`VICTORY_REMAP_FAST=1`;
/// strictly OFF when unset so default behavior is bit-identical to
/// `rel/v2.2-tester`).
#[inline]
pub(crate) fn remap_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REMAP_FAST").is_some_and(|v| v == "1"))
}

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
    if crate::asked_for!("VICTORY_REMAP_WAIT_TOUCHING") || super::relay_hitch_fix() {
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

/// Pure lock-free computation of what `items` may write in title memory,
/// exposed for [`super::relay_worker`] under `VICTORY_RELAY_HITCH_FIX=1` so
/// `Line::hand_written` is populated atomically under `LINE` before releasing
/// the lock (eliminating `Why::HandUnknown` races).
pub(super) fn compute_item_writes(items: &[Late]) -> Vec<(usize, usize)> {
    item_writes(items)
}

/// Zero-allocation version of [`item_writes`] into a recycled buffer `out`
/// (`VICTORY_REMAP_FAST=1`), called atomically inside `LINE` in `relay_worker`
/// so `Why::HandUnknown` never fires.
pub(super) fn fill_item_writes(items: &[Late], out: &mut Vec<(usize, usize)>) {
    out.clear();
    each_item_write(items, 0, |_, a, b| out.push((a, b)));
    join_ranges_in_place(out);
}

/// Whether `[from, to)` touches one of sorted disjoint `ranges`, with an O(1)
/// bounding-box guard for fast non-overlap rejection.
#[inline]
pub(crate) fn touches_fast(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if ranges.is_empty() || from >= to {
        return false;
    }
    if to <= ranges[0].0 || from >= ranges[ranges.len() - 1].1 {
        return false;
    }
    touches(ranges, from, to)
}

/// Whether any interval in sorted disjoint `a` overlaps any interval in sorted
/// disjoint `b`, using an O(1) bounding-box guard and an adaptive binary-search
/// or O(N + M) two-pointer scan with zero allocations.
pub(crate) fn any_touches(a: &[(usize, usize)], b: &[(usize, usize)]) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    if a[0].0 >= b[b.len() - 1].1 || b[0].0 >= a[a.len() - 1].1 {
        return false;
    }
    if b.len() <= 4 && a.len() > 16 {
        return b.iter().any(|&(from, to)| touches(a, from, to));
    }
    if a.len() <= 4 && b.len() > 16 {
        return a.iter().any(|&(from, to)| touches(b, from, to));
    }
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (af, at) = a[i];
        let (bf, bt) = b[j];
        if af < bt && bf < at {
            return true;
        }
        if at <= bt {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

/// Visits every title-memory write range of a single `Late` item. When
/// `include_written` is `false` (already proven disjoint from `Line::written`),
/// skips `flight.back` and `flight.texture_back_ranges`.
#[inline]
fn each_single_item_write(item: &Late, include_written: bool, mut f: impl FnMut(usize, usize)) {
    match item {
        Late::Run(flight) => {
            if include_written {
                for (_, ranges) in &flight.back {
                    for r in ranges {
                        f(r.from, r.to);
                    }
                }
                for &(a, b) in &flight.texture_back_ranges {
                    f(a, b);
                }
            }
            for &(a, b) in &flight.deferred_back_ranges {
                f(a, b);
            }
            for taken in &flight.own {
                card_steps::each_copied(taken, |a, b| f(a, b));
            }
        }
        Late::Write(w) => f(w.at, w.at + w.bytes),
        Late::Signal(at, _) => f(*at, at.saturating_add(FENCE_BYTES)),
    }
}

/// Result of [`evaluate_line_fast`] for a coalesced set of sorted disjoint
/// destination and source/alias ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FastEval {
    /// One past the item number of the latest item that must land (0: none).
    pub upto: u64,
    /// One past the last item in `line` at the check.
    pub end: u64,
    /// Why the remap waits (or does not).
    pub why: Why,
    /// Defensive fallback: `written` or `hand` hit yet `upto <= landed_items`.
    pub widened: bool,
}

/// Zero-allocation exact evaluation of `line` against coalesced sorted disjoint
/// `dests` and `more` (`VICTORY_REMAP_FAST=1`). Scans `line.line` in reverse
/// for early exit on the latest overlapping item and skips `flight.back` +
/// `texture_back_ranges` whenever `line.written` is already disjoint.
pub(crate) fn evaluate_line_fast(
    line: &Line,
    dests: &[(usize, usize)],
    more: &[(usize, usize)],
    many: bool,
) -> FastEval {
    let eff_more: &[(usize, usize)] = if many { &[] } else { more };
    let end = line.taken + line.line.len() as u64;
    let written_dest = any_touches(&line.written, dests);
    let written_more = any_touches(&line.written, eff_more);
    let include_written = written_dest || written_more;

    let mut upto = 0u64;
    let mut line_writes_dest = false;
    let mut line_writes_more = false;

    for (i, item) in line.line.iter().enumerate().rev() {
        let n = line.taken + i as u64;
        let mut hit_dest = false;
        let mut hit_more = false;
        each_single_item_write(item, include_written, |a, b| {
            if !hit_dest && touches_fast(dests, a, b) {
                hit_dest = true;
            } else if !hit_more && !eff_more.is_empty() && touches_fast(eff_more, a, b) {
                hit_more = true;
            }
        });
        if hit_dest {
            upto = upto.max(n + 1);
            line_writes_dest = true;
            break;
        }
        if hit_more {
            upto = upto.max(n + 1);
            line_writes_more = true;
            if written_dest {
                break;
            }
        }
    }

    let hand = if line.settling {
        line.hand_written.as_deref()
    } else {
        None
    };
    let hand_dest = hand.is_some_and(|h| any_touches(h, dests));
    let hand_more = !eff_more.is_empty() && hand.is_some_and(|h| any_touches(h, eff_more));
    if upto == 0 && line.settling && (hand.is_none() || hand_dest || hand_more) {
        upto = line.taken;
    }

    let touching_any = written_dest
        || written_more
        || line_writes_dest
        || line_writes_more
        || (line.settling && (hand.is_none() || hand_dest || hand_more));
    let mut widened = false;
    if touching_any && upto <= line.landed_items {
        widened = true;
        upto = end;
    }

    let why = if written_dest {
        Why::Line
    } else if line_writes_dest {
        Why::LineWrites
    } else if line.settling && hand_dest {
        Why::Hand
    } else if written_more || line_writes_more || (line.settling && hand_more) {
        Why::Alias
    } else if !line.settling {
        Why::Free
    } else if hand.is_none() {
        Why::HandUnknown
    } else {
        Why::SettlingOnly
    };

    FastEval {
        upto,
        end,
        why,
        widened,
    }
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
    if super::relay_hitch_fix() || mode() == Mode::Old {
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

#[derive(Default)]
struct RemapScratch {
    dests: Vec<(usize, usize)>,
    more: Vec<(usize, usize)>,
    elsewhere: Vec<(usize, usize)>,
}

thread_local! {
    static REMAP_SCRATCH: RefCell<RemapScratch> = const {
        RefCell::new(RemapScratch {
            dests: Vec::new(),
            more: Vec::new(),
            elsewhere: Vec::new(),
        })
    };
}

struct ScratchGuard(RemapScratch);

impl ScratchGuard {
    fn take() -> Self {
        let mut s = REMAP_SCRATCH.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        s.dests.clear();
        s.more.clear();
        s.elsewhere.clear();
        Self(s)
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        const CAP_LIMIT: usize = 2048;
        let mut s = std::mem::take(&mut self.0);
        s.dests.clear();
        if s.dests.capacity() > CAP_LIMIT {
            s.dests.shrink_to(CAP_LIMIT);
        }
        s.more.clear();
        if s.more.capacity() > CAP_LIMIT {
            s.more.shrink_to(CAP_LIMIT);
        }
        s.elsewhere.clear();
        if s.elsewhere.capacity() > CAP_LIMIT {
            s.elsewhere.shrink_to(CAP_LIMIT);
        }
        REMAP_SCRATCH.with(|cell| {
            *cell.borrow_mut() = s;
        });
    }
}

/// Coalesced fast remap check (`VICTORY_REMAP_FAST=1`): checks all modified
/// destination sub-ranges and mapped pool sources of a `CopyPageMappingsBatchX`
/// call in a single `remap_holds`, `VIEWS`, and `LINE` pass with zero per-call
/// heap allocations, a lock-free idle fast path, and exact touching-only item
/// sequence waiting.
pub(super) fn before_remap_batch(
    queue: usize,
    batch_count: u64,
    fill_dests: impl FnOnce(&mut Vec<(usize, usize)>),
    fill_sources: impl FnOnce(&mut Vec<(usize, usize)>),
) {
    REMAP_MODE.set(Some(Mode::Touching));
    let st = stats(Mode::Touching);
    st[CHECKED].fetch_add(batch_count, Ordering::Relaxed);

    // Acquire queue ordering state FIRST (AcqRel/Acquire happens-before chain
    // with `LINE_BUSY`'s Release store inside `LINE`).
    let (own_runs, own_wait, any) = crate::queue::remap_holds(queue);
    if any && !own_runs && !own_wait {
        st[OTHER_ONLY].fetch_add(batch_count, Ordering::Relaxed);
    }

    // Lock-free idle fast path: no submissions/waits on our own queue in `LANE`,
    // nothing in `LINE`, and no batch being landed.
    if !own_runs && !own_wait && !line_busy() {
        st[WHY_AT + Why::Free as usize].fetch_add(batch_count, Ordering::Relaxed);
        st[CLASS_AT + Class::Free as usize].fetch_add(batch_count, Ordering::Relaxed);
        return;
    }

    let mut scratch = ScratchGuard::take();
    let many = {
        let s = &mut scratch.0;
        fill_dests(&mut s.dests);
        join_ranges_in_place(&mut s.dests);
        if s.dests.is_empty() {
            st[WHY_AT + Why::Free as usize].fetch_add(batch_count, Ordering::Relaxed);
            st[CLASS_AT + Class::Free as usize].fetch_add(batch_count, Ordering::Relaxed);
            return;
        }

        fill_sources(&mut s.more);
        join_ranges_in_place(&mut s.more);
        let many = !crate::inplace::collect_shown_elsewhere_all(&s.more, &mut s.elsewhere);
        if !many && !s.elsewhere.is_empty() {
            s.more.extend_from_slice(&s.elsewhere);
            join_ranges_in_place(&mut s.more);
        }
        many
    };

    let (eval, class, rule, pending) = {
        let line = line();
        let eval = evaluate_line_fast(&line, &scratch.0.dests, &scratch.0.more, many);
        st[WHY_AT + eval.why as usize].fetch_add(batch_count, Ordering::Relaxed);
        if eval.widened {
            st[WIDENED].fetch_add(1, Ordering::Relaxed);
        }
        let class = class_of(own_runs, own_wait, many, relay(), eval.upto > line.landed_items);
        let rule = rule_for(Mode::Touching, class);
        st[CLASS_AT + class as usize].fetch_add(batch_count, Ordering::Relaxed);
        let pending = match rule {
            Mode::Touching => eval.upto > line.landed_items,
            _ => line.settling || any_touches(&line.written, &scratch.0.dests),
        };
        (eval, class, rule, pending)
    };

    if !pending {
        return;
    }

    super::LATE_STATS[18].fetch_add(1, Ordering::Relaxed);
    let waiting = Instant::now();
    if relay() {
        let waited = relay_wait(super::WHY_REMAP, |line| match rule {
            Mode::Touching => line.landed_items >= eval.upto,
            _ => !line.settling && !any_touches(&line.written, &scratch.0.dests),
        });
        if !waited {
            return;
        }
        let eff_more: &[(usize, usize)] = if many { &[] } else { &scratch.0.more };
        let line = line();
        let mut later = false;
        for (i, item) in line.line.iter().enumerate().rev() {
            let n = line.taken + i as u64;
            if n < eval.end {
                break;
            }
            each_single_item_write(item, true, |a, b| {
                later |= touches_fast(&scratch.0.dests, a, b)
                    || (!eff_more.is_empty() && touches_fast(eff_more, a, b));
            });
            if later {
                break;
            }
        }
        if later {
            st[LATER].fetch_add(1, Ordering::Relaxed);
        }
    } else {
        super::settle_now(super::WHY_SYNC);
    }

    let us = waiting.elapsed().as_micros() as u64;
    st[WAITED].fetch_add(1, Ordering::Relaxed);
    st[WAITED_US].fetch_add(us, Ordering::Relaxed);
    st[CLASS_US + class as usize].fetch_add(us, Ordering::Relaxed);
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
    let mode = if remap_fast() { Mode::Touching } else { mode() };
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
    let st = stats(REMAP_MODE.get().unwrap_or_else(|| {
        if remap_fast() {
            Mode::Touching
        } else {
            mode()
        }
    }));
    st[MAPPING_US].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    st[MAPPING_TAKEN].fetch_add(1, Ordering::Relaxed);
}

/// For the frame-rate line (once a second): the remaps per frame since the
/// last one, a line for each mode that saw any, and one for the switch's mode
/// now under `count` or `1` even with none; each names the mode most remaps
/// of the second ran under, so the two sides of an in-run A/B split apart.
pub(super) fn log(frames: f64) {
    let fast = remap_fast();
    let modes = [
        (Mode::Old, "0"),
        (Mode::Count, "count"),
        (
            Mode::Touching,
            if fast { "1 (VICTORY_REMAP_FAST=1)" } else { "1" },
        ),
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
    let now = if fast { Mode::Touching } else { mode() };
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
            hand_scratch: None,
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
            _hoist_lists: Vec::new(),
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

    fn shared_test_shadow() -> std::sync::Arc<crate::shadow::Shadow> {
        static DATA: [u8; 0x1000] = [0u8; 0x1000];
        crate::shadow::Shadow::unbacked(
            0x1000,
            DATA.as_ptr() as *mut u8,
            DATA.len() as u64,
            false,
        )
    }

    fn test_flight(
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        fence: u64,
        back: &[(usize, usize)],
        texture: &[(usize, usize)],
        buffer: &[(usize, usize)],
    ) -> Late {
        let back_vec = if back.is_empty() {
            Vec::new()
        } else {
            vec![(
                shadow.clone(),
                back.iter()
                    .map(|&(a, b)| super::super::DeclRange::unmarked(a, b))
                    .collect(),
            )]
        };
        Late::Run(super::super::Flight {
            number: fence,
            fence,
            lists: Vec::new(),
            order: Vec::new(),
            card: None,
            back: back_vec,
            own: None,
            _hoist_lists: Vec::new(),
            texture_back_ranges: texture.to_vec(),
            deferred_back_ranges: buffer.to_vec(),
        })
    }

    fn populate_line_written(line: &mut Line) {
        line.written.clear();
        for item in &line.line {
            if let Late::Run(f) = item {
                for (_, ranges) in &f.back {
                    for r in ranges {
                        line.written.push((r.from, r.to));
                    }
                }
                line.written.extend_from_slice(&f.texture_back_ranges);
            }
        }
        join_ranges_in_place(&mut line.written);
    }

    #[test]
    fn remap_fast_unset_defaults_off() {
        if std::env::var_os("VICTORY_REMAP_FAST").is_none() {
            assert!(!remap_fast());
        }
    }

    #[test]
    fn join_ranges_in_place_matches_reference_fuzz() {
        let mut g = Lcg(0x5eed_1234);
        let mut buf: Vec<(usize, usize)> = Vec::with_capacity(64);
        let init_ptr = buf.as_ptr();
        for _ in 0..20_000 {
            let n = g.next(16);
            buf.clear();
            let mut input = Vec::with_capacity(n);
            for _ in 0..n {
                let a = g.next(48) * 0x1000;
                let len = g.next(6) * 0x1000;
                // Include empty and inverted ranges too.
                let pair = if g.next(7) == 0 {
                    (a + len, a)
                } else {
                    (a, a + len)
                };
                input.push(pair);
                buf.push(pair);
            }
            let mut reference = Vec::new();
            join_ranges(&mut reference, input);
            join_ranges_in_place(&mut buf);
            assert_eq!(buf, reference);
            // Zero reallocation when capacity already covers input.
            assert_eq!(buf.as_ptr(), init_ptr);
        }
    }

    #[test]
    fn any_touches_and_touches_fast_differential_fuzz() {
        let mut g = Lcg(0xbeef_cafe);
        for iter in 0..30_000 {
            let mut a = Vec::new();
            let mut b = Vec::new();
            let na = if iter % 5 == 0 { g.next(40) } else { g.next(6) };
            let nb = if iter % 7 == 0 { g.next(40) } else { g.next(6) };
            for _ in 0..na {
                let f = g.next(128) * 0x1000;
                a.push((f, f + (1 + g.next(4)) * 0x1000));
            }
            for _ in 0..nb {
                let f = g.next(128) * 0x1000;
                b.push((f, f + (1 + g.next(4)) * 0x1000));
            }
            join_ranges_in_place(&mut a);
            join_ranges_in_place(&mut b);

            let ref_any = b.iter().any(|&(f, t)| touches(&a, f, t));
            assert_eq!(any_touches(&a, &b), ref_any, "iter={iter} a={a:?} b={b:?}");
            assert_eq!(any_touches(&b, &a), ref_any, "symmetric iter={iter}");

            for &(f, t) in &b {
                assert_eq!(touches_fast(&a, f, t), touches(&a, f, t));
            }
            // Boundary half-open checks.
            if let Some(&(f, t)) = a.first() {
                assert!(!touches_fast(&a, f.saturating_sub(0x1000), f));
                assert!(!touches_fast(&a, t, t));
            }
        }
    }

    #[test]
    fn evaluate_line_fast_differential_fuzz_matches_reference() {
        let shadow = shared_test_shadow();
        let mut g = Lcg(0x9999_7777);
        for iter in 0..20_000 {
            let n_items = g.next(8);
            let mut items = Vec::with_capacity(n_items);
            for k in 0..n_items {
                match g.next(5) {
                    0 => {
                        let at = g.next(64) * 0x1000 + g.next(16) * 4;
                        items.push(Late::Write(Written::Value(k as u64).record(at, 4)));
                    }
                    1 => {
                        let at = g.next(64) * 0x1000 + g.next(16) * 8;
                        items.push(Late::Signal(at, k as u64));
                    }
                    _ => {
                        let mut back = Vec::new();
                        for _ in 0..g.next(3) {
                            let f = g.next(64) * 0x1000;
                            back.push((f, f + (1 + g.next(3)) * 0x1000));
                        }
                        let mut tex = Vec::new();
                        if g.next(3) == 0 {
                            let f = g.next(64) * 0x1000;
                            tex.push((f, f + 0x1000));
                        }
                        let mut buf = Vec::new();
                        if g.next(3) == 0 {
                            let f = g.next(64) * 0x1000;
                            buf.push((f, f + 0x40));
                        }
                        items.push(test_flight(&shadow, 10 + k as u64, &back, &tex, &buf));
                    }
                }
            }
            let mut line = empty_line(items);
            line.taken = 10;
            line.landed_items = if g.next(2) == 0 { 10 } else { 7 };
            line.settling = g.next(2) == 1;
            let hand_ranges = g.ranges();
            line.hand_written = match g.next(3) {
                0 => None,
                1 => Some(Vec::new()),
                _ => Some(hand_ranges),
            };
            populate_line_written(&mut line);

            // Single dest (compare directly against reference `must_land_upto` + `why`).
            let from = g.next(70) * 0x1000;
            let dest = (from, from + (1 + g.next(4)) * 0x1000);
            let more = g.ranges();
            let many = g.next(5) == 0;
            let eff_more: &[(usize, usize)] = if many { &[] } else { &more };

            let mut hits: Vec<(u64, usize, usize)> = Vec::new();
            each_item_write(&line.line, line.taken, |n, a, b| {
                if on_pages(a, b, dest, eff_more) {
                    hits.push((n, a, b));
                }
            });
            let mut waiting = Vec::new();
            join_ranges(&mut waiting, hits.iter().map(|&(_, a, b)| (a, b)));
            let seen = seen_in(&line, &waiting);
            let ref_why = why(&seen, dest, eff_more);
            let mut ref_upto = must_land_upto(
                hits,
                seen.hand,
                seen.settling,
                line.taken,
                dest,
                eff_more,
            );
            let mut ref_widened = false;
            if remap_must_wait(&seen, dest, eff_more, Mode::Touching)
                && ref_upto <= line.landed_items
            {
                ref_widened = true;
                ref_upto = line.taken + line.line.len() as u64;
            }

            let eval = evaluate_line_fast(&line, &[dest], &more, many);
            assert_eq!(
                eval.upto, ref_upto,
                "upto mismatch at iter={iter}: eval={eval:?} ref_upto={ref_upto} ref_why={ref_why:?}"
            );
            assert_eq!(
                eval.why, ref_why,
                "why mismatch at iter={iter}: eval={eval:?} ref_why={ref_why:?}"
            );
            assert_eq!(eval.widened, ref_widened, "widened mismatch at iter={iter}");
            assert_eq!(eval.end, line.taken + line.line.len() as u64);
        }
    }

    #[test]
    fn multi_flight_exact_fence_selection_and_non_overlap() {
        let shadow = shared_test_shadow();
        // Build 10 in-flight items numbered 20..30 plus a settling batch (15..20).
        let mut items = Vec::new();
        for i in 0..10usize {
            let base = 0x1000_0000 + i * 0x10_0000;
            let buf_back = if i == 4 {
                vec![(0x4000_0000, 0x4000_0100)]
            } else {
                Vec::new()
            };
            if i == 7 {
                items.push(Late::Write(Written::Value(99).record(0x5000_0000, 8)));
            } else {
                items.push(test_flight(
                    &shadow,
                    20 + i as u64,
                    &[(base, base + 0x2_0000)],
                    &[],
                    &buf_back,
                ));
            }
        }
        let mut line = empty_line(items);
        line.taken = 20;
        line.landed_items = 15;
        line.settling = true;
        // Batch currently landing (15..20) writes 0x0800_0000..0x0804_0000.
        let mut hand_buf = Vec::with_capacity(64);
        let hand_items = [test_flight(
            &shadow,
            19,
            &[(0x0800_0000, 0x0804_0000)],
            &[],
            &[],
        )];
        fill_item_writes(&hand_items, &mut hand_buf);
        let hand_ptr = hand_buf.as_ptr();
        line.hand_written = Some(hand_buf);
        populate_line_written(&mut line);

        // 1. Disjoint tiled-texture remap during active landing -> SettlingOnly, upto == 0 (NO WAIT!).
        let eval_disjoint = evaluate_line_fast(
            &line,
            &[(0x9000_0000, 0x9010_0000)],
            &[(0x8000_0000, 0x8004_0000)],
            false,
        );
        assert_eq!(eval_disjoint.upto, 0);
        assert_eq!(eval_disjoint.why, Why::SettlingOnly);

        // 2. Remap overlapping ONLY flight #22 (index 2) -> upto == 23 (ignores flights 23..29!).
        let eval_f22 = evaluate_line_fast(&line, &[(0x1020_0000, 0x1021_0000)], &[], false);
        assert_eq!(eval_f22.upto, 23);
        assert_eq!(eval_f22.why, Why::Line);

        // 3. Remap overlapping ONLY the landing batch `hand` (15..20) -> upto == 20 (ignores 20..29!).
        let eval_hand = evaluate_line_fast(&line, &[(0x0801_0000, 0x0802_0000)], &[], false);
        assert_eq!(eval_hand.upto, 20);
        assert_eq!(eval_hand.why, Why::Hand);

        // 4. Remap overlapping flight #24 (deferred readback) AND #27 (Late::Write) -> upto == 28.
        let eval_lw = evaluate_line_fast(
            &line,
            &[(0x4000_0000, 0x4001_0000), (0x5000_0000, 0x5001_0000)],
            &[],
            false,
        );
        assert_eq!(eval_lw.upto, 28);
        assert_eq!(eval_lw.why, Why::LineWrites);

        // 5. Remap whose source/alias touches flight #26 -> upto == 27, Why::Alias.
        let eval_alias = evaluate_line_fast(
            &line,
            &[(0x9000_0000, 0x9001_0000)],
            &[(0x1060_0000, 0x1061_0000)],
            false,
        );
        assert_eq!(eval_alias.upto, 27);
        assert_eq!(eval_alias.why, Why::Alias);

        // 6. Recycling `hand_written` into `hand_scratch` and re-filling avoids heap reallocation.
        let mut recycled = line.hand_written.take().unwrap();
        fill_item_writes(&hand_items, &mut recycled);
        assert_eq!(recycled.as_ptr(), hand_ptr);
        assert_eq!(recycled, vec![(0x0800_0000, 0x0804_0000)]);
    }

    #[test]
    fn already_landed_and_zero_alloc_landable_fast_path() {
        let shadow = shared_test_shadow();
        // Verify zero-alloc `relay_worker` landable scan matches `super::super::landable`.
        let items = vec![
            test_flight(&shadow, 10, &[], &[], &[]),
            Late::Write(Written::Value(1).record(0x1000, 4)),
            test_flight(&shadow, 12, &[], &[], &[]),
            Late::Signal(0x2000, 5),
            test_flight(&shadow, 15, &[], &[], &[]),
        ];
        let fences: Vec<Option<u64>> = items
            .iter()
            .map(|l| match l {
                Late::Run(f) => Some(f.fence),
                _ => None,
            })
            .collect();
        for completed in [0u64, 9, 10, 11, 12, 14, 15, 100, u64::MAX] {
            let fast_n = items
                .iter()
                .position(|l| matches!(l, Late::Run(f) if f.fence > completed))
                .unwrap_or(items.len());
            assert_eq!(
                fast_n,
                super::super::landable(&fences, completed),
                "completed={completed}"
            );
        }

        // Verify already-landed flights satisfy `upto <= landed_items` with zero wait.
        let mut line = empty_line(Vec::new());
        line.taken = 25;
        line.landed_items = 25;
        line.settling = false;
        let eval = evaluate_line_fast(&line, &[(0x1000_0000, 0x1004_0000)], &[], false);
        assert_eq!(eval.upto, 0);
        assert_eq!(eval.why, Why::Free);
        assert!(eval.upto <= line.landed_items);
    }

    #[test]
    fn coalesced_batch_remaps_and_skip_ranges() {
        use crate::queue::{PageBatch, PageRange, collect_remap_dests, collect_remap_sources};

        let pool = 0x2000_0000u64;
        let pool_pages = 32u32;
        // Batch 1: map 2 pages from pool[0..2], SKIP 1024 pages (64 MiB hole!), unmap 1 page.
        let r1 = [
            PageRange { kind: 0, start: 0, count: 2 },
            PageRange { kind: 3, start: 0, count: 1024 },
            PageRange { kind: 2, start: 0, count: 1 },
        ];
        // Batch 2: constant pool[5] across 3 pages + out-of-bounds invalid range + zero-count range.
        let r2 = [
            PageRange { kind: 1, start: 5, count: 3 },
            PageRange { kind: 0, start: 30, count: 8 }, // out of bounds (>32), ignored
            PageRange { kind: 1, start: 1, count: 0 },  // zero count, ignored
        ];
        // Batch 3: pure SKIP batch (modifies nothing).
        let r3 = [PageRange { kind: 3, start: 0, count: 16 }];

        let b1_dest = 0x5000_0000u64;
        let b2_dest = 0x6000_0000u64;
        let batches = [
            PageBatch { destination: b1_dest, count: r1.len() as u32, ranges: r1.as_ptr() },
            PageBatch { destination: b2_dest, count: r2.len() as u32, ranges: r2.as_ptr() },
            PageBatch { destination: 0x7000_0000, count: r3.len() as u32, ranges: r3.as_ptr() },
        ];

        let mut dests = Vec::new();
        let mut sources = Vec::new();
        let non_empty = collect_remap_dests(&batches, pool_pages, &mut dests);
        collect_remap_sources(&batches, pool, pool_pages, &mut sources);
        join_ranges_in_place(&mut dests);
        join_ranges_in_place(&mut sources);

        assert_eq!(non_empty, 2);
        let hole_start = (b1_dest + 2 * PAGE as u64) as usize;
        let hole_end = (b1_dest + 1026 * PAGE as u64) as usize;
        assert_eq!(
            dests,
            vec![
                (b1_dest as usize, hole_start),
                (hole_end, hole_end + PAGE),
                (b2_dest as usize, b2_dest as usize + 3 * PAGE),
            ]
        );
        assert_eq!(
            sources,
            vec![
                (pool as usize, pool as usize + 2 * PAGE),
                (pool as usize + 5 * PAGE, pool as usize + 6 * PAGE),
            ]
        );

        // A flight writing INSIDE the 64 MiB `kind == 3` SKIP hole must NOT trigger a wait!
        let shadow = shared_test_shadow();
        let mut line = empty_line(vec![
            test_flight(&shadow, 30, &[(hole_start + 0x10_0000, hole_start + 0x12_0000)], &[], &[]),
            test_flight(&shadow, 31, &[(0x9000_0000, 0x9001_0000)], &[], &[]),
        ]);
        line.taken = 30;
        line.landed_items = 30;
        populate_line_written(&mut line);

        let eval_hole = evaluate_line_fast(&line, &dests, &sources, false);
        assert_eq!(eval_hole.upto, 0, "write inside SKIP hole must not wait");
        assert_eq!(eval_hole.why, Why::Free);

        // Now add a flight touching Batch 2's destination (item 32): coalesced check selects max upto = 33.
        line.line.push(test_flight(
            &shadow,
            32,
            &[(b2_dest as usize + PAGE, b2_dest as usize + PAGE + 0x100)],
            &[],
            &[],
        ));
        populate_line_written(&mut line);
        let eval_hit = evaluate_line_fast(&line, &dests, &sources, false);
        assert_eq!(eval_hit.upto, 33);
        assert_eq!(eval_hit.why, Why::Line);
    }

    #[test]
    fn collect_shown_elsewhere_all_matches_reference() {
        let section = 0x7f00_0000_0042usize;
        let view_a = 0x5100_0000_0000usize;
        let view_b = 0x5200_0000_0000usize;
        let view_c = 0x5300_0000_0000usize;

        crate::inplace::title_memory_view(view_a, 2 * PAGE, section, 0);
        crate::inplace::title_memory_view(view_b, PAGE, section, 0);
        crate::inplace::title_memory_view(view_c, PAGE, section, PAGE as u64);

        let query = [(view_a, view_a + 2 * PAGE)];
        let mut fast_out = Vec::new();
        assert!(crate::inplace::collect_shown_elsewhere_all(&query, &mut fast_out));
        join_ranges_in_place(&mut fast_out);

        let mut ref_out = Vec::new();
        for &(a, b) in &query {
            for (_, others) in crate::inplace::shown_elsewhere_all(a, b).unwrap() {
                ref_out.extend(others.into_iter().map(|at| (at, at + PAGE)));
            }
        }
        join_ranges_in_place(&mut ref_out);

        crate::inplace::views_gone(view_a, 2 * PAGE);
        crate::inplace::views_gone(view_b, PAGE);
        crate::inplace::views_gone(view_c, PAGE);

        assert_eq!(fast_out, ref_out);
        assert_eq!(
            fast_out,
            vec![(view_b, view_b + PAGE), (view_c, view_c + PAGE)]
        );
    }

    #[test]
    fn scratch_guard_reuses_and_bounds_capacity() {
        // Warm up with small buffer -> zero reallocation across repeated takes.
        {
            let mut g = ScratchGuard::take();
            g.0.dests.reserve(64);
            g.0.dests.push((0x1000, 0x2000));
        }
        let ptr1 = {
            let mut g = ScratchGuard::take();
            g.0.dests.push((0x3000, 0x4000));
            g.0.dests.as_ptr()
        };
        let ptr2 = {
            let mut g = ScratchGuard::take();
            assert!(g.0.dests.is_empty());
            g.0.dests.push((0x5000, 0x6000));
            g.0.dests.as_ptr()
        };
        assert_eq!(ptr1, ptr2);

        // Oversized spike shrinks back to <= 2048 on Drop so memory never bloats.
        {
            let mut g = ScratchGuard::take();
            g.0.dests.resize(8192, (0x1000, 0x2000));
        }
        {
            let g = ScratchGuard::take();
            assert!(g.0.dests.capacity() <= 2048);
        }
    }

    /// Release microbenchmark modeling BOAT burst streaming: 68 remaps/frame x
    /// 1,000 frames with 18 in-flight submissions (32 shader UAV ranges each +
    /// BoP writes + fence signals) and an active unrelated landing batch.
    #[test]
    fn bench_remap_fast_cpu() {
        let shadow = shared_test_shadow();
        let mut items = Vec::with_capacity(54);
        for f in 0..18usize {
            let mut back = Vec::with_capacity(32);
            for r in 0..32usize {
                let addr = 0x1000_0000 + f * 0x40_0000 + r * 0x1_0000;
                back.push((addr, addr + 0x4000));
            }
            items.push(test_flight(&shadow, 100 + f as u64, &back, &[], &[]));
            items.push(Late::Write(
                Written::Value(f as u64).record(0x0200_0000 + f * 0x100, 8),
            ));
            items.push(Late::Signal(0x0300_0000 + f * 0x100, f as u64));
        }
        let mut line = empty_line(items);
        line.taken = 100;
        line.landed_items = 90;
        line.settling = true;
        let hand_items = [test_flight(
            &shadow,
            99,
            &[(0x0800_0000, 0x0810_0000)],
            &[],
            &[],
        )];
        let mut hand = Vec::new();
        fill_item_writes(&hand_items, &mut hand);
        line.hand_written = Some(hand);
        populate_line_written(&mut line);

        // 68 remaps per frame (grouped into 17 CopyPageMappingsBatchX calls of 4 batches each)
        // in the disjoint tiled texture virtual heap (0x4000_0000+).
        let frames = 500usize;
        let batches_per_call = 4usize;
        let calls_per_frame = 17usize;
        let remaps_per_frame = batches_per_call * calls_per_frame;
        let dest_calls: Vec<Vec<(usize, usize)>> = (0..calls_per_frame)
            .map(|c| {
                (0..batches_per_call)
                    .map(|b| {
                        let base = 0x4000_0000 + (c * batches_per_call + b) * 0x20_0000;
                        (base, base + 0x4_0000)
                    })
                    .collect()
            })
            .collect();
        let src_calls: Vec<Vec<(usize, usize)>> = (0..calls_per_frame)
            .map(|c| {
                (0..batches_per_call)
                    .map(|b| {
                        let base = 0x6000_0000 + (c * batches_per_call + b) * 0x10_0000;
                        (base, base + 0x2_0000)
                    })
                    .collect()
            })
            .collect();

        // 1. Legacy per-batch Count/Touching evaluation (hits + waiting + join_ranges + must_land_upto + why).
        let t_old = Instant::now();
        let mut old_stalls = 0u64;
        let mut old_checksum = 0u64;
        for _ in 0..frames {
            for (dests, srcs) in dest_calls.iter().zip(&src_calls) {
                for (&dest, &src) in dests.iter().zip(srcs) {
                    let more = [src];
                    let mut hits: Vec<(u64, usize, usize)> = Vec::new();
                    each_item_write(&line.line, line.taken, |n, a, b| {
                        if on_pages(a, b, dest, &more) {
                            hits.push((n, a, b));
                        }
                    });
                    let mut waiting = Vec::new();
                    join_ranges(&mut waiting, hits.iter().map(|&(_, a, b)| (a, b)));
                    let s = seen_in(&line, &waiting);
                    let w = why(&s, dest, &more);
                    let upto = must_land_upto(hits, s.hand, s.settling, line.taken, dest, &more);
                    if remap_must_wait(&s, dest, &more, Mode::Count) {
                        old_stalls += 1;
                    }
                    old_checksum = old_checksum.wrapping_add(upto + w as u64);
                }
            }
        }
        let old_us = t_old.elapsed().as_secs_f64() * 1e6;

        // 2. Fast coalesced zero-alloc evaluation (`VICTORY_REMAP_FAST=1`).
        let t_fast = Instant::now();
        let mut fast_stalls = 0u64;
        let mut fast_checksum = 0u64;
        let mut scratch = ScratchGuard::take();
        for _ in 0..frames {
            for (dests, srcs) in dest_calls.iter().zip(&src_calls) {
                scratch.0.dests.clear();
                scratch.0.dests.extend_from_slice(dests);
                join_ranges_in_place(&mut scratch.0.dests);
                scratch.0.more.clear();
                scratch.0.more.extend_from_slice(srcs);
                join_ranges_in_place(&mut scratch.0.more);
                let eval = evaluate_line_fast(&line, &scratch.0.dests, &scratch.0.more, false);
                if eval.upto > line.landed_items {
                    fast_stalls += 1;
                }
                fast_checksum = fast_checksum.wrapping_add(eval.upto + eval.why as u64);
            }
        }
        let fast_us = t_fast.elapsed().as_secs_f64() * 1e6;

        let total_remaps = (frames * remaps_per_frame) as u64;
        assert_eq!(old_stalls, total_remaps);
        assert_eq!(fast_stalls, 0);
        assert_eq!(old_checksum, total_remaps * Why::SettlingOnly as u64);
        assert_eq!(
            fast_checksum,
            (frames * calls_per_frame) as u64 * Why::SettlingOnly as u64
        );

        let old_per_frame_us = old_us / frames as f64;
        let fast_per_frame_us = fast_us / frames as f64;
        let speedup = old_us / fast_us.max(1e-9);
        println!(
            "bench_remap_fast_cpu ({frames} frames x {remaps_per_frame} remaps/f, 18 flights x 32 UAV ranges + active landing):"
        );
        println!(
            "  false SettlingOnly stalls: legacy={old_stalls}/{total_remaps} (100.0%) -> fast={fast_stalls}/{total_remaps} (0.0%)"
        );
        println!(
            "  check CPU: legacy={old_per_frame_us:.2} us/f ({:.1} ns/remap) -> fast={fast_per_frame_us:.2} us/f ({:.1} ns/remap), speedup={speedup:.2}x",
            (old_us * 1000.0) / total_remaps as f64,
            (fast_us * 1000.0) / total_remaps as f64,
        );
    }
}
