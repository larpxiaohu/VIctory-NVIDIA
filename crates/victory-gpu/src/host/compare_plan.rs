//! Write marks, the compare's side: which pieces of a submission's declared
//! ranges the compare after its lists goes over, each piece once, in which
//! mode and of which kind ([`plan`]), kept apart from the ranges fetched
//! where pieces differ (`CardRange`: today's byte spans, unchanged); and the
//! pieces of a copy whose stored hash may not be their bytes
//! ([`crate::shadow::Unsure`]).
//!
//! Why one compare per piece: two declared ranges of a copy may share a
//! piece (the end of one, the start of the next, with bytes between them
//! nobody declared). Compared once per range, with the hash stored (mode
//! 2), the second compare of the piece finds the hash the first stored and
//! says "same", and the second range's bytes of the piece are never
//! fetched. Compared once, every range that holds the piece reads the same
//! result, and each fetches only its own bytes of it.

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use windows::Win32::Graphics::Direct3D12::ID3D12CommandList;

use crate::shadow::Shadow;
use crate::write_marks::{CompareRun, KIND_FULL, KIND_HONOURED, UNSURE_ADDED, UNSURE_COMPARED};

/// A range as [`plan`] takes it: a declared range (its byte span joined
/// with those it overlaps), or one only looked at (`picked`), in pieces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PlanRange {
    /// The caller's number for its copy.
    pub(super) copy: usize,
    pub(super) first: u32,
    pub(super) pieces: u32,
    /// Looked at only (`crate::picked`): never stores its hashes, never
    /// honoured.
    pub(super) picked: bool,
    /// Every range joined into it is marked (`DeclRange::marked`).
    pub(super) marked: bool,
    /// The copy has its stored hashes (`Shadow::card_has_before`): else it
    /// is not compared, and fetched whole.
    pub(super) twin: bool,
}

/// One run of pieces of a copy, each piece of a plan in one run only, all
/// of one mode and kind (`crate::write_marks::CompareRun` without its copy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PlanRun {
    pub(super) copy: usize,
    pub(super) first: u32,
    pub(super) pieces: u32,
    /// Its first piece's dword in the compare's results.
    pub(super) at: u32,
    /// 2 if a declared range that is not only looked at holds a piece and
    /// the submission is flown (sent ahead with the relay), else 1.
    pub(super) mode: u32,
    pub(super) kind: u32,
}

/// What [`plan`] gives.
#[derive(Debug, Default)]
pub(super) struct Planned {
    pub(super) runs: Vec<PlanRun>,
    /// Per range given (same order): its first piece's dword in the
    /// results, and whether it is compared. A compared range's pieces have
    /// the dwords from there on, one after another.
    pub(super) ranges: Vec<(u32, bool)>,
    /// The first dword after the plan's.
    pub(super) end: u32,
}

/// Whether the compare goes over each piece once ([`plan`]) and not once
/// per range ([`plan_apart`], as before marks): `VICTORY_PIECE_JOIN=1`, or
/// on whenever write marks are (`VICTORY_WRITE_MARKS=1`, which need it: a
/// piece's mark is kept by its one compare); else off. Read once.
///
/// On its own it also ends an old race: two ranges sharing a piece (the end
/// of one, the start of the next, with bytes between them nobody declared)
/// were two compares of the piece with no barrier between; in mode 2 the
/// second could find the hash the first stored and say "same", and its
/// range's bytes of the piece were not fetched. Joined, both read the one
/// result: at most more fetches. It may move `crate::picked`'s counts (a
/// looked-at range sharing a piece reads the same result).
pub(super) fn piece_join() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_PIECE_JOIN").is_some_and(|v| v == "1") || victory_shader::emit::write_marks_on()
    })
}

/// The compare as before marks ([`piece_join`] off): a run per range, in
/// the order given, each range compared if it fits in `room` (results from
/// `at` on), mode 2 if `flown` and declared, else 1; every run in full.
pub(super) fn plan_apart(ranges: &[PlanRange], at: u32, room: u32, flown: bool) -> Planned {
    let mut out = Planned {
        runs: Vec::new(),
        ranges: vec![(at, false); ranges.len()],
        end: at,
    };
    for (i, r) in ranges.iter().enumerate() {
        out.ranges[i] = (out.end, false);
        if !r.twin || r.pieces == 0 || u64::from(out.end) + u64::from(r.pieces) > u64::from(room) {
            continue;
        }
        out.ranges[i].1 = true;
        out.runs.push(PlanRun {
            copy: r.copy,
            first: r.first,
            pieces: r.pieces,
            at: out.end,
            mode: if flown && !r.picked { 2 } else { 1 },
            kind: KIND_FULL,
        });
        out.end += r.pieces;
    }
    out
}

/// The compare runs of `ranges`, results from dword `at` on, at most `room`
/// dwords in all (a group of pieces that touch is compared whole or not at
/// all: its ranges are then fetched whole). `flown`: the submission is sent
/// ahead (mode 2 stores the hashes it makes). `honoured(copy)`: the copy's
/// marks may be honoured (`VICTORY_MARKS_HONOUR`, the copy has marks);
/// `unsure(copy, piece)`: the piece's stored hash may not be its bytes.
///
/// A piece is [`KIND_HONOURED`] only if its copy may be honoured, every
/// range that holds it is declared (not looked at) and marked, and it is
/// not unsure; else [`KIND_FULL`].
pub(super) fn plan(
    ranges: &[PlanRange],
    at: u32,
    room: u32,
    flown: bool,
    honoured: impl Fn(usize) -> bool,
    unsure: impl Fn(usize, u32) -> bool,
) -> Planned {
    let mut out = Planned {
        runs: Vec::new(),
        ranges: vec![(at, false); ranges.len()],
        end: at,
    };
    // The copies in the order they come first; their ranges sorted once.
    let fast = super::fast_alloc() || super::submit_v2_copies();
    let mut sorted: Vec<usize> = (0..ranges.len()).filter(|&i| ranges[i].twin && ranges[i].pieces > 0).collect();
    if fast {
        let mut rank: super::ByCopy<usize> =
            std::collections::HashMap::with_capacity_and_hasher(ranges.len().min(64), Default::default());
        for r in ranges {
            let next = rank.len();
            rank.entry(r.copy).or_insert(next);
        }
        sorted.sort_by_key(|&i| (rank[&ranges[i].copy], ranges[i].first, ranges[i].pieces));
    } else {
        let mut rank: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        for r in ranges {
            let next = rank.len();
            rank.entry(r.copy).or_insert(next);
        }
        sorted.sort_by_key(|&i| (rank[&ranges[i].copy], ranges[i].first, ranges[i].pieces));
    }
    let mut declared_buf: Vec<bool> = Vec::new();
    let mut whole_buf: Vec<bool> = Vec::new();
    for mine in sorted.chunk_by(|&a, &b| ranges[a].copy == ranges[b].copy) {
        let copy = ranges[mine[0]].copy;
        let may_honour = honoured(copy);
        let mut i = 0;
        while i < mine.len() {
            // A group: ranges whose pieces overlap or touch.
            let first = ranges[mine[i]].first;
            let mut end = first + ranges[mine[i]].pieces;
            let mut j = i + 1;
            while j < mine.len() && ranges[mine[j]].first <= end {
                end = end.max(ranges[mine[j]].first + ranges[mine[j]].pieces);
                j += 1;
            }
            let group = &mine[i..j];
            i = j;
            let pieces = end - first;
            if u64::from(out.end) + u64::from(pieces) > u64::from(room) {
                continue;
            }
            let base = out.end;
            out.end += pieces;
            // Per piece: a declared range holds it; something forces it
            // whole (looked at, unmarked).
            let (declared, whole): (&mut [bool], &mut [bool]) = if fast {
                declared_buf.clear();
                declared_buf.resize(pieces as usize, false);
                whole_buf.clear();
                whole_buf.resize(pieces as usize, !may_honour);
                (&mut declared_buf, &mut whole_buf)
            } else {
                declared_buf = vec![false; pieces as usize];
                whole_buf = vec![!may_honour; pieces as usize];
                (&mut declared_buf, &mut whole_buf)
            };
            for &g in group {
                let r = &ranges[g];
                out.ranges[g] = (base + (r.first - first), true);
                for p in r.first - first..r.first - first + r.pieces {
                    declared[p as usize] |= !r.picked;
                    whole[p as usize] |= r.picked || !r.marked;
                }
            }
            let piece_of = |p: u32| {
                let mode = if flown && declared[p as usize] { 2 } else { 1 };
                let kind = if whole[p as usize] || unsure(copy, first + p) { KIND_FULL } else { KIND_HONOURED };
                (mode, kind)
            };
            let mut p = 0;
            while p < pieces {
                let (mode, kind) = piece_of(p);
                let mut q = p + 1;
                while q < pieces && piece_of(q) == (mode, kind) {
                    q += 1;
                }
                out.runs.push(PlanRun {
                    copy,
                    first: first + p,
                    pieces: q - p,
                    at: base + p,
                    mode,
                    kind,
                });
                p = q;
            }
        }
    }
    out
}

/// Fast [`plan`] under `VICTORY_COMPARE_FETCH_FAST=1`: reuses thread-local
/// scratch buffers (zero per-submission heap scratch allocations, `ByCopy`
/// hashing instead of SipHash) and takes an O(`group.len()`) uniform-group
/// fast path whenever `copy_unsure_empty(copy)` is true and every range in a
/// touching group agrees on `(!picked, !may_honour || picked || !marked)`.
/// Produces output bit-identical to [`plan`].
pub(super) fn plan_fast(
    ranges: &[PlanRange],
    at: u32,
    room: u32,
    flown: bool,
    honoured: impl Fn(usize) -> bool,
    copy_unsure_empty: impl Fn(usize) -> bool,
    unsure: impl Fn(usize, u32) -> bool,
) -> Planned {
    struct PlanScratch {
        sorted: Vec<usize>,
        rank: super::ByCopy<usize>,
        declared: Vec<bool>,
        whole: Vec<bool>,
    }
    impl Default for PlanScratch {
        fn default() -> Self {
            Self {
                sorted: Vec::new(),
                rank: std::collections::HashMap::with_capacity_and_hasher(64, Default::default()),
                declared: Vec::new(),
                whole: Vec::new(),
            }
        }
    }
    thread_local! {
        static SCRATCH: std::cell::RefCell<PlanScratch> = std::cell::RefCell::new(PlanScratch::default());
    }
    let mut out = Planned {
        runs: Vec::with_capacity(ranges.len()),
        ranges: vec![(at, false); ranges.len()],
        end: at,
    };
    if ranges.is_empty() {
        return out;
    }
    SCRATCH.with_borrow_mut(|s| {
        s.sorted.clear();
        s.rank.clear();
        for (i, r) in ranges.iter().enumerate() {
            let next = s.rank.len();
            s.rank.entry(r.copy).or_insert(next);
            if r.twin && r.pieces > 0 {
                s.sorted.push(i);
            }
        }
        let rank = &s.rank;
        s.sorted.sort_unstable_by_key(|&i| (rank[&ranges[i].copy], ranges[i].first, ranges[i].pieces, i));
        for mine in s.sorted.chunk_by(|&a, &b| ranges[a].copy == ranges[b].copy) {
            let copy = ranges[mine[0]].copy;
            let may_honour = honoured(copy);
            let no_unsure = copy_unsure_empty(copy);
            let mut i = 0;
            while i < mine.len() {
                let first = ranges[mine[i]].first;
                let mut end = first + ranges[mine[i]].pieces;
                let mut j = i + 1;
                while j < mine.len() && ranges[mine[j]].first <= end {
                    end = end.max(ranges[mine[j]].first + ranges[mine[j]].pieces);
                    j += 1;
                }
                let group = &mine[i..j];
                i = j;
                let pieces = end - first;
                if u64::from(out.end) + u64::from(pieces) > u64::from(room) {
                    continue;
                }
                let base = out.end;
                out.end += pieces;
                if no_unsure {
                    let r0 = &ranges[group[0]];
                    let d0 = !r0.picked;
                    let w0 = !may_honour || r0.picked || !r0.marked;
                    let uniform = group.len() == 1
                        || group[1..].iter().all(|&g| {
                            let r = &ranges[g];
                            (!r.picked) == d0 && (!may_honour || r.picked || !r.marked) == w0
                        });
                    if uniform {
                        for &g in group {
                            out.ranges[g] = (base + (ranges[g].first - first), true);
                        }
                        out.runs.push(PlanRun {
                            copy,
                            first,
                            pieces,
                            at: base,
                            mode: if flown && d0 { 2 } else { 1 },
                            kind: if w0 { KIND_FULL } else { KIND_HONOURED },
                        });
                        continue;
                    }
                }
                s.declared.clear();
                s.declared.resize(pieces as usize, false);
                s.whole.clear();
                s.whole.resize(pieces as usize, !may_honour);
                for &g in group {
                    let r = &ranges[g];
                    out.ranges[g] = (base + (r.first - first), true);
                    let p_lo = (r.first - first) as usize;
                    let p_hi = p_lo + r.pieces as usize;
                    if !r.picked {
                        s.declared[p_lo..p_hi].fill(true);
                    }
                    if r.picked || !r.marked {
                        s.whole[p_lo..p_hi].fill(true);
                    }
                }
                let piece_of = |p: u32| {
                    let mode = if flown && s.declared[p as usize] { 2 } else { 1 };
                    let kind = if s.whole[p as usize] || (!no_unsure && unsure(copy, first + p)) {
                        KIND_FULL
                    } else {
                        KIND_HONOURED
                    };
                    (mode, kind)
                };
                let mut p = 0;
                while p < pieces {
                    let (mode, kind) = piece_of(p);
                    let mut q = p + 1;
                    while q < pieces && piece_of(q) == (mode, kind) {
                        q += 1;
                    }
                    out.runs.push(PlanRun {
                        copy,
                        first: first + p,
                        pieces: q - p,
                        at: base + p,
                        mode,
                        kind,
                    });
                    p = q;
                }
            }
        }
        if s.declared.capacity() > 65_536 {
            s.declared = Vec::new();
            s.whole = Vec::new();
        }
    });
    out
}

/// Joins `ranges` into `out` in place, avoiding allocation for `<= 1` range.
fn joined_spans_into(ranges: &[super::DeclRange], out: &mut Vec<super::DeclRange>) {
    out.clear();
    out.extend_from_slice(ranges);
    if out.len() <= 1 {
        return;
    }
    out.sort_unstable();
    let mut w = 0usize;
    for r in 1..out.len() {
        let cur = out[r];
        if cur.from <= out[w].to {
            out[w].to = out[w].to.max(cur.to);
            out[w].marked &= cur.marked;
        } else {
            w += 1;
            out[w] = cur;
        }
    }
    out.truncate(w + 1);
}

/// A copy's declared ranges as they are fetched: each byte once, as the
/// copy-back joins them (ranges that overlap or touch joined, ranges with
/// bytes between them kept apart); a joined range is marked only if every
/// range in it is.
pub(super) fn joined_spans(ranges: &[super::DeclRange]) -> Vec<super::DeclRange> {
    let mut sorted = ranges.to_vec();
    if sorted.len() <= 1 {
        return sorted;
    }
    sorted.sort_unstable();
    let mut w = 0usize;
    for r in 1..sorted.len() {
        let cur = sorted[r];
        if cur.from <= sorted[w].to {
            sorted[w].to = sorted[w].to.max(cur.to);
            sorted[w].marked &= cur.marked;
        } else {
            w += 1;
            sorted[w] = cur;
        }
    }
    sorted.truncate(w + 1);
    sorted
}

/// A submission's compare (`Host::card_record`): the ranges fetched where
/// pieces differ (its declared ranges, joined where they overlap, a joined
/// range marked only if each of its parts is; and those looked at that are
/// compared), the compare's runs, and the first results' dword after them.
/// From dword `at` on, at most `room` in all. `honour`: runs may be
/// [`KIND_HONOURED`] (honouring or CHECK is on, and marks have their
/// buffer); whether the card then skips is the pass's ([`SKIP`]).
/// `rehashed`: whether a range that is not compared has its hashes stored
/// anew behind the lists (mode 0).
///
/// The unsure pieces are kept here, when the plan is made (never when its
/// results are read, which may be after the next plan): a piece of a mode-2
/// run, or of a range hashed anew, is sure again (its stored hash is what
/// its bytes will be); a piece of a declared range neither compared nor
/// hashed anew becomes unsure (its hash may be stale with its mark 0); a
/// mode-1 piece stays what it was.
pub(super) fn card_plan(
    declared: &[super::Declared],
    looked: &[crate::picked::Range],
    at: u32,
    room: u32,
    flown: bool,
    honour: bool,
    rehashed: impl Fn(&super::CardRange) -> bool,
) -> (Vec<super::CardRange>, Vec<CompareRun>, u32) {
    let mut copies: Vec<Arc<Shadow>> = Vec::with_capacity(declared.len());
    let mut places: super::ByCopy<usize> =
        std::collections::HashMap::with_capacity_and_hasher(declared.len(), Default::default());
    let mut copy_of = |shadow: &Arc<Shadow>| {
        *places.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| {
            copies.push(shadow.clone());
            copies.len() - 1
        })
    };
    let mut asked: Vec<PlanRange> = Vec::new();
    let mut fetch: Vec<super::CardRange> = Vec::new();
    for (shadow, ranges) in declared {
        let spans = joined_spans(ranges);
        let twin = shadow.card_has_before();
        let copy = copy_of(shadow);
        for r in spans {
            let Some(span) = shadow.card_span(r.from, r.to) else {
                continue;
            };
            asked.push(PlanRange {
                copy,
                first: span.first,
                pieces: span.pieces,
                picked: false,
                marked: r.marked,
                twin,
            });
            fetch.push(super::CardRange {
                shadow: shadow.clone(),
                declared: (r.from, r.to),
                span,
                at: 0,
                compared: false,
                picked: false,
            });
        }
    }
    for (shadow, from, len) in looked {
        if let Some(span) = shadow.card_span(*from, from + len)
            && shadow.card_has_before()
        {
            asked.push(PlanRange {
                copy: copy_of(shadow),
                first: span.first,
                pieces: span.pieces,
                picked: true,
                marked: false,
                twin: true,
            });
            fetch.push(super::CardRange {
                shadow: shadow.clone(),
                declared: (*from, from + len),
                span,
                at: 0,
                compared: false,
                picked: true,
            });
        }
    }
    let unsure: Vec<Vec<(u32, u32)>> = copies.iter().map(|c| c.unsure.lock().unwrap_or_else(|e| e.into_inner()).runs.clone()).collect();
    let any_unsure = unsure.iter().any(|u| !u.is_empty());
    let planned = if piece_join() {
        plan(
            &asked,
            at,
            room,
            flown,
            |c| honour && copies[c].mark_base().is_some(),
            |c, p| any_unsure && !unsure[c].is_empty() && has(&unsure[c], p),
        )
    } else {
        plan_apart(&asked, at, room, flown)
    };
    for (r, &(at, compared)) in fetch.iter_mut().zip(&planned.ranges) {
        (r.at, r.compared) = (at, compared);
    }
    // Looked at and not compared: nothing to do (as before).
    fetch.retain(|r| !r.picked || r.compared);
    let runs: Vec<CompareRun> = planned
        .runs
        .iter()
        .map(|r| CompareRun {
            shadow: copies[r.copy].clone(),
            first: r.first,
            pieces: r.pieces,
            at: r.at,
            mode: r.mode,
            kind: r.kind,
        })
        .collect();
    for run in runs.iter().filter(|r| r.mode == 2) {
        sure_again(&run.shadow, std::iter::once((run.first, run.pieces)));
    }
    for r in fetch.iter().filter(|r| rehashed(r)) {
        sure_again(&r.shadow, std::iter::once((r.span.first, r.span.pieces)));
    }
    // (A copy without stored hashes has none to be stale: it is hashed
    // whole when it gets them.)
    for r in fetch.iter().filter(|r| !r.picked && !r.compared && !rehashed(r) && r.shadow.card_has_before()) {
        let added = r.shadow.unsure.lock().unwrap_or_else(|e| e.into_inner()).add(r.span.first, r.span.pieces);
        UNSURE_ADDED.fetch_add(added, Relaxed);
    }
    (fetch, runs, planned.end)
}

/// Fast [`card_plan`] under `VICTORY_COMPARE_FETCH_FAST=1`: reuses thread-local
/// scratch buffers, avoids `shadow.unsure.lock()` + `Vec` cloning when global
/// [`crate::shadow::ANY_UNSURE`] is 0, and delegates to [`plan_fast`].
pub(super) fn card_plan_fast(
    declared: &[super::Declared],
    looked: &[crate::picked::Range],
    at: u32,
    room: u32,
    flown: bool,
    honour: bool,
    rehashed: impl Fn(&super::CardRange) -> bool,
) -> (Vec<super::CardRange>, Vec<CompareRun>, u32) {
    struct CardPlanScratch {
        places: super::ByCopy<usize>,
        asked: Vec<PlanRange>,
        spans: Vec<super::DeclRange>,
    }
    impl Default for CardPlanScratch {
        fn default() -> Self {
            Self {
                places: std::collections::HashMap::with_capacity_and_hasher(64, Default::default()),
                asked: Vec::with_capacity(64),
                spans: Vec::with_capacity(32),
            }
        }
    }
    thread_local! {
        static SCRATCH: std::cell::RefCell<CardPlanScratch> = std::cell::RefCell::new(CardPlanScratch::default());
    }
    let mut copies: Vec<Arc<Shadow>> = Vec::with_capacity(declared.len());
    let mut fetch: Vec<super::CardRange> = Vec::with_capacity(declared.len() + looked.len());
    let planned = SCRATCH.with_borrow_mut(|s| {
        s.places.clear();
        s.asked.clear();
        let mut copy_of = |shadow: &Arc<Shadow>| {
            *s.places.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| {
                copies.push(shadow.clone());
                copies.len() - 1
            })
        };
        for (shadow, ranges) in declared {
            let twin = shadow.card_has_before();
            let copy = copy_of(shadow);
            if ranges.len() == 1 {
                let r = ranges[0];
                if let Some(span) = shadow.card_span(r.from, r.to) {
                    s.asked.push(PlanRange {
                        copy,
                        first: span.first,
                        pieces: span.pieces,
                        picked: false,
                        marked: r.marked,
                        twin,
                    });
                    fetch.push(super::CardRange {
                        shadow: shadow.clone(),
                        declared: (r.from, r.to),
                        span,
                        at: 0,
                        compared: false,
                        picked: false,
                    });
                }
            } else if !ranges.is_empty() {
                joined_spans_into(ranges, &mut s.spans);
                for &r in &s.spans {
                    let Some(span) = shadow.card_span(r.from, r.to) else {
                        continue;
                    };
                    s.asked.push(PlanRange {
                        copy,
                        first: span.first,
                        pieces: span.pieces,
                        picked: false,
                        marked: r.marked,
                        twin,
                    });
                    fetch.push(super::CardRange {
                        shadow: shadow.clone(),
                        declared: (r.from, r.to),
                        span,
                        at: 0,
                        compared: false,
                        picked: false,
                    });
                }
            }
        }
        for (shadow, from, len) in looked {
            if let Some(span) = shadow.card_span(*from, from + len)
                && shadow.card_has_before()
            {
                s.asked.push(PlanRange {
                    copy: copy_of(shadow),
                    first: span.first,
                    pieces: span.pieces,
                    picked: true,
                    marked: false,
                    twin: true,
                });
                fetch.push(super::CardRange {
                    shadow: shadow.clone(),
                    declared: (*from, from + len),
                    span,
                    at: 0,
                    compared: false,
                    picked: true,
                });
            }
        }
        if piece_join() {
            let any_unsure = crate::shadow::ANY_UNSURE.load(std::sync::atomic::Ordering::Acquire) != 0;
            if !any_unsure {
                plan_fast(&s.asked, at, room, flown, |c| honour && copies[c].mark_base().is_some(), |_| true, |_, _| false)
            } else {
                let unsure: Vec<Vec<(u32, u32)>> =
                    copies.iter().map(|c| c.unsure.lock().unwrap_or_else(|e| e.into_inner()).runs.clone()).collect();
                plan_fast(
                    &s.asked,
                    at,
                    room,
                    flown,
                    |c| honour && copies[c].mark_base().is_some(),
                    |c| unsure[c].is_empty(),
                    |c, p| has(&unsure[c], p),
                )
            }
        } else {
            plan_apart(&s.asked, at, room, flown)
        }
    });
    for (r, &(at, compared)) in fetch.iter_mut().zip(&planned.ranges) {
        (r.at, r.compared) = (at, compared);
    }
    fetch.retain(|r| !r.picked || r.compared);
    let runs: Vec<CompareRun> = planned
        .runs
        .iter()
        .map(|r| CompareRun {
            shadow: copies[r.copy].clone(),
            first: r.first,
            pieces: r.pieces,
            at: r.at,
            mode: r.mode,
            kind: r.kind,
        })
        .collect();
    if crate::shadow::ANY_UNSURE.load(std::sync::atomic::Ordering::Acquire) != 0 {
        for run in runs.iter().filter(|r| r.mode == 2) {
            sure_again(&run.shadow, std::iter::once((run.first, run.pieces)));
        }
        for r in fetch.iter().filter(|r| rehashed(r)) {
            sure_again(&r.shadow, std::iter::once((r.span.first, r.span.pieces)));
        }
    }
    for r in fetch.iter().filter(|r| !r.picked && !r.compared && !rehashed(r) && r.shadow.card_has_before()) {
        let added = r.shadow.unsure.lock().unwrap_or_else(|e| e.into_inner()).add(r.span.first, r.span.pieces);
        UNSURE_ADDED.fetch_add(added, Relaxed);
    }
    (fetch, runs, planned.end)
}

/// The compare's `kind` bit beside [`KIND_HONOURED`]: honouring is on, an
/// honoured piece whose mark is 0 is not read.
pub(super) const SKIP: u32 = 2;
/// The compare's `kind` bit: CHECK, a state word per piece is written
/// `states_at` above its result (bit 0 written, 1 its mark, 2 changed, 3
/// honoured if honouring were on).
pub(super) const COUNT: u32 = 4;
/// Where the state words are, in dwords above the results (1 MiB; the
/// shader has it as a number).
#[cfg(test)]
const STATES_AT: usize = 1 << 18;

/// The `missed` buffer (`crate::write_marks::MISSED`, its layout) as the
/// card would have written it: counters since the start (wrapping) and a
/// ring; made on the host from the compare's state words, which the card
/// writes with plain stores beside its results (no atomics to PC memory, no
/// list or submission of its own).
static MISSED_SO_FAR: std::sync::Mutex<[u32; crate::write_marks::MISSED]> = std::sync::Mutex::new([0; crate::write_marks::MISSED]);

/// Where the compare's results of `plans` are read (`Host::card_back`, and
/// the relay's): the state words of those counted (CHECK) go into the
/// `missed` counts, which CHECK then reads (`crate::write_marks::check`'s
/// `read_back`). `results`: the results' mapping, with the state words
/// `states_at` dwords above.
///
/// # Safety
/// `results` is the mapping of the compare's results, `2 * states_at`
/// dwords, and the compares of `plans` have run.
pub(super) unsafe fn count_back<'a>(plans: impl Iterator<Item = &'a super::CardPlan>, results: *const u32, states_at: usize) {
    let mut missed = MISSED_SO_FAR.lock().unwrap_or_else(|e| e.into_inner());
    for plan in plans.filter(|p| p.counted) {
        for run in &plan.runs {
            let counted = CountedRun {
                // (Told to count only with a mark base, `Host::card_record`:
                // the state words of the others are an earlier plan's.)
                told: run.shadow.mark_base().is_some(),
                mode: run.mode,
                copy: run.shadow.id() as u32,
                first: run.first,
                pieces: run.pieces,
                at: run.at,
            };
            // SAFETY: the caller's; `run.at + pieces` is within the
            // results' room (`card_plan`), the state words as far above.
            unsafe { count_run(&mut missed, &counted, results, states_at) };
        }
    }
    // SAFETY: MISSED dwords, ours.
    unsafe { crate::write_marks::check::read_back(missed.as_ptr()) };
}

/// What [`count_run`] needs of a compare run.
struct CountedRun {
    /// The compare was told to write its state words (the copy has a mark
    /// base); else they are not read.
    told: bool,
    mode: u32,
    copy: u32,
    first: u32,
    pieces: u32,
    at: u32,
}

/// One run's state words into `missed`.
///
/// # Safety
/// `results` holds `states_at + run.at + run.pieces` dwords.
unsafe fn count_run(missed: &mut [u32; crate::write_marks::MISSED], run: &CountedRun, results: *const u32, states_at: usize) {
    if !run.told {
        return;
    }
    for p in 0..run.pieces {
        // SAFETY: the caller's.
        let state = unsafe { results.add(states_at + (run.at + p) as usize).read_volatile() };
        tally(missed, state, run.mode, run.copy, run.first + p);
    }
}

/// One piece's state word (`COUNT`) into `missed`.
fn tally(missed: &mut [u32; crate::write_marks::MISSED], state: u32, mode: u32, copy: u32, piece: u32) {
    use crate::write_marks::*;
    if state & 1 == 0 {
        return;
    }
    let (mark, changed, honoured) = (state >> 1 & 1 != 0, state >> 2 & 1 != 0, state >> 3 & 1 != 0);
    let mut add = |at: usize| missed[at] = missed[at].wrapping_add(1);
    match (honoured && !mark, mark) {
        (true, _) if changed => add(MISSED_HONOURED),
        (true, _) => add(MISSED_SKIPPABLE),
        (false, true) if changed => add(MISSED_MARKED_CHANGED),
        (false, true) => add(MISSED_MARKED_EQUAL),
        (false, false) => {}
    }
    if mode == 1 && changed {
        add(MISSED_MODE1_SET);
    }
    if !honoured && changed {
        add(MISSED_FULL_CHANGED);
    }
    if honoured && !mark && changed {
        let n = missed[MISSED_RING_AT];
        let entry = MISSED_RING_AT + 1 + (n as usize % MISSED_RING) * MISSED_ENTRY_DWORDS;
        missed[entry..entry + 3].copy_from_slice(&[copy, piece, CAUSE_HONOURED_MISSED]);
        missed[MISSED_RING_AT] = n.wrapping_add(1);
    }
}

/// Before a submission's lists go to the queue: its compare (`check`, the
/// check list) is its last list, only the diagnostics' time-stamp lists
/// after it (two at most), so that no title work is in one
/// `ExecuteCommandLists` call behind it. Why: the compare stores mark 0
/// for pieces it found the same; a shader of the next submission storing 1
/// in the same call, with no barrier between, could be overwritten, and the
/// piece it wrote then skipped when honoured (a lost write).
pub(super) fn check_list_last(lists: &[Option<ID3D12CommandList>], check: Option<&ID3D12CommandList>) {
    let Some(check) = check else {
        return;
    };
    let at = lists.iter().rposition(|l| l.as_ref() == Some(check));
    let after = at.map(|at| lists.len() - 1 - at);
    debug_assert!(
        after.is_some_and(|n| n <= if cfg!(feature = "diagnostics") { 2 } else { 0 }),
        "the compare is not the last list of its submission ({after:?} after it)"
    );
}

/// Pieces `runs` (first, count) of `shadow` have their bytes' hash stored
/// (hashed anew, or compared and stored): no longer unsure.
pub(super) fn sure_again(shadow: &Shadow, runs: impl Iterator<Item = (u32, u32)>) {
    if super::compare_fetch_fast() && crate::shadow::ANY_UNSURE.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let mut unsure = shadow.unsure.lock().unwrap_or_else(|e| e.into_inner());
    if unsure.runs.is_empty() {
        return;
    }
    let removed: u64 = runs.map(|(first, count)| unsure.remove(first, count)).sum();
    UNSURE_COMPARED.fetch_add(removed, Relaxed);
}

/// The skew of `shadow`'s pieces (where it starts in its piece 0), as its
/// spans have it.
pub(super) fn skew_of(shadow: &Shadow) -> u32 {
    shadow.card_run(0, 1).skew
}

impl crate::shadow::Unsure {
    /// Whether piece `piece` is unsure.
    pub(crate) fn has(&self, piece: u32) -> bool {
        has(&self.runs, piece)
    }

    /// Pieces `first..first + count` are unsure; how many were not before.
    pub(crate) fn add(&mut self, first: u32, count: u32) -> u64 {
        let end = u64::from(first) + u64::from(count);
        if count == 0 {
            return 0;
        }
        let before: u64 = self.runs.iter().map(|r| u64::from(r.1)).sum();
        let mut from = u64::from(first);
        let mut to = end;
        let mut kept: Vec<(u32, u32)> = Vec::with_capacity(self.runs.len() + 1);
        let mut placed = false;
        for &(f, n) in &self.runs {
            let (a, e) = (u64::from(f), u64::from(f) + u64::from(n));
            if e < from {
                kept.push((f, n));
            } else if to < a {
                if !placed {
                    kept.push((from as u32, (to - from) as u32));
                    placed = true;
                }
                kept.push((f, n));
            } else {
                // Overlaps or touches: one run.
                from = from.min(a);
                to = to.max(e);
            }
        }
        if !placed {
            kept.push((from as u32, (to - from) as u32));
        }
        self.runs = kept;
        let after: u64 = self.runs.iter().map(|r| u64::from(r.1)).sum();
        let added = after - before;
        if added > 0 {
            crate::shadow::ANY_UNSURE.fetch_add(added, std::sync::atomic::Ordering::Release);
        }
        added
    }

    /// Pieces `first..first + count` are sure again; how many were unsure.
    pub(crate) fn remove(&mut self, first: u32, count: u32) -> u64 {
        if self.runs.is_empty() || count == 0 {
            return 0;
        }
        let (from, to) = (u64::from(first), u64::from(first) + u64::from(count));
        let mut removed = 0u64;
        let mut kept: Vec<(u32, u32)> = Vec::with_capacity(self.runs.len() + 1);
        for &(f, n) in &self.runs {
            let (a, b) = (u64::from(f), u64::from(f) + u64::from(n));
            if b <= from || to <= a {
                kept.push((f, n));
                continue;
            }
            removed += b.min(to) - a.max(from);
            if a < from {
                kept.push((f, (from - a) as u32));
            }
            if to < b {
                kept.push((to as u32, (b - to) as u32));
            }
        }
        self.runs = kept;
        if removed > 0 {
            crate::shadow::ANY_UNSURE.fetch_sub(removed, std::sync::atomic::Ordering::Release);
        }
        removed
    }
}

/// Whether sorted, apart runs `runs` (first, count) hold `piece`.
pub(super) fn has(runs: &[(u32, u32)], piece: u32) -> bool {
    let i = runs.partition_point(|r| r.0 <= piece);
    i > 0 && u64::from(piece) < u64::from(runs[i - 1].0) + u64::from(runs[i - 1].1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shadow::Unsure;

    fn range(copy: usize, first: u32, pieces: u32, marked: bool) -> PlanRange {
        PlanRange {
            copy,
            first,
            pieces,
            picked: false,
            marked,
            twin: true,
        }
    }

    /// Every piece of a compared range is in exactly one run, at the dword
    /// its range says; no run holds a piece of no range; the mode rule.
    fn check(ranges: &[PlanRange], planned: &Planned, flown: bool) {
        for (i, r) in ranges.iter().enumerate() {
            let (at, compared) = planned.ranges[i];
            if !compared {
                continue;
            }
            for p in 0..r.pieces {
                let piece = r.first + p;
                let holding: Vec<&PlanRun> =
                    planned.runs.iter().filter(|run| run.copy == r.copy && (run.first..run.first + run.pieces).contains(&piece)).collect();
                assert_eq!(holding.len(), 1, "range {i} piece {piece}: in {} runs", holding.len());
                let run = holding[0];
                assert_eq!(run.at + (piece - run.first), at + p, "range {i} piece {piece}: its dword");
                let declared = ranges.iter().any(|o| o.copy == r.copy && !o.picked && o.twin && (o.first..o.first + o.pieces).contains(&piece));
                assert_eq!(run.mode, if flown && declared { 2 } else { 1 }, "range {i} piece {piece}: mode");
            }
        }
        for run in &planned.runs {
            for piece in run.first..run.first + run.pieces {
                assert!(
                    ranges.iter().any(|r| r.copy == run.copy && r.twin && (r.first..r.first + r.pieces).contains(&piece)),
                    "piece {piece} of copy {} is in no range",
                    run.copy
                );
            }
        }
        // Dwords: each once.
        let mut dwords: Vec<u32> = planned.runs.iter().flat_map(|r| r.at..r.at + r.pieces).collect();
        let n = dwords.len();
        dwords.sort_unstable();
        dwords.dedup();
        assert_eq!(dwords.len(), n, "a dword given twice");
        assert!(dwords.iter().all(|&d| d < planned.end));
    }

    /// Two ranges sharing a piece: compared once, both read its dword.
    #[test]
    fn a_shared_piece_is_compared_once() {
        let ranges = [range(0, 3, 2, false), range(0, 4, 3, false), range(1, 0, 1, false)];
        let planned = plan(&ranges, 10, 1000, true, |_| false, |_, _| false);
        check(&ranges, &planned, true);
        assert_eq!(planned.runs.iter().map(|r| r.pieces).sum::<u32>(), 5);
        assert_eq!(planned.ranges[0], (10, true));
        assert_eq!(planned.ranges[1], (11, true));
        assert_eq!(planned.ranges[2], (14, true));
        assert_eq!(planned.end, 15);
        assert!(planned.runs.iter().all(|r| r.kind == KIND_FULL && r.mode == 2));
    }

    /// Without the join: a run per range in the order given, as before
    /// marks (a shared piece compared twice, ranges that do not fit left
    /// out one by one, later ones that fit still compared).
    #[test]
    fn apart_is_a_run_per_range_as_before() {
        let mut looked = range(0, 4, 1, true);
        looked.picked = true;
        let mut no_twin = range(1, 0, 2, false);
        no_twin.twin = false;
        let ranges = [range(0, 3, 2, true), range(0, 4, 3, false), no_twin, range(2, 0, 9, false), looked];
        let planned = plan_apart(&ranges, 10, 17, true);
        assert_eq!(planned.ranges, [(10, true), (12, true), (15, false), (15, false), (15, true)]);
        assert_eq!(planned.end, 16);
        let runs: Vec<(usize, u32, u32, u32, u32, u32)> = planned.runs.iter().map(|r| (r.copy, r.first, r.pieces, r.at, r.mode, r.kind)).collect();
        assert_eq!(runs, [(0, 3, 2, 10, 2, KIND_FULL), (0, 4, 3, 12, 2, KIND_FULL), (0, 4, 1, 15, 1, KIND_FULL)]);
    }

    /// Nothing marked, or not honoured: every piece in full (as before
    /// marks), whatever else.
    #[test]
    fn nothing_marked_is_all_full() {
        let ranges = [range(0, 0, 4, false), range(0, 9, 2, true)];
        let planned = plan(&ranges, 0, 1000, false, |_| true, |_, _| false);
        assert!(planned.runs.iter().filter(|r| r.first < 4).all(|r| r.kind == KIND_FULL));
        let planned = plan(&ranges, 0, 1000, false, |_| false, |_, _| false);
        assert!(planned.runs.iter().all(|r| r.kind == KIND_FULL));
        check(&ranges, &planned, false);
    }

    /// Honoured only where every range is marked and the piece is sure.
    #[test]
    fn honoured_needs_every_range_marked_and_sure() {
        // Pieces 0-3 marked; 3-5 unmarked (shares 3); piece 1 unsure.
        let ranges = [range(0, 0, 4, true), range(0, 3, 3, false)];
        let planned = plan(&ranges, 0, 1000, true, |_| true, |_, p| p == 1);
        check(&ranges, &planned, true);
        let kind = |piece: u32| planned.runs.iter().find(|r| (r.first..r.first + r.pieces).contains(&piece)).unwrap().kind;
        assert_eq!([0, 1, 2, 3, 4, 5].map(kind), [KIND_HONOURED, KIND_FULL, KIND_HONOURED, KIND_FULL, KIND_FULL, KIND_FULL]);
    }

    /// Looked-at ranges: mode 1, full; a piece also declared: mode 2.
    #[test]
    fn looked_at_pieces_are_mode_one_and_full() {
        let mut looked = range(0, 5, 2, true);
        looked.picked = true;
        let ranges = [range(0, 0, 6, true), looked];
        let planned = plan(&ranges, 0, 1000, true, |_| true, |_, _| false);
        check(&ranges, &planned, true);
        let run = |piece: u32| *planned.runs.iter().find(|r| (r.first..r.first + r.pieces).contains(&piece)).unwrap();
        assert_eq!((run(4).mode, run(4).kind), (2, KIND_HONOURED));
        assert_eq!((run(5).mode, run(5).kind), (2, KIND_FULL));
        assert_eq!((run(6).mode, run(6).kind), (1, KIND_FULL));
    }

    /// Without room a group is not compared (fetched whole), and later ones
    /// that fit still are; without stored hashes nothing is compared.
    #[test]
    fn room_and_hashes() {
        let mut no_twin = range(2, 0, 3, false);
        no_twin.twin = false;
        let ranges = [range(0, 0, 5, false), range(0, 5, 1, false), range(1, 0, 2, false), no_twin];
        // Copy 0's group is pieces 0-5 (6 dwords: too many), copy 1's fits.
        let planned = plan(&ranges, 0, 4, false, |_| false, |_, _| false);
        check(&ranges, &planned, false);
        assert_eq!(planned.ranges.iter().map(|r| r.1).collect::<Vec<_>>(), [false, false, true, false]);
        assert_eq!(planned.end, 2);
    }

    #[test]
    fn larger_room_drains_then_reuses_slots() {
        use crate::host::{compare_low, compare_plane_bytes, compare_source, retire_compare_plan};
        for setting in [None, Some("0"), Some("bad"), Some("512")] {
            assert_eq!(compare_plane_bytes(setting), 1 << 20);
        }
        assert_eq!(compare_plane_bytes(Some("9000")), 16 << 20);
        let capacity = compare_plane_bytes(Some("1024"));
        assert_eq!(capacity, 2 << 20);
        assert!(compare_source(capacity).starts_with("#define CHECK_BASE 2097152u"));
        let room = (capacity / 4) as u32;
        let mut at = room / 2;
        assert!(!compare_low(u64::from(at) * 4, capacity));
        let ranges = [range(0, 0, room / 2, false)];
        at = plan_apart(&ranges, at, room, true).end;
        assert_eq!(at, room);
        assert!(compare_low(u64::from(at) * 4, capacity));
        let mut out = 2;
        retire_compare_plan(&mut out, &mut at, true);
        assert_eq!(at, room);
        retire_compare_plan(&mut out, &mut at, true);
        assert_eq!(at, 0);
        assert!(!compare_low(u64::from(at) * 4, capacity));
        assert_eq!(plan_apart(&ranges, at, room, true).end, room / 2);
    }

    #[test]
    fn compare_plane_bytes_trims_and_clamps_values() {
        use crate::host::compare_plane_bytes;
        for setting in [
            None,
            Some(""),
            Some("   "),
            Some("bad"),
            Some("-512"),
            Some("1024kb"),
            Some("0"),
            Some("511"),
            Some("512"),
            Some(" 512 \r\n"),
        ] {
            assert_eq!(compare_plane_bytes(setting), 1 << 20, "setting {setting:?}");
        }
        assert_eq!(compare_plane_bytes(Some("1024 ")), 2 << 20);
        assert_eq!(compare_plane_bytes(Some(" 1024")), 2 << 20);
        assert_eq!(compare_plane_bytes(Some("\t2048\r\n")), 4 << 20);
        assert_eq!(compare_plane_bytes(Some("8192")), 16 << 20);
        assert_eq!(compare_plane_bytes(Some(" 8193 ")), 16 << 20);
        assert_eq!(compare_plane_bytes(Some("9000")), 16 << 20);
    }

    #[test]
    fn compare_buffer_allocation_falls_back_to_default_plane_size() {
        use crate::host::{allocate_compare_buffer, compare_source};

        let mut seen = Vec::new();
        let got = allocate_compare_buffer(2 << 20, |size| {
            seen.push(size);
            Some(size)
        });
        assert_eq!(got, Some((2 << 20, 4 << 20)));
        assert_eq!(seen, [4 << 20]);

        let mut seen = Vec::new();
        let got = allocate_compare_buffer(2 << 20, |size| {
            seen.push(size);
            (size <= (2 << 20)).then_some(size)
        });
        assert_eq!(got, Some((1 << 20, 2 << 20)));
        assert_eq!(seen, [4 << 20, 2 << 20]);
        assert!(!compare_source(got.unwrap().0).starts_with("#define CHECK_BASE"));

        let mut seen = Vec::new();
        let got: Option<(u64, u64)> = allocate_compare_buffer(4 << 20, |size| {
            seen.push(size);
            None
        });
        assert_eq!(got, None);
        assert_eq!(seen, [8 << 20, 2 << 20]);

        let mut seen = Vec::new();
        let got: Option<(u64, u64)> = allocate_compare_buffer(1 << 20, |size| {
            seen.push(size);
            None
        });
        assert_eq!(got, None);
        assert_eq!(seen, [2 << 20]);
    }

    /// Random plans: every property of `check`, and no piece of a compared
    /// range left out.
    #[test]
    fn random_plans_compare_each_piece_once() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n) as u32
        };
        for _ in 0..2000 {
            let count = 1 + next(12) as usize;
            let ranges: Vec<PlanRange> = (0..count)
                .map(|_| PlanRange {
                    copy: next(3) as usize,
                    first: next(40),
                    pieces: 1 + next(6),
                    picked: next(5) == 0,
                    marked: next(2) == 0,
                    twin: next(8) != 0,
                })
                .collect();
            let flown = next(2) == 0;
            let room = 5 + next(60);
            let planned = plan(&ranges, 3, room, flown, |c| c != 2, |c, p| (c + p as usize) % 7 == 0);
            check(&ranges, &planned, flown);
            assert!(planned.end <= room.max(3));
            for run in &planned.runs {
                for piece in run.first..run.first + run.pieces {
                    let holders = ranges.iter().filter(|r| r.copy == run.copy && r.twin && (r.first..r.first + r.pieces).contains(&piece));
                    let honoured =
                        run.copy != 2 && (run.copy + piece as usize) % 7 != 0 && holders.clone().all(|r| !r.picked && r.marked);
                    assert_eq!(run.kind, if honoured { KIND_HONOURED } else { KIND_FULL });
                }
            }
        }
    }

    /// The numbers the compare's source has as numbers.
    #[test]
    fn the_compare_source_agrees_with_its_constants() {
        let source = crate::host::CARD_COMPARE;
        let last = victory_shader::emit::MARK_SINK + victory_shader::emit::MARK_SINK_DWORDS - 1;
        assert_eq!(last, victory_shader::emit::MARK_BUFFER_DWORDS - 1);
        assert!(source.contains(&format!("min(mark_base + piece, {last}u)")));
        assert!(source.contains(&format!("#define CHECK_BASE {}u", STATES_AT * 4)));
        assert!(source.contains("num32BitConstants=8") && source.contains("UAV(u2)"));
        assert_eq!((KIND_HONOURED, SKIP, COUNT), (1, 2, 4));
    }

    /// No list sets the compare's root signature but through
    /// `host::bind_compare`, which binds MARKS with it (an unset root view
    /// faults the card).
    #[test]
    fn the_compare_is_bound_only_through_bind_compare() {
        let sources = [
            ("host.rs", include_str!("../host.rs")),
            ("indirect.rs", include_str!("../indirect.rs")),
            ("sender.rs", include_str!("sender.rs")),
            ("upcheck.rs", include_str!("upcheck.rs")),
            ("send.rs", include_str!("send.rs")),
        ];
        for (name, text) in sources {
            for raw in ["SetComputeRootSignature(&work.root", "SetComputeRootSignature(&compare.root", "SetComputeRootSignature(root)"] {
                let n = text.matches(raw).count();
                let allowed = usize::from(name == "host.rs" && raw == "SetComputeRootSignature(root)");
                assert_eq!(n, allowed, "{name}: {raw}");
            }
        }
        let host = include_str!("../host.rs");
        assert_eq!(host.matches("Dispatch(groups, 1, 1)").count(), 1, "the compare's one dispatch");
    }

    /// CHECK's tally of the compare's state words, by cause.
    #[test]
    fn state_words_count_by_cause() {
        use crate::write_marks::*;
        let mut missed = [0u32; MISSED];
        // 13: honoured, mark 0, changed (mode 1): a lost write if honoured.
        tally(&mut missed, 13, 1, 0xC0, 4);
        // 9: honoured, mark 0, same: the gain. 3: marked, same. 5: full,
        // changed. 7: marked, changed, full. 0: not told.
        for (state, mode) in [(9, 2), (9, 1), (3, 2), (5, 2), (7, 1), (0, 1)] {
            tally(&mut missed, state, mode, 0xC0, 5);
        }
        assert_eq!(missed[MISSED_HONOURED], 1);
        assert_eq!(missed[MISSED_SKIPPABLE], 2);
        assert_eq!(missed[MISSED_MARKED_EQUAL], 1);
        assert_eq!(missed[MISSED_MARKED_CHANGED], 1);
        assert_eq!(missed[MISSED_MODE1_SET], 2);
        assert_eq!(missed[MISSED_FULL_CHANGED], 2);
        assert_eq!(missed[MISSED_RING_AT], 1);
        assert_eq!(missed[MISSED_RING_AT + 1..MISSED_RING_AT + 4], [0xC0, 4, CAUSE_HONOURED_MISSED]);
        // The ring wraps.
        for _ in 0..MISSED_RING {
            tally(&mut missed, 13, 2, 1, 9);
        }
        assert_eq!(missed[MISSED_RING_AT] as usize, MISSED_RING + 1);
        assert_eq!(missed[MISSED_RING_AT + 1..MISSED_RING_AT + 4], [1, 9, CAUSE_HONOURED_MISSED]);
    }

    /// A run whose copy has no mark base is not counted: its state words
    /// are what an earlier plan left there (review F1).
    #[test]
    fn runs_not_told_to_count_are_not_read() {
        use crate::write_marks::*;
        let states_at = (crate::host::compare_plane_bytes(Some("1024")) / 4) as usize;
        let mut results = vec![0u32; states_at + 64];
        // An earlier plan's words at dwords 40-41: honoured missed.
        results[states_at + 40] = 13;
        results[states_at + 41] = 13;
        // This plan's copy with marks at dwords 10-11.
        results[states_at + 10] = 9;
        results[states_at + 11] = 3;
        let run = |told, at| CountedRun {
            told,
            mode: 2,
            copy: 7,
            first: 100,
            pieces: 2,
            at,
        };
        let mut missed = [0u32; MISSED];
        // SAFETY: inside `results`.
        unsafe {
            count_run(&mut missed, &run(false, 40), results.as_ptr(), states_at);
            count_run(&mut missed, &run(true, 10), results.as_ptr(), states_at);
        }
        assert_eq!(missed[MISSED_HONOURED], 0);
        assert_eq!((missed[MISSED_SKIPPABLE], missed[MISSED_MARKED_EQUAL]), (1, 1));
        assert_eq!(missed[MISSED_RING_AT], 0);
    }

    /// The fetched spans are today's (overlapping or touching ranges
    /// joined, others apart), and a joined span is marked only if each of
    /// its ranges is.
    #[test]
    fn fetched_spans_join_as_before_and_and_their_marks() {
        use crate::host::DeclRange;
        let r = |from, to, marked| DeclRange { from, to, marked };
        let ranges = [r(50, 60, true), r(0, 10, true), r(10, 20, false), r(30, 40, true), r(35, 45, true), r(5, 8, true), r(70, 80, true)];
        let spans = joined_spans(&ranges);
        assert_eq!(spans, [r(0, 20, false), r(30, 45, true), r(50, 60, true), r(70, 80, true)]);
        // The same spans as before marks, at random.
        let mut seed = 99u64;
        let mut next = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) % n) as usize
        };
        for _ in 0..500 {
            let ranges: Vec<DeclRange> = (0..1 + next(10))
                .map(|_| {
                    let from = next(1000);
                    r(from, from + 1 + next(200), next(3) != 0)
                })
                .collect();
            let mut before: Vec<(usize, usize)> = ranges.iter().map(|r| (r.from, r.to)).collect();
            before.sort_unstable();
            let mut old: Vec<(usize, usize)> = Vec::new();
            for (from, to) in before {
                match old.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => old.push((from, to)),
                }
            }
            let spans = joined_spans(&ranges);
            assert_eq!(spans.iter().map(|s| (s.from, s.to)).collect::<Vec<_>>(), old);
            for s in &spans {
                let inside = ranges.iter().filter(|r| s.from <= r.from && r.to <= s.to);
                assert_eq!(s.marked, inside.clone().all(|r| r.marked));
            }
        }
    }

    #[test]
    fn unsure_adds_and_removes_pieces() {
        let mut u = Unsure::default();
        assert_eq!(u.add(10, 5), 5);
        assert_eq!(u.add(12, 5), 2);
        assert_eq!(u.add(30, 1), 1);
        assert_eq!(u.add(17, 1), 1); // touches: joined
        assert_eq!(u.runs, [(10, 8), (30, 1)]);
        assert!(u.has(10) && u.has(17) && u.has(30));
        assert!(!u.has(9) && !u.has(18) && !u.has(29) && !u.has(31));
        assert_eq!(u.remove(12, 2), 2);
        assert_eq!(u.runs, [(10, 2), (14, 4), (30, 1)]);
        assert_eq!(u.remove(0, 100), 7);
        assert!(u.runs.is_empty());
        assert_eq!(u.add(0, 0), 0);
        assert_eq!(u.add(u32::MAX - 3, 3), 3);
        assert_eq!(u.remove(0, u32::MAX), 3);
        // Random against a plain set.
        let mut seed = 7u64;
        let mut next = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) % n) as u32
        };
        let mut set = std::collections::BTreeSet::new();
        for _ in 0..3000 {
            let (first, count) = (next(200), next(9));
            if next(2) == 0 {
                let new = (first..first + count).filter(|p| set.insert(*p)).count() as u64;
                assert_eq!(u.add(first, count), new);
            } else {
                let gone = (first..first + count).filter(|p| set.remove(p)).count() as u64;
                assert_eq!(u.remove(first, count), gone);
            }
            assert!(u.runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "runs sorted and apart: {:?}", u.runs);
            for p in 0..210 {
                assert_eq!(u.has(p), set.contains(&p));
            }
        }
    }
}
