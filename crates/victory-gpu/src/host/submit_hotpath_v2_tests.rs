//! Differential equivalence tests and release microbenchmarks for
//! `VICTORY_SUBMIT_HOTPATH_V2=1` covering all four submit-thread pillars:
//! 1. `merge_under_writes` (4 KiB dirty subranges, zero-alloc scratch, inline
//!    long-run detection, exact short-run copy).
//! 2. `card_steps` (`cut_for` prefilter, zero-bloat 256-byte `CopyBufferRegion`
//!    coalescing).
//! 3. `copies in the card's memory` + `sender` recording (`joined_fast`/`mt`,
//!    `lay_mt`, `scatter_direct_avx2`, `card_runs_sorted`, `compare_plan::plan`).
//! 4. `asking the write watch` (16-entry cached `copy_spans_v2`, delta
//!    `ask_more`, `writes_stale_parts` on live `MEM_WRITE_WATCH` memory).

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::AtomicI64;
use std::time::Instant;

use super::card_steps::{TestDoes, test_coalesce_fill_places, test_cut_for_prefilter_vs_plan};
use super::compare_plan::{self, PlanRange};
use super::send::{
    test_lay_compare, test_scatter_avx2, test_scatter_baseline, test_scatter_fast, test_short,
};
use super::{
    AddressHash, submit_hotpath_v2, submit_v2_copies, submit_v2_steps, submit_v2_under,
    submit_v2_watch, with_submit_hotpath_v2,
};
use crate::shadow::{
    card_runs_sorted_raw, find_word_runs_into_v2, joined_fast, joined_mt_on,
    test_apply_runs_exact, test_card_runs_baseline, test_dirty_subranges, test_joined_baseline,
    test_reserve_long_runs, test_word_runs,
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

#[test]
fn submit_hotpath_v2_defaults_off_when_unset() {
    // Unless the test harness explicitly set the env var, unset must be OFF.
    if std::env::var_os("VICTORY_SUBMIT_HOTPATH_V2").is_none() {
        assert!(!submit_hotpath_v2());
        assert!(!submit_v2_under());
        assert!(!submit_v2_steps());
        assert!(!submit_v2_copies());
        assert!(!submit_v2_watch());
    }
    with_submit_hotpath_v2(false, || {
        assert!(!submit_hotpath_v2());
        assert!(!submit_v2_under());
        assert!(!submit_v2_steps());
        assert!(!submit_v2_copies());
        assert!(!submit_v2_watch());
        with_submit_hotpath_v2(true, || {
            assert!(submit_hotpath_v2());
            assert!(submit_v2_under());
            assert!(submit_v2_steps());
            assert!(submit_v2_copies());
            assert!(submit_v2_watch());
        });
        assert!(!submit_hotpath_v2());
    });
}

#[test]
fn pillar1_find_word_runs_v2_bit_identical_and_any_long_exact() {
    let mut rng = Rng::new(0x5017_0001);

    // Exhaustive edge lengths including exact 252/256/260B boundaries, AVX2 tails, and unaligned.
    let edge_cases: &[(usize, usize, usize)] = &[
        (0x10000, 0, 0),
        (0x10000, 0, 4),
        (0x10000, 0, 252),
        (0x10000, 0, 256),
        (0x10000, 0, 260),
        (0x10000, 0, 288),
        (0x10000, 0, 512),
        (0x10000, 0, 4096),
        (0x10000, 0, 65536),
        (0x10004, 4, 4096),
        (0x10002, 2, 1024),   // unaligned title_addr & base_off
        (0x10000, 2, 1024),   // aligned title_addr, unaligned base_off
        (0x10000, 0, 4098),   // unaligned len
        (0x10001, 1, 259),    // all unaligned
    ];

    let check_case = |title_addr: usize, base_off: usize, title: &[u8], held_init: &[u8]| {
        let base_rel = test_word_runs(title_addr, title, held_init);
        let mut expected: Vec<(usize, usize)> = Vec::new();
        for (r, m) in base_rel {
            let lo = base_off + r;
            let hi = lo + m;
            match expected.last_mut() {
                Some((_, prev_hi)) if *prev_hi == lo => *prev_hi = hi,
                _ => expected.push((lo, hi)),
            }
        }
        let mut got = Vec::new();
        let any_long = find_word_runs_into_v2(title_addr, title, held_init, base_off, &mut got);
        assert_eq!(
            got, expected,
            "run mismatch for addr={title_addr:#x} base_off={base_off:#x} len={}",
            title.len()
        );

        let actual_has_non_short = got.iter().any(|&(lo, hi)| !test_short(lo, hi - lo));
        if !any_long {
            assert!(
                !actual_has_non_short,
                "any_long=false missed a non-short run! addr={title_addr:#x} base_off={base_off:#x} runs={got:?}"
            );
        }

        // Verify `apply_runs_exact` updates strictly differing runs and touches zero unchanged bytes.
        let mut held_ref = held_init.to_vec();
        let mut bytes_ref = 0u64;
        for &(lo, hi) in &expected {
            let off = lo - base_off;
            let len = hi - lo;
            held_ref[off..off + len].copy_from_slice(&title[off..off + len]);
            bytes_ref += len as u64;
        }
        let mut held_v2 = held_init.to_vec();
        let bytes_v2 = test_apply_runs_exact(title, &mut held_v2, base_off, &got);
        assert_eq!(bytes_v2, bytes_ref);
        assert_eq!(held_v2, held_ref);
    };

    for &(addr, base_off, len) in edge_cases {
        let held = vec![0x5Au8; len];
        // All identical
        check_case(addr, base_off, &held, &held);
        // All different
        let all_diff = vec![0xA5u8; len];
        check_case(addr, base_off, &all_diff, &held);
        // Exact boundary 256-byte run followed by 4-byte gap then 260-byte run
        if len >= 600 {
            let mut mixed = held.clone();
            for b in &mut mixed[0..256] {
                *b ^= 1;
            }
            check_case(addr, base_off, &mixed, &held);
            for b in &mut mixed[256..260] {
                *b ^= 2;
            }
            check_case(addr, base_off, &mixed, &held);
            // Tail crossing 256 bytes across the 256B AVX2 chunk boundary (240..500)
            let mut cross = held.clone();
            for b in &mut cross[240..500] {
                *b ^= 0x33;
            }
            check_case(addr, base_off, &cross, &held);
        }
    }

    // 200 randomized fuzz cases across varied densities and run lengths.
    for case in 0..200 {
        let aligned = case % 5 != 0;
        let len = if aligned {
            (rng.range(2048) + 1) * 4
        } else {
            rng.range(4096) + 1
        };
        let addr = if aligned { 0x1000_0000 + rng.range(1024) * 4 } else { 0x1000_0000 + rng.range(4096) };
        let base_off = if aligned && case % 7 != 0 { rng.range(1024) * 4 } else { rng.range(4096) };
        let mut held = vec![0u8; len];
        for b in &mut held {
            *b = rng.next_u64() as u8;
        }
        let mut title = held.clone();
        let edits = rng.range(40);
        for _ in 0..edits {
            let start = rng.range(len);
            let span = (rng.range(320) + 1).min(len - start);
            for b in &mut title[start..start + span] {
                *b ^= (rng.next_u64() as u8) | 1;
            }
        }
        check_case(addr, base_off, &title, &held);
    }

    // Verify `dirty_subranges` and `reserve_long_runs` exhaustion semantics.
    let (subs, n) = test_dirty_subranges(16, 16 * 65536 + 100, 17 * 65536 - 200, 0b1010_0000_0000_0101);
    assert_eq!(n, 4);
    assert_eq!(subs[0], (16 * 65536 + 100, 16 * 65536 + 4096));
    assert_eq!(subs[3], (16 * 65536 + 15 * 4096, 17 * 65536 - 200));

    let left = AtomicI64::new(5);
    assert!(test_reserve_long_runs(&left, 0));
    assert_eq!(left.load(std::sync::atomic::Ordering::Relaxed), 5);
    assert!(test_reserve_long_runs(&left, 3));
    assert_eq!(left.load(std::sync::atomic::Ordering::Relaxed), 2);
    assert!(!test_reserve_long_runs(&left, 3));
    // Must not subtract or leak on failure.
    assert_eq!(left.load(std::sync::atomic::Ordering::Relaxed), 2);
    assert!(test_reserve_long_runs(&left, 2));
    assert_eq!(left.load(std::sync::atomic::Ordering::Relaxed), 0);
}

#[test]
fn pillar2_cut_for_prefilter_never_misses_behind_placed() {
    let mut rng = Rng::new(0x5017_0002);

    // Explicit cases: disjoint placed copy + fills must reject (`false`).
    let disjoint = vec![
        TestDoes::Placed { dst: 0x10_0000, src: 0x20_0000, len: 0x1000 },
        TestDoes::Fill { src: 0x30_0000, len: 256, asked: true, to: true },
        TestDoes::Copy { dst: 0x40_0000, src: 0x50_0000, len: 512, asked: false },
    ];
    assert_eq!(test_cut_for_prefilter_vs_plan(&disjoint), (false, false));

    // A `Run` step returns a different error ("a step of ours runs"), never `BEHIND_PLACED`.
    let with_run = vec![
        TestDoes::Placed { dst: 0x10_0000, src: 0x20_0000, len: 0x1000 },
        TestDoes::Run,
    ];
    assert_eq!(test_cut_for_prefilter_vs_plan(&with_run), (false, false));

    // Fill reading placed dst must pass prefilter (`true`) and trigger `BEHIND_PLACED`.
    let fill_behind = vec![
        TestDoes::Placed { dst: 0x10_0000, src: 0x20_0000, len: 0x1000 },
        TestDoes::Fill { src: 0x10_0400, len: 256, asked: true, to: true },
    ];
    assert_eq!(test_cut_for_prefilter_vs_plan(&fill_behind), (true, true));

    // Copy writing placed src after placed copy must pass prefilter (`true`).
    let copy_overwrites_src = vec![
        TestDoes::Placed { dst: 0x10_0000, src: 0x20_0000, len: 0x1000 },
        TestDoes::Copy { dst: 0x20_0800, src: 0x30_0000, len: 256, asked: true },
    ];
    assert_eq!(test_cut_for_prefilter_vs_plan(&copy_overwrites_src), (true, true));

    // 500 randomized step sequences (including >16 placed copies to exercise spill Vec).
    let mut rejected = 0usize;
    let mut caught = 0usize;
    for case in 0..500 {
        let n = 4 + rng.range(48);
        let n_placed_cap = if case % 20 == 0 { 22 } else { 4 };
        let mut placed_count = 0usize;
        let mut seq = Vec::with_capacity(n);
        for _ in 0..n {
            let kind = rng.range(10);
            let base = 0x1000_0000 + rng.range(32) * 0x1000;
            let len = if rng.range(12) == 0 { 0 } else { (rng.range(8) + 1) * 256 };
            match kind {
                0 if placed_count < n_placed_cap => {
                    let src = 0x1000_0000 + rng.range(32) * 0x1000;
                    seq.push(TestDoes::Placed { dst: base, src, len });
                    placed_count += 1;
                }
                1..=5 => {
                    seq.push(TestDoes::Fill {
                        src: base,
                        len,
                        asked: rng.range(3) == 0,
                        to: true,
                    });
                }
                6..=8 => {
                    let src = 0x1000_0000 + rng.range(32) * 0x1000;
                    seq.push(TestDoes::Copy {
                        dst: base,
                        src,
                        len,
                        asked: rng.range(4) == 0,
                    });
                }
                _ => {
                    seq.push(TestDoes::Read {
                        from: base,
                        to: base + len,
                        asked: false,
                    });
                }
            }
        }
        let (prefilter, plan_behind) = test_cut_for_prefilter_vs_plan(&seq);
        if plan_behind {
            assert!(
                prefilter,
                "cut_for prefilter false negative on fuzz case {case}!"
            );
            caught += 1;
        } else if !prefilter {
            rejected += 1;
        }
    }
    assert!(caught > 0 && rejected > 0, "fuzz should exercise both paths: caught={caught} rejected={rejected}");
}

#[test]
fn pillar2_coalesce_fill_places_bit_identical_and_zero_bloat() {
    let mut rng = Rng::new(0x5017_0003);

    // Deterministic CB ring test: 16 consecutive 256B-aligned CBs collapse into 1 CopyRun!
    let cb_places: Vec<(u32, usize, usize)> = (0..16).map(|i| (0, 0x1000 + i * 256, 128 + (i % 3) * 32)).collect();
    let cb_ops: Vec<u32> = (0..16).map(|i| i as u32).collect();
    let (places, ops, runs, unmerged_end, coalesced_end) = test_coalesce_fill_places(&cb_places, &cb_ops);
    assert_eq!(runs.len(), 1, "16 consecutive 256B CBs must coalesce into 1 CopyBufferRegion");
    assert!(coalesced_end <= unmerged_end);
    assert_eq!(places.len(), 16);
    assert_eq!(ops.len(), 16);

    // 250 randomized multi-shadow tests with full byte-by-byte simulated CopyBufferRegion check.
    let shadow_size: usize = 64 * 1024;
    let shadows: Vec<Vec<u8>> = (0usize..4)
        .map(|s| {
            (0usize..shadow_size)
                .map(|i| ((i.wrapping_mul(31) ^ (s * 97 + 13)) & 0xFF) as u8)
                .collect()
        })
        .collect();

    for case in 0..250 {
        let n_places = 1 + rng.range(80);
        let mut raw_places = Vec::with_capacity(n_places);
        for _ in 0..n_places {
            let shadow = rng.range(shadows.len()) as u32;
            // Mix 256B-aligned, 64B-aligned, and arbitrary offsets.
            let src = match rng.range(4) {
                0..=1 => rng.range(64) * 256,
                2 => rng.range(64) * 256 + 64,
                _ => rng.range(shadow_size - 1024),
            };
            let len = (rng.range(16) + 1) * 32;
            let len = len.min(shadow_size - src);
            raw_places.push((shadow, src, len));
        }
        let n_ops = n_places + rng.range(n_places + 1);
        let op_indices: Vec<u32> = (0..n_ops).map(|_| rng.range(n_places) as u32).collect();

        let (places, ops, runs, unmerged_end, coalesced_end) =
            test_coalesce_fill_places(&raw_places, &op_indices);

        // Zero-bloat invariant: coalesced staging never exceeds unmerged staging!
        assert!(
            coalesced_end <= unmerged_end,
            "case {case}: coalesced_end={coalesced_end} > unmerged_end={unmerged_end}"
        );
        assert!(coalesced_end.is_multiple_of(256));

        // Simulate GPU CopyBufferRegion into `between_coalesced`.
        let mut between = vec![0xCCu8; coalesced_end as usize];
        for r in &runs {
            assert!(r.at.is_multiple_of(256));
            let s_mem = &shadows[r.shadow as usize];
            let dst = r.at as usize;
            let len = r.len as usize;
            between[dst..dst + len].copy_from_slice(&s_mem[r.src..r.src + len]);
        }

        // Verify every single op reads the exact expected bytes at a 256B-aligned offset!
        for (op_idx, &(p_idx, op_at)) in ops.iter().enumerate() {
            assert_eq!(p_idx, op_indices[op_idx]);
            let (sh, src, len, p_at) = places[p_idx as usize];
            assert_eq!(u64::from(op_at), p_at);
            assert!(p_at.is_multiple_of(256), "CBV offset must remain 256B aligned");
            let expected = &shadows[sh as usize][src..src + len];
            let actual = &between[p_at as usize..p_at as usize + len];
            assert_eq!(actual, expected, "byte mismatch at case {case} op {op_idx}");
        }
    }
}

#[test]
fn pillar3_joined_scatter_avx2_lay_and_card_runs_bit_identical() {
    let mut rng = Rng::new(0x5017_0004);

    // 1) joined_fast / joined_mt vs baseline joined (including zero-len, unsorted, inverted, large)
    let tricky: Vec<Vec<(usize, usize)>> = vec![
        vec![],
        vec![(10, 10)],
        vec![(10, 20), (10, 10)],
        vec![(10, 10), (10, 20)],
        vec![(10, 10), (10, 10), (10, 15)],
        vec![(10, 20), (20, 30), (25, 25), (30, 40)],
        vec![(50, 60), (10, 20), (15, 25), (10, 10)],
        vec![(10, 5), (10, 20)], // degenerate inverted edge
    ];
    for case in tricky {
        let base = test_joined_baseline(case.clone());
        assert_eq!(joined_fast(case.clone()), base);
        for w in [1, 2, 4] {
            assert_eq!(
                joined_mt_on(case.clone(), w, |n, f| crate::land::test_pool_each(w, n, f)),
                base
            );
        }
    }
    // Large unsorted batch exercising parallel joined_mt_on (>= 16_384).
    let mut large = Vec::with_capacity(20_000);
    for _ in 0..20_000 {
        let a = rng.range(100_000) * 4;
        let len = if rng.range(30) == 0 { 0 } else { (rng.range(16) + 1) * 4 };
        large.push((a, a + len));
    }
    let base_large = test_joined_baseline(large.clone());
    assert_eq!(joined_fast(large.clone()), base_large);
    assert_eq!(
        joined_mt_on(large, 4, |n, f| crate::land::test_pool_each(4, n, f)),
        base_large
    );

    // 2) scatter_direct_avx2 vs scatter_direct_fast vs scalar baseline across ALL lengths 4..=256 + mixed.
    let src_len: usize = 256 * 1024;
    let src: Vec<u8> = (0usize..src_len).map(|i| ((i.wrapping_mul(131) ^ (i >> 5)) & 0xFF) as u8).collect();
    let mut all_short_ranges = Vec::new();
    let mut mixed_ranges = Vec::new();
    let mut cur = 0usize;
    for words in 1..=64 {
        let len = words * 4;
        all_short_ranges.push((cur, cur + len));
        mixed_ranges.push((cur, cur + len));
        cur += len + 4;
        if words % 5 == 0 {
            // Long (>256B), unaligned start, unaligned len (must be skipped when all_short=false)
            mixed_ranges.push((cur, cur + 260));
            mixed_ranges.push((cur + 2, cur + 10));
            mixed_ranges.push((cur + 16, cur + 22));
            cur += 512;
        }
    }
    for (ranges, all_short) in [(&all_short_ranges, true), (&all_short_ranges, false), (&mixed_ranges, false)] {
        let short_words: usize = ranges
            .iter()
            .filter(|&&(a, b)| test_short(a, b - a))
            .map(|&(a, b)| (b - a) / 4)
            .sum();
        let out_bytes = short_words * 8;
        let mut ref_buf = vec![0xEEu8; out_bytes];
        let mut fast_buf = vec![0xDDu8; out_bytes];
        let mut avx2_buf = vec![0xBBu8; out_bytes];
        let n = test_scatter_baseline(&src, ranges, &mut ref_buf);
        assert_eq!(n, short_words);
        test_scatter_fast(&src, ranges, all_short, &mut fast_buf);
        test_scatter_avx2(&src, ranges, all_short, &mut avx2_buf);
        assert_eq!(fast_buf, ref_buf, "scatter_direct_fast mismatch all_short={all_short}");
        assert_eq!(avx2_buf, ref_buf, "scatter_direct_avx2 mismatch all_short={all_short}");
    }

    // 3) lay_mt vs lay (single & multi-chunk)
    let mut dirty_vecs: Vec<Vec<(usize, usize)>> = Vec::new();
    for s in 0..3 {
        let mut v = Vec::new();
        let mut at = s * 16;
        for i in 0..4000 {
            let len = if i % 40 == 0 { 512 } else { ((i % 12) + 1) * 4 };
            v.push((at, at + len));
            at += len + 4;
        }
        dirty_vecs.push(v);
    }
    let slices: Vec<&[(usize, usize)]> = dirty_vecs.iter().map(Vec::as_slice).collect();
    for chunk in [u64::MAX, 8 << 20] {
        let (a_at, b_at, a_rb, b_rb, a_pw, b_pw, _, _, eq) = test_lay_compare(&slices, chunk, 4);
        assert_eq!((b_at, b_rb, b_pw), (a_at, a_rb, a_pw));
        assert!(eq, "lay_mt copies diverged from lay for chunk={chunk}");
    }
    // Multi-chunk boundary stress (256 KiB >= largest part): finer 1024-range
    // pair blocks pack differently across chunk boundaries, while total
    // run bytes and scatter word counts must match identically.
    let (_, _, a_rb, b_rb, a_pw, b_pw, _, _, _) = test_lay_compare(&slices, 256 * 1024, 4);
    assert_eq!((b_rb, b_pw), (a_rb, a_pw));

    // 4) card_runs_sorted_raw vs baseline card_run + joined_piece_runs (with non-zero skew!)
    for &(start, shadow_len) in &[(0x1000_0000usize, 8 << 20), (0x1000_1234usize, 8 << 20), (0x1000_FFF0usize, 1 << 20)] {
        let mut raw = Vec::new();
        let mut at = 0usize;
        while at + 1024 < shadow_len && raw.len() < 4000 {
            let step = match rng.range(5) {
                0 => 4,
                1 => 256,
                2 => 4096,
                3 => 70000,
                _ => 64,
            };
            let len = (rng.range(32) + 1) * 4;
            let end = (at + len).min(shadow_len);
            if at < end {
                raw.push((at, end));
            }
            at = end + step;
        }
        let sorted = joined_fast(raw);
        let expected = test_card_runs_baseline(start, shadow_len, &sorted);
        let got = card_runs_sorted_raw(start, shadow_len, &sorted);
        assert_eq!(got, expected, "card_runs_sorted mismatch at start={start:#x}");
    }
}

#[test]
fn pillar3_compare_plan_v2_bit_identical_to_baseline() {
    let mut rng = Rng::new(0x5017_0005);
    for case in 0..100 {
        let n_copies = 1 + rng.range(10);
        let n_ranges = 1 + rng.range(64);
        let mut ranges = Vec::with_capacity(n_ranges);
        for _ in 0..n_ranges {
            ranges.push(PlanRange {
                copy: rng.range(n_copies),
                first: rng.range(500) as u32,
                pieces: (1 + rng.range(16)) as u32,
                picked: rng.range(5) == 0,
                marked: rng.range(3) != 0,
                twin: rng.range(8) != 0,
            });
        }
        let honoured_mask = rng.next_u64();
        let unsure_piece = (rng.range(500)) as u32;
        let has_unsure = case % 3 == 0;
        let flown = case % 2 == 0;
        let room = 100 + rng.range(600) as u32;

        let base = with_submit_hotpath_v2(false, || {
            compare_plan::plan(
                &ranges,
                16,
                room,
                flown,
                |c| (honoured_mask >> (c & 63)) & 1 != 0,
                |_, p| has_unsure && p == unsure_piece,
            )
        });
        let v2 = with_submit_hotpath_v2(true, || {
            compare_plan::plan(
                &ranges,
                16,
                room,
                flown,
                |c| (honoured_mask >> (c & 63)) & 1 != 0,
                |_, p| has_unsure && p == unsure_piece,
            )
        });
        assert_eq!(v2.end, base.end, "end mismatch case {case}");
        assert_eq!(v2.ranges, base.ranges, "ranges mismatch case {case}");
        assert_eq!(v2.runs, base.runs, "runs mismatch case {case}");
    }
}

#[test]
fn pillar4_copy_spans_v2_cache_matches_hashmap_and_write_watch_live() {
    // 1) Verify the 16-entry direct-mapped cache produces bit-identical span order & bounds
    //    even under heavy collisions and alternating keys.
    let mut rng = Rng::new(0x5017_0006);
    let keys: Vec<usize> = (0..48).map(|i| 0x7FF0_0000_0000usize + i * 256).collect();
    let mut steps = Vec::with_capacity(4000);
    for _ in 0..4000 {
        let key = keys[rng.range(keys.len())];
        let from = rng.range(1 << 20);
        let to = from + 64 + rng.range(4096);
        steps.push((key, from, to));
    }

    // Reference (1-entry cache + AddressHash map, matching `Batch::copy_spans`)
    let mut ref_spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut ref_map: HashMap<usize, usize, BuildHasherDefault<AddressHash>> = HashMap::default();
    let mut last = (0usize, 0usize);
    for &(key, from, to) in &steps {
        let at = if last.0 == key && key != 0 {
            last.1
        } else {
            match ref_map.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                std::collections::hash_map::Entry::Vacant(v) => {
                    let idx = ref_spans.len();
                    v.insert(idx);
                    ref_spans.push((key, from, to));
                    idx
                }
            }
        };
        last = (key, at);
        let s = &mut ref_spans[at];
        (s.1, s.2) = (s.1.min(from), s.2.max(to));
    }

    // V2 (16-entry direct-mapped stack cache, matching `Batch::copy_spans_v2`)
    let mut v2_spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut v2_map: HashMap<usize, usize, BuildHasherDefault<AddressHash>> = HashMap::default();
    let mut cache = [(0usize, 0usize); 16];
    for &(key, from, to) in &steps {
        let slot = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (usize::BITS - 4)) & 15;
        let at = if cache[slot].0 == key && key != 0 {
            cache[slot].1
        } else {
            let at = match v2_map.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                std::collections::hash_map::Entry::Vacant(v) => {
                    let idx = v2_spans.len();
                    v.insert(idx);
                    v2_spans.push((key, from, to));
                    idx
                }
            };
            cache[slot] = (key, at);
            at
        };
        let s = &mut v2_spans[at];
        if from < s.1 {
            s.1 = from;
        }
        if to > s.2 {
            s.2 = to;
        }
    }
    assert_eq!(v2_spans, ref_spans);

    // 2) Live Windows MEM_WRITE_WATCH test verifying `ask_once` + `ask_more` + `writes_stale_parts`
    //    under V2 reports exact dirty 4 KiB sub-pages with zero missed writes.
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    let _serial = crate::watch::one_submission();
    const SIZE: usize = 256 * 1024; // 4 x 64 KiB pages
    // SAFETY: allocating fresh write-watched private pages for test, freed before return.
    let ptr = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            SIZE,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        )
    } as *mut u8;
    assert!(!ptr.is_null(), "VirtualAlloc(MEM_WRITE_WATCH) failed");
    let start = ptr as usize;
    let end = start + SIZE;
    let base = start / 65536;

    // Touch page 0 subpage 0 and page 2 subpages 3 & 15, reset watch, then check V2.
    with_submit_hotpath_v2(true, || {
        // Initial prime & reset
        crate::watch::ask_once(&[(start, end)]);
        let (now0, _) = crate::watch::writes_stale_parts(start, end, base, &[0, 0, 0, 0])
            .expect("covered by ask_once");
        crate::watch::ask_once_end();

        let copied = [now0; 4];
        // Write only page 1 subpage 2 (offset 64K + 8K) and page 3 subpage 11 (offset 192K + 44K).
        // SAFETY: inside allocated `SIZE`.
        unsafe {
            ptr.add(65536 + 2 * 4096 + 16).write_volatile(0x42);
            ptr.add(3 * 65536 + 11 * 4096 + 8).write_volatile(0x99);
        }
        // Ask first half, then delta ask_more for second half!
        crate::watch::ask_once(&[(start, start + 131072)]);
        assert!(crate::watch::ask_more(&[(start + 131072, end)]));
        // Re-asking already-covered range must return false (no redundant ask).
        assert!(!crate::watch::ask_more(&[(start, end)]));

        let (_now1, stale) = crate::watch::writes_stale_parts(start, end, base, &copied)
            .expect("full range covered after ask_once + ask_more");
        crate::watch::ask_once_end();

        assert_eq!(stale.len(), 2, "only 2 of 4 64 KiB pages were dirtied: {stale:?}");
        assert_eq!(stale[0], (base + 1, 1u16 << 2));
        assert_eq!(stale[1], (base + 3, 1u16 << 11));
    });

    // SAFETY: freeing the test allocation.
    unsafe { VirtualFree(ptr.cast(), 0, MEM_RELEASE) };
}

/// Release wall-clock microbenchmark covering all 4 pillars at realistic
/// HEAVY per-frame counts (`bench-v22b-tester-heavy-counts.log`:
/// 450 stale pages / 3 dirty 4 KiB sub-pages per page / ~114k runs;
/// 16 submissions × 139 fills; 122,421 dirty ranges / 483,470 scatter words;
/// 16 submissions × 1,000 alternating refresh spans).
#[test]
fn submit_hotpath_v2_release_microbench() {
    let mut rng = Rng::new(0xB34C_4001);

    // -------------------------------------------------------------------------
    // Pillar 1: merge_under_writes (450 pages/f, 3 dirty 4 KiB sub-pages/page)
    // -------------------------------------------------------------------------
    const PAGES: usize = 450;
    const PAGE_SIZE: usize = 65536;
    const SUB_MASK: u16 = 0b0000_0010_0001_0001; // 3 dirty 4 KiB sub-pages per 64 KiB page
    let held_pages = vec![0x11u8; PAGES * PAGE_SIZE];
    let mut title_pages = held_pages.clone();
    // ~250 small changed dword runs per page (~112,500 runs/frame across 450 pages) inside the 3 dirty 4 KiB sub-pages
    for p in 0..PAGES {
        for &sub in &[0usize, 4, 9] {
            let sub_base = p * PAGE_SIZE + sub * 4096;
            for r in 0..84 {
                let off = sub_base + r * 48;
                let len = 4 + (r % 4) * 4; // 4..16 bytes
                for k in 0..len {
                    title_pages[off + k] ^= 0x5A;
                }
            }
        }
    }

    let iters = 8;
    // Baseline: full 64 KiB compare + per-page Vec alloc/free + goes_as_words scan + copy_from_slice + push_dirty_runs
    let mut base_p1_runs = 0usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        let mut held = held_pages.clone();
        let mut dirty: Vec<(usize, usize)> = Vec::new();
        let mut page_vecs: Vec<Vec<(usize, usize)>> = Vec::with_capacity(PAGES);
        for p in 0..PAGES {
            let lo = p * PAGE_SIZE;
            let t_slice = &title_pages[lo..lo + PAGE_SIZE];
            let h_slice = &mut held[lo..lo + PAGE_SIZE];
            let runs = test_word_runs(0x1000_0000 + lo, t_slice, h_slice);
            let _copies = runs.iter().filter(|&&(r, m)| !test_short(lo + r, m)).count();
            for &(r, m) in &runs {
                h_slice[r..r + m].copy_from_slice(&t_slice[r..r + m]);
            }
            page_vecs.push(runs);
        }
        let total: usize = page_vecs.iter().map(Vec::len).sum();
        dirty.reserve(total);
        for (p, runs) in page_vecs.iter().enumerate() {
            let base_off = p * PAGE_SIZE;
            for &(r, m) in runs {
                let a = base_off + r;
                let b = a + m;
                match dirty.last_mut() {
                    Some(last) if a <= last.1 && b >= last.0 => *last = (last.0.min(a), last.1.max(b)),
                    _ => dirty.push((a, b)),
                }
            }
        }
        base_p1_runs = dirty.len();
        drop(page_vecs);
    }
    let base_p1_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    // V2: 4 KiB dirty_subranges + reused MergeScratch Vecs + find_word_runs_into_v2 (inline any_long) + apply_runs_exact + extend_from_slice
    let mut scratch_runs: Vec<Vec<(usize, usize)>> = (0..PAGES).map(|_| Vec::with_capacity(256)).collect();
    let mut v2_p1_runs = 0usize;
    let t1 = Instant::now();
    for _ in 0..iters {
        let mut held = held_pages.clone();
        let mut dirty: Vec<(usize, usize)> = Vec::new();
        for p in 0..PAGES {
            let lo = p * PAGE_SIZE;
            let hi = lo + PAGE_SIZE;
            let (subs, sub_count) = test_dirty_subranges(p, lo, hi, SUB_MASK);
            let runs = &mut scratch_runs[p];
            runs.clear();
            let mut sub_end = [0usize; 8];
            let mut any_long = false;
            for k in 0..sub_count {
                let (slo, shi) = subs[k];
                any_long |= find_word_runs_into_v2(
                    0x1000_0000 + slo,
                    &title_pages[slo..shi],
                    &held[slo..shi],
                    slo,
                    runs,
                );
                sub_end[k] = runs.len();
            }
            let _copies = if !any_long {
                0usize
            } else {
                runs.iter().filter(|&&(a, b)| !test_short(a, b - a)).count()
            };
            let mut rs = 0usize;
            for k in 0..sub_count {
                let re = sub_end[k];
                if rs < re {
                    let (slo, shi) = subs[k];
                    test_apply_runs_exact(&title_pages[slo..shi], &mut held[slo..shi], slo, &runs[rs..re]);
                }
                rs = re;
            }
        }
        let total: usize = scratch_runs.iter().map(Vec::len).sum();
        dirty.reserve(total);
        for runs in &scratch_runs {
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
        v2_p1_runs = dirty.len();
    }
    let v2_p1_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    assert_eq!(v2_p1_runs, base_p1_runs);

    // -------------------------------------------------------------------------
    // Pillar 2: card_steps coalescing (16 submissions × 139 fills on CB rings)
    // -------------------------------------------------------------------------
    let mut sub_places = Vec::with_capacity(16);
    let mut sub_ops = Vec::with_capacity(16);
    for s in 0..16usize {
        let mut places = Vec::new();
        // 4 CB rings per submission, ~35 unique 256B-aligned CBs each
        for ring in 0..4usize {
            let base = 0x10_0000 + s * 0x10000 + ring * 0x4000;
            for i in 0..35usize {
                places.push((0u32, base + i * 256, 128 + (i % 4) * 32));
            }
        }
        let ops: Vec<u32> = (0..places.len() as u32).collect();
        sub_places.push(places);
        sub_ops.push(ops);
    }
    let mut total_unmerged_copies = 0usize;
    let mut total_coalesced_copies = 0usize;
    let t2 = Instant::now();
    for _ in 0..100 {
        total_unmerged_copies = 0;
        total_coalesced_copies = 0;
        for (p, o) in sub_places.iter().zip(&sub_ops) {
            let (_, _, runs, unmerged_end, coalesced_end) = test_coalesce_fill_places(p, o);
            assert!(coalesced_end <= unmerged_end);
            total_unmerged_copies += p.len();
            total_coalesced_copies += runs.len();
        }
    }
    let p2_coalesce_ms = t2.elapsed().as_secs_f64() * 1000.0 / 100.0;

    // -------------------------------------------------------------------------
    // Pillar 3: card_dirty joined + scatter (122k ranges / 483k words) + card_runs_sorted
    // -------------------------------------------------------------------------
    const DIRTY_RANGES: usize = 122_421;
    let mut dirty_ranges = Vec::with_capacity(DIRTY_RANGES);
    let mut off = 0usize;
    for i in 0..DIRTY_RANGES {
        let words = 1 + (i % 7); // avg 4 words -> ~489k words/frame
        let len = words * 4;
        dirty_ranges.push((off, off + len));
        off += len + 4;
    }
    let src_buf = vec![0x3Cu8; off + 64];
    let total_words: usize = dirty_ranges.iter().map(|&(a, b)| (b - a) / 4).sum();
    let mut out_base = vec![0u8; total_words * 8];
    let mut out_v2 = vec![0u8; total_words * 8];

    let t3b = Instant::now();
    for _ in 0..iters {
        let j = test_joined_baseline(dirty_ranges.clone());
        let _cloned = j.clone();
        test_scatter_baseline(&src_buf, &j, &mut out_base);
        let _runs = test_card_runs_baseline(0x1000_0000, off + 64, &j);
    }
    let base_p3_ms = t3b.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let t3v = Instant::now();
    for _ in 0..iters {
        let j = joined_fast(dirty_ranges.clone());
        let shared = std::sync::Arc::new(j);
        test_scatter_avx2(&src_buf, &shared, true, &mut out_v2);
        let _runs = card_runs_sorted_raw(0x1000_0000, off + 64, &shared);
    }
    let v2_p3_ms = t3v.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    assert_eq!(out_v2, out_base);

    // -------------------------------------------------------------------------
    // Pillar 4: copy_spans double walk vs single copy_spans_v2 (16 × 1000 steps)
    // -------------------------------------------------------------------------
    let keys: Vec<usize> = (0..24).map(|i| 0x7FF0_0000_0000usize + i * 256).collect();
    let steps: Vec<(usize, usize, usize)> = (0..16_000)
        .map(|_| {
            let k = keys[rng.range(keys.len())];
            let a = rng.range(1 << 20);
            (k, a, a + 256)
        })
        .collect();

    let t4b = Instant::now();
    let mut sink4 = 0usize;
    for _ in 0..50 {
        for pass in 0..2 {
            let _ = pass;
            for chunk in steps.chunks(1000) {
                let mut spans: Vec<(usize, usize, usize)> = Vec::new();
                let mut map: HashMap<usize, usize, BuildHasherDefault<AddressHash>> = HashMap::default();
                let mut last = (0usize, 0usize);
                for &(key, from, to) in chunk {
                    let at = if last.0 == key && key != 0 {
                        last.1
                    } else {
                        match map.entry(key) {
                            std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                            std::collections::hash_map::Entry::Vacant(v) => {
                                let idx = spans.len();
                                v.insert(idx);
                                spans.push((key, from, to));
                                idx
                            }
                        }
                    };
                    last = (key, at);
                    let s = &mut spans[at];
                    (s.1, s.2) = (s.1.min(from), s.2.max(to));
                }
                sink4 = sink4.wrapping_add(spans.len());
            }
        }
    }
    let base_p4_ms = t4b.elapsed().as_secs_f64() * 1000.0 / 50.0;

    let t4v = Instant::now();
    for _ in 0..50 {
        for chunk in steps.chunks(1000) {
            let mut spans: Vec<(usize, usize, usize)> = Vec::new();
            let mut map: HashMap<usize, usize, BuildHasherDefault<AddressHash>> = HashMap::default();
            let mut cache = [(0usize, 0usize); 16];
            for &(key, from, to) in chunk {
                let slot = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (usize::BITS - 4)) & 15;
                let at = if cache[slot].0 == key && key != 0 {
                    cache[slot].1
                } else {
                    let at = match map.entry(key) {
                        std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                        std::collections::hash_map::Entry::Vacant(v) => {
                            let idx = spans.len();
                            v.insert(idx);
                            spans.push((key, from, to));
                            idx
                        }
                    };
                    cache[slot] = (key, at);
                    at
                };
                let s = &mut spans[at];
                if from < s.1 {
                    s.1 = from;
                }
                if to > s.2 {
                    s.2 = to;
                }
            }
            sink4 = sink4.wrapping_add(spans.len());
        }
    }
    let v2_p4_ms = t4v.elapsed().as_secs_f64() * 1000.0 / 50.0;
    std::hint::black_box(sink4);

    eprintln!(
        "\n=== VICTORY_SUBMIT_HOTPATH_V2 RELEASE MICROBENCH (per-frame HEAVY scale) ==="
    );
    eprintln!(
        "  Pillar 1 (merge_under_writes, {PAGES} pages / {v2_p1_runs} runs): base={base_p1_ms:.3} ms  v2={v2_p1_ms:.3} ms  speedup={:.2}x",
        base_p1_ms / v2_p1_ms.max(1e-6)
    );
    eprintln!(
        "  Pillar 2 (card_steps CopyBufferRegion coalescing): {total_unmerged_copies} -> {total_coalesced_copies} calls ({:.1}x fewer, coalesce cost {p2_coalesce_ms:.3} ms/f)",
        total_unmerged_copies as f64 / total_coalesced_copies.max(1) as f64
    );
    eprintln!(
        "  Pillar 3 (joined+scatter_avx2+card_runs, {DIRTY_RANGES} ranges / {total_words} words): base={base_p3_ms:.3} ms  v2={v2_p3_ms:.3} ms  speedup={:.2}x",
        base_p3_ms / v2_p3_ms.max(1e-6)
    );
    eprintln!(
        "  Pillar 4 (copy_spans double vs single v2, 16k steps): base={base_p4_ms:.3} ms  v2={v2_p4_ms:.3} ms  speedup={:.2}x",
        base_p4_ms / v2_p4_ms.max(1e-6)
    );
}
