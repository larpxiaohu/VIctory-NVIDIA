use super::*;
use crate::shadow::Shadow;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Instant;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

const TEST_PAGE: usize = 64 << 10;
const MEM_WRITE_WATCH: u32 = 0x20_0000;

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() >> 11) as usize % n
    }
}

fn alloc_watched(len: usize) -> usize {
    // SAFETY: plain test allocation.
    let at = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            len,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        ) as usize
    };
    assert_ne!(at, 0);
    at
}

fn alloc_buf(len: usize) -> *mut u8 {
    // SAFETY: plain test allocation.
    let p = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>() };
    assert!(!p.is_null());
    p
}

#[test]
fn cpu_hitch_relay_switches_default_off_when_unset() {
    assert!(!submit_steps_fast(), "VICTORY_SUBMIT_STEPS_FAST must be OFF by default");
    assert!(!crate::shadow::wide_fast(), "VICTORY_WIDE_FAST must be OFF by default");
    assert!(!relay_hitch_fix(), "VICTORY_RELAY_HITCH_FIX must be OFF by default");
    assert_ne!(
        remap_wait::mode(),
        remap_wait::Mode::Touching,
        "remap_wait::mode() must not be Touching when both switches are unset"
    );

    with_submit_steps_fast(true, || assert!(submit_steps_fast()));
    assert!(!submit_steps_fast());

    crate::shadow::with_wide_fast(true, || assert!(crate::shadow::wide_fast()));
    assert!(!crate::shadow::wide_fast());

    with_relay_hitch_fix(true, || {
        assert!(relay_hitch_fix());
        assert_eq!(remap_wait::mode(), remap_wait::Mode::Touching);
    });
    assert!(!relay_hitch_fix());
}

#[test]
fn cpu_hitch_relay_invalidate_written_indexed_differential_and_bench() {
    let mut rng = Rng(0xC0DE_5739_A11B_EEF1);

    for round in 0..200usize {
        let mut legacy = Batch::default();
        let mut indexed = Batch::default();
        legacy.front = true;
        indexed.front = true;

        let n_spans = 40 + rng.below(360);
        for k in 0..n_spans {
            let key = (k + 1) * 0x100;
            let span = match rng.below(20) {
                // Large > 1 MiB heap span (e.g. 174 MiB buffer)
                0 => {
                    let base = 0x1_0000_0000usize + rng.below(4) * 0x1000_0000;
                    let len = (2 << 20) + rng.below(172 << 20);
                    (base, base + len)
                }
                // Zero-length span edge case
                1 => {
                    let at = 0x2000_0000 + rng.below(0x400_0000);
                    (at, at)
                }
                // Near usize::MAX saturation edge case
                2 => {
                    let len = 64 + rng.below(4096);
                    (usize::MAX - len - rng.below(256), usize::MAX - rng.below(32))
                }
                // Ordinary small/medium spans
                _ => {
                    let base = 0x1000_0000 + rng.below(0x800_0000);
                    let len = 1 + rng.below(256 << 10);
                    (base, base + len)
                }
            };
            let (from, to) = if span.0 <= span.1 { span } else { (span.1, span.0) };
            legacy.ahead.insert(key, (from, to));
            indexed.ahead.insert(key, (from, to));
        }

        for _ in 0..15 {
            let (dst, len) = match rng.below(12) {
                0 => (0x1_0000_0000usize + rng.below(0x4000_0000), 1 + rng.below(0x8000)),
                1 => (usize::MAX - 128, 256), // saturating end
                2 => (0x1000_0000 + rng.below(0x800_0000), 0), // zero-length write
                _ => (0x1000_0000 + rng.below(0x800_0000), 1 + rng.below(0x2_0000)),
            };
            let n_alias = rng.below(4);
            let mut aliases = Vec::with_capacity(n_alias);
            for _ in 0..n_alias {
                if rng.below(16) == 0 {
                    aliases.push(usize::MAX - 16);
                } else {
                    aliases.push((0x1000_0000 + rng.below(0x800_0000)) & !(TEST_PAGE - 1));
                }
            }

            let before_keys: Vec<usize> = indexed.ahead.keys().copied().collect();
            with_submit_steps_fast(false, || legacy.invalidate_written(dst, len, &aliases));
            with_submit_steps_fast(true, || indexed.invalidate_written(dst, len, &aliases));

            assert_eq!(
                indexed.ahead.len(),
                legacy.ahead.len(),
                "round {round}: ahead len mismatch after dst={dst:#x} len={len:#x}"
            );
            for (&k, &v) in &legacy.ahead {
                assert_eq!(
                    indexed.ahead.get(&k).copied(),
                    Some(v),
                    "round {round}: missing/different key {k:#x}"
                );
            }
            // Every evicted key MUST be tainted so `fast_covered` never falsely skips it!
            for k in before_keys {
                if !indexed.ahead.contains_key(&k) {
                    assert!(
                        !indexed.fast_covered(k),
                        "round {round}: evicted key {k:#x} still reported fast_covered!"
                    );
                }
            }
        }

        // `title_written` must taint all keys and reset index flag.
        indexed.title_written();
        assert!(!indexed.fast_covered(0x100));
        assert!(!indexed.ahead_idx_built);

        // `give_back` + `reused` must reset all fast-path fields cleanly.
        indexed.give_back();
        let reused = Batch::reused();
        assert_eq!(reused.tainted_bloom, 0);
        assert!(!reused.tainted_all);
        assert!(!reused.ahead_idx_built);
        assert!(reused.front_bounds.is_empty());
        assert!(reused.ahead_small.is_empty());
        assert!(reused.ahead_large.is_empty());
        reused.give_back();
    }

    // Microbenchmark: 400 ahead spans x 40 scoped writes x 200 submissions
    let mut base_entries = Vec::with_capacity(400);
    for k in 0..400usize {
        let base = 0x1000_0000 + k * 0x20000;
        base_entries.push(((k + 1) * 0x100, (base, base + 0x1_0000)));
    }
    base_entries.push((0x9999_0000, (0x2_0000_0000, 0x2_0AE0_0000))); // 174 MiB heap
    let writes: Vec<(usize, usize)> = (0..40)
        .map(|i| (0x1000_0000 + (i * 19 % 400) * 0x20000 + 0x100, 0x400))
        .collect();

    let t0 = Instant::now();
    for _ in 0..200 {
        let mut b = Batch::default();
        for &(k, v) in &base_entries {
            b.ahead.insert(k, v);
        }
        with_submit_steps_fast(false, || {
            for &(dst, len) in &writes {
                b.invalidate_written(dst, len, &[]);
            }
        });
        std::hint::black_box(b.ahead.len());
    }
    let legacy_us = t0.elapsed().as_micros();

    let t1 = Instant::now();
    for _ in 0..200 {
        let mut b = Batch::default();
        for &(k, v) in &base_entries {
            b.ahead.insert(k, v);
        }
        with_submit_steps_fast(true, || {
            for &(dst, len) in &writes {
                b.invalidate_written(dst, len, &[]);
            }
        });
        std::hint::black_box(b.ahead.len());
    }
    let fast_us = t1.elapsed().as_micros();
    eprintln!(
        "[bench] invalidate_written (400 spans x 40 writes x 200 subs): legacy={legacy_us} us, indexed={fast_us} us"
    );
}

#[test]
fn cpu_hitch_relay_bloom_skip_and_run_steps_differential() {
    let _one = crate::watch::one_submission();
    let mut rng = Rng(0x51EF_77AA_3311_9903);
    const LEN: usize = 8 * TEST_PAGE;
    let region_legacy = alloc_watched(LEN);
    let region_fast = alloc_watched(LEN);

    let mut shadows_legacy = Vec::new();
    let mut shadows_fast = Vec::new();
    let mut shadow_ptrs_legacy = Vec::new();
    let mut shadow_ptrs_fast = Vec::new();
    let ranges_spec: Vec<(usize, usize)> = (0..16)
        .map(|i| {
            let off = (i * 0x4000) % (LEN - 0x8000);
            (off, off + 0x4000)
        })
        .collect();
    for &(from, to) in &ranges_spec {
        let dl = alloc_buf(to - from);
        let df = alloc_buf(to - from);
        shadows_legacy.push(Shadow::unbacked((region_legacy + from) as u64, dl, (to - from) as u64, false));
        shadows_fast.push(Shadow::unbacked((region_fast + from) as u64, df, (to - from) as u64, false));
        shadow_ptrs_legacy.push((from, to - from, dl));
        shadow_ptrs_fast.push((from, to - from, df));
    }

    let fill_dst_legacy = alloc_buf(4096);
    let fill_dst_fast = alloc_buf(4096);

    for round in 0..40usize {
        // Mutate both title regions identically.
        for _ in 0..12 {
            let off = rng.below(LEN - 64);
            let n = 1 + rng.below(64);
            for i in 0..n {
                let v = (rng.below(256)) as u8;
                // SAFETY: inside test title regions.
                unsafe {
                    ((region_legacy + off + i) as *mut u8).write_volatile(v);
                    ((region_fast + off + i) as *mut u8).write_volatile(v);
                }
            }
        }

        // Build identical step streams: Refresh (including zero-len), Fill, Host, Copy, GpuWrite, Run.
        let mut steps_legacy: Vec<Step> = Vec::new();
        let mut steps_fast: Vec<Step> = Vec::new();
        let host_hits_legacy = Arc::new(AtomicUsize::new(0));
        let host_hits_fast = Arc::new(AtomicUsize::new(0));
        let mut fill_cursor = 0usize;

        for _ in 0..60 {
            match rng.below(10) {
                0..=5 => {
                    let idx = rng.below(shadows_legacy.len());
                    let (base_off, cap, _) = shadow_ptrs_legacy[idx];
                    let rel = rng.below(cap);
                    let len = if rng.below(10) == 0 { 0 } else { 1 + rng.below(cap - rel) };
                    steps_legacy.push(Step::Refresh(shadows_legacy[idx].clone(), region_legacy + base_off + rel, len));
                    steps_fast.push(Step::Refresh(shadows_fast[idx].clone(), region_fast + base_off + rel, len));
                }
                6 => {
                    if fill_cursor + 64 <= 4096 {
                        let src_off = rng.below(LEN - 64);
                        steps_legacy.push(Step::Fill(
                            fill_dst_legacy as usize + fill_cursor,
                            region_legacy + src_off,
                            64,
                            None,
                        ));
                        steps_fast.push(Step::Fill(
                            fill_dst_fast as usize + fill_cursor,
                            region_fast + src_off,
                            64,
                            None,
                        ));
                        fill_cursor += 64;
                    }
                }
                7 => {
                    let hl = host_hits_legacy.clone();
                    let hf = host_hits_fast.clone();
                    steps_legacy.push(Step::Host(Box::new(move || { hl.fetch_add(1, Ordering::Relaxed); }), (0, 0)));
                    steps_fast.push(Step::Host(Box::new(move || { hf.fetch_add(1, Ordering::Relaxed); }), (0, 0)));
                }
                8 => {
                    // Non-overlapping Copy inside title memory.
                    let dst_off = rng.below(LEN / 2 - 64);
                    let src_off = LEN / 2 + rng.below(LEN / 2 - 64);
                    let len = 1 + rng.below(64);
                    steps_legacy.push(Step::Copy(region_legacy + dst_off, region_legacy + src_off, len));
                    steps_fast.push(Step::Copy(region_fast + dst_off, region_fast + src_off, len));
                }
                _ => {
                    let idx = rng.below(shadows_legacy.len());
                    let (base_off, cap, _) = shadow_ptrs_legacy[idx];
                    let rel = rng.below(cap - 16);
                    steps_legacy.push(Step::GpuWrite(shadows_legacy[idx].clone(), region_legacy + base_off + rel, 16, false));
                    steps_fast.push(Step::GpuWrite(shadows_fast[idx].clone(), region_fast + base_off + rel, 16, false));
                }
            }
        }

        // Pre-populate `ahead` for the first half of shadows (not the rest, testing taint/miss).
        let mut bl = Batch::default();
        let mut bf = Batch::default();
        bl.front = true;
        bf.front = true;
        crate::watch::ask_once(&[(region_legacy, region_legacy + LEN), (region_fast, region_fast + LEN)]);
        for i in 0..shadows_legacy.len() {
            let (base_off, cap, _) = shadow_ptrs_legacy[i];
            if i < shadows_legacy.len() / 2 {
                let kl = Arc::as_ptr(&shadows_legacy[i]) as usize;
                let kf = Arc::as_ptr(&shadows_fast[i]) as usize;
                let _ = shadows_legacy[i].update(region_legacy + base_off, cap);
                let _ = shadows_fast[i].update(region_fast + base_off, cap);
                bl.ahead.insert(kl, (region_legacy + base_off, region_legacy + base_off + cap));
                bf.ahead.insert(kf, (region_fast + base_off, region_fast + base_off + cap));
            } else {
                // Not refreshed ahead -> must be tainted under fast path!
                bf.taint(Arc::as_ptr(&shadows_fast[i]) as usize);
            }
        }
        // Taint any shadow that appears in a GpuWrite step (just as fused `refresh_front` does).
        for step in &steps_fast {
            if let Step::GpuWrite(s, ..) = step {
                bf.taint(Arc::as_ptr(s) as usize);
            }
        }

        with_submit_steps_fast(false, || {
            run_steps(&steps_legacy, &mut bl, &[], |_| false, true);
            bl.fill();
            bl.flush();
        });
        with_submit_steps_fast(true, || {
            run_steps(&steps_fast, &mut bf, &[], |_| false, true);
            bf.fill();
            bf.flush();
        });
        crate::watch::ask_once_end();

        assert_eq!(host_hits_legacy.load(Ordering::Relaxed), host_hits_fast.load(Ordering::Relaxed));
        // Compare fill outputs byte-for-byte.
        // SAFETY: valid allocations of size `fill_cursor <= 4096`.
        unsafe {
            assert_eq!(
                std::slice::from_raw_parts(fill_dst_legacy, fill_cursor),
                std::slice::from_raw_parts(fill_dst_fast, fill_cursor),
                "round {round}: fill destination bytes differed"
            );
        }
        // Compare title memory byte-for-byte.
        // SAFETY: valid regions of size `LEN`.
        unsafe {
            assert_eq!(
                std::slice::from_raw_parts(region_legacy as *const u8, LEN),
                std::slice::from_raw_parts(region_fast as *const u8, LEN),
                "round {round}: title region bytes differed"
            );
        }
        // Compare every shadow buffer byte-for-byte.
        for i in 0..shadows_legacy.len() {
            let (_, cap, dl) = shadow_ptrs_legacy[i];
            let (_, _, df) = shadow_ptrs_fast[i];
            // SAFETY: valid shadow buffers.
            unsafe {
                assert_eq!(
                    std::slice::from_raw_parts(dl, cap),
                    std::slice::from_raw_parts(df, cap),
                    "round {round}: shadow {i} bytes differed"
                );
            }
        }
    }
}

#[test]
fn cpu_hitch_relay_step_flags_and_fused_front_bounds() {
    // 1. Verify Deferred::push_step sets exact flags & direct mutation falls back conservatively.
    let mut d = Deferred::default();
    assert!(!d.has_step_flag(STEP_GPU_WRITE));
    assert!(!d.has_step_flag(STEP_PLACED));
    assert!(!d.has_step_flag(STEP_HOST));
    d.push_step(Step::Host(Box::new(|| {}), (0, 0)));
    assert!(d.has_step_flag(STEP_HOST));
    assert!(!d.has_step_flag(STEP_GPU_WRITE));
    assert!(!d.has_step_flag(STEP_PLACED));
    d.push_step(Step::Copy(0x1000, 0x2000, 16));
    assert!(d.has_step_flag(STEP_COPY));
    assert!(!d.has_step_flag(STEP_GPU_WRITE));

    // Direct bypass mutation to `copies` must make `has_step_flag` return true conservatively!
    d.copies.push(Step::Fill(0, 0, 8, None));
    assert!(d.has_step_flag(STEP_GPU_WRITE));
    assert!(d.has_step_flag(STEP_PLACED));

    // 2. Verify fused `front_bounds` state machine matches `front_spans` across 100 multi-part streams.
    let mut rng = Rng(0x700C_9911_2233_4455);
    for round in 0..100usize {
        let n_keys = 1 + rng.below(32);
        let keys: Vec<usize> = (0..n_keys).map(|i| (i + 1) * 0x1000).collect();
        let mut touches = Vec::new();
        let mut spans_at: ByCopy<usize> = ByCopy::default();
        for (idx, &k) in keys.iter().enumerate() {
            spans_at.insert(k, idx);
        }
        for _ in 0..200 {
            match rng.below(10) {
                0 => touches.push(Touch::Part),
                1 | 2 => touches.push(Touch::Write(keys[rng.below(n_keys)])),
                _ => {
                    let k = keys[rng.below(n_keys)];
                    let from = rng.below(4096);
                    let len = rng.below(512);
                    touches.push(Touch::Refresh(k, from, from + len));
                }
            }
        }
        let expected = front_spans(touches.iter().map(|t| match *t {
            Touch::Refresh(k, a, b) => Touch::Refresh(k, a, b),
            Touch::Write(k) => Touch::Write(k),
            Touch::Part => Touch::Part,
            Touch::Title => Touch::Title,
            Touch::Nothing => Touch::Nothing,
        }));

        let mut front_bounds = vec![(usize::MAX, 0usize, 0u32); n_keys];
        let mut part = 1u32;
        for t in &touches {
            match *t {
                Touch::Part => part += 1,
                Touch::Refresh(k, from, to) => {
                    let idx = spans_at[&k];
                    let fb = &mut front_bounds[idx];
                    if fb.2 != part {
                        fb.0 = fb.0.min(from);
                        fb.1 = fb.1.max(to);
                    }
                }
                Touch::Write(k) => {
                    let idx = spans_at[&k];
                    front_bounds[idx].2 = part;
                }
                _ => {}
            }
        }
        let mut got: Vec<(usize, usize, usize)> = front_bounds
            .iter()
            .enumerate()
            .filter(|&(_, &(from, to, _))| from < to)
            .map(|(idx, &(from, to, _))| (keys[idx], from, to))
            .collect();
        let mut exp_sorted = expected;
        got.sort_unstable_by_key(|x| x.0);
        exp_sorted.sort_unstable_by_key(|x| x.0);
        assert_eq!(got, exp_sorted, "round {round}: fused front_bounds differed from front_spans");
    }
}

#[test]
fn cpu_hitch_relay_fast_wide_pool_correctness_reentry_panic_and_bench() {
    crate::shadow::with_wide_fast(true, || {
        let _hot = crate::shadow::hot();

        // 1. Exact visit-once coverage across small, medium, and large counts + single/chunk variants.
        for &n in &[0usize, 1, 2, 3, 7, 15, 16, 31, 32, 64, 127, 128, 360, 1025] {
            let counts: Arc<Vec<AtomicUsize>> = Arc::new((0..n).map(|_| AtomicUsize::new(0)).collect());
            let c = counts.clone();
            crate::shadow::wide_each(n, move |i| {
                c[i].fetch_add(1, Ordering::Relaxed);
            });
            for (i, slot) in counts.iter().enumerate() {
                assert_eq!(slot.load(Ordering::Relaxed), 1, "wide_each n={n} missed/duped index {i}");
            }

            for &(single, chunk) in &[(0usize, 1usize), (1, 2), (4, 4), (20, 8)] {
                let counts: Arc<Vec<AtomicUsize>> = Arc::new((0..n).map(|_| AtomicUsize::new(0)).collect());
                let c = counts.clone();
                crate::shadow::wide_each_from(n, single, chunk, move |i| {
                    c[i].fetch_add(1, Ordering::Relaxed);
                });
                for (i, slot) in counts.iter().enumerate() {
                    assert_eq!(
                        slot.load(Ordering::Relaxed),
                        1,
                        "wide_each_from n={n} single={single} chunk={chunk} index {i}"
                    );
                }
            }
        }

        // 2. Nested re-entry must run inline without deadlocking on `turn`.
        let outer_sum = Arc::new(AtomicUsize::new(0));
        let os = outer_sum.clone();
        crate::shadow::wide_each(32, move |i| {
            let inner = Arc::new(AtomicUsize::new(0));
            let inc = inner.clone();
            crate::shadow::wide_each(8, move |j| {
                inc.fetch_add(j + 1, Ordering::Relaxed);
            });
            os.fetch_add(inner.load(Ordering::Relaxed) + i, Ordering::Relaxed);
        });
        assert_eq!(outer_sum.load(Ordering::Relaxed), 32 * 36 + (31 * 32) / 2);

        // 3. Panic inside a job must propagate and leave the pool clean for later calls.
        let panicked = std::panic::catch_unwind(|| {
            crate::shadow::wide_each(64, |i| {
                if i == 17 {
                    panic!("simulated wide_fast worker panic");
                }
            });
        });
        assert!(panicked.is_err(), "panic in wide_fast job must propagate");

        // Subsequent call must succeed cleanly.
        let ok = Arc::new(AtomicUsize::new(0));
        let okc = ok.clone();
        crate::shadow::wide_each(128, move |_| {
            okc.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(ok.load(Ordering::Relaxed), 128);

        // 4. `land::Pool::each` with `wide_fast = true` (atomic claim + bounded spin).
        for w in [1usize, 2, 4, 8] {
            let hits: Vec<AtomicUsize> = (0..513).map(|_| AtomicUsize::new(0)).collect();
            crate::land::test_pool_each(w, hits.len(), &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            for (i, h) in hits.iter().enumerate() {
                assert_eq!(h.load(Ordering::Relaxed), 1, "land::Pool w={w} idx={i}");
            }
        }
    });

    // 5. Microbenchmark: legacy `wide_each` vs `FastWidePool` (200 flushes x 360 items).
    let sink = Arc::new(AtomicUsize::new(0));
    let t_legacy = Instant::now();
    crate::shadow::with_wide_fast(false, || {
        let _hot = crate::shadow::hot();
        for _ in 0..200 {
            let s = sink.clone();
            crate::shadow::wide_each(360, move |i| {
                let mut v = i.wrapping_mul(2654435761);
                for _ in 0..16 {
                    v = v.rotate_left(5) ^ 0x9E37_79B9;
                }
                if v == 0 {
                    s.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    let legacy_us = t_legacy.elapsed().as_micros();

    let t_fast = Instant::now();
    crate::shadow::with_wide_fast(true, || {
        let _hot = crate::shadow::hot();
        for _ in 0..200 {
            let s = sink.clone();
            crate::shadow::wide_each(360, move |i| {
                let mut v = i.wrapping_mul(2654435761);
                for _ in 0..16 {
                    v = v.rotate_left(5) ^ 0x9E37_79B9;
                }
                if v == 0 {
                    s.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    let fast_us = t_fast.elapsed().as_micros();
    eprintln!(
        "[bench] wide_each (200 flushes x 360 items): legacy={legacy_us} us, FastWidePool={fast_us} us"
    );
}

#[test]
fn cpu_hitch_relay_joined_fast_equivalence() {
    let mut rng = Rng(0xABCD_1234_EF56_7891);
    let ref_join = |mut ranges: Vec<(usize, usize)>| -> Vec<(usize, usize)> {
        ranges.sort_unstable();
        let mut out: Vec<(usize, usize)> = Vec::new();
        for (a, b) in ranges {
            if a >= b {
                continue;
            }
            match out.last_mut() {
                Some((_, end)) if a <= *end => *end = (*end).max(b),
                _ => out.push((a, b)),
            }
        }
        out
    };

    for round in 0..50usize {
        let n = rng.below(2000);
        let mut input = Vec::with_capacity(n);
        if round % 3 == 0 {
            // Already sorted with overlaps & touching boundaries.
            let mut at = 0usize;
            for _ in 0..n {
                let len = 1 + rng.below(255);
                input.push((at, at + len));
                at = at.saturating_add(rng.below(300));
            }
        } else {
            // Random unsorted ranges.
            for _ in 0..n {
                let a = rng.below(100_000);
                let b = a + 1 + rng.below(511);
                input.push((a, b));
            }
        }
        let expected = ref_join(input.clone());
        let got = crate::shadow::joined_fast(input);
        assert_eq!(got, expected, "round {round}: joined_fast mismatch");
    }
}

#[test]
fn cpu_hitch_relay_remap_wait_and_bury_worker_fifo() {
    // 1. Atomic `compute_item_writes` accurately summarizes Late::Write + Late::Signal.
    let items = vec![
        Late::Write(Written::Value(7).record(0x40_0000, 8)),
        Late::Write(Written::Value(8).record(0x40_0008, 8)), // adjacent -> merges
        Late::Signal(0x80_0000, 12),
    ];
    let hand = remap_wait::compute_item_writes(&items);
    assert_eq!(hand, vec![(0x40_0000, 0x40_0010), (0x80_0000, 0x80_0008)]);

    // 2. With populated `hand` (eliminating `Why::HandUnknown`), a non-touching settling
    //    batch is `Why::SettlingOnly` and requires ZERO wait under `Mode::Touching`!
    let seen_non_touching = remap_wait::Seen {
        written: &[],
        waiting: &[],
        hand: Some(&hand),
        settling: true,
    };
    let unrelated_dest = (0x90_0000, 0x91_0000);
    assert_eq!(remap_wait::why(&seen_non_touching, unrelated_dest, &[]), remap_wait::Why::SettlingOnly);
    assert!(!remap_wait::remap_must_wait(
        &seen_non_touching,
        unrelated_dest,
        &[],
        remap_wait::Mode::Touching
    ));
    assert_eq!(
        remap_wait::must_land_upto(std::iter::empty(), Some(&hand), true, 10, unrelated_dest, &[]),
        0
    );

    // 3. Touching destination or alias page MUST still wait (`upto == taken`).
    let touching_dest = (0x40_0000, 0x41_0000);
    assert_eq!(remap_wait::why(&seen_non_touching, touching_dest, &[]), remap_wait::Why::Hand);
    assert!(remap_wait::remap_must_wait(
        &seen_non_touching,
        touching_dest,
        &[],
        remap_wait::Mode::Touching
    ));
    assert_eq!(
        remap_wait::must_land_upto(std::iter::empty(), Some(&hand), true, 10, touching_dest, &[]),
        10
    );
    // Alias touching the hand's signal/write range must wait too.
    assert_eq!(
        remap_wait::must_land_upto(
            std::iter::empty(),
            Some(&hand),
            true,
            10,
            unrelated_dest,
            &[(0x80_0000, 0x81_0000)]
        ),
        10
    );

    // 4. `victory-bury` executes > BURY_QUEUE_CAP packets strictly FIFO on background thread.
    let total = BURY_QUEUE_CAP + 8;
    let order = Arc::new(Mutex::new(Vec::<usize>::with_capacity(total)));
    let thread_name_ok = Arc::new(AtomicBool::new(true));
    let done_barrier = Arc::new(Barrier::new(2));

    for i in 0..total {
        let ord = order.clone();
        let name_ok = thread_name_ok.clone();
        let bar = (i + 1 == total).then(|| done_barrier.clone());
        enqueue_bury(BuryWork {
            last: 0,
            excess_sends: Vec::new(),
            own_deferreds: Vec::new(),
            lists_to_release: Vec::new(),
            on_done: Some(Box::new(move || {
                if std::thread::current().name() != Some("victory-bury") {
                    name_ok.store(false, Ordering::Relaxed);
                }
                ord.lock().unwrap().push(i);
                if let Some(b) = bar {
                    b.wait();
                }
            })),
        });
    }
    done_barrier.wait();

    assert!(thread_name_ok.load(Ordering::Relaxed), "BuryWork must run on victory-bury thread");
    let expected: Vec<usize> = (0..total).collect();
    assert_eq!(*order.lock().unwrap(), expected, "victory-bury must execute strictly FIFO");
}
