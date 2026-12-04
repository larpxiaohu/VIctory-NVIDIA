use super::Batch;
use std::sync::Arc;

#[test]
fn a_texture_is_checked_once_per_submission() {
    let mut batch = Batch::default();
    let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
    // The first list sampling each texture checks it ...
    assert!(batch.texture_due(&a));
    assert!(batch.texture_due(&b));
    // ... later lists of the same submission do not.
    assert!(!batch.texture_due(&a));
    assert!(!batch.texture_due(&a.clone()));
    assert!(!batch.texture_due(&b));
}

#[test]
fn title_writes_make_textures_due_again() {
    let mut batch = Batch::default();
    let a = Arc::new(1u32);
    assert!(batch.texture_due(&a));
    assert!(!batch.texture_due(&a));
    // A copy into title memory or work that may write it may have
    // changed the texture's memory.
    batch.title_written();
    assert!(batch.texture_due(&a));
    assert!(!batch.texture_due(&a));
    // A fresh submission starts over.
    let mut next = Batch::default();
    assert!(next.texture_due(&a));
}

#[test]
fn scoped_title_writes_invalidate_only_overlapping_entries() {
    let mut batch = Batch::default();
    let (a, b, c) = (Arc::new(1u32), Arc::new(2u32), Arc::new(3u32));
    assert!(batch.texture_due_range(&a, 0x10_0000, 0x1_0000));
    assert!(batch.texture_due_range(&b, 0x20_0000, 0x1_0000));
    assert!(batch.texture_due_range(&c, 0x30_0000, 0x1_0000));
    batch.ahead.insert(1, (0x10_0000, 0x11_0000));
    batch.ahead.insert(2, (0x20_0000, 0x21_0000));
    batch.ahead.insert(3, (0x30_0000, 0x31_0000));

    // Write overlapping `a` and aliasing `c`'s block leaves `b` untouched.
    batch.invalidate_written(0x10_2000, 0x1000, &[0x30_0000]);
    assert!(batch.texture_due_range(&a, 0x10_0000, 0x1_0000));
    assert!(!batch.texture_due_range(&b, 0x20_0000, 0x1_0000));
    assert!(batch.texture_due_range(&c, 0x30_0000, 0x1_0000));
    assert!(!batch.ahead.contains_key(&1));
    assert!(batch.ahead.contains_key(&2));
    assert!(!batch.ahead.contains_key(&3));
}

#[test]
fn written_over_edge_cases() {
    use super::written_over;
    let page = crate::watch::PAGE;

    // Overlapping: partial left, partial right, containment both ways, exact match.
    assert!(written_over(100, 200, 50, 101, &[]));
    assert!(written_over(100, 200, 199, 250, &[]));
    assert!(written_over(100, 200, 120, 130, &[]));
    assert!(written_over(120, 130, 100, 200, &[]));
    assert!(written_over(100, 200, 100, 200, &[]));

    // Disjoint and touching ends (half-open intervals do not overlap at shared boundary).
    assert!(!written_over(100, 200, 0, 50, &[]));
    assert!(!written_over(100, 200, 250, 300, &[]));
    assert!(!written_over(100, 200, 200, 300, &[]));
    assert!(!written_over(200, 300, 100, 200, &[]));

    // Zero-length write strictly inside span, or zero-length span strictly inside write.
    assert!(!written_over(100, 200, 150, 150, &[]));
    assert!(!written_over(150, 150, 100, 200, &[]));
    assert!(!written_over(150, 150, 150, 150, &[]));

    // Wrap / saturating end near usize::MAX must not wrap around to match low addresses.
    let hi = usize::MAX - 16;
    let hi_end = hi.saturating_add(64);
    assert_eq!(hi_end, usize::MAX);
    assert!(written_over(usize::MAX - 32, usize::MAX, hi, hi_end, &[]));
    assert!(!written_over(0, 64, hi, hi_end, &[]));
    assert!(!written_over(usize::MAX - 32, hi, hi, hi_end, &[]));

    // Aliased 64 KiB block: overlap, touching ends, and saturation near usize::MAX.
    let alias = 0x50_0000;
    assert!(written_over(alias + page - 1, alias + page + 16, 0x10_0000, 0x10_1000, &[alias]));
    assert!(!written_over(alias + page, alias + 2 * page, 0x10_0000, 0x10_1000, &[alias]));
    assert!(!written_over(alias - page, alias, 0x10_0000, 0x10_1000, &[alias]));
    assert!(!written_over(0, page, 0x10_0000, 0x10_1000, &[usize::MAX - 8]));
    assert!(written_over(usize::MAX - 16, usize::MAX, 0x10_0000, 0x10_1000, &[usize::MAX - 8]));
}

#[test]
fn scoped_write_edge_cases_on_batch() {
    let mut batch = Batch::default();
    let (a, b, hi_tex) = (Arc::new(1u32), Arc::new(2u32), Arc::new(3u32));
    assert!(batch.texture_due_range(&a, 0x10_0000, 0x1000));
    assert!(batch.texture_due_range(&b, 0x10_1000, 0x1000));
    assert!(batch.texture_due_range(&hi_tex, usize::MAX - 32, 64));
    batch.ahead.insert(1, (0x10_0000, 0x10_1000));
    batch.ahead.insert(2, (0x10_1000, 0x10_2000));
    batch.ahead.insert(3, (usize::MAX - 32, usize::MAX));

    // Zero-length write inside `a`: scoped leaves everything intact.
    batch.title_wrote_as(true, 0x10_0500, 0);
    assert!(!batch.texture_due_range(&a, 0x10_0000, 0x1000));
    assert!(!batch.texture_due_range(&b, 0x10_1000, 0x1000));
    assert!(batch.ahead.contains_key(&1) && batch.ahead.contains_key(&2));

    // Touching ends: write `[0x10_0000, 0x10_1000)` evicts `a` only, not `b` starting at `0x10_1000`.
    batch.title_wrote_as(true, 0x10_0000, 0x1000);
    assert!(batch.texture_due_range(&a, 0x10_0000, 0x1000));
    assert!(!batch.texture_due_range(&b, 0x10_1000, 0x1000));
    assert!(!batch.ahead.contains_key(&1));
    assert!(batch.ahead.contains_key(&2));

    // Wrap near usize::MAX evicts `hi_tex`/ahead(3) without panicking or evicting `a`/`b`.
    batch.title_wrote_as(true, usize::MAX - 16, 64);
    assert!(batch.texture_due_range(&hi_tex, usize::MAX - 32, 64));
    assert!(!batch.texture_due_range(&a, 0x10_0000, 0x1000));
    assert!(!batch.texture_due_range(&b, 0x10_1000, 0x1000));
    assert!(!batch.ahead.contains_key(&3));
    assert!(batch.ahead.contains_key(&2));

    // Unscoped (`scoped = false`, switch unset) clears everything even on zero-length write.
    batch.title_wrote_as(false, 0x10_0500, 0);
    assert!(batch.ahead.is_empty());
    assert!(batch.textures.is_empty());
}

/// The hashing a submission does for textures in physical-page memory,
/// with every list checking the textures it samples (before) and with
/// each checked once (after). Run with
/// `cargo test --release -p victory-gpu -- --ignored --nocapture texture_checks`.
#[test]
#[ignore = "benchmark"]
fn texture_checks_per_submission() {
    const TEXTURES: usize = 48;
    const SIZE: usize = 4 << 20;
    const LISTS: usize = 12;
    let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
        .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
        .collect();
    let submit = |dedupe: bool| {
        let mut batch = Batch::default();
        let mut hashed = 0usize;
        let started = std::time::Instant::now();
        for _ in 0..LISTS {
            for t in &textures {
                if !dedupe || batch.texture_due(t) {
                    std::hint::black_box(blake3::hash(t));
                    hashed += 1;
                }
            }
        }
        (started.elapsed(), hashed)
    };
    submit(false); // warm up
    let (before, n_before) = submit(false);
    let (after, n_after) = submit(true);
    assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
    println!(
        "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
         before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
        SIZE >> 20,
        before.as_secs_f64() / after.as_secs_f64()
    );
}

#[test]
fn vram_idle_ms_scales_with_pressure() {
    let vram_idle_ms = |memory| super::vram_idle_for(memory, false);
    let keeps = |memory| super::vram_idle_for(memory, true);
    let gib = 1024 * 1024 * 1024;
    assert_eq!(keeps(Some([100, 67, 0, 0])), 600_000);
    assert_eq!(keeps(Some([100, 68, 0, 0])), 30_000);
    assert_eq!(keeps(Some([100, 75, 0, 0])), 2_500);
    assert_eq!(keeps(Some([100, 85, 0, 0])), 1_000);
    assert_eq!(keeps(None), 5_000);
    // Normal (< 75%)
    assert_eq!(vram_idle_ms(Some([10 * gib, 0, 0, 0])), 5_000);
    assert_eq!(vram_idle_ms(Some([10 * gib, 7 * gib, 0, 0])), 5_000);
    assert_eq!(vram_idle_ms(Some([100, 74, 0, 0])), 5_000);
    // Moderate (75%..85%)
    assert_eq!(vram_idle_ms(Some([100, 75, 0, 0])), 2_500);
    assert_eq!(vram_idle_ms(Some([100, 84, 0, 0])), 2_500);
    // High (>= 85%, including over-budget)
    assert_eq!(vram_idle_ms(Some([100, 85, 0, 0])), 1_000);
    assert_eq!(vram_idle_ms(Some([10 * gib, 12 * gib, 0, 0])), 1_000);
    // Missing or zero budget falls back to normal
    assert_eq!(vram_idle_ms(None), 5_000);
    assert_eq!(vram_idle_ms(Some([0, 100, 0, 0])), 5_000);
}

#[test]
fn textures_are_kept_while_the_card_has_room() {
    use super::vram_keep;
    let gib = 1 << 30;
    assert_eq!(vram_keep(100 * gib, 87 * gib).0, 600_000);
    // Past it: the longest idle ones, enough to come down to 85 %.
    let (ms, bytes) = vram_keep(100 * gib, 90 * gib);
    assert_eq!((ms, bytes), (5_000, 5 * gib));
    assert_eq!(vram_keep(100 * gib, 120 * gib), (1_500, 35 * gib));
    assert_eq!(vram_keep(0, 7).0, 5_000);
    // Around a line of 93 % instead: kept under 91 %, down to 88 %.
    use super::vram_keep_below;
    assert_eq!(vram_keep_below(100 * gib, 90 * gib, 93 * gib).0, 600_000);
    assert_eq!(vram_keep_below(100 * gib, 92 * gib, 93 * gib), (5_000, 4 * gib));
    assert_eq!(vram_keep_below(100 * gib, 99 * gib, 93 * gib), (1_500, 11 * gib));
}

#[test]
fn ram_idle_ms_scales_with_pressure() {
    let ram_idle_ms = |avail| super::ram_idle_for(avail, false);
    assert_eq!(super::ram_idle_for(Some(12 << 30), true), 300_000);
    assert_eq!(super::ram_idle_for(Some((12 << 30) - 1), true), 10_000);
    assert_eq!(super::ram_idle_for(None, true), 10_000);
    let gib = 1024 * 1024 * 1024;
    // Normal (>= 4 GiB)
    assert_eq!(ram_idle_ms(Some(8 * gib)), 10_000);
    assert_eq!(ram_idle_ms(Some(4 * gib)), 10_000);
    // Moderate (2 GiB..4 GiB)
    assert_eq!(ram_idle_ms(Some(4 * gib - 1)), 5_000);
    assert_eq!(ram_idle_ms(Some(2 * gib)), 5_000);
    // High (< 2 GiB)
    assert_eq!(ram_idle_ms(Some(2 * gib - 1)), 2_000);
    assert_eq!(ram_idle_ms(Some(0)), 2_000);
    // Missing falls back to normal
    assert_eq!(ram_idle_ms(None), 10_000);
}
