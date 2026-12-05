#[test]
fn fenced_batch_returns_keep_only_the_spares_that_fit() {
    use super::{BATCH_SPARES_KEPT, keep_batch_spares};
    let mut pool: Vec<_> = (0..BATCH_SPARES_KEPT - 1).collect();
    assert_eq!(keep_batch_spares(&mut pool, vec![1000, 1001, 1002]), [1001, 1002]);
    assert_eq!(pool.len(), BATCH_SPARES_KEPT);
    assert_eq!(keep_batch_spares(&mut pool, vec![1003]), [1003]);
    assert_eq!(pool.pop(), Some(1000));
    assert!(keep_batch_spares(&mut pool, vec![1004]).is_empty());
    assert_eq!(pool.pop(), Some(1004));
}

/// A failed call waits a second; a success clears the wait.
#[test]
fn swap_chain_failures_retry_once_per_second_and_success_clears_the_wait() {
    use super::{Duration, Instant, SwapChainRetry};

    let start = Instant::now();
    let mut retry = SwapChainRetry::default();
    let mut attempts = 0;
    // Two seconds at 60 Hz, with a failure on every eligible attempt.
    for frame in 0..120 {
        retry.attempt(start + Duration::from_millis(frame * 1000 / 60), || {
            attempts += 1;
            Err::<(), _>("desktop unavailable")
        });
    }
    assert_eq!(attempts, 2);
    let recovered = start + Duration::from_secs(2);
    assert_eq!(retry.attempt(recovered, || Ok::<_, ()>(42)), Some(Ok(42)));
    assert_eq!(retry.attempt(recovered, || Ok::<_, ()>(43)), Some(Ok(43)));
}

/// A list of ours is found by its name, with the debug layer's note or not.
#[cfg(feature = "diagnostics")]
#[test]
fn a_list_is_found_by_the_number_in_its_name() {
    assert_eq!(super::list_number("victory host list 7"), Some(7));
    assert_eq!(super::list_number("victory host list 158 (debug layer indirect)"), Some(158));
    assert_eq!(super::list_number("victory host list 7x"), None);
    assert_eq!(super::list_number("victory host list 7 x"), None);
    assert_eq!(super::list_number("another list 7"), None);
    assert_eq!(super::list_number(""), None);
}

/// What is there of a range some of whose pages are not: those bytes,
/// counted, and zeros for the rest, whatever the buffer held.
#[test]
fn what_is_there_is_read_and_the_rest_is_zeros() {
    use windows_sys::Win32::System::Memory::*;
    const SIZE: usize = 0x8_0000;
    // SAFETY: a reservation of ours; only committed pages are written.
    unsafe {
        let at = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!at.is_null());
        // 0-0x1_1000 and 0x3_0000-0x4_0000 are there.
        for (from, len) in [(0, 0x1_1000), (0x3_0000, 0x1_0000)] {
            assert!(!VirtualAlloc(at.add(from).cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.add(from).write_bytes(0x5a, len);
        }
        // From an address inside a page, as textures are packed.
        let mut out = vec![0x77u8; SIZE - 0x300];
        assert_eq!(super::read_there(at.add(0x300), &mut out), 0x1_1000 - 0x300 + 0x1_0000);
        for (i, &b) in out.iter().enumerate() {
            let from = i + 0x300;
            let there = from < 0x1_1000 || (0x3_0000..0x4_0000).contains(&from);
            assert_eq!(b, if there { 0x5a } else { 0 }, "byte {from:#x}");
        }
        // All there: one read.
        let mut out = vec![0x77u8; 0x1_0000];
        assert_eq!(super::read_there(at.add(0x1000), &mut out), 0x1_0000);
        assert!(out.iter().all(|&b| b == 0x5a));
        // Nothing there.
        let mut out = vec![0x77u8; 0x1_0000];
        assert_eq!(super::read_there(at.add(0x5_0000), &mut out), 0);
        assert!(out.iter().all(|&b| b == 0));
        assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
    }
}

/// Views the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`) are
/// placeholders to the host: their bytes are read from their pages,
/// beside memory read as before and memory that is not there (zeros),
/// and they count as committed.
#[test]
fn views_in_the_books_alone_are_read_from_their_pages() {
    use crate::watch::test_books::{IN_BOOKS, books};
    use windows_sys::Win32::System::Memory::*;
    const K: usize = 64 << 10;
    books();
    let (pages, more) = (vec![0x22u8; K], vec![0x33u8; K]);
    // SAFETY: a reservation of ours, of which the first block is
    // committed and written; the second and the fourth are views in the
    // books, the third is not there.
    unsafe {
        let at = VirtualAlloc(std::ptr::null(), 4 * K, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!at.is_null());
        assert!(!VirtualAlloc(at.cast(), K, MEM_COMMIT, PAGE_READWRITE).is_null());
        at.write_bytes(0x11, K);
        let views = [(at as usize + K, K, pages.as_ptr() as usize), (at as usize + 3 * K, K, more.as_ptr() as usize)];
        IN_BOOKS.lock().unwrap().extend(views);
        let expected = |from: usize| match from / K {
            0 => 0x11,
            1 => 0x22,
            3 => 0x33,
            _ => 0,
        };
        // All there, from inside a page into the view in the books.
        let mut out = vec![0xeeu8; 2 * K - 0x300];
        assert!(super::read_into(at.add(0x300), &mut out));
        assert!(out.iter().enumerate().all(|(i, &b)| b == expected(i + 0x300)));
        // Over the block that is not there: no whole read; the copy has
        // zeros there and the bytes around it, the views' from the pages.
        let mut out = vec![0xeeu8; 4 * K];
        assert!(!super::read_into(at, &mut out));
        let mut out = vec![0xeeu8; 4 * K - 54];
        super::copy_mapped(out.as_mut_ptr(), at.add(27), 4 * K - 54, false);
        for (i, &b) in out.iter().enumerate() {
            assert_eq!(b, expected(i + 27), "byte {:#x}", i + 27);
        }
        let mut out = vec![0xeeu8; 4 * K];
        assert_eq!(super::read_there(at, &mut out), 3 * K);
        assert!(out.iter().enumerate().all(|(i, &b)| b == expected(i)));
        // Committed, as far as the title goes; the hole is not.
        assert!(crate::texture::committed(at, 2 * K));
        assert!(crate::texture::committed(at.add(K + 5), K - 5));
        assert!(!crate::texture::committed(at, 3 * K));
        assert!(crate::texture::committed(at.add(3 * K), K));
        IN_BOOKS.lock().unwrap().retain(|view| !views.contains(view));
        assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
    }
}

/// Zeros for a title destination that went meanwhile are no fault.
#[test]
fn zeros_where_nothing_is_are_lost() {
    use windows_sys::Win32::System::Memory::*;
    // SAFETY: a reservation of ours, its first page committed.
    unsafe {
        let at = VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE).is_null());
        at.write_bytes(7, 4096);
        super::zero(at, 4096);
        assert!(std::slice::from_raw_parts(at, 4096).iter().all(|&b| b == 0));
        super::zero(at.add(4096), 4096);
        VirtualFree(at.cast(), 0, MEM_RELEASE);
    }
}

#[test]
fn sparse_copies_preserve_islands_and_observe_remaps() {
    use windows_sys::Win32::System::Memory::*;
    const N: usize = 5 << 16;
    // SAFETY: we reserve a private region, commit selected pages inside it,
    // and only directly access the pages while they are writable.
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!base.is_null());
        let mut expected = vec![0; N];
        for (offset, value) in [(0, 9), (2 << 16, 37), (N - 4096, 85)] {
            let at = base.add(offset);
            assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
            at.write_bytes(value, 4096);
            expected[offset..offset + 4096].fill(value);
        }
        for remap in [false, true] {
            if remap {
                let mut old = 0;
                assert_ne!(VirtualProtect(base.cast(), 4096, PAGE_NOACCESS, &mut old), 0);
                expected[..4096].fill(0);
                let at = base.add(1 << 16);
                assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                at.write_bytes(0xc7, 4096);
                expected[1 << 16..(1 << 16) + 4096].fill(0xc7);
            }
            let mut out = vec![0xee; N];
            super::copy_mapped(out.as_mut_ptr().add(27), base.add(27), N - 54, false);
            assert_eq!(out[27..N - 27], expected[27..N - 27]);
            assert!(out[..27].iter().chain(&out[N - 27..]).all(|&v| v == 0xee));
        }
        assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
    }
}

use super::*;

#[test]
fn warp_adapter_accepts_only_software() {
    // This probes DXGI without creating a D3D12 device or running a title.
    // SAFETY: plain DXGI adapter queries.
    let raw = unsafe {
        let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
        else {
            return;
        };
        factory.EnumWarpAdapter::<IDXGIAdapter>()
    };
    let Ok(raw) = raw else { return };
    // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
    // IDXGIAdapter1; `raw` owns that interface.
    let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
    eprintln!(
        "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
        desc.VendorId, desc.Flags
    );
    assert_eq!(
        warp_adapter().is_ok(),
        desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
    );
}

/// `VICTORY_GPU_RO_SKIP` (on for this thread, `crate::gpu_ro::test`): a
/// shader write declared over a buffer whose start is read-only for the card
/// keeps only the rest; wholly read-only, nothing is declared; off (or no
/// read-only memory there), the whole range, as v1.5.
#[test]
fn shader_writes_leave_out_title_memory_read_only_for_the_card() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    let Some(host) = super::host() else {
        return;
    };
    const LEN: usize = 1 << 20;
    const RO: usize = 0x4_0000;
    const WRITE_WATCH: u32 = 0x20_0000;
    // SAFETY: memory of our own, never freed (the registry keeps its copy).
    let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | WRITE_WATCH, PAGE_READWRITE) } as usize;
    assert_ne!(base, 0);
    crate::shadow::register(0x5a5a_0001, base as u64, LEN as u64);
    let shadow = crate::shadow::find(base as u64, 64).expect("a copy");
    if shadow.in_place() || shadow.span() != (base as u64, LEN as u64) {
        return;
    }
    let declared = |list: &super::HostList| -> Vec<(usize, usize)> {
        list.deferred()
            .copies
            .iter()
            .filter_map(|step| match step {
                super::Step::GpuWrite(s, at, n, _) if std::sync::Arc::ptr_eq(s, &shadow) => Some((*at, *n)),
                _ => None,
            })
            .collect()
    };
    let off = host.new_list().unwrap();
    shadow.shader_writes(&off, base as u64, LEN as u64);
    assert_eq!(declared(&off), [(base, LEN)], "off: all of it");
    {
        let _on = crate::gpu_ro::test::skip();
        let none = host.new_list().unwrap();
        shadow.shader_writes(&none, base as u64, LEN as u64);
        assert_eq!(declared(&none), [(base, LEN)], "on, nothing read-only: all of it");
        crate::gpu_ro::title_memory_gpu_readonly(base, RO);
        let on = host.new_list().unwrap();
        shadow.shader_writes(&on, base as u64, LEN as u64);
        assert_eq!(declared(&on), [(base + RO, LEN - RO)], "on: the read-only start left out");
        let ro = host.new_list().unwrap();
        shadow.shader_writes(&ro, base as u64 + 0x1000, 0x1000);
        assert!(declared(&ro).is_empty(), "wholly read-only: nothing");
        crate::gpu_ro::title_memory_gpu_writable(base, RO);
        let again = host.new_list().unwrap();
        shadow.shader_writes(&again, base as u64, LEN as u64);
        assert_eq!(declared(&again), [(base, LEN)], "writable again: all of it");
        for list in [none, on, ro, again] {
            list.close();
        }
    }
    off.close();
}

/// Upload buffers are waited for only when buffers are and the switch
/// (`VICTORY_WAIT_RESIDENT_UPLOADS`) is not `0`: `=0` never adds a wait, and
/// `VICTORY_WAIT_RESIDENT=0` or `=textures` stay as they were.
#[test]
fn upload_buffers_wait_only_when_buffers_wait_and_the_switch_is_on() {
    use super::wait_resident_uploads_with;
    assert!(wait_resident_uploads_with(true, true));
    assert!(!wait_resident_uploads_with(true, false));
    assert!(!wait_resident_uploads_with(false, true));
    assert!(!wait_resident_uploads_with(false, false));
}

/// `VICTORY_GPU_RO_PLAN` (on for this thread): the planner's test of a read
/// against flights' declared writes (`read_blocked`, for fills) leaves out
/// title memory read-only for the card; a copy's source (`copy_blocked`)
/// keeps the plain test; off, as before.
#[test]
fn read_blocked_leaves_out_read_only_memory_with_the_plan_switch() {
    let _table = crate::gpu_ro::test::table();
    let base = 0x7e90_0000_0000usize;
    let written = [(base, base + 0x10_0000)];
    assert!(super::read_blocked(&written, base + 0x100, 0x100), "off: stopped");
    let _plan = crate::gpu_ro::test::plan();
    crate::gpu_ro::title_memory_gpu_readonly(base, 0x4_0000);
    assert!(!super::read_blocked(&written, base + 0x100, 0x100), "on: a read of read-only memory alone goes");
    assert!(super::read_blocked(&written, base + 0x4_0000, 0x100), "on: a read of declared writable memory waits");
    assert!(super::read_blocked(&written, base + 0x3_ff00, 0x200), "on: half of each waits");
    assert_eq!(super::copy_blocked(&written, base + 0x8_0000, base + 0x100, 0x100), Some(true), "a copy out of read-only memory into declared memory: stopped by its source");
    assert_eq!(super::copy_blocked(&written, base + 0x20_0000, base + 0x100, 0x100), Some(true), "a copy out of read-only memory still waits");
    crate::gpu_ro::title_memory_gpu_writable(base, 0x4_0000);
}

#[test]
fn fast_copies_coalesce_fills_preserves_bytes() {
    let src: Vec<u8> = (0..4096).map(|i| (i * 19 + 5) as u8).collect();
    let mut dst_off = vec![0xCCu8; 4096];
    let mut dst_on = vec![0xCCu8; 4096];
    let raw_fills = vec![
        (0usize, 0usize, 64usize),
        (64, 64, 128),   // contiguous -> merges with (0, 0, 64) -> (0, 0, 192)
        (192, 192, 0),   // zero-len -> dropped
        (192, 192, 64),  // contiguous -> merges -> (0, 0, 256)
        (300, 256, 32),  // gap in dst -> separate
        (332, 300, 32),  // gap in src -> separate
        (364, 332, 100), // contiguous with (332, 300, 32) -> (332, 300, 132)
    ];
    for &(d, s, n) in &raw_fills {
        dst_off[d..d + n].copy_from_slice(&src[s..s + n]);
    }
    let mut fills = raw_fills
        .iter()
        .map(|&(d, s, n)| (dst_on.as_mut_ptr() as usize + d, src.as_ptr() as usize + s, n))
        .collect::<Vec<_>>();
    super::coalesce_fills(&mut fills);
    assert_eq!(fills.len(), 3);
    assert_eq!(fills[0].2, 256);
    assert_eq!(fills[1].2, 32);
    assert_eq!(fills[2].2, 132);
    for (d, s, n) in fills {
        // SAFETY: valid non-overlapping slices inside `src` and `dst_on`.
        unsafe { std::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, n) };
    }
    assert_eq!(dst_on, dst_off);
}

#[test]
fn copies_mt_fill_tasks_preserve_bytes() {
    let _mt = crate::safecopy::TestCopiesMt::on();
    const TOTAL: usize = 2 << 20;
    let src: Vec<u8> = (0..TOTAL).map(|i| (i.wrapping_mul(29).wrapping_add(7)) as u8).collect();
    let mut dst_ref = vec![0xAAu8; TOTAL];
    let raw_fills = vec![
        (0usize, 0usize, 1 << 20),             // single 1 MiB fill (must split!)
        (1 << 20, 1 << 20, 16),                // tiny fill
        ((1 << 20) + 16, (1 << 20) + 16, 48),  // contiguous with tiny -> coalesces
        ((1 << 20) + 128, (1 << 20) + 64, 4096),
        ((1 << 20) + 8192, (1 << 20) + 8192, 200_000), // 200 KiB fill (must split!)
        ((1 << 20) + 300_000, 500, 0),         // zero-len -> dropped
    ];
    for &(d, s, n) in &raw_fills {
        dst_ref[d..d + n].copy_from_slice(&src[s..s + n]);
    }
    for w in [1usize, 2, 4, 8] {
        let mut dst_mt = vec![0xAAu8; TOTAL];
        let mut fills: Vec<(usize, usize, usize)> = raw_fills
            .iter()
            .map(|&(d, s, n)| (dst_mt.as_mut_ptr() as usize + d, src.as_ptr() as usize + s, n))
            .collect();
        super::coalesce_fills(&mut fills);
        let (pieces, tasks) = super::pack_fill_tasks_mt(&fills, w);
        assert!(tasks.len() >= 16, "expected 1 MiB + 200 KiB fills to split into >=16 tasks, got {}", tasks.len());
        crate::land::test_pool_each(w, tasks.len(), &|t| {
            let (lo, hi) = tasks[t];
            for &(d, s, n) in &pieces[lo..hi] {
                // SAFETY: disjoint non-overlapping slices inside `src` and `dst_mt`.
                unsafe { std::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, n) };
            }
        });
        assert_eq!(dst_mt, dst_ref, "pack_fill_tasks_mt mismatch at w={w}");
    }
}

#[test]
fn fast_alloc_is_off_when_unset() {
    if std::env::var_os("VICTORY_FAST_ALLOC").is_none() {
        assert!(!super::fast_alloc(), "VICTORY_FAST_ALLOC must default to off when unset");
    }
    assert!(super::with_fast_alloc(true, super::fast_alloc));
    assert!(!super::with_fast_alloc(false, super::fast_alloc));
}

#[test]
fn front_spans_into_matches_front_spans_across_reuses() {
    use super::{ByCopy, Touch, front_spans, front_spans_into};

    let mut seed = 0x5EED_CAFEu64;
    let mut next = |n: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) % n) as usize
    };
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let mut peak_cap = 0usize;

    for round in 0..80 {
        let count = 10 + next(200);
        let mut touches = Vec::with_capacity(count);
        for _ in 0..count {
            let copy = 0x1000_0000 + (next(24) << 12);
            match next(10) {
                0 => touches.push(Touch::Part),
                1 | 2 => touches.push(Touch::Write(copy)),
                _ => {
                    let from = next(4096);
                    let to = from + 1 + next(4096);
                    touches.push(Touch::Refresh(copy, from, to));
                }
            }
        }
        let expected = front_spans(touches.iter().map(|t| match *t {
            Touch::Refresh(c, a, b) => Touch::Refresh(c, a, b),
            Touch::Write(c) => Touch::Write(c),
            Touch::Title => Touch::Title,
            Touch::Nothing => Touch::Nothing,
            Touch::Part => Touch::Part,
        }));
        front_spans_into(touches.into_iter(), &mut at, &mut spans, &mut given);
        assert_eq!(spans, expected, "round {round}");
        peak_cap = peak_cap.max(spans.capacity());
    }
    assert!(peak_cap > 0);
    assert_eq!(spans.capacity(), peak_cap, "scratch Vec capacity stays reused");
}

#[test]
fn compare_plan_fast_alloc_matches_unset() {
    use super::compare_plan::{PlanRange, plan};

    let mut seed = 0x1234_5678u64;
    let mut next = |n: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) % n) as usize
    };
    for round in 0..60 {
        let n = 1 + next(80);
        let ranges: Vec<PlanRange> = (0..n)
            .map(|_| PlanRange {
                copy: 0x2000_0000 + (next(12) << 16),
                first: next(40) as u32,
                pieces: (next(8)) as u32,
                picked: next(5) == 0,
                marked: next(2) == 0,
                twin: next(6) != 0,
            })
            .collect();
        let flown = round % 2 == 0;
        let off = super::with_fast_alloc(false, || {
            plan(&ranges, 4, 256, flown, |c| (c >> 16) % 2 == 0, |c, p| ((c >> 16) + p as usize) % 7 == 0)
        });
        let on = super::with_fast_alloc(true, || {
            plan(&ranges, 4, 256, flown, |c| (c >> 16) % 2 == 0, |c, p| ((c >> 16) + p as usize) % 7 == 0)
        });
        assert_eq!(on.end, off.end, "round {round}");
        assert_eq!(on.ranges, off.ranges, "round {round}");
        assert_eq!(on.runs.len(), off.runs.len(), "round {round}");
        for (a, b) in on.runs.iter().zip(off.runs.iter()) {
            assert_eq!((a.copy, a.first, a.pieces, a.at, a.mode, a.kind), (b.copy, b.first, b.pieces, b.at, b.mode, b.kind));
        }
    }
}

#[test]
fn address_hash_works_across_key_types() {
    use std::hash::{BuildHasher, BuildHasherDefault, Hasher};
    let bh = BuildHasherDefault::<super::AddressHash>::default();
    let mut seen = std::collections::HashSet::new();
    for i in 0u32..256 {
        seen.insert(bh.hash_one(i));
    }
    assert_eq!(seen.len(), 256);

    let mut desc_hashes = std::collections::HashSet::new();
    for i in 0u32..128 {
        let mut d = [0u32; 14];
        d[4] = 512 + i;
        d[6] = 256;
        d[8] = i % 16;
        desc_hashes.insert(bh.hash_one(d));
    }
    assert_eq!(desc_hashes.len(), 128);

    // Byte slices of every length 0..17 produce distinct hashes for distinct payloads.
    let mut slice_hashes = std::collections::HashSet::new();
    for len in 1..=17 {
        let buf: Vec<u8> = (0..len).map(|j| (j as u8).wrapping_mul(37).wrapping_add(1)).collect();
        let mut h = super::AddressHash::default();
        h.write(&buf);
        slice_hashes.insert(h.finish());
    }
    assert_eq!(slice_hashes.len(), 17);
}

/// CPU microbenchmark for `cpu-alloc` hot-path improvements, scaled to
/// `bench-v21rc2-heavy-counts-1.log` per-frame counts. Run with
/// `--ignored --nocapture`.
#[test]
#[ignore]
fn cpu_alloc_timing_bench() {
    use std::collections::HashMap;
    use std::hash::BuildHasherDefault;
    use std::sync::{Arc, Weak};
    use std::time::Instant;
    use super::{AddressHash, ByCopy, Touch, compare_plan::{PlanRange, plan}, front_spans, front_spans_into};

    fn median_us(rounds: usize, mut f: impl FnMut()) -> f64 {
        f(); // warm up
        let mut times = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let t = Instant::now();
            f();
            times.push(t.elapsed().as_secs_f64() * 1e6);
        }
        times.sort_by(f64::total_cmp);
        times[rounds / 2]
    }

    // 1. CARDED send_copied: 4,516 entries x 14 title copies/frame.
    let owned: Vec<Arc<(usize, usize)>> = (0..4516)
        .map(|i| Arc::new((0x1_0000_0000usize + i * 0x10_0000, 0x1_0000_0000usize + i * 0x10_0000 + 0x4_0000)))
        .collect();
    let weaks_old: Vec<Weak<(usize, usize)>> = owned.iter().map(Arc::downgrade).collect();
    let weaks_new: Vec<(usize, usize, Weak<(usize, usize)>)> =
        owned.iter().map(|a| (a.0, a.1, Arc::downgrade(a))).collect();
    let copies: Vec<(usize, usize)> = (0..14).map(|i| (0x1_0000_0000usize + i * 0x100_0000, 0x1000)).collect();

    let carded_old_us = median_us(15, || {
        let mut hits = 0usize;
        for &(dst, len) in &copies {
            let all: Vec<Arc<(usize, usize)>> = weaks_old.iter().filter_map(Weak::upgrade).collect();
            for s in all {
                if dst.max(s.0) < (dst + len).min(s.1) {
                    hits += 1;
                }
            }
        }
        std::hint::black_box(hits);
    });
    let carded_new_us = median_us(15, || {
        let mut hits = 0usize;
        for &(dst, len) in &copies {
            let dst_end = dst + len;
            let mut matched = Vec::new();
            for &(start, end, ref w) in &weaks_new {
                if dst < end && dst_end > start
                    && let Some(s) = w.upgrade()
                {
                    matched.push(s);
                }
            }
            hits += matched.len();
        }
        std::hint::black_box(hits);
    });

    // 2. front_spans fresh vs front_spans_into reused: 16 submissions/frame x 1,200 touches.
    let touches_template: Vec<(u8, usize, usize, usize)> = (0..1200)
        .map(|i| {
            let copy = 0x4000_0000 + ((i % 96) << 12);
            if i % 15 == 0 {
                (1, copy, 0, 0)
            } else {
                (0, copy, (i * 64) & 0xfff, ((i * 64) & 0xfff) + 256)
            }
        })
        .collect();
    let make_iter = || {
        touches_template.iter().map(|&(k, c, a, b)| {
            if k == 1 { Touch::Write(c) } else { Touch::Refresh(c, a, b) }
        })
    };
    let front_old_us = median_us(15, || {
        let mut n = 0usize;
        for _ in 0..16 {
            n += front_spans(make_iter()).len();
        }
        std::hint::black_box(n);
    });
    let mut scratch_at: ByCopy<usize> = ByCopy::default();
    let mut scratch_spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut scratch_given: Vec<u32> = Vec::new();
    let front_new_us = median_us(15, || {
        let mut n = 0usize;
        for _ in 0..16 {
            front_spans_into(make_iter(), &mut scratch_at, &mut scratch_spans, &mut scratch_given);
            n += scratch_spans.len();
        }
        std::hint::black_box(n);
    });

    // 3. SipHash vs AddressHash on 25,000 hot lookups/inserts per frame (Flights + Spans::sizes + Deferred::textures).
    let keys_pair: Vec<(usize, usize)> = (0..10_000).map(|i| (0x7f00_0000 + ((i % 256) << 12), 4096)).collect();
    let keys_desc: Vec<[u32; 14]> = (0..15_000)
        .map(|i| {
            let mut d = [0u32; 14];
            d[4] = (i % 512) as u32;
            d[6] = 256;
            d[8] = (i % 16) as u32;
            d
        })
        .collect();
    let sip_us = median_us(15, || {
        let mut m1: HashMap<(usize, usize), u64> = HashMap::new();
        let mut m2: HashMap<[u32; 14], u64> = HashMap::new();
        for &k in &keys_pair {
            *m1.entry(k).or_insert(0) += 1;
        }
        for &k in &keys_desc {
            *m2.entry(k).or_insert(0) += 1;
        }
        std::hint::black_box((m1.len(), m2.len()));
    });
    let fx_us = median_us(15, || {
        let mut m1: HashMap<(usize, usize), u64, BuildHasherDefault<AddressHash>> = HashMap::default();
        let mut m2: HashMap<[u32; 14], u64, BuildHasherDefault<AddressHash>> = HashMap::default();
        for &k in &keys_pair {
            *m1.entry(k).or_insert(0) += 1;
        }
        for &k in &keys_desc {
            *m2.entry(k).or_insert(0) += 1;
        }
        std::hint::black_box((m1.len(), m2.len()));
    });

    // 4. compare_plan::plan off vs on: 16 submissions/frame x 120 ranges.
    let plan_ranges: Vec<PlanRange> = (0..120)
        .map(|i| PlanRange {
            copy: 0x3000_0000 + ((i % 24) << 16),
            first: ((i / 24) * 5) as u32,
            pieces: 4,
            picked: false,
            marked: i % 2 == 0,
            twin: true,
        })
        .collect();
    let plan_old_us = median_us(15, || {
        super::with_fast_alloc(false, || {
            let mut n = 0usize;
            for _ in 0..16 {
                n += plan(&plan_ranges, 0, 4096, true, |_| true, |_, _| false).runs.len();
            }
            std::hint::black_box(n);
        });
    });
    let plan_new_us = median_us(15, || {
        super::with_fast_alloc(true, || {
            let mut n = 0usize;
            for _ in 0..16 {
                n += plan(&plan_ranges, 0, 4096, true, |_| true, |_, _| false).runs.len();
            }
            std::hint::black_box(n);
        });
    });

    println!("cpu_alloc_timing_bench (per-frame scaled):");
    println!("  CARDED send_copied (4516 x 14): old={carded_old_us:.1} us | new={carded_new_us:.1} us | save={:.1} us ({:.2}x)", carded_old_us - carded_new_us, carded_old_us / carded_new_us.max(0.1));
    println!("  front_spans (16 x 1200):        old={front_old_us:.1} us | new={front_new_us:.1} us | save={:.1} us ({:.2}x)", front_old_us - front_new_us, front_old_us / front_new_us.max(0.1));
    println!("  SipHash vs AddressHash (25k):   old={sip_us:.1} us | new={fx_us:.1} us | save={:.1} us ({:.2}x)", sip_us - fx_us, sip_us / fx_us.max(0.1));
    println!("  compare_plan::plan (16 x 120):  old={plan_old_us:.1} us | new={plan_new_us:.1} us | save={:.1} us ({:.2}x)", plan_old_us - plan_new_us, plan_old_us / plan_new_us.max(0.1));
}

#[test]
fn bury_async_defaults_off_without_hw_rt_and_on_with_hw_rt() {
    const CHILD: &str = "VICTORY_BURY_ASYNC_TEST_CHILD";
    if std::env::var_os(CHILD).is_some() {
        println!("bury-async={}", super::bury_async_on());
        return;
    }
    let check = |hwrt: Option<&str>, hwrt_bury: Option<&str>, global_bury: Option<&str>| {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["bury_async_defaults_off_without_hw_rt_and_on_with_hw_rt", "--nocapture", "--test-threads=1"])
            .env(CHILD, "1")
            .env_remove("VICTORY_HW_RT")
            .env_remove("VICTORY_HW_RT_BURY_ASYNC")
            .env_remove("VICTORY_BURY_ASYNC");
        if let Some(v) = hwrt {
            cmd.env("VICTORY_HW_RT", v);
        }
        if let Some(v) = hwrt_bury {
            cmd.env("VICTORY_HW_RT_BURY_ASYNC", v);
        }
        if let Some(v) = global_bury {
            cmd.env("VICTORY_BURY_ASYNC", v);
        }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{out:?}");
        let s = String::from_utf8(out.stdout).unwrap();
        s.lines()
            .find_map(|l| l.split_once("bury-async=").map(|(_, v)| v.trim()))
            .expect("child output")
            .parse::<bool>()
            .unwrap()
    };
    assert!(!check(None, None, None), "non-RT path must stay synchronous when unset");
    assert!(check(Some("1"), None, None), "VICTORY_HW_RT=1 enables async bury by default");
    assert!(!check(Some("1"), Some("0"), None), "VICTORY_HW_RT_BURY_ASYNC=0 disables async bury");
    assert!(check(None, None, Some("1")), "VICTORY_BURY_ASYNC=1 opts in globally");
    assert!(!check(Some("1"), None, Some("0")), "VICTORY_BURY_ASYNC=0 overrides globally");
}

#[test]
fn bury_pool_drops_retired_batch_off_calling_thread() {
    use std::sync::{Arc, Condvar, Mutex};

    struct DroppedOn {
        done: Arc<(Mutex<Option<std::thread::ThreadId>>, Condvar)>,
    }
    impl Drop for DroppedOn {
        fn drop(&mut self) {
            let (lock, cv) = &*self.done;
            *lock.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::thread::current().id());
            cv.notify_all();
        }
    }

    let caller = std::thread::current().id();
    let done = Arc::new((Mutex::new(None), Condvar::new()));
    super::drop_retired_async(vec![super::Retired::Any(Box::new(DroppedOn { done: done.clone() }))]);
    let (lock, cv) = &*done;
    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    let (guard, _) = cv
        .wait_timeout_while(guard, std::time::Duration::from_secs(5), |id| id.is_none())
        .unwrap_or_else(|e| e.into_inner());
    let dropped_on = guard.expect("victory-bury dropped the batch");
    assert_ne!(dropped_on, caller, "retired objects must drop off the calling thread");
}

#[test]
fn rt_stalls_v2_spare_pressure_floor_preserves_non_rt_and_protects_rt() {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    // >= 8 GiB free keeps SPARE_MOST (128 MiB) in both modes.
    assert_eq!(super::spare_pressure_floor_for(8 * GIB, false, None), 128 * MIB);
    assert_eq!(super::spare_pressure_floor_for(8 * GIB, true, None), 128 * MIB);
    // Non-RT < 8 GiB free drains to 0 (100% invariant) unless explicitly opted in.
    assert_eq!(super::spare_pressure_floor_for(4 * GIB, false, None), 0);
    assert_eq!(super::spare_pressure_floor_for(4 * GIB, false, Some("1")), 16 * MIB);
    // RT < 8 GiB & >= 2 GiB keeps 16 MiB hot floor unless rolled back with =0.
    assert_eq!(super::spare_pressure_floor_for(4 * GIB, true, None), 16 * MIB);
    assert_eq!(super::spare_pressure_floor_for(4 * GIB, true, Some("0")), 0);
    // Critically low RAM (< 2 GiB free) always drains to 0 for OOM safety.
    assert_eq!(super::spare_pressure_floor_for(1 * GIB, true, None), 0);
}
