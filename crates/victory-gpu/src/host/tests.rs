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
