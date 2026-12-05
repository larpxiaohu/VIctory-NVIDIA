//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, RwLock};
use crate::fast::{FastReadGuard, FastRwLock, FastWriteGuard, FxHashMap};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT,
    SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use crate::{HleModule, hle_export};

/// Our memory calls that hold the address space, timed ([`slow`]).
mod slow;

const MIB: usize = 1 << 20;

/// Whether we run under Wine (its ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: LazyLock<bool> = LazyLock::new(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    });
    *WINE
}

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// The console's page protections for the card (bits of the `protect`
/// argument). A region with a read-only one (`READONLY`, `EXECUTE`,
/// `EXECUTE_READ`) and no writable one (`READWRITE`, `EXECUTE_READWRITE`)
/// cannot be written by shaders on the console. `NOACCESS` marks neither:
/// titles pass `PAGE_NOACCESS | PAGE_GRAPHICS_NOACCESS` for empty placeholder
/// reservations before they replace parts of them.
const PAGE_GRAPHICS_NOACCESS: u32 = 0x0000_0800;
const PAGE_GRAPHICS_READONLY: u32 = 0x0000_1000;
const PAGE_GRAPHICS_READWRITE: u32 = 0x0000_2000;
const PAGE_GRAPHICS_EXECUTE: u32 = 0x0000_4000;
const PAGE_GRAPHICS_EXECUTE_READ: u32 = 0x0000_8000;
const PAGE_GRAPHICS_EXECUTE_READWRITE: u32 = 0x0001_0000;
const PAGE_GRAPHICS_RO_MASK: u32 = PAGE_GRAPHICS_READONLY | PAGE_GRAPHICS_EXECUTE | PAGE_GRAPHICS_EXECUTE_READ;
const PAGE_GRAPHICS_RW_MASK: u32 = PAGE_GRAPHICS_READWRITE | PAGE_GRAPHICS_EXECUTE_READWRITE;
const HOST_PAGE: usize = 4096;

/// `[at, at + size)` widened to the whole 4 KiB host pages a protection
/// call changes; `None` for an empty or null range, or one that overflows.
fn page_aligned_range(at: usize, size: usize) -> Option<(usize, usize)> {
    if at == 0 || size == 0 {
        return None;
    }
    let start = at & !(HOST_PAGE - 1);
    let end = at.checked_add(size)?.checked_next_multiple_of(HOST_PAGE)?;
    Some((start, end - start))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuProtection {
    ReadOnly,
    /// Writable for the card, or no bits for it at all (a plain protection
    /// on a commit or a protect): a read-only record there goes.
    Clear,
    Keep,
}

fn classify_gpu_protection(asked: u32) -> GpuProtection {
    if asked & PAGE_GRAPHICS_RO_MASK != 0 && asked & PAGE_GRAPHICS_RW_MASK == 0 {
        GpuProtection::ReadOnly
    } else if asked & PAGE_GRAPHICS_RW_MASK != 0 || asked & (PAGE_GRAPHICS_NOACCESS | PAGE_GRAPHICS_RO_MASK) == 0 {
        GpuProtection::Clear
    } else {
        GpuProtection::Keep
    }
}

/// The title asked for `asked` on `[at, at + size)`: what the GPU side
/// records of memory read-only for the card (only with `VICTORY_RO_COUNT=1`:
/// `victory_gpu::gpu_ro_noting`; nothing else follows from it).
fn note_gpu_protection(at: usize, size: usize, asked: u32) {
    if !victory_gpu::gpu_ro_noting() {
        return;
    }
    let Some((at, size)) = page_aligned_range(at, size) else {
        return;
    };
    // (The title may ask for the call's error next: a log line written here
    // must not change it.)
    slow::keeping_last_error(|| match classify_gpu_protection(asked) {
        GpuProtection::ReadOnly => victory_gpu::title_memory_gpu_readonly(at, size),
        GpuProtection::Clear => victory_gpu::title_memory_gpu_writable(at, size),
        GpuProtection::Keep => {}
    });
}
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

/// Whether the title's reservations in its window are placed at an address
/// our own walk of the window found ([`reserve_first_fit`]), not by the
/// system's search. Off unless `VICTORY_XMEM_OWN_SEARCH=1` (a port: our line
/// changes nothing until a launcher asks for it; upstream has it on, `=0`
/// there restoring the system's search).
/// Upstream's reason: on a second start with a saved pipeline library, its
/// pipelines starting early beside the title's 3.9 GB placeholder, the
/// system's search for that placeholder ran 27 s in the kernel
/// (`nt!RtlFindClearBitsEx` under `MiFindEmptyAddressRange`) holding the
/// process's address-space lock; the graphics kernel's memory manager
/// (`dxgmms2`), waiting for that lock under its own, held up every program's
/// GPU allocations behind it, and the PC needed its power button (upstream
/// issues #3765 and #2737). A walk of the regions (`VirtualQueryEx`, a few
/// hundred) holds no lock that long, and an address given to the system is
/// not searched for.
fn own_search() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let on = std::env::var_os("VICTORY_XMEM_OWN_SEARCH").is_some_and(|v| v == "1");
        tracing::info!(
            on,
            "the title's reservations in its window are placed by our own walk of it, not the system's search (VICTORY_XMEM_OWN_SEARCH=1; off: the system's)"
        );
        on
    });
    *ON
}

/// The first address from `from` at which `size` bytes, `align`ed (64 KiB at
/// least, the allocation granularity), fit inside one free region of
/// `regions` (start, length, free; in address order) and end by `highest`
/// (the window's last address, inclusive). Regions are read only as far as
/// the first that holds it.
fn first_fit(
    regions: impl IntoIterator<Item = (usize, usize, bool)>,
    from: usize,
    highest: usize,
    size: usize,
    align: usize,
) -> Option<usize> {
    let align = align.max(64 << 10).next_power_of_two();
    let limit = highest.saturating_add(1);
    regions.into_iter().filter(|&(_, _, free)| free).find_map(|(start, len, _)| {
        let end = start.saturating_add(len).min(limit);
        let at = start.max(from).checked_add(align - 1)? & !(align - 1);
        (at < end && end - at >= size).then_some(at)
    })
}

/// This process's regions of addresses from `from` up to `highest`: start,
/// length and whether free, in address order, each asked for as it is read.
fn regions(from: usize, highest: usize) -> impl Iterator<Item = (usize, usize, bool)> {
    const MEM_FREE: u32 = 0x1_0000;
    let mut at = from;
    std::iter::from_fn(move || {
        if at > highest {
            return None;
        }
        // SAFETY: plain data, filled by the call.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: `info` is an out-parameter of the right size; a pseudo
        // handle needs no closing.
        let n = unsafe {
            VirtualQueryEx(GetCurrentProcess(), at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>())
        };
        let start = info.BaseAddress as usize;
        let next = start.saturating_add(info.RegionSize);
        if n == 0 || info.RegionSize == 0 || next <= at {
            return None;
        }
        at = next;
        Some((start, info.RegionSize, info.State == MEM_FREE))
    })
}

/// Reserves (or reserves and commits, as `kind` says) `size` bytes in
/// [`lowest`, `highest`] at the first place [`first_fit`] finds there, the
/// address given to the system so that it searches nothing. Tried a few
/// times, further on each time, as another thread may take the place between
/// the walk and the call; `None` when nothing fits or every try was refused
/// (the system's own search is asked then).
fn reserve_first_fit(
    lowest: usize,
    highest: usize,
    size: usize,
    align: usize,
    kind: u32,
    protect: u32,
) -> Option<*mut c_void> {
    place_first_fit(lowest, highest, size, align, |from| regions(from, highest), |at| {
        // SAFETY: a free range of our own addresses, as the walk just found
        // it; the system refuses it if it has been taken since.
        unsafe { VirtualAlloc2(GetCurrentProcess(), at as *const c_void, size, kind, protect, std::ptr::null_mut(), 0) }
    })
}

/// [`reserve_first_fit`] with the walk (`walk(from)`) and the reservation at
/// an address (`reserve(at)`, null when refused) given, for tests.
fn place_first_fit<I: IntoIterator<Item = (usize, usize, bool)>>(
    lowest: usize,
    highest: usize,
    size: usize,
    align: usize,
    mut walk: impl FnMut(usize) -> I,
    mut reserve: impl FnMut(usize) -> *mut c_void,
) -> Option<*mut c_void> {
    let step = align.max(64 << 10).next_power_of_two();
    // Not from 0 (the 32-bit window's start): a null address is the system's
    // to choose, anywhere.
    let mut from = lowest.max(step);
    for _ in 0..4 {
        let at = first_fit(walk(from), from, highest, size, align)?;
        let got = reserve(at);
        if !got.is_null() {
            return Some(got);
        }
        from = at.saturating_add(step);
    }
    None
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    // Asked of addresses a lazy view shows: as if the view were mapped.
    if !base.is_null() {
        materialize_for(base as usize, size, Touch::TitleCall);
    }
    let (lowest, highest) = address_range(flags);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
            2 * MIB
        } else {
            0
        },
    };
    let asked = protect;
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // shortcut: committing part of such a reservation later would fail
    // (the title's 23 calls never do); replace that part of the
    // placeholder then.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one. (Its
            // protection for the card is noted all the same: the parts of
            // one placeholder may differ.)
            note_gpu_protection(base as usize, size, asked);
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy (`victory_gpu`, decision 0007); placeholders cannot be
        // watched (their physical-page views are copied whole).
        if kind & MEM_RESERVE_PLACEHOLDER == 0 {
            kind |= MEM_WRITE_WATCH;
        }
    }
    const MEM_TOP_DOWN: u32 = 0x10_0000;
    // In the window, at the place our own walk of it found (see
    // [`own_search`], off unless asked for); from its top, as the system
    // finds it.
    let ours = constrained && kind & MEM_TOP_DOWN == 0 && own_search();
    let call = slow::begin(slow::What::Reserve, if constrained { lowest } else { base as usize }, size);
    let at = if ours
        && let Some(at) = reserve_first_fit(lowest, highest, size, requirements.Alignment, kind, protect)
    {
        at
    } else {
        // SAFETY: the title's own arguments, cleaned of console bits; the
        // parameter points at `requirements`, which outlives the call.
        unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                base,
                size,
                kind,
                protect,
                if constrained {
                    &mut parameter
                } else {
                    std::ptr::null_mut()
                },
                constrained.into(),
            )
        }
    };
    let took = call.end();
    if at.is_null() {
        let error = std::io::Error::last_os_error();
        if kind & MEM_COMMIT != 0 {
            commit_refused(size, "virtual memory", error);
        } else {
            tracing::warn!(
                size,
                kind = format_args!("{kind:#x}"),
                flags = format_args!("{flags:#x}"),
                %error,
                "XMemVirtualAlloc refused"
            );
        }
    }
    // A call that held the process's address space this long (upstream's
    // whole-PC hang was one such call, 27 s in the system's search): said
    // always, with what was asked, so that a stall can be checked against it.
    // (The title may ask for the call's error next: kept across the line.)
    if took >= slow::LONG {
        slow::keeping_last_error(|| tracing::warn!(
            ms = took.as_millis() as u64,
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            window = format_args!("{lowest:#x}..={highest:#x}"),
            align = requirements.Alignment,
            search = if !constrained {
                "none (an address given)"
            } else if ours {
                "ours, then the system's if it found nothing"
            } else {
                "the system's"
            },
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc: one call took long"
        ));
    }
    if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc"
        );
    }
    if !at.is_null() && !placeholder {
        victory_gpu::title_memory_allocated(at as usize, size);
    }
    // For hosts that cannot be asked whether memory is a placeholder (Wine)
    // and for lock-free `not_write_watched` checks (`VICTORY_STREAM_NOTICE_FAST=1`).
    if !at.is_null() && kind & MEM_RESERVE_PLACEHOLDER != 0 {
        victory_gpu::title_placeholder_reserved(at as usize, size);
    }
    // Write-combined: memory the title's CPU writes and does not read.
    if !at.is_null() && asked & 0x400 != 0 {
        victory_gpu::title_memory_write_combined(at as usize, size);
    }
    if !at.is_null() && victory_gpu::gpu_ro_noting() {
        // A new reservation: nothing of older memory there stays noted.
        if kind & MEM_RESERVE != 0
            && let Some((page_at, page_size)) = page_aligned_range(at as usize, size)
        {
            victory_gpu::title_memory_gpu_writable(page_at, page_size);
        }
        note_gpu_protection(at as usize, size, asked);
    }
    // (the game asks for its 32-bit heap with kind 0x42000,
    // without the 64 KiB page bits: not `placeholder` above, though the host
    // makes a placeholder of it all the same.)
    if !at.is_null() && constrained && kind & MEM_COMMIT == 0 && flags & ADDRESS_32BIT != 0 {
        LOW_RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()).push((at as usize, size));
    }
    note_protection(asked, kind, flags, at as usize, size);
    at
}

/// What the title asks its memory to be (the console's protection, with the
/// bits that say how each processor reaches it: 0x200 uncached, 0x400
/// write-combined, 0x800 and on the GPU's): said for the 1st, 2nd, 4th.. time of
/// each, with how much so far. (For placing it: memory the CPU reaches
/// uncached or write-combined is memory it does not read.)
fn note_protection(protect: u32, kind: u32, flags: u64, at: usize, size: usize) {
    type Seen = std::collections::HashMap<(u32, u32, u64), (u64, usize)>;
    static SEEN: std::sync::Mutex<Option<Seen>> = std::sync::Mutex::new(None);
    let (n, bytes) = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let e = seen.get_or_insert_with(Default::default).entry((protect, kind, flags)).or_default();
        *e = (e.0 + 1, e.1 + size);
        *e
    };
    if n.is_power_of_two() {
        tracing::info!(
            "title memory asked for as protection {protect:#x}, kind {kind:#x}, flags {flags:#x}: {n} times, {} MB, last {at:#x}+{size:#x}",
            bytes >> 20
        );
    }
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // A lazy view is committed memory to the title.
    materialize_for(address as usize, 1, Touch::TitleCall);
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the
/// pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |f| f as usize);
                tracing::info!(found = at != 0, "xmem allocation hooks");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        );
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // shortcut: the host heap's addresses lie above 2^40, unlike the
    // console's; nothing seen builds ray-tracing structures in this memory
    // (the title uses its GPU heap). Sub-allocate from a
    // reservation below 2^40 if one does.
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        tracing::warn!(size, "XMemAllocDefault: the host heap is out of memory");
        return block.cast();
    }
    // SAFETY: the block holds the alignment (at least the header) and then
    // `size` bytes.
    unsafe {
        let user = block.add(layout.align());
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
        user.cast()
    }
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a
    // whole reservation, or a header-prefixed block.
    unsafe {
        if attributes & ALLOC_32BIT != 0 {
            slow::timed(slow::What::TitleFree, address as usize, 0, || VirtualFree(address, 0, MEM_RELEASE));
            return;
        }
        let user = address.cast::<u8>();
        let [size, align] = user.sub(HEADER).cast::<[usize; 2]>().read();
        dealloc(
            user.sub(align),
            Layout::from_size_align_unchecked(size, align),
        );
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

const PAGE: usize = 64 << 10;

struct Section {
    handle: HANDLE,
    pages: usize,
    /// A view of the whole section, kept ([`Section::window`]); 0 if the
    /// host gave none.
    window: std::sync::OnceLock<usize>,
    /// A bit per page: committed, as far as [`Section::window`] asked.
    committed: Box<[std::sync::atomic::AtomicU64]>,
}

impl Section {
    /// Where bytes of `n` pages from page `index` on can be written,
    /// whether or not the pages are mapped anywhere, committed.
    ///
    /// Every DirectStorage write mapped a view of its pages, committed it,
    /// faulted each of its 4 KiB pages in and unmapped it again, all of it
    /// under the process's one address-space lock, with 24 workers, the
    /// title's own mapping calls (about 100,000 views of one page) and our
    /// guards asking for the same lock. One view of the section, kept,
    /// costs that once per page.
    /// `VICTORY_SECTION_WINDOW=0`: a view for each write, as before.
    fn window(&self, index: usize, n: usize) -> Option<usize> {
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        static ON: LazyLock<bool> =
            LazyLock::new(|| std::env::var_os("VICTORY_SECTION_WINDOW").is_none_or(|v| v != "0"));
        if !*ON || index + n > self.pages {
            return None;
        }
        let base = *self.window.get_or_init(|| {
            // SAFETY: the whole of a section we own.
            unsafe { MapViewOfFile(self.handle, FILE_MAP_WRITE, 0, 0, self.pages * PAGE) }.Value as usize
        });
        if base == 0 {
            return None;
        }
        if crate::fast::enabled() {
            let mut page = index;
            let end = index + n;
            while page < end {
                let word_idx = page / 64;
                let bit_off = page % 64;
                let bits_in_word = (64 - bit_off).min(end - page);
                let mask = if bits_in_word == 64 {
                    u64::MAX
                } else {
                    ((1u64 << bits_in_word) - 1) << bit_off
                };
                if self.committed[word_idx].load(Ordering::Acquire) & mask == mask {
                    page += bits_in_word;
                    continue;
                }
                let missing = |p: usize| {
                    self.committed[p / 64].load(Ordering::Acquire) >> (p % 64) & 1 == 0
                };
                while page < end && !missing(page) {
                    page += 1;
                }
                if page >= end {
                    break;
                }
                let run = (page..end).take_while(|&p| missing(p)).count();
                if run == 0 {
                    continue;
                }
                let (at, len) = (base + page * PAGE, run * PAGE);
                if !slow::timed(slow::What::Commit, at, len, || commit(at, len)).0 {
                    return None;
                }
                self.mark_committed_words(page, run);
                page += run;
            }
            return Some(base + index * PAGE);
        }
        let missing = |page: usize| self.committed[page / 64].load(Ordering::Acquire) >> (page % 64) & 1 == 0;
        let mut page = index;
        while page < index + n {
            if !missing(page) {
                page += 1;
                continue;
            }
            let run = (page..index + n).take_while(|&p| missing(p)).count();
            if run == 0 {
                continue; // another worker committed it meanwhile
            }
            let (at, len) = (base + page * PAGE, run * PAGE);
            if !slow::timed(slow::What::Commit, at, len, || commit(at, len)).0 {
                return None;
            }
            for p in page..page + run {
                self.committed[p / 64].fetch_or(1 << (p % 64), Ordering::AcqRel);
            }
            page += run;
        }
        Some(base + index * PAGE)
    }

    /// Word-at-a-time atomic bitset mark for `[first, first + count)`.
    #[inline]
    fn mark_committed_words(&self, first: usize, count: usize) {
        let mut p = first;
        let end = first + count;
        while p < end {
            let w = p / 64;
            let bit = p % 64;
            let take = (64 - bit).min(end - p);
            let mask = if take == 64 {
                u64::MAX
            } else {
                ((1u64 << take) - 1) << bit
            };
            self.committed[w].fetch_or(mask, Ordering::AcqRel);
            p += take;
        }
    }

    #[inline]
    fn all_committed_words(&self, first: usize, count: usize) -> bool {
        let mut p = first;
        let end = first + count;
        while p < end {
            let w = p / 64;
            let bit = p % 64;
            let take = (64 - bit).min(end - p);
            let mask = if take == 64 {
                u64::MAX
            } else {
                ((1u64 << take) - 1) << bit
            };
            if self.committed[w].load(Ordering::Acquire) & mask != mask {
                return false;
            }
            p += take;
        }
        true
    }
}

impl Section {
    /// Commits the pages from `index` on that a view at `base` shows, unless
    /// all of them are ([`lean`]): committed for one view is for all.
    fn commit_shown(&self, index: usize, base: usize, len: usize) -> bool {
        use std::sync::atomic::Ordering;
        let end = (index + len / PAGE).min(self.pages);
        let count = end.saturating_sub(index);
        if crate::fast::enabled() {
            if lean() && self.all_committed_words(index, count) {
                return true;
            }
            if !counted(Call::Commit, slow::What::Commit, base, len, || commit(base, len)) {
                return false;
            }
            self.mark_committed_words(index, count);
            return true;
        }
        let pages = index..end;
        let bit = |p: usize| (&self.committed[p / 64], 1 << (p % 64));
        let done = || {
            pages.clone().all(|p| {
                let (word, bit) = bit(p);
                word.load(Ordering::Acquire) & bit != 0
            })
        };
        if lean() && done() {
            return true;
        }
        if !counted(Call::Commit, slow::What::Commit, base, len, || commit(base, len)) {
            return false;
        }
        for p in pages {
            let (word, bit) = bit(p);
            word.fetch_or(bit, Ordering::AcqRel);
        }
        true
    }
}

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Drop for Section {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        if let Some(&base) = self.window.get()
            && base != 0
        {
            // SAFETY: our view; whoever writes through it holds the section.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: base as *mut c_void,
                })
            };
        }
        victory_gpu::title_memory_section_gone(self.handle as usize);
        // SAFETY: our handle; views keep the section alive on their own.
        unsafe { CloseHandle(self.handle) };
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

#[derive(Default)]
struct Physical {
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// Placeholders that are some view's own, left by its unmapping: address
    /// and length. The title may have joined one with others since.
    holes: HashMap<usize, usize>,
}

impl Physical {
    /// What the page at `at` shows.
    fn slice_at(&self, at: usize) -> Option<Slice> {
        self.views
            .range(..=at)
            .next_back()
            .filter(|(base, (size, _))| at < *base + size)
            .map(|(base, (_, s))| Slice {
                index: s.index + (at - base) / PAGE,
                section: s.section.clone(),
            })
    }
}

/// The title's pages by number.
struct Pages {
    next_page: usize,
    pages: HashMap<usize, Slice>,
    /// Flat O(1) direct-indexed page table when `fast == true` (`VICTORY_HLE_FAST=1`):
    /// index `(page - FIRST_PAGE) >> 4`. Empty (0 bytes) when off.
    fast_slots: Vec<Option<Slice>>,
    fast: bool,
}

/// The first page number given out; 0 stays unused.
const FIRST_PAGE: usize = 0x10_0000;
/// Numbers from here on do not survive the title's 21-bit `number >> 4`
/// ([`FRAMES`]).
const PAGE_LIMIT: usize = 1 << 25;
const MAX_FAST_SLOTS: usize = (PAGE_LIMIT - FIRST_PAGE) / FRAMES;
const _: () = assert!(FRAMES == 16);

/// Whether the SAFE XMem streaming page-mapping fixes are enabled
/// (`VICTORY_XMEM_SAFE=1`; off by default so unset = `rel/v2.1-rc2` path
/// exactly):
/// - `63986c3` (PR #150): page numbers past 21 bits come from free runs only
/// - `9ac7f7a` (PR #195): avoid global remapping lock on read-only alias source check
/// - `d311ef0c4`: place single-page aliases directly without `Vec`/run scan
/// - `b03c8817d`: retry `commit()` after dropping spare D3D12 upload chunks (#1049)
fn xmem_safe() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_XMEM_SAFE").is_some_and(|v| v == "1"));
    *ON
}

impl Pages {
    #[inline]
    fn slot_index(page: usize) -> Option<usize> {
        if (FIRST_PAGE..PAGE_LIMIT).contains(&page) && (page - FIRST_PAGE) & (FRAMES - 1) == 0 {
            Some((page - FIRST_PAGE) >> 4)
        } else {
            None
        }
    }

    #[inline]
    fn get_page(&self, page: usize) -> Option<&Slice> {
        if self.fast {
            Self::slot_index(page).and_then(|idx| self.fast_slots.get(idx)?.as_ref())
        } else {
            self.pages.get(&page)
        }
    }

    #[inline]
    fn get_page_mut(&mut self, page: usize) -> Option<&mut Slice> {
        if self.fast {
            Self::slot_index(page).and_then(|idx| self.fast_slots.get_mut(idx)?.as_mut())
        } else {
            self.pages.get_mut(&page)
        }
    }

    #[inline]
    fn contains_page(&self, page: usize) -> bool {
        self.get_page(page).is_some()
    }

    fn insert_contiguous(&mut self, first: usize, section: &Arc<Section>, n: usize) {
        if self.fast {
            if let Some(base_idx) = Self::slot_index(first) {
                let end_idx = base_idx + n;
                if self.fast_slots.len() < end_idx {
                    self.fast_slots.resize(end_idx, None);
                }
                for index in 0..n {
                    self.fast_slots[base_idx + index] = Some(Slice {
                        section: section.clone(),
                        index,
                    });
                }
                return;
            }
        }
        for index in 0..n {
            let slice = Slice {
                section: section.clone(),
                index,
            };
            self.pages.insert(first + index * FRAMES, slice);
        }
    }

    fn remove_page(&mut self, page: usize) -> Option<Slice> {
        if self.fast {
            Self::slot_index(page).and_then(|idx| self.fast_slots.get_mut(idx)?.take())
        } else {
            self.pages.remove(&page)
        }
    }

    /// The first of `n` numbers, [`FRAMES`] apart, for new pages: after the
    /// last given while they fit the title's 21 bits (as before), then the
    /// lowest run of `n` freed ones. `None` if there is no such run.
    fn take(&mut self, n: usize) -> Option<usize> {
        self.take_with(n, xmem_safe())
    }

    /// [`take`], with `clamp_next` controlling whether falling back past the
    /// title's 21-bit limit moves `next_page` to [`PAGE_LIMIT`] (`63986c3`,
    /// PR #150) so later smaller takes never hand out an unallocated number
    /// already claimed by a free run.
    fn take_with(&mut self, n: usize, clamp_next: bool) -> Option<usize> {
        let len = n.checked_mul(FRAMES)?;
        let end = self.next_page.checked_add(len);
        if let Some(end) = end.filter(|&end| end <= PAGE_LIMIT) {
            let first = self.next_page;
            self.next_page = end;
            return Some(first);
        }
        static REUSING: std::sync::Once = std::sync::Once::new();
        REUSING.call_once(|| {
            tracing::info!("page numbers reach the title's 21 bits: freed ones given again");
        });
        if clamp_next {
            // From here on numbers come from the free runs only: those never
            // given, from `next_page` up, count as free there, and a later
            // `take` that fit in order gave one of them a second time.
            self.next_page = PAGE_LIMIT;
        }
        if self.fast {
            // `fast_slots` is already in strict sorted page-number order: find lowest free run
            // of `n` slots in O(slots) with zero heap allocation and zero sorting.
            if n == 0 {
                return Some(FIRST_PAGE);
            }
            if n > MAX_FAST_SLOTS {
                return None;
            }
            let mut run_start = 0usize;
            for (idx, slot) in self.fast_slots.iter().enumerate() {
                if slot.is_some() {
                    if idx - run_start >= n {
                        return Some(FIRST_PAGE + run_start * FRAMES);
                    }
                    run_start = idx + 1;
                }
            }
            return (MAX_FAST_SLOTS.saturating_sub(run_start) >= n)
                .then_some(FIRST_PAGE + run_start * FRAMES);
        }
        let mut used: Vec<usize> = self.pages.keys().copied().collect();
        used.sort_unstable();
        free_run(used, len)
    }
}

/// The lowest `start` from [`FIRST_PAGE`] where `len` (a multiple of
/// [`FRAMES`]) numbers up to [`PAGE_LIMIT`] are all outside `used`
/// (sorted).
fn free_run(used: impl IntoIterator<Item = usize>, len: usize) -> Option<usize> {
    let mut start = FIRST_PAGE;
    for at in used.into_iter().chain([PAGE_LIMIT]) {
        if at.checked_sub(start).is_some_and(|gap| gap >= len) {
            return Some(start);
        }
        start = start.max(at.checked_add(FRAMES)?);
    }
    None
}

/// Inline small-address storage for [`Shown`] (`VICTORY_HLE_FAST=1`): >99% of physical pages are
/// mapped at 1 or 2 virtual addresses (pool + tiled heap), avoiding 100k+ tiny heap `Vec`s.
enum ShownAddrs {
    One(usize),
    Two(usize, usize),
    Many(Vec<usize>),
}

impl ShownAddrs {
    #[inline]
    fn push(&mut self, addr: usize) {
        match self {
            ShownAddrs::One(a) => *self = ShownAddrs::Two(*a, addr),
            ShownAddrs::Two(a, b) => *self = ShownAddrs::Many(vec![*a, *b, addr]),
            ShownAddrs::Many(v) => v.push(addr),
        }
    }

    /// Removes all occurrences of `addr`; returns `true` when no addresses remain.
    #[inline]
    fn remove(&mut self, addr: usize) -> bool {
        match self {
            ShownAddrs::One(a) => *a == addr,
            ShownAddrs::Two(a, b) => {
                if *a == addr && *b == addr {
                    true
                } else if *a == addr {
                    *self = ShownAddrs::One(*b);
                    false
                } else if *b == addr {
                    *self = ShownAddrs::One(*a);
                    false
                } else {
                    false
                }
            }
            ShownAddrs::Many(v) => {
                v.retain(|&x| x != addr);
                match v.len() {
                    0 => true,
                    1 => {
                        *self = ShownAddrs::One(v[0]);
                        false
                    }
                    2 => {
                        *self = ShownAddrs::Two(v[0], v[1]);
                        false
                    }
                    _ => false,
                }
            }
        }
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(usize)) {
        match self {
            ShownAddrs::One(a) => f(*a),
            ShownAddrs::Two(a, b) => {
                f(*a);
                f(*b);
            }
            ShownAddrs::Many(v) => {
                for &a in v {
                    f(a);
                }
            }
        }
    }
}

/// Where the title sees its pages: [`Physical::views`] the other way.
/// Locked apart from them, and only for a moment ([`PAGES`]).
struct Shown {
    /// The addresses that show a page, by the page's section and index (legacy path).
    /// Views of more than [`SHORT`] pages are in `long`.
    pages: HashMap<(usize, usize), Vec<usize>>,
    /// Opt-in FxHash + inline small-vec map (`VICTORY_HLE_FAST=1`, empty when off).
    fast_pages: FxHashMap<(usize, usize), ShownAddrs>,
    /// Address, bytes, section, first page.
    long: Vec<(usize, usize, usize, usize)>,
    fast: bool,
}

impl Shown {
    fn new(fast: bool) -> Self {
        Self {
            pages: HashMap::new(),
            fast_pages: FxHashMap::default(),
            long: Vec::new(),
            fast,
        }
    }
}

/// Pages of a view noted page by page in [`Shown::pages`].
const SHORT: usize = 64;

/// Taken after [`PHYSICAL`] (and after [`PAGES`]) where multiple are held.
static SHOWN: LazyLock<FastRwLock<Shown>> =
    LazyLock::new(|| FastRwLock::new(Shown::new(crate::fast::enabled()), crate::fast::enabled()));

fn shown_mut() -> FastWriteGuard<'static, Shown> {
    SHOWN.write()
}

impl Shown {
    fn note(&mut self, base: usize, len: usize, slice: &Slice) {
        let section = Arc::as_ptr(&slice.section) as usize;
        if len / PAGE > SHORT {
            self.long.push((base, len, section, slice.index));
            return;
        }
        if self.fast {
            for k in 0..len / PAGE {
                let key = (section, slice.index + k);
                let addr = base + k * PAGE;
                match self.fast_pages.get_mut(&key) {
                    Some(addrs) => addrs.push(addr),
                    None => {
                        self.fast_pages.insert(key, ShownAddrs::One(addr));
                    }
                }
            }
            return;
        }
        for k in 0..len / PAGE {
            self.pages.entry((section, slice.index + k)).or_default().push(base + k * PAGE);
        }
    }

    fn forget(&mut self, base: usize, len: usize, slice: &Slice) {
        if len / PAGE > SHORT {
            self.long.retain(|view| view.0 != base);
            return;
        }
        let section = Arc::as_ptr(&slice.section) as usize;
        if self.fast {
            for k in 0..len / PAGE {
                let key = (section, slice.index + k);
                let empty = self
                    .fast_pages
                    .get_mut(&key)
                    .is_some_and(|addrs| addrs.remove(base + k * PAGE));
                if empty {
                    self.fast_pages.remove(&key);
                }
            }
            return;
        }
        for k in 0..len / PAGE {
            let key = (section, slice.index + k);
            if let Some(at) = self.pages.get_mut(&key) {
                at.retain(|&at| at != base + k * PAGE);
                if at.is_empty() {
                    self.pages.remove(&key);
                }
            }
        }
    }

    /// Pushes `(addr + lo, hi - lo)` for every virtual address showing `(section, index)` directly
    /// into `out` without intermediate per-page `Vec` allocation.
    #[inline]
    fn push_slice_range(
        &self,
        section: usize,
        index: usize,
        lo: usize,
        hi: usize,
        out: &mut Vec<(usize, usize)>,
    ) {
        let span = hi - lo;
        if self.fast {
            if let Some(addrs) = self.fast_pages.get(&(section, index)) {
                addrs.for_each(|at| out.push((at + lo, span)));
            }
        } else if let Some(addrs) = self.pages.get(&(section, index)) {
            for &at in addrs {
                out.push((at + lo, span));
            }
        }
        for &(base, len, of, first) in &self.long {
            if of == section && (first..first + len / PAGE).contains(&index) {
                out.push((base + (index - first) * PAGE + lo, span));
            }
        }
    }

    /// Where the title sees the page at `slice`: addresses and bytes.
    fn at(&self, slice: &Slice) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        self.push_slice_range(Arc::as_ptr(&slice.section) as usize, slice.index, 0, PAGE, &mut out);
        out
    }
}

/// See [`pages_written`].
pub(crate) fn stream_notice() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("VICTORY_STREAM_NOTICE").is_none_or(|v| v != "0"));
    *ON
}

/// The views, changed by the title's mapping calls; held for as long as
/// those take (the host maps, commits and unmaps under it).
static PHYSICAL: LazyLock<Mutex<Physical>> = LazyLock::new(Default::default);

fn physical() -> Held {
    let guard = PHYSICAL.lock().unwrap_or_else(|e| e.into_inner());
    HOLDING.set(true);
    Held(guard)
}

thread_local! {
    /// This thread holds [`PHYSICAL`]: a fault of its own in lazily mapped
    /// title memory cannot be made real here ([`materialize`]).
    static HOLDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`PHYSICAL`] held, and [`HOLDING`] said while it is.
struct Held(MutexGuard<'static, Physical>);

impl std::ops::Deref for Held {
    type Target = Physical;
    fn deref(&self) -> &Physical {
        &self.0
    }
}

impl std::ops::DerefMut for Held {
    fn deref_mut(&mut self) -> &mut Physical {
        &mut self.0
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        HOLDING.set(false);
    }
}

/// The title's pages. Apart from the views: DirectStorage looks pages up at
/// every request, from 24 workers, and used to wait there for the title's
/// mapping calls (12,000 waits of 1 to 170 ms in a load of 90 s). Written
/// only where the title allocates or frees pages. Taken after [`PHYSICAL`]
/// where both are.
static PAGES: LazyLock<FastRwLock<Pages>> = LazyLock::new(|| {
    let fast = crate::fast::enabled();
    FastRwLock::new(
        Pages {
            // Page numbers are opaque to titles.
            next_page: FIRST_PAGE,
            pages: HashMap::new(),
            fast_slots: Vec::new(),
            fast,
        },
        fast,
    )
});

fn page_table() -> FastReadGuard<'static, Pages> {
    PAGES.read()
}

fn page_table_mut() -> FastWriteGuard<'static, Pages> {
    PAGES.write()
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let Some(size) = n.checked_mul(PAGE).filter(|&s| s > 0) else {
        return 0;
    };
    // A pagefile-backed section of `size` bytes, its pages committed when
    // first mapped or written (`commit`): the title asks for 6.1
    // GiB at once, which a busy host often cannot commit (error 1450).
    // SAFETY: plain section creation.
    let handle = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            // Under Wine a committed section is a sparse file, free until
            // touched, and committing a reserved one page by page costs a
            // wineserver request each that scans every range committed so
            // far: commit it whole there.
            PAGE_READWRITE | if on_wine() { SEC_COMMIT } else { SEC_RESERVE },
            (size as u64 >> 32) as u32,
            size as u32,
            std::ptr::null(),
        )
    };
    if handle.is_null() {
        let error = std::io::Error::last_os_error();
        tracing::warn!(n, %error, "XMemAllocatePhysicalPages failed");
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
        return 0;
    }
    tracing::debug!(
        n,
        flags = format_args!("{flags:#x}"),
        "XMemAllocatePhysicalPages"
    );
    // For the GPU side's in-place census: only a committed section can be
    // opened as a host heap.
    victory_gpu::title_memory_section(handle as usize, size as u64, on_wine());
    let section = Arc::new(Section {
        handle,
        pages: n,
        window: std::sync::OnceLock::new(),
        committed: (0..n.div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
    });
    let mut table = page_table_mut();
    let Some(first) = table.take(n) else {
        drop(table);
        // The title keeps 21 bits of a number (`FRAMES`).
        tracing::warn!(n, "XMemAllocatePhysicalPages: out of page numbers");
        // SAFETY: checked non-null. The section goes with `section`.
        unsafe { count.write(0) };
        return 0;
    };
    table.insert_contiguous(first, &section, n);
    // Title memory is touched without our locks: a fault there may wait for
    // a mapping call, which takes them.
    drop(table);
    for index in 0..n {
        // SAFETY: the title passes room for `n` page numbers.
        unsafe { pages.add(index).write(first + index * FRAMES) };
    }
    1
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    // SAFETY: the title passes `n` page numbers.
    let numbers = unsafe { std::slice::from_raw_parts(pages, n) }.to_vec();
    let mut table = page_table_mut();
    // Dropped without the lock: the last page of a section unmaps its window.
    let gone: Vec<Slice> = numbers.iter().filter_map(|number| table.remove_page(*number)).collect();
    drop(table);
    drop(gone);
    1
}

/// A view of our own on consecutive slices of one section, committed and
/// writable, unmapped when dropped.
struct View {
    at: MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
}

impl View {
    /// Maps `n` slices from `slice` on.
    fn map(slice: &Slice, n: usize) -> Option<View> {
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let (offset, len) = ((slice.index * PAGE) as u64, n * PAGE);
        // SAFETY: slices of a section we own; the view is ours until dropped.
        let at = unsafe {
            MapViewOfFile(
                slice.section.handle,
                FILE_MAP_WRITE,
                (offset >> 32) as u32,
                offset as u32,
                len,
            )
        };
        if at.Value.is_null() {
            tracing::warn!(error = %std::io::Error::last_os_error(), n, "physical pages not mapped for a write");
            return None;
        }
        let view = View { at, len };
        if !commit(at.Value as usize, len) {
            tracing::warn!(error = %std::io::Error::last_os_error(), n, "physical pages not committed for a write");
            return None;
        }
        Some(view)
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the view holds `len` committed read-write bytes, ours
        // alone while `self` lives (other views of the slices only alias
        // them, as the console's do).
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(self.at) };
    }
}

/// The pages behind bytes `[offset, offset + len)` of `pages` (64 KiB
/// each), as runs of consecutive slices of one section: each run's first
/// slice and its length in pages. One look at the page table. `None`
/// if a page is unknown or `pages` ends early.
fn runs(pages: &[usize], offset: usize, len: usize) -> Option<Vec<(Slice, usize)>> {
    let end = offset.checked_add(len)?;
    let pages = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
    let table = page_table();
    let mut runs: Vec<(Slice, usize)> = Vec::new();
    for page in pages {
        let Some(slice) = table.get_page(*page) else {
            tracing::warn!(page, offset, len, "a physical page the title does not own (any more)");
            return None;
        };
        match runs.last_mut() {
            Some((first, n))
                if Arc::ptr_eq(&first.section, &slice.section)
                    && slice.index == first.index + *n =>
            {
                *n += 1;
            }
            _ => runs.push((slice.clone(), 1)),
        }
    }
    Some(runs)
}

/// Whether the title owns every page under bytes `[offset, offset + len)`.
pub(crate) fn pages_known(pages: &[usize], offset: usize, len: usize) -> bool {
    let table = page_table();
    pages
        .get(offset / PAGE..(offset + len).div_ceil(PAGE))
        .is_some_and(|pages| pages.iter().all(|page| table.contains_page(*page)))
}

/// Where the title sees the pages under bytes `[offset, offset + len)` now,
/// in order (for the streaming trace: whether that changed while a request
/// wrote them).
pub(crate) fn pages_shown(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let numbers = pages.get(offset / PAGE..(offset + len).div_ceil(PAGE)).unwrap_or_default();
    if crate::fast::enabled() {
        let mut at: Vec<(usize, usize)> = Vec::with_capacity(numbers.len());
        {
            // Lock hierarchy: `PAGES -> SHOWN` (never reversed).
            let table = page_table();
            let shown = SHOWN.read();
            for &n in numbers {
                if let Some(slice) = table.get_page(n) {
                    shown.push_slice_range(Arc::as_ptr(&slice.section) as usize, slice.index, 0, PAGE, &mut at);
                }
            }
        }
        at.sort_unstable();
        return at;
    }
    let slices: Vec<Slice> = {
        let table = page_table();
        numbers.iter().filter_map(|n| table.get_page(*n)).cloned().collect()
    };
    let shown = SHOWN.read();
    let mut at: Vec<(usize, usize)> = slices.iter().flat_map(|slice| shown.at(slice)).collect();
    at.sort_unstable();
    at
}

/// Copies `data` into physical pages, from `offset` bytes into the first,
/// whether or not they are mapped anywhere (DirectStorage destinations).
/// One view per run of consecutive pages, not one per page: each view
/// costs a map, a commit and an unmap (which flushes every core's TLB).
/// False if a page is unknown or the host fails.
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    let Some(runs) = runs(pages, offset, data.len()) else {
        return false;
    };
    let (mut within, mut done) = (offset % PAGE, 0);
    for (slice, n) in &runs {
        let k = (n * PAGE - within).min(data.len() - done);
        if let Some(at) = slice.section.window(slice.index, *n) {
            // SAFETY: committed bytes of the section's view, which `runs`
            // holds; the title's other uses of them race as on the console.
            unsafe { std::ptr::copy_nonoverlapping(data[done..].as_ptr(), (at + within) as *mut u8, k) };
        } else {
            let Some(mut view) = View::map(slice, *n) else {
                return false;
            };
            view.bytes()[within..within + k].copy_from_slice(&data[done..done + k]);
        }
        (within, done) = (0, done + k);
    }
    true
}

/// Bytes `[offset, offset + len)` of physical pages, writable in place
/// until dropped: DirectStorage decodes into it instead of a buffer it
/// would then copy.
pub(crate) struct PageWindow {
    view: Window,
    within: usize,
    len: usize,
}

enum Window {
    /// In the section's own view, which the section holds.
    Kept(usize, #[expect(dead_code, reason = "held for the view")] Arc<Section>),
    Own(View),
}

impl PageWindow {
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        let (within, len) = (self.within, self.len);
        match &mut self.view {
            // SAFETY: committed bytes of the section's view, ours alone as
            // far as the runtime goes (other views alias them, as the
            // console's do).
            Window::Kept(at, _) => unsafe { std::slice::from_raw_parts_mut((*at + within) as *mut u8, len) },
            Window::Own(view) => &mut view.bytes()[within..within + len],
        }
    }
}

/// A window on bytes `[offset, offset + len)` of `pages` when they are
/// consecutive pages of one allocation (how titles usually hand them out);
/// `None` otherwise (pages of several allocations, out of order, or
/// unknown, or a host failure), which `write_physical` then handles or
/// reports.
pub(crate) fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    if crate::fast::enabled() {
        let end = offset.checked_add(len)?;
        let touched = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
        let (&first_page, rest) = touched.split_first()?;
        let (slice, n) = {
            let table = page_table();
            let Some(first) = table.get_page(first_page) else {
                tracing::warn!(page = first_page, offset, len, "a physical page the title does not own (any more)");
                return None;
            };
            for (k, &page) in rest.iter().enumerate() {
                let Some(next) = table.get_page(page) else {
                    tracing::warn!(page, offset, len, "a physical page the title does not own (any more)");
                    return None;
                };
                if !Arc::ptr_eq(&first.section, &next.section) || next.index != first.index + k + 1 {
                    return None;
                }
            }
            (first.clone(), touched.len())
        };
        let view = match slice.section.window(slice.index, n) {
            Some(at) => Window::Kept(at, slice.section.clone()),
            None => Window::Own(View::map(&slice, n)?),
        };
        return Some(PageWindow {
            view,
            within: offset % PAGE,
            len,
        });
    }
    let runs = runs(pages, offset, len)?;
    let [(slice, n)] = runs.as_slice() else {
        return None;
    };
    let view = match slice.section.window(slice.index, *n) {
        Some(at) => Window::Kept(at, slice.section.clone()),
        None => Window::Own(View::map(slice, *n)?),
    };
    Some(PageWindow {
        view,
        within: offset % PAGE,
        len,
    })
}

thread_local! {
    static SHOWN_SCRATCH: std::cell::RefCell<(Vec<(usize, usize)>, Vec<(usize, usize)>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// Fast-path [`shown_at`] filling reusable buffers with zero `Arc<Section>` clones
/// and zero per-page `Vec` allocations (lock hierarchy: `PAGES -> SHOWN`).
fn shown_at_into(
    pages: &[usize],
    offset: usize,
    len: usize,
    pieces: &mut Vec<(usize, usize)>,
    out: &mut Vec<(usize, usize)>,
) {
    pieces.clear();
    out.clear();
    let Some(end) = offset.checked_add(len) else {
        return;
    };
    let first = offset / PAGE;
    let Some(touched) = pages.get(first..end.div_ceil(PAGE)) else {
        return;
    };
    {
        let table = page_table();
        let shown = SHOWN.read();
        for (i, &page) in touched.iter().enumerate() {
            let Some(slice) = table.get_page(page) else {
                continue;
            };
            let lo = if i == 0 { offset % PAGE } else { 0 };
            let hi = (end - (first + i) * PAGE).min(PAGE);
            shown.push_slice_range(Arc::as_ptr(&slice.section) as usize, slice.index, lo, hi, pieces);
        }
    }
    if pieces.is_empty() {
        return;
    }
    if pieces.len() > 1 {
        pieces.sort_unstable();
    }
    for &(at, bytes) in pieces.iter() {
        match out.last_mut() {
            Some((start, n)) if *start + *n == at => *n += bytes,
            _ => out.push((at, bytes)),
        }
    }
}

/// The title addresses that show bytes `[offset, offset + len)` of `pages`
/// now, byte for byte, as runs (address, bytes) in address order: a write
/// to the pages through a view of our own ([`page_window`],
/// [`write_physical`]) lands there too, and nothing that watches those
/// addresses sees it. Empty if no view shows them. Byte for byte, not by
/// whole pages: the title packs several small textures into one page and
/// fills each with a request of its own.
pub(crate) fn shown_at(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    if crate::fast::enabled() {
        let mut pieces = Vec::new();
        let mut runs = Vec::new();
        shown_at_into(pages, offset, len, &mut pieces, &mut runs);
        return runs;
    }
    let Some(end) = offset.checked_add(len) else {
        return Vec::new();
    };
    let first = offset / PAGE;
    let Some(touched) = pages.get(first..end.div_ceil(PAGE)) else {
        return Vec::new();
    };
    let slices: Vec<Option<Slice>> = {
        let table = page_table();
        touched.iter().map(|page| table.get_page(*page).cloned()).collect()
    };
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    {
        let shown = SHOWN.read();
        for (i, slice) in slices.iter().enumerate() {
            let Some(slice) = slice else { continue };
            // The bytes of this page that the write covers.
            let lo = if i == 0 { offset % PAGE } else { 0 };
            let hi = (end - (first + i) * PAGE).min(PAGE);
            pieces.extend(shown.at(slice).into_iter().map(|(at, _)| (at + lo, hi - lo)));
        }
    }
    pieces.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (at, bytes) in pieces {
        match runs.last_mut() {
            Some((start, n)) if *start + *n == at => *n += bytes,
            _ => runs.push((at, bytes)),
        }
    }
    runs
}

/// DirectStorage has put bytes `[offset, offset + len)` of `pages` into
/// memory, through a view of our own: the GPU side is told where the title
/// sees them, so that what it copied there before they arrived (a texture
/// uploaded when its view was written holds whatever the pages held then)
/// is copied again. Call when the bytes are there.
/// `VICTORY_STREAM_NOTICE=0`: not told; what is then done is
/// `VICTORY_PAGE_WRITES`' to say (`victory_gpu::title_memory_written`).
pub(crate) fn pages_written(pages: &[usize], offset: usize, len: usize) {
    if len == 0 {
        return;
    }
    if crate::fast::enabled() {
        let (mut pieces, mut runs) = SHOWN_SCRATCH
            .try_with(|cell| {
                cell.try_borrow_mut()
                    .map(|mut pair| std::mem::take(&mut *pair))
                    .unwrap_or_default()
            })
            .unwrap_or_default();
        shown_at_into(pages, offset, len, &mut pieces, &mut runs);
        let notice = stream_notice();
        for &(at, bytes) in &runs {
            if notice {
                victory_gpu::stream_memory_written(at, bytes, true);
            } else {
                victory_gpu::title_memory_written(at, bytes, true);
            }
        }
        pieces.clear();
        runs.clear();
        if pieces.capacity() <= 256 && runs.capacity() <= 256 {
            let _ = SHOWN_SCRATCH.try_with(|cell| {
                if let Ok(mut pair) = cell.try_borrow_mut() {
                    *pair = (pieces, runs);
                }
            });
        }
        return;
    }
    for (at, bytes) in shown_at(pages, offset, len) {
        if stream_notice() {
            victory_gpu::stream_memory_written(at, bytes, true);
        } else {
            victory_gpu::title_memory_written(at, bytes, true);
        }
    }
}

/// What the title's mapping calls cost since the last asking, for the
/// streaming log, counted only while that log is on: calls, pages,
/// milliseconds in all, the longest one's and waiting for the lock; the same
/// of the GPU's page-mapping copies ([`map_aliases`], or [`map_alias`]
/// called alone; calls and milliseconds); by system call (unmap, split, map,
/// commit) how many and their milliseconds; and of the pages those copies
/// map, how many, and how many of them show the section page after the one
/// the page before them shows (what one view could show with it:
/// [`alias_runs`]).
///
/// (A copy of mappings was counted twice, once as the batch and once per
/// range, when one thread maps: the streaming log's copies' calls and
/// milliseconds were up to twice what they were.)
static MAPPING: [std::sync::atomic::AtomicU64; 17] = [const { std::sync::atomic::AtomicU64::new(0) }; 17];

/// The streaming log's line of mapping costs ([`MAPPING`]), then, with
/// `VICTORY_LAZY_VIEWS=1` or `VICTORY_SOFT_VIEWS`, of the views kept in the
/// books alone, since the last line: noted, let go untouched, made real;
/// noted by the title's mapping calls and by page-mapping copies; made real
/// by a fault of the title's code, by a fault of other code, asked for by
/// the GPU side, by a call of the title's; reads of the GPU side served
/// from the pages and their KiB ([`Soft`]); and how many such views there
/// are now.
pub(crate) fn map_costs() -> Option<String> {
    static BEFORE: Mutex<[u64; SOFT_FIELDS]> = Mutex::new([0; SOFT_FIELDS]);
    let mapping: [u64; 17] = std::array::from_fn(|i| MAPPING[i].swap(0, Ordering::Relaxed));
    let mut soft = soft_since(&mut BEFORE.lock().unwrap_or_else(|e| e.into_inner())).to_vec();
    soft[Soft::ReadBytes as usize] >>= 10;
    soft.push(LAZY_N.load(Ordering::Relaxed) as u64);
    let books = lazy_views() || soft_views() != 0;
    let n: Vec<u64> = mapping.iter().chain(if books { &soft[..] } else { &[] }).copied().collect();
    let time = |i: usize| matches!(i, 2 | 3 | 4 | 6 | 8 | 10 | 12 | 14);
    (n[0] + n[5] > 0).then(|| {
        let all: Vec<String> = n
            .iter()
            .enumerate()
            .map(|(i, &n)| if time(i) { n / 1_000_000 } else { n })
            .map(|n| n.to_string())
            .collect();
        all.join("\t")
    })
}

/// The system calls that change a mapping, as [`MAPPING`] counts them.
#[derive(Clone, Copy)]
enum Call {
    Unmap = 7,
    Split = 9,
    Map = 11,
    Commit = 13,
}

/// Runs `f`, a system call (`what`, on `len` bytes at `at`), and counts it
/// while the streaming log is on; one that takes long is said always
/// ([`slow`]).
fn counted<T>(call: Call, what: slow::What, at: usize, len: usize, f: impl FnOnce() -> T) -> T {
    let (done, took) = slow::timed(what, at, len, f);
    if super::dstorage::stream_log::on() {
        MAPPING[call as usize].fetch_add(1, Ordering::Relaxed);
        MAPPING[call as usize + 1].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    }
    done
}

/// Counts a mapping call when dropped.
struct Costed {
    started: std::time::Instant,
    /// `None`: a copy of mappings.
    pages: Option<usize>,
    waited: u64,
}

impl Costed {
    fn begin(pages: Option<usize>) -> Option<Costed> {
        super::dstorage::stream_log::on().then(|| Costed { started: std::time::Instant::now(), pages, waited: 0 })
    }
}

impl Drop for Costed {
    fn drop(&mut self) {
        let ns = self.started.elapsed().as_nanos() as u64;
        let Some(pages) = self.pages else {
            MAPPING[5].fetch_add(1, Ordering::Relaxed);
            MAPPING[6].fetch_add(ns, Ordering::Relaxed);
            return;
        };
        for (i, n) in [1, pages as u64, ns].into_iter().enumerate() {
            MAPPING[i].fetch_add(n, Ordering::Relaxed);
        }
        MAPPING[3].fetch_max(ns, Ordering::Relaxed);
        MAPPING[4].fetch_add(self.waited, Ordering::Relaxed);
    }
}

/// Whether a mapping change asks the host only for what it needs: no split
/// of a placeholder that is already the view's own, no commit of section
/// pages that are committed (`VICTORY_MAP_LEAN=0`: both every time, as
/// before).
///
/// All of the title's streaming goes through one thread, which maps the
/// pages of a batch and then submits it. Each call waits for the process's
/// one address-space lock, behind the guards' and the driver's: 200 to 400
/// us a page in the world against 10 in a menu, 2 to 4 s of every 5 s of
/// that thread (runs stream-1 and -2; all six stacks taken of it in the
/// opening were in these calls), so that models came as fast as their pages
/// could be mapped. A page took up to four calls (unmap, split, map,
/// commit), twice: the title maps a page into its pool and then has the GPU
/// map it into its tiled heap.
fn lean() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_MAP_LEAN").is_none_or(|v| v != "0"));
    *ON
}

/// The title's streaming thread runs below normal priority, as do sixteen
/// workers of ours when pipelines are made; on the console nothing else
/// wants its core. Called where that thread maps and submits: lifts a
/// thread that is below normal to above it (`VICTORY_STREAM_PRIORITY=0`:
/// left as the title set it).
pub(crate) fn lift_thread() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("VICTORY_STREAM_PRIORITY").is_none_or(|v| v != "0"));
    if !*ON {
        return;
    }
    if crate::fast::enabled() {
        thread_local! {
            static LIFTED_EPOCH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        }
        let epoch = crate::fast::priority_epoch();
        if LIFTED_EPOCH.get() == epoch {
            return;
        }
        // SAFETY: plain calls on this thread.
        unsafe {
            let thread = GetCurrentThread();
            if matches!(GetThreadPriority(thread), -2..0) {
                SetThreadPriority(thread, THREAD_PRIORITY_ABOVE_NORMAL);
            }
        }
        LIFTED_EPOCH.set(epoch);
        return;
    }
    // SAFETY: plain calls on this thread.
    unsafe {
        let thread = GetCurrentThread();
        if matches!(GetThreadPriority(thread), -2..0) {
            SetThreadPriority(thread, THREAD_PRIORITY_ABOVE_NORMAL);
        }
    }
}

/// Renderer port 1 (`VICTORY_PORT_CONSTANTS=1`; the GPU side's half is
/// `victory_gpu`'s `port`): read here for xmem's part, [`arrange`].
fn port_on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("VICTORY_PORT_CONSTANTS").is_ok_and(|v| v.trim() == "1"));
    *ON
}

/// The title's reservations of 64 KiB pages for 32-bit graphics memory:
/// base and bytes (one, of 185 MB, in the game).
static LOW_RESERVATIONS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Pages given another place in their section so far by [`arrange`], and
/// the times it found a page that was not fresh.
static ARRANGED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Before `pages` are mapped at `base`: if `base` lies in a 32-bit graphics
/// reservation ([`LOW_RESERVATIONS`]) whose pages are all one section of
/// the same size, the page numbers are given the slices of that section in
/// the reservation's address order (each page at its offset in the
/// reservation), so that the reservation becomes one stretch of the section
/// and the GPU side can open it as one heap.
///
/// The game takes all the pages of its 185 MB heap in one call
/// and maps its five pieces in another order than their addresses (run
/// port1-1: "Scattered"). Only fresh slices are exchanged: never mapped,
/// never written (no commit bit), so every page still reads as zeros and
/// which slice a number names is not observable by the title.
fn arrange(base: usize, pages: &[usize]) {
    let Some((first, bytes)) = LOW_RESERVATIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .copied()
        .find(|&(at, len)| at <= base && base + pages.len() * PAGE <= at + len)
    else {
        return;
    };
    let mut table = page_table_mut();
    let Some(section) = pages.first().and_then(|p| table.get_page(*p)).map(|s| s.section.clone()) else {
        return;
    };
    if section.pages * PAGE < bytes
        || !pages.iter().all(|p| table.get_page(*p).is_some_and(|s| Arc::ptr_eq(&s.section, &section)))
    {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
            tracing::warn!(
                at = format_args!("{base:#x}"),
                pages = pages.len(),
                section_pages = section.pages,
                reservation = bytes / PAGE,
                "renderer port 1: pages mapped into the 32-bit heap are not of one section as big as it: left where they are"
            );
        }
        return;
    }
    let fresh = |index: usize| section.committed[index / 64].load(Ordering::Acquire) >> (index % 64) & 1 == 0;
    // Which number has which slice of the section.
    let mut owner: HashMap<usize, usize> = if table.fast {
        table
            .fast_slots
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| {
                let s = slot.as_ref()?;
                Arc::ptr_eq(&s.section, &section).then_some((s.index, FIRST_PAGE + idx * FRAMES))
            })
            .collect()
    } else {
        table
            .pages
            .iter()
            .filter(|(_, s)| Arc::ptr_eq(&s.section, &section))
            .map(|(&number, s)| (s.index, number))
            .collect()
    };
    let mut moved = 0u64;
    for (i, number) in pages.iter().enumerate() {
        let want = (base - first) / PAGE + i;
        let Some(have) = table.get_page(*number).map(|s| s.index) else {
            continue;
        };
        if have == want {
            continue;
        }
        if !fresh(have) || !fresh(want) {
            ARRANGED[1].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        if let Some(other) = owner.get(&want).copied()
            && let Some(slice) = table.get_page_mut(other)
        {
            slice.index = have;
            owner.insert(have, other);
        }
        if let Some(slice) = table.get_page_mut(*number) {
            slice.index = want;
        }
        owner.insert(want, *number);
        moved += 1;
    }
    if moved > 0 {
        let all = ARRANGED[0].fetch_add(moved, Ordering::Relaxed) + moved;
        tracing::info!(
            at = format_args!("{base:#x}"),
            pages = pages.len(),
            moved,
            all,
            not_fresh = ARRANGED[1].load(Ordering::Relaxed),
            "renderer port 1: the title's 32-bit graphics pages given their section's slices in address order"
        );
    }
}

/// Whether a page mapping that shows the pages asked for already, at those
/// addresses, is left alone (`VICTORY_REMAP_SAME=1`; off by default so unset =
/// `rel/v2.1-rc2` path exactly; ported from `b2dfede2a`). The views stay as
/// they are, and their guards too (a guard says the title wrote the pages, and
/// the pages are the same).
fn remap_same() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_REMAP_SAME").is_some_and(|v| v == "1"));
    *ON
}

/// Page mappings left alone ([`remap_same`]): calls and pages, since the start.
static REMAP_SAVED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Counts a mapping left alone; said in the log on the first and every
/// 4,096th.
fn remap_saved(pages: usize) {
    let calls = REMAP_SAVED[0].fetch_add(1, Ordering::Relaxed) + 1;
    let all = REMAP_SAVED[1].fetch_add(pages as u64, Ordering::Relaxed) + pages as u64;
    if calls == 1 || calls.is_multiple_of(4096) {
        tracing::info!(
            calls,
            pages = all,
            "page mappings that showed the same pages already were left alone (VICTORY_REMAP_SAME=1)"
        );
    }
}

impl Physical {
    /// Whether a view shows `slice` at `at` now.
    fn shows(&self, at: usize, slice: &Slice) -> bool {
        self.slice_at(at).is_some_and(|shown| Arc::ptr_eq(&shown.section, &slice.section) && shown.index == slice.index)
    }
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
/// Unknown page numbers always leave the old mapping intact because the title
/// can still read that buffer after a failed remap.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    victory_gpu::title_memory_freed_gathered(|| {
        map_pages(address, n, pages, lazy_views() || soft_views() & SOFT_POOL != 0)
    })
}

/// [`XMemMapPhysicalPages`]; `lazy`: views are mapped on the host when first
/// touched ([`lazy_views`], [`soft_views`]).
fn map_pages(address: *mut c_void, n: usize, pages: *const usize, lazy: bool) -> *mut c_void {
    map_pages_as(address, n, pages, lazy, remap_same())
}

/// [`map_pages`], with `skip_same` controlling [`remap_same`] so tests can
/// exercise both unset and enabled behaviour in one process.
fn map_pages_as(address: *mut c_void, n: usize, pages: *const usize, lazy: bool, skip_same: bool) -> *mut c_void {
    let base = address as usize;
    if crate::fast::enabled() && n == 1 && !pages.is_null() {
        // Zero-allocation stack fast path for single-page remaps (the title's hot streaming path).
        // Read before any lock is taken, as below.
        // SAFETY: the title passes 1 page number.
        let single_page = unsafe { *pages };
        if port_on() {
            arrange(base, std::slice::from_ref(&single_page));
        }
        let mut costed = Costed::begin(Some(1));
        let _called = victory_gpu::timeline::span("the title's XMemMapPhysicalPages");
        let _busy = Busy::begin();
        let _changing = victory_gpu::title_memory_remapping();
        let mut physical = physical();
        if let Some(costed) = &mut costed {
            costed.waited = costed.started.elapsed().as_nanos() as u64;
        }
        let slice = {
            let table = page_table();
            let Some(slice) = table.get_page(single_page) else {
                drop(table);
                tracing::warn!(page = single_page, "XMemMapPhysicalPages: unknown page");
                return std::ptr::null_mut();
            };
            if skip_same && physical.shows(base, slice) {
                drop(table);
                remap_saved(1);
                return address;
            }
            slice.clone()
        };
        unmap(&mut physical, base, PAGE);
        if !place(&mut physical, base, PAGE, slice, lazy.then_some(Soft::NotedPool)) {
            return std::ptr::null_mut();
        }
        return address;
    }
    // Read before any lock is taken: a fault in title memory may wait for
    // the mapping call that holds them.
    // SAFETY: the title passes `n` page numbers, or null.
    let pages = (!pages.is_null()).then(|| unsafe { std::slice::from_raw_parts(pages, n) }.to_vec());
    if port_on()
        && let Some(pages) = &pages
    {
        arrange(base, pages);
    }
    let mut costed = Costed::begin(Some(n));
    let _called = victory_gpu::timeline::span("the title's XMemMapPhysicalPages");
    let _busy = Busy::begin();
    // Until the pages are mapped again: `unmap` takes whole views away and
    // maps what stays of them again, and a mapped view is a reservation
    // until it is committed. A read of title memory in place must not fall
    // into that gap (`victory_gpu::title_memory_remapping`). Taken before
    // the views, as everywhere: a reader that holds it may fault into a
    // lazy view and need the views to make it real ([`materialize`]).
    let _changing = victory_gpu::title_memory_remapping();
    let mut physical = physical();
    if let Some(costed) = &mut costed {
        costed.waited = costed.started.elapsed().as_nanos() as u64;
    }
    // Pages that show the pages asked for already, at these addresses:
    // nothing to do (`VICTORY_REMAP_SAME=1`).
    if let Some(pages) = &pages
        && n > 0
        && skip_same
        && {
            let table = page_table();
            pages.iter().enumerate().all(|(i, page)| {
                table.get_page(*page).is_some_and(|slice| physical.shows(base + i * PAGE, slice))
            })
        }
    {
        remap_saved(n);
        return address;
    }
    let Some(pages) = pages else {
        unmap(&mut physical, base, n * PAGE);
        return address;
    };
    let slices = {
        let table = page_table();
        pages.into_iter().map(|page| table.get_page(page).cloned().ok_or(page)).collect::<Result<Vec<_>, _>>()
    };
    let slices = match slices {
        Ok(slices) => slices,
        Err(page) => {
            tracing::warn!(page, "XMemMapPhysicalPages: unknown page");
            return std::ptr::null_mut();
        }
    };
    unmap(&mut physical, base, n * PAGE);
    let mut i = 0;
    while i < n {
        let first = slices[i].clone();
        // One view per run of consecutive slices of one section.
        let run = 1 + slices[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(s, k)| Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k)
            .count();
        if !place(&mut physical, base + i * PAGE, run * PAGE, first, lazy.then_some(Soft::NotedPool)) {
            return std::ptr::null_mut();
        }
        i += run;
    }
    address
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    victory_gpu::title_memory_freed_gathered(|| map_physical_pages_scatter_inner(addresses, n, pages))
}

fn map_physical_pages_scatter_inner(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    lift_thread();
    if side_by_side() > 1 && n > 1 {
        // Read before any lock is taken, as in `XMemMapPhysicalPages`.
        let wanted: Vec<(usize, usize)> = (0..n)
            // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
            .map(|i| unsafe { (*addresses.add(i) as usize, if pages.is_null() { 0 } else { *pages.add(i) }) })
            .collect();
        if wanted.iter().all(|w| w.0 % PAGE == 0) {
            return scatter(&wanted).into();
        }
    }
    for i in 0..n {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let (address, page) = unsafe {
            (
                *addresses.add(i),
                if pages.is_null() || *pages.add(i) == 0 {
                    std::ptr::null()
                } else {
                    pages.add(i)
                },
            )
        };
        if XMemMapPhysicalPages(address, 1, page).is_null() {
            return 0;
        }
    }
    1
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well,
/// in place of what `to` shows; `from` 0 unmaps. The GPU's page-mapping
/// copies (`victory_gpu`, queue `CopyPageMappingsBatchX`):
/// the title maps pages into a pool view, then has the GPU map them into its tiled
/// heap. Page by page; false if a source page is not mapped physical memory,
/// with the destination left as it was.
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    let _costed = Costed::begin(None);
    alias(to, from, len)
}

/// [`map_alias`], not counted as a call of its own.
fn alias(to: u64, from: u64, len: u64) -> bool {
    alias_as(to, from, len, alias_runs(), soft_views() & SOFT_COPIES != 0)
}

/// [`alias`]; `runs`: a view per run of consecutive section pages
/// ([`alias_runs`]), else a view per page; `lazy`: the views are kept in the
/// books alone ([`soft_views`]), a page each.
fn alias_as(to: u64, from: u64, len: u64, runs_in_one: bool, lazy: bool) -> bool {
    let (to, from, len) = (to as usize, from as usize, len as usize);
    let lazy = lazy.then_some(Soft::NotedCopies);
    let _busy = Busy::begin();
    // As in `XMemMapPhysicalPages`: no read in place meets the gap (taken
    // before the views, as there).
    let _changing = victory_gpu::title_memory_remapping();
    let mut physical = physical();
    alias_held(&mut physical, to, from, len, runs_in_one, lazy, remap_same(), xmem_safe())
}

/// [`alias_as`] with the change of mapping and [`PHYSICAL`] held by the caller.
#[allow(clippy::too_many_arguments)]
fn alias_held(
    physical: &mut Physical,
    to: usize,
    from: usize,
    len: usize,
    runs_in_one: bool,
    lazy: Option<Soft>,
    skip_same: bool,
    single_fast: bool,
) -> bool {
    // Every page of `to` shows what `from` shows there already: nothing to do
    // (`VICTORY_REMAP_SAME=1`).
    if from != 0
        && len > 0
        && skip_same
        && (0..len)
            .step_by(PAGE)
            .all(|k| physical.slice_at(from + k).is_some_and(|slice| physical.shows(to + k, &slice)))
    {
        remap_saved(len.div_ceil(PAGE));
        return true;
    }
    // Every source page is looked at before the destination is touched:
    // `unmap` takes whole views away, so a source range that overlaps the
    // destination would lose its pages with it, and a source page that is not
    // mapped physical memory must fail the copy with the destination unchanged.
    // A single page cannot join another into a run (`d311ef0c4`, under
    // `VICTORY_XMEM_SAFE=1`): look it up and place it directly without a
    // `Vec<Slice>` or run scan.
    if single_fast && from != 0 && len == PAGE {
        let Some(slice) = physical.slice_at(from) else {
            return false;
        };
        unmap(physical, to, PAGE);
        if super::dstorage::stream_log::on() {
            MAPPING[15].fetch_add(1, Ordering::Relaxed);
        }
        return place(physical, to, PAGE, slice, lazy);
    }
    let mut slices: Vec<Slice> = Vec::new();
    if from != 0 {
        slices.reserve(len.div_ceil(PAGE));
        for k in (0..len).step_by(PAGE) {
            let Some(slice) = physical.slice_at(from + k) else {
                return false;
            };
            slices.push(slice);
        }
    }
    unmap(physical, to, len);
    if from == 0 {
        return true;
    }
    // A range mapped onto itself (shifted) is mapped page by page from the
    // pages looked at above.
    if to < from + len && from < to + len {
        for (k, slice) in slices.into_iter().enumerate() {
            if !place(physical, to + k * PAGE, PAGE, slice, lazy) {
                return false;
            }
        }
        return true;
    }
    let runs = runs_of(&slices);
    if super::dstorage::stream_log::on() {
        MAPPING[15].fetch_add(slices.len() as u64, Ordering::Relaxed);
        MAPPING[16].fetch_add((slices.len() - runs.len()) as u64, Ordering::Relaxed);
    }
    if runs_in_one && lazy.is_none() {
        // One view per run of consecutive section pages, where its
        // addresses are one placeholder or can be joined into one; else a
        // view a page, as before.
        let mut k = 0;
        for run in runs {
            let base = to + k * PAGE;
            let len = run * PAGE;
            let one = run > 1
                && if one_placeholder(physical, base, len) {
                    if !map(physical, base, len, slices[k].clone()) {
                        return false;
                    }
                    true
                } else {
                    // Memory no view of ours left holes in: mostly part of
                    // one placeholder the title reserved, which is cut there
                    // (else nothing is changed, and it goes page by page).
                    (k..k + run).all(|page| !physical.holes.contains_key(&(to + page * PAGE)))
                        && map_as(physical, base, len, slices[k].clone(), true)
                };
            if !one {
                for page in k..k + run {
                    if !map(physical, to + page * PAGE, PAGE, slices[page].clone()) {
                        return false;
                    }
                }
            }
            k += run;
        }
        return true;
    }
    for (k, slice) in slices.into_iter().enumerate() {
        if !place(physical, to + k * PAGE, PAGE, slice, lazy) {
            return false;
        }
    }
    true
}

/// Whether `[base, base + len)`, all placeholders after an unmapping, is
/// one placeholder of exactly that length now, so that a view of it all can
/// be mapped there: one already (the hole a view of that length left), or
/// several such holes side by side that cover it exactly, joined into one
/// here (one system call, counted as a split). Anything else (memory never
/// mapped, holes not known, a hole reaching past it) says no: the caller
/// maps page by page, as before.
fn one_placeholder(physical: &mut Physical, base: usize, len: usize) -> bool {
    // (`VirtualFree`'s flag to join placeholders; not in windows-sys.)
    const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
    if physical.holes.get(&base) == Some(&len) {
        return true;
    }
    let mut parts = Vec::new();
    let mut at = base;
    while at < base + len {
        match physical.holes.get(&at) {
            Some(&part) if part > 0 && at + part <= base + len => {
                parts.push(at);
                at += part;
            }
            _ => return false,
        }
    }
    if parts.len() < 2 {
        return false;
    }
    // SAFETY: acts only on placeholders, which our views left there.
    let joined = counted(Call::Split, slow::What::Join, base, len, || unsafe {
        VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS)
    }) != 0;
    if joined {
        for part in parts {
            physical.holes.remove(&part);
        }
        physical.holes.insert(base, len);
    }
    joined
}

/// The lengths of the runs of `slices` that are consecutive pages of one
/// section, in order.
fn runs_of(slices: &[Slice]) -> Vec<usize> {
    let mut runs: Vec<usize> = Vec::new();
    for (k, slice) in slices.iter().enumerate() {
        let continues = k > 0 && {
            let before = &slices[k - 1];
            Arc::ptr_eq(&before.section, &slice.section) && before.index + 1 == slice.index
        };
        match runs.last_mut() {
            Some(run) if continues => *run += 1,
            _ => runs.push(1),
        }
    }
    runs
}

/// Whether a page-mapping copy ([`map_alias`]) shows a run of consecutive
/// section pages through one view rather than a view a page
/// (`VICTORY_MAP_RUNS=1`; off by default: one view a page, as before).
///
/// Each view is a system call to map and one to unmap again (unmapping is
/// the dearest: 110 us a view in a cutscene, 330,000 of them in 4 minutes
/// of run x1440-streamlog), so a run of n pages in one view costs 2 calls
/// where it cost 2n. The streaming log's last two fields say how many of
/// the copies' pages continue a run. What it may cost: a later change of a
/// single page inside such a view unmaps all of it and maps the rest again
/// (`unmap`), three calls where one page alone took one.
fn alias_runs() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_MAP_RUNS").is_some_and(|v| v == "1"));
    *ON
}

/// Applies [`map_alias`] to each range in order. The aligned batched path
/// checks source availability across ranges before applying the first group.
pub fn map_aliases(ranges: &[(u64, u64, u64)]) -> bool {
    victory_gpu::title_memory_freed_gathered(|| map_aliases_inner(ranges))
}

fn map_aliases_inner(ranges: &[(u64, u64, u64)]) -> bool {
    let _costed = Costed::begin(None);
    lift_thread();
    if side_by_side() <= 1 {
        return one_after_another(ranges);
    }
    if ranges.iter().any(|&(to, from, len)| len != 0 && (to as usize % PAGE != 0 || from as usize % PAGE != 0)) {
        return one_after_another(ranges);
    }
    if map_once() {
        // The texture pass's notes of every group at the end, at once
        // (`VICTORY_MAP_ONCE=1`, ported from `59605c930`).
        return victory_gpu::title_memory_notes_gathered(|| map_aliases_batched(ranges));
    }
    map_aliases_batched(ranges)
}

/// [`map_aliases`] a range after the other, as [`map_alias`] would each:
/// with [`map_once`], under the locks taken once for them all.
fn one_after_another(ranges: &[(u64, u64, u64)]) -> bool {
    if map_once() {
        return alias_all(ranges, alias_runs(), soft_views() & SOFT_COPIES != 0, remap_same());
    }
    ranges.iter().all(|&(to, from, len)| alias(to, from, len))
}

/// Whether a page-mapping copy of many ranges (`CopyPageMappingsBatchX`,
/// [`map_aliases`]) takes the locks once for all of them rather than once a
/// range (`VICTORY_MAP_ONCE=1`; off by default: a range at a time, as before;
/// ported from `59605c930`).
///
/// On the single-thread path (`side_by_side() <= 1`), takes
/// `title_memory_remapping` and [`PHYSICAL`] once for the whole call, joins
/// consecutive constant-source pages into one unmapping ([`alias_constant`]),
/// and gathers the texture invalidation notes into one `REMAPPED` lock hold at
/// the end (`victory_gpu::title_memory_notes_gathered`). With several mapping
/// threads (`side_by_side() > 1`), gathers the texture invalidation notes into
/// one `REMAPPED` lock hold across all groups.
fn map_once() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_MAP_ONCE").is_some_and(|v| v == "1"));
    *ON
}

/// Whether slow page-mapping copies say how long they waited for the locks
/// and how long they mapped (`VICTORY_REMAP_TIMING=1`).
fn remap_timing() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_REMAP_TIMING").is_some_and(|v| v == "1"));
    *ON
}

/// A range of a page-mapping copy for [`alias_all`]: `len` bytes at `to`
/// to show what `from` shows (0: unmapped); `constant`: every page of it
/// shows the one page at `from` (the copy's pages mapped from one pool
/// page, which come a page a range).
struct Alias {
    to: usize,
    from: usize,
    len: usize,
    constant: bool,
}

/// `ranges` as [`alias_all`] does them: in order, with pages side by side
/// mapped from one and the same page joined into one range.
fn aliases_of(ranges: &[(u64, u64, u64)]) -> Vec<Alias> {
    let mut out: Vec<Alias> = Vec::with_capacity(ranges.len());
    for &(to, from, len) in ranges {
        let (to, from, len) = (to as usize, from as usize, len as usize);
        if len == PAGE
            && from != 0
            && let Some(last) = out.last_mut()
            && last.from == from
            && last.to.checked_add(last.len) == Some(to)
            && (last.constant || last.len == PAGE)
        {
            last.len += PAGE;
            last.constant = true;
            continue;
        }
        out.push(Alias { to, from, len, constant: false });
    }
    out
}

/// [`map_aliases`] with [`map_once`]: the change of mapping and
/// [`PHYSICAL`] taken once for every destination of `ranges`, then each
/// range as [`alias_as`] does it alone, in order, until one fails. `runs`,
/// `lazy`, and `skip_same` as for [`alias_held`].
fn alias_all(ranges: &[(u64, u64, u64)], runs_in_one: bool, lazy: bool, skip_same: bool) -> bool {
    let lazy = lazy.then_some(Soft::NotedCopies);
    let aliases = aliases_of(ranges);
    if aliases.is_empty() {
        return true;
    }
    let _busy = Busy::begin();
    let started = remap_timing().then(std::time::Instant::now);
    // As one range takes them ([`alias_as`]): the change first, then the
    // views.
    let _changing = victory_gpu::title_memory_remapping();
    let mut physical = physical();
    let held = started.map(|_| std::time::Instant::now());
    let ok = victory_gpu::title_memory_notes_gathered(|| {
        aliases.iter().all(|one| match one.constant {
            true => alias_constant(&mut physical, one.to, one.from, one.len / PAGE, lazy, skip_same),
            false => alias_held(&mut physical, one.to, one.from, one.len, runs_in_one, lazy, skip_same, xmem_safe()),
        })
    });
    if let (Some(started), Some(held)) = (started, held) {
        let total = started.elapsed();
        if total >= std::time::Duration::from_millis(5) {
            tracing::info!(
                ranges = ranges.len(),
                joined = aliases.len(),
                ok,
                total_us = total.as_micros() as u64,
                locks_us = held.duration_since(started).as_micros() as u64,
                map_us = held.elapsed().as_micros() as u64,
                "slow page-mapping copy, mapped at once (VICTORY_MAP_ONCE)"
            );
        }
    }
    ok
}

/// `n` pages from `to` on to show the one page at `from`, as `n` ranges of
/// a page each would ([`alias_held`]), with the locks held: the pages that
/// show it already are left alone (`skip_same`), the others unmapped side by
/// side as one range (a view over several of them goes in one unmapping, not
/// cut down a page at a time), then each given its own view of the page.
fn alias_constant(
    physical: &mut Physical,
    to: usize,
    from: usize,
    n: usize,
    lazy: Option<Soft>,
    skip_same: bool,
) -> bool {
    let len = n * PAGE;
    // The page among the destinations: a page after the other, as they came.
    if from < to + len && to < from + PAGE {
        return (0..n).all(|k| alias_held(physical, to + k * PAGE, from, PAGE, false, lazy, skip_same, xmem_safe()));
    }
    let Some(slice) = physical.slice_at(from) else {
        return false;
    };
    let mut todo: Vec<usize> = Vec::with_capacity(n);
    for k in 0..n {
        let at = to + k * PAGE;
        if skip_same && physical.shows(at, &slice) {
            remap_saved(1);
        } else {
            todo.push(at);
        }
    }
    let mut k = 0;
    while k < todo.len() {
        let first = k;
        while k + 1 < todo.len() && todo[k + 1] == todo[k] + PAGE {
            k += 1;
        }
        k += 1;
        unmap(physical, todo[first], (k - first) * PAGE);
    }
    if super::dstorage::stream_log::on() {
        MAPPING[15].fetch_add(todo.len() as u64, Ordering::Relaxed);
    }
    todo.into_iter().all(|at| place(physical, at, PAGE, slice.clone(), lazy))
}

/// Checks all sources before applying the aligned ranges in order.
fn map_aliases_batched(ranges: &[(u64, u64, u64)]) -> bool {
    let missing = {
        let _busy = Busy::begin();
        // Read-only pre-check (`9ac7f7a`, PR #195, under `VICTORY_XMEM_SAFE=1`):
        // taking `title_memory_remapping()` here stalls every concurrent GPU
        // reader across the whole address space even though no page mapping
        // changes until the loop below.
        let _changing = (!xmem_safe()).then(victory_gpu::title_memory_remapping);
        let physical = physical();
        missing_source(ranges, |page| physical.slice_at(page).is_some())
    };
    if let Some(from) = missing {
        tracing::warn!(from = format_args!("{from:#x}"), "map_aliases: unknown source page");
        return false;
    }
    let mut pages = Vec::new();
    for &(to, from, len) in ranges {
        let (to, from, len) = (to as usize, from as usize, len as usize);
        if from != 0 && to.abs_diff(from) < len {
            // Earlier ranges may supply these sources. Finish those ranges
            // before retaining the slices that this range will overwrite.
            if !apply_alias_pages(&pages) || !copy_overlapping_pages(to, from, len) {
                return false;
            }
            pages.clear();
        } else {
            pages.extend((0..len).step_by(PAGE).map(|k| (to + k, (from != 0).then_some(from + k))));
        }
    }
    apply_alias_pages(&pages)
}

fn copy_overlapping_pages(to: usize, from: usize, len: usize) -> bool {
    let slices = {
        let _busy = Busy::begin();
        let _changing = (!xmem_safe()).then(victory_gpu::title_memory_remapping);
        let physical = physical();
        (0..len).step_by(PAGE).map(|k| physical.slice_at(from + k)).collect::<Option<Vec<_>>>()
    };
    let Some(slices) = slices else { return false };
    for (group, chunk) in slices.chunks(GROUP).enumerate() {
        let base = to + group * GROUP * PAGE;
        let ops = chunk.iter().enumerate().map(|(i, slice)| Op::new(base + i * PAGE, Some(slice.clone()))).collect();
        let _busy = Busy::begin();
        let _changing = victory_gpu::title_memory_remapping();
        if !change(&mut physical(), ops) {
            return false;
        }
    }
    true
}

fn apply_alias_pages(pages: &[(usize, Option<usize>)]) -> bool {
    let mut ok = true;
    let mut at = 0;
    while at < pages.len() {
        let _busy = Busy::begin();
        let _changing = victory_gpu::title_memory_remapping();
        let mut physical = physical();
        let mut ops: Vec<Op> = Vec::new();
        let mut touched = std::collections::HashSet::new();
        for &(to, from) in &pages[at..] {
            // A page the group changes already, or one it would be mapped
            // from: after it.
            if ops.len() == GROUP || touched.contains(&to) || from.is_some_and(|from| touched.contains(&from)) {
                break;
            }
            let slice = from.map(|from| physical.slice_at(from));
            at += 1;
            // A source unmapped since the look above (the locks are given
            // back between groups): its destination stays as it is, not a
            // hole.
            if matches!(slice, Some(None)) {
                return false;
            }
            touched.insert(to);
            ops.push(Op::new(to, slice.flatten()));
        }
        ok &= change(&mut physical, ops);
    }
    ok
}

/// Each range reads the mappings left by earlier ranges. Publish its planned
/// destinations only after checking every source in that range.
fn missing_source(ranges: &[(u64, u64, u64)], mapped: impl Fn(usize) -> bool) -> Option<usize> {
    let mut will = HashMap::new();
    for &(to, from, len) in ranges {
        let offsets = (0..len as usize).step_by(PAGE);
        if from != 0 {
            for k in offsets.clone() {
                let page = from as usize + k;
                if !will.get(&page).copied().unwrap_or_else(|| mapped(page)) {
                    return Some(page);
                }
            }
        }
        for k in offsets {
            will.insert(to as usize + k, from != 0);
        }
    }
    None
}

/// Maps (page number not 0) or unmaps each address; false if a page is not
/// the title's or the host refuses one.
fn scatter(wanted: &[(usize, usize)]) -> bool {
    let mut ok = true;
    let mut at = 0;
    while at < wanted.len() {
        let _busy = Busy::begin();
        let mut costed = Costed::begin(None);
        let mut ops: Vec<Op> = Vec::new();
        let _changing = victory_gpu::title_memory_remapping();
        let mut physical = physical();
        if let Some(costed) = &mut costed {
            costed.waited = costed.started.elapsed().as_nanos() as u64;
        }
        {
            let table = page_table();
            let mut touched = std::collections::HashSet::new();
            for &(to, page) in &wanted[at..] {
                if ops.len() == GROUP || !touched.insert(to) {
                    break;
                }
                let slice = table.get_page(page).cloned();
                if page != 0 && slice.is_none() {
                    tracing::warn!(page, "XMemMapPhysicalPagesScatter: unknown page");
                    ok = false;
                }
                ops.push(Op::new(to, slice));
                at += 1;
            }
        }
        if let Some(costed) = &mut costed {
            costed.pages = Some(ops.len());
        }
        ok &= change(&mut physical, ops);
    }
    ok
}

/// Pages changed under the locks at once.
const GROUP: usize = 64;

/// How many threads map a group of pages side by side (`VICTORY_MAP_THREADS`;
/// 8 unless set; 1: the caller alone, a page after the other; `auto`: 1 while
/// mapping takes little of the time, [`WIDE`] while the title streams as fast
/// as its pages are mapped, [`Busy`]).
///
/// shortcut: `auto` is not the default. The intro's diner was there in time
/// with it (one run, textures-d3), but in the dorm, where each call takes 0.3
/// ms of something that only one at a time gets (until a step of the mission,
/// after which it takes 0.01), 16 threads map no more pages than one, and the
/// groups hold the mapping lock: 260 ms a frame against 125 (textures-d4, -d2).
///
/// Mapping and unmapping a view wait for a lock that every protection change
/// of a view takes too, and our guards make 100,000 of those a second, from
/// many threads, in the world: 0.2 to 4 ms a page. One thread stands in that
/// queue once at a time. In a bench (60,000 views, five threads changing
/// protections) one thread mapped 1,500 pages a second, eight 30,000.
fn side_by_side() -> usize {
    // Views kept in the books alone are noted by the caller, one after the
    // other, with no call to stand in the host's queue for.
    if soft_views() != 0 {
        return 1;
    }
    // Diagnostics: 1 and 8 by turns.
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(on) = victory_gpu::switched("VICTORY_MAP_THREADS") {
        return if on { 8 } else { 1 };
    }
    match asked_threads() {
        Some(n) => n,
        None if BUSY.2.load(Ordering::Relaxed) => WIDE,
        None => 1,
    }
}

/// Threads while the title streams fast: they stand in the host's queue side
/// by side, each for a millisecond or two a page in the world's first seconds.
const WIDE: usize = 16;

/// `VICTORY_MAP_THREADS` as a number; `None`: by how much there is to map.
fn asked_threads() -> Option<usize> {
    static ASKED: LazyLock<Option<usize>> = LazyLock::new(|| {
        match std::env::var("VICTORY_MAP_THREADS") {
            Ok(v) if v.trim() == "auto" => None,
            v => Some(v.ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8).clamp(1, 32)),
        }
    });
    *ASKED
}

/// Of the window under way: when it began, the nanoseconds spent mapping in
/// it; and whether the last one was busy.
static BUSY: (Mutex<Option<std::time::Instant>>, AtomicU64, std::sync::atomic::AtomicBool) =
    (Mutex::new(None), AtomicU64::new(0), std::sync::atomic::AtomicBool::new(false));

/// Counts the time a mapping call of the title's takes, as long as it lives.
/// More than a quarter of a window, and the calls are what loading waits for
/// (one thread of the title's makes them); less than a twentieth, they are
/// not any more.
struct Busy(Option<std::time::Instant>);

impl Busy {
    fn begin() -> Busy {
        // When `VICTORY_MAP_THREADS` is fixed (default 8), nothing reads `BUSY.2`,
        // so skip the two `Instant::now()` queries and global `BUSY.0` Mutex lock.
        if crate::fast::enabled() && asked_threads().is_some() {
            return Busy(None);
        }
        Busy(Some(std::time::Instant::now()))
    }
}

/// Whether mapping is busy after a window of `window` with `spent` in it.
fn busy_after(was: bool, spent: std::time::Duration, window: std::time::Duration) -> bool {
    spent * if was { 20 } else { 4 } > window
}

impl Drop for Busy {
    fn drop(&mut self) {
        const WINDOW: std::time::Duration = std::time::Duration::from_millis(250);
        let Some(started) = self.0 else {
            return;
        };
        let now = std::time::Instant::now();
        let all = BUSY.1.fetch_add((now - started).as_nanos() as u64, Ordering::Relaxed) + (now - started).as_nanos() as u64;
        let mut began = BUSY.0.lock().unwrap_or_else(|e| e.into_inner());
        let window = now - *began.get_or_insert(started);
        if window < WINDOW {
            return;
        }
        *began = Some(now);
        BUSY.1.store(0, Ordering::Relaxed);
        let was = BUSY.2.load(Ordering::Relaxed);
        let is = busy_after(was, std::time::Duration::from_nanos(all), window);
        if was != is {
            BUSY.2.store(is, Ordering::Relaxed);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if asked_threads().is_none() && SAID.fetch_add(1, Ordering::Relaxed) < 200 {
                tracing::info!(
                    "title pages are mapped by {} (VICTORY_MAP_THREADS): {:.0} ms of the last {:.0} ms went into mapping calls",
                    if is { "several threads" } else { "the caller alone" },
                    all as f64 / 1e6,
                    window.as_secs_f64() * 1e3
                );
            }
        }
    }
}

/// A page of address space to unmap and, with a slice, map anew.
struct Op {
    at: usize,
    slice: Option<Slice>,
    /// A view of this page alone is there, to be unmapped.
    had: bool,
    /// The placeholder is the page's own (or will be, after the unmapping).
    own: bool,
}

impl Op {
    fn new(at: usize, slice: Option<Slice>) -> Op {
        Op { at, slice, had: false, own: false }
    }

    /// The system calls; whether the host did as asked.
    fn run(&self) -> bool {
        if self.had {
            // SAFETY: a view we mapped; it becomes a placeholder again.
            let gone = counted(Call::Unmap, slow::What::Unmap, self.at, PAGE, || unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS { Value: self.at as *mut c_void },
                    MEM_PRESERVE_PLACEHOLDER,
                )
            });
            if gone == 0 {
                return false;
            }
        }
        let Some(slice) = &self.slice else {
            return true;
        };
        show(self.at, PAGE, slice, self.own)
    }
}

/// Does `ops`, each of another page, side by side: first what is noted of
/// the pages goes, then the system calls, then what is there now is noted.
/// With [`PHYSICAL`] and the change of mapping (`title_memory_remapping`)
/// held.
fn change(physical: &mut Physical, ops: Vec<Op>) -> bool {
    change_as(physical, ops, remap_same())
}

/// [`change`], with `skip_same` controlling [`remap_same`] so both unset and
/// enabled behaviour on the multi-threaded batched/scatter path can be tested.
fn change_as(physical: &mut Physical, mut ops: Vec<Op>, skip_same: bool) -> bool {
    if skip_same {
        let before = ops.len();
        ops.retain(|op| !op.slice.as_ref().is_some_and(|slice| physical.shows(op.at, slice)));
        let skipped = before - ops.len();
        if skipped > 0 {
            remap_saved(skipped);
        }
        if ops.is_empty() {
            return true;
        }
    }
    if crate::fast::enabled() {
        let mut to_forget: Vec<(usize, usize, Slice)> = Vec::new();
        let mut removed_single: Vec<usize> = Vec::new();
        for (idx, op) in ops.iter_mut().enumerate() {
            let there = physical
                .views
                .range(..=op.at)
                .next_back()
                .filter(|(base, view)| op.at < **base + view.0)
                .map(|(base, view)| (*base, view.0));
            match there {
                Some((base, PAGE)) if base == op.at => {
                    if let Some((size, slice)) = physical.views.remove(&op.at) {
                        to_forget.push((op.at, size, slice));
                    }
                    removed_single.push(idx);
                }
                // Part of a larger view.
                Some(_) => {
                    unmap(physical, op.at, PAGE);
                }
                None => {}
            }
        }
        // Batch all 1-page `Shown::forget` updates into one `SHOWN` write lock instead of up to 64.
        if !to_forget.is_empty() {
            let mut shown = shown_mut();
            for (at, size, slice) in &to_forget {
                shown.forget(*at, *size, slice);
            }
            drop(shown);
            drop(to_forget);
        }
        for idx in removed_single {
            let op = &mut ops[idx];
            victory_gpu::title_memory_unmapping(op.at, PAGE);
            physical.holes.remove(&op.at);
            if unlazy(op.at) {
                // Only in our books: its own placeholder is there.
                count(Soft::Gone, 1);
                if op.slice.is_none() {
                    physical.holes.insert(op.at, PAGE);
                }
                op.own = true;
                continue;
            }
            (op.had, op.own) = (true, lean());
        }
        for op in &mut ops {
            if op.had || op.own {
                continue;
            }
            op.own = physical.holes.remove(&op.at) == Some(PAGE) && lean();
            if op.slice.is_some() && !op.own {
                split(op.at, PAGE);
                op.own = true;
            }
        }
        let done = pool::all(ops);
        // Batch all succeeded `Shown::note` updates into one `SHOWN` write lock, released before GPU callbacks.
        if done.iter().any(|(op, ok)| *ok && op.slice.is_some()) {
            let mut shown = shown_mut();
            for (op, ok) in &done {
                if *ok
                    && let Some(slice) = &op.slice
                {
                    shown.note(op.at, PAGE, slice);
                }
            }
        }
        let mut ok = true;
        for (op, done) in done {
            match op.slice {
                Some(slice) if done => {
                    victory_gpu::title_memory_remapped(op.at, PAGE);
                    victory_gpu::title_memory_view(op.at, PAGE, slice.section.handle as usize, (slice.index * PAGE) as u64);
                    physical.views.insert(op.at, (PAGE, slice));
                }
                None if op.had && done => {
                    physical.holes.insert(op.at, PAGE);
                }
                _ => ok &= done,
            }
        }
        return ok;
    }
    for op in &mut ops {
        let there = physical
            .views
            .range(..=op.at)
            .next_back()
            .filter(|(base, view)| op.at < **base + view.0)
            .map(|(base, view)| (*base, view.0));
        match there {
            Some((base, PAGE)) if base == op.at => {
                if let Some((size, slice)) = physical.views.remove(&op.at) {
                    shown_mut().forget(op.at, size, &slice);
                }
                victory_gpu::title_memory_unmapping(op.at, PAGE);
                physical.holes.remove(&op.at);
                if unlazy(op.at) {
                    // Only in our books: its own placeholder is there.
                    count(Soft::Gone, 1);
                    if op.slice.is_none() {
                        physical.holes.insert(op.at, PAGE);
                    }
                    op.own = true;
                    continue;
                }
                (op.had, op.own) = (true, lean());
            }
            // Part of a larger view.
            Some(_) => {
                unmap(physical, op.at, PAGE);
            }
            None => {}
        }
        if op.had {
            continue;
        }
        op.own = physical.holes.remove(&op.at) == Some(PAGE) && lean();
        if op.slice.is_some() && !op.own {
            // Cut out of a larger placeholder here, not side by side: a
            // thread that maps a piece while others cut the same one can
            // fail.
            split(op.at, PAGE);
            op.own = true;
        }
    }
    let done = pool::all(ops);
    let mut ok = true;
    for (op, done) in done {
        match op.slice {
            Some(slice) if done => {
                // As in `map`.
                shown_mut().note(op.at, PAGE, &slice);
                victory_gpu::title_memory_remapped(op.at, PAGE);
                victory_gpu::title_memory_view(op.at, PAGE, slice.section.handle as usize, (slice.index * PAGE) as u64);
                physical.views.insert(op.at, (PAGE, slice));
            }
            None if op.had && done => {
                physical.holes.insert(op.at, PAGE);
            }
            _ => ok &= done,
        }
    }
    ok
}

/// The threads that do the system calls of [`change`].
mod pool {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    use super::{Op, side_by_side};

    struct Batch {
        ops: Vec<(Op, AtomicBool)>,
        next: AtomicUsize,
        /// Ops not done yet.
        left: AtomicUsize,
        over: (Mutex<bool>, Condvar),
    }

    impl Batch {
        /// Does ops until none is left to begin.
        fn work(&self) {
            loop {
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                let Some((op, done)) = self.ops.get(i) else {
                    return;
                };
                done.store(op.run(), Ordering::Release);
                if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
                    *self.over.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                    self.over.1.notify_all();
                }
            }
        }
    }

    struct Pool {
        batches: Mutex<VecDeque<Arc<Batch>>>,
        more: Condvar,
    }

    fn pool() -> Option<&'static Pool> {
        static POOL: OnceLock<Pool> = OnceLock::new();
        static HAS_WORKERS: OnceLock<bool> = OnceLock::new();
        let pool = POOL.get_or_init(|| Pool { batches: Mutex::default(), more: Condvar::new() });
        let has_workers = *HAS_WORKERS.get_or_init(|| {
            let started = (1..super::asked_threads().unwrap_or(super::WIDE).max(side_by_side()))
                .filter(|i| std::thread::Builder::new().name(format!("mapping {i}")).spawn(|| serve(pool)).is_ok())
                .count();
            tracing::info!(started, "threads that map pages side by side (VICTORY_MAP_THREADS=1: none)");
            started > 0
        });
        has_workers.then_some(pool)
    }

    fn serve(pool: &Pool) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
        };
        // SAFETY: a plain call on our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
        victory_gpu::keep_critical_on_fast_cores("xmem-mapping");
        let mut batches = pool.batches.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let Some(batch) = batches.front().cloned() else {
                batches = pool.more.wait(batches).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            if batch.next.load(Ordering::Relaxed) >= batch.ops.len() {
                // All begun: nobody needs to see it any more.
                if batches.front().is_some_and(|b| Arc::ptr_eq(b, &batch)) {
                    batches.pop_front();
                }
                continue;
            }
            drop(batches);
            batch.work();
            batches = pool.batches.lock().unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Runs `ops`; each with whether the host did it.
    pub(super) fn all(ops: Vec<Op>) -> Vec<(Op, bool)> {
        // Small batches run inline. Only workers dequeue batches, so a pool
        // with no workers must also run inline to release the section handles.
        let Some(pool) = (ops.len() >= 3).then(pool).flatten() else {
            return ops
                .into_iter()
                .map(|op| {
                    let done = op.run();
                    (op, done)
                })
                .collect();
        };
        let n = ops.len();
        let batch = Arc::new(Batch {
            ops: ops.into_iter().map(|op| (op, AtomicBool::new(false))).collect(),
            next: AtomicUsize::new(0),
            left: AtomicUsize::new(n),
            over: Default::default(),
        });
        pool.batches.lock().unwrap_or_else(|e| e.into_inner()).push_back(batch.clone());
        if n > side_by_side() {
            pool.more.notify_all();
        } else {
            (1..n).for_each(|_| pool.more.notify_one());
        }
        batch.work();
        let mut over = batch.over.0.lock().unwrap_or_else(|e| e.into_inner());
        while !*over {
            over = batch.over.1.wait(over).unwrap_or_else(|e| e.into_inner());
        }
        drop(over);
        // No worker changes it any more (one may still hold it for a moment).
        batch
            .ops
            .iter()
            .map(|(op, done)| {
                let op = Op { at: op.at, slice: op.slice.clone(), had: op.had, own: op.own };
                (op, done.load(Ordering::Acquire))
            })
            .collect()
    }
}

/// Maps `slice` and the slices after it over `[base, base + len)`, which
/// must lie in one placeholder.
fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> bool {
    map_as(physical, base, len, slice, false)
}

/// [`map`]; `quiet`: a failure is not said (the caller tries another way).
fn map_as(physical: &mut Physical, base: usize, len: usize, slice: Slice, quiet: bool) -> bool {
    let own = physical.holes.remove(&base) == Some(len) && lean();
    if !show_as(base, len, &slice, own, quiet) {
        return false;
    }
    // Noted before the GPU side is told: bytes DirectStorage put in earlier,
    // without notice at these addresses ([`pages_written`]), are there by
    // the time the copies of them go.
    shown_mut().note(base, len, &slice);
    // New contents, read-write: the GPU side's copies no longer guard it.
    victory_gpu::title_memory_remapped(base, len);
    // What the range shows now, for the GPU side's in-place census.
    victory_gpu::title_memory_view(base, len, slice.section.handle as usize, (slice.index * PAGE) as u64);
    physical.views.insert(base, (len, slice));
    true
}

/// Cuts `[base, base + len)` out of the placeholder it is in (which fails
/// harmlessly when the range is the whole placeholder).
fn split(base: usize, len: usize) {
    // SAFETY: acts only on a placeholder.
    counted(Call::Split, slow::What::Split, base, len, || unsafe {
        VirtualFree(
            base as *mut c_void,
            len,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
        )
    });
}

/// The system calls of [`map`]; `own`: the placeholder at `base` is `len`
/// long already.
fn show(base: usize, len: usize, slice: &Slice, own: bool) -> bool {
    show_as(base, len, slice, own, false)
}

/// [`show`]; `quiet`: a failure to map is not said.
fn show_as(base: usize, len: usize, slice: &Slice, own: bool, quiet: bool) -> bool {
    let map_view = || {
        // SAFETY: maps the section over a placeholder; acts only on one.
        counted(Call::Map, slow::What::Map, base, len, || unsafe {
            MapViewOfFile3(
                slice.section.handle,
                GetCurrentProcess(),
                base as *const c_void,
                (slice.index * PAGE) as u64,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        })
    };
    let mut view = if own { map_view() } else { MEMORY_MAPPED_VIEW_ADDRESS { Value: std::ptr::null_mut() } };
    if view.Value as usize != base {
        split(base, len);
        view = map_view();
    }
    if view.Value as usize != base {
        if quiet {
            return false;
        }
        tracing::warn!(
            address = format_args!("{base:#x}"),
            len,
            error = %std::io::Error::last_os_error(),
            "mapping physical pages failed (not a placeholder?)"
        );
        return false;
    }
    if !slice.section.commit_shown(slice.index, base, len) {
        // SAFETY: the view just mapped, back to a placeholder.
        unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) };
        return false;
    }
    true
}

/// Runs `try_commit`; on failure when `retry_on_pressure` is true
/// (`VICTORY_XMEM_SAFE=1`, `b03c8817d`, fixes `#1049`), calls `trim_spares` to
/// drop spare D3D12 upload buffers and retries `try_commit` once if bytes were
/// freed. Returns `Ok(freed_bytes_used_for_retry)` on success or `Err(())`.
fn commit_with_retry(
    retry_on_pressure: bool,
    mut try_commit: impl FnMut() -> bool,
    trim_spares: impl FnOnce() -> u64,
) -> Result<u64, ()> {
    if try_commit() {
        return Ok(0);
    }
    if retry_on_pressure {
        let freed = trim_spares();
        if freed > 0 && try_commit() {
            return Ok(freed);
        }
    }
    Err(())
}

/// Commits the section pages a view shows (once per page, whichever view).
fn commit(base: usize, len: usize) -> bool {
    if on_wine() {
        return true; // sections are committed whole there
    }
    // On commit limit (`VICTORY_XMEM_SAFE=1`, `b03c8817d`), drop Victory's
    // spare D3D12 upload buffers (they hold committed pages Windows can then
    // reuse) and retry once. 16 GB systems hit the limit while streaming
    // core_restofworld.rpf (~6.1 GB physical pages); logging `freed_mb` shows
    // whether the pool had anything to give.
    match commit_with_retry(
        xmem_safe(),
        // SAFETY: `[base, base + len)` is a view of a reserved section.
        || !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null(),
        victory_gpu::trim_spare_chunks,
    ) {
        Ok(0) => true,
        Ok(freed) => {
            let freed_mb = freed / (1024 * 1024);
            static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !LOGGED.swap(true, Ordering::Relaxed) {
                tracing::info!(freed_mb, "physical pages committed after spare scratch freed");
            }
            true
        }
        Err(()) => {
            commit_refused(len, "physical pages", std::io::Error::last_os_error());
            false
        }
    }
}

/// Reports memory the host would not give: at the Windows commit limit to
/// `crashes.log`, since the title usually faults soon after on the null it
/// gets; otherwise as a warning.
fn commit_refused(len: usize, what: &str, error: std::io::Error) {
    if error.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
        let mut info = PERFORMANCE_INFORMATION {
            cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
            ..Default::default()
        };
        // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
        let queried = unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0;
        victory_loader::log_crash(&commit_limit_message(
            len,
            what,
            &error,
            queried.then_some(&info),
        ));
    } else {
        tracing::warn!(len, %error, "committing {what} failed");
    }
}

fn commit_limit_message(
    len: usize,
    what: &str,
    error: &std::io::Error,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    let mut message = format!(
        "VIctory: Windows commit limit reached while committing {len} bytes of {what}: {error}.\n"
    );
    if let Some(info) = info {
        use std::fmt::Write;

        let committed = info.CommitTotal * info.PageSize / MIB;
        let limit = info.CommitLimit * info.PageSize / MIB;
        let _ = writeln!(
            message,
            "System commit: {committed} MiB of {limit} MiB in use."
        );
    }
    message.push_str(
        "Close other applications or increase the Windows paging file size, then retry.\n",
    );
    message
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it.
fn unmap(physical: &mut Physical, base: usize, len: usize) {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return;
    }
    let end = base + len;
    // Views do not overlap: the one holding `base`, then those starting
    // inside (the GPU's page mappings make one view per page).
    let first = physical
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(physical.views.range(base + 1..end).map(|(at, _)| *at))
        .collect();
    for at in hit {
        let Some((size, slice)) = physical.views.remove(&at) else {
            continue;
        };
        shown_mut().forget(at, size, &slice);
        if at < base || at + size > end {
            // Parts of it stay, and are mapped again below.
            victory_gpu::title_memory_splitting(at, size);
        }
        victory_gpu::title_memory_unmapping(at, size);
        if unlazy(at) {
            // A view only in our books ([`map_lazy`]): no host view to
            // unmap; its own placeholder is there, and what stays of it
            // stays lazy.
            count(Soft::Gone, 1);
            if at >= base && at + size <= end {
                physical.holes.insert(at, size);
            }
            if at < base {
                map_lazy(physical, at, base - at, slice.clone(), None);
            }
            if at + size > end {
                let index = slice.index + (end - at) / PAGE;
                map_lazy(physical, end, at + size - end, Slice { index, ..slice }, None);
            }
            continue;
        }
        // SAFETY: a view we mapped; it becomes a placeholder again.
        let gone = counted(Call::Unmap, slow::What::Unmap, at, size, || unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                },
                MEM_PRESERVE_PLACEHOLDER,
            )
        });
        if gone != 0 && at >= base && at + size <= end {
            physical.holes.insert(at, size);
        }
        if at < base {
            map(physical, at, base - at, slice.clone());
        }
        if at + size > end {
            let index = slice.index + (end - at) / PAGE;
            map(physical, end, at + size - end, Slice { index, ..slice });
        }
    }
}

/// Whether the title's own mapping calls (`XMemMapPhysicalPages`) map
/// lazily (`VICTORY_LAZY_VIEWS=1`; off by default): the view is noted, and
/// told to the GPU side, as mapped, and its addresses are made a
/// placeholder of their own (a split, cheap), but the host maps the view
/// only when something touches it: a fault in it, the title's or ours (the
/// GPU side's fault handler asks [`materialize`] first:
/// `victory_gpu::use_lazy_views`), or a touch that handler does not see
/// (the GPU side's reads and writes through the kernel, its guards, its
/// questions to Windows; the title's `XMemVirtualQuery`, `VirtualFree` and
/// `XMemVirtualAlloc` there), which asks [`materialize`] itself. A view no
/// one touched is let go with no system call at all.
///
/// Why: the title maps the pages it streams into one call a page (365,000
/// calls in 4 minutes of run x1440-streamlog, 25.7 s), and DirectStorage
/// fills them through views of its own of the pages (by page number); the
/// GPU side's page-mapping copies read what the pool shows from our books
/// alone. Each such view was a map (45 us) and later an unmap (110 us, the
/// TLB shootdown), and a cutscene's streaming thread spent 846 ms of 1.7 s
/// in them (timeline tl.120), on the frame's critical path.
///
/// Page-mapping copies (`map_alias`) map as before: the GPU side reads the
/// textures there. Mapping side by side (`VICTORY_MAP_THREADS` over 1)
/// maps as before too, and lets lazy views go as views of their own.
fn lazy_views() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let on = std::env::var_os("VICTORY_LAZY_VIEWS").is_some_and(|v| v == "1");
        if on {
            victory_gpu::use_lazy_views(materialize);
            tracing::info!("title pages are mapped on the host when first touched (VICTORY_LAZY_VIEWS=1)");
        }
        on
    });
    *ON
}

/// The title's own mapping calls keep their views in our books alone
/// ([`soft_views`]).
const SOFT_POOL: u8 = 1;
/// The GPU's page-mapping copies do.
const SOFT_COPIES: u8 = 2;

/// Which of the title's views are kept in our books alone, with no view of
/// the host's until the title's CPU touches them (`VICTORY_SOFT_VIEWS`; off
/// unless asked for). `1`: those of the title's own mapping calls
/// (`XMemMapPhysicalPages`, into its pool) and those of the GPU's
/// page-mapping copies (`CopyPageMappingsBatchX`, into its tiled heap);
/// `pool`: the first alone; `copies`: the second alone.
///
/// Why: every view of the host's is a call to map it (45 us) and one to
/// unmap it (93 us), each waiting for a lock of the kernel's that our
/// guards' protection changes take too. In 143 s of run stream2: 445,503
/// maps (20.1 s) and 349,175 unmaps (32.6 s); the title's 359,969 mapping
/// calls took 23.8 s and its 3,294 page-mapping copies 33.7 s, one of them
/// 467 ms of a frame of 608 (timeline tl.120). A view kept in the books is
/// one split of a placeholder the first time its addresses are used and no
/// call after that.
///
/// Who needs the bytes at such a view, and how they get them:
/// - DirectStorage writes the pages by number, through the section's own
///   view ([`Section::window`]): as before, no view of the title's needed.
/// - The page-mapping copies take what the pool shows from the books
///   ([`Physical::slice_at`]): as before.
/// - The GPU side reads title memory through one function, which takes the
///   bytes of such a view from the pages ([`soft_read`]), asks which memory
///   is such a view ([`soft_runs`]) to take it for committed and to read a
///   texture there through a copy, and guards such a view in its books,
///   with no protection change (`victory_gpu::SoftViews`).
/// - The title's CPU, and whatever of ours touches the memory itself: the
///   access faults, the GPU side's handler (first in the process) makes the
///   view a mapping of the host's ([`materialize_for`]) and the access is
///   made again. From then on it is a view as before, until the title
///   unmaps it. What that handler does not see asks first: our writes
///   through the kernel, the kernel's writes the runtime announces (file
///   reads, DirectStorage's memory destinations), the title's
///   `XMemVirtualQuery`, `VirtualFree` and `XMemVirtualAlloc` there, and,
///   with this switch, its `VirtualQuery` and `VirtualProtect`
///   ([`title_virtual_query`]). Not covered: another call of the host's
///   that the title makes itself with such memory as an argument.
///
/// What it differs in from `VICTORY_LAZY_VIEWS=1` (2 fps in run xw-lazy,
/// 2.4 to 3.4 GB of copies a frame): there the GPU side made a lazy view
/// real whenever it guarded a range (every refresh of a copy or texture
/// over it), and a view guarded together with a lazy view of the same page
/// was never clean, since the host refused to protect the placeholder; and
/// only the title's own calls mapped lazily. Here a view in the books is
/// guarded in the books, read from the pages, and the copies' views are
/// kept there too.
///
/// What a run must show (the streaming log's M line, and a line of the log
/// every 10 s): how many views were made real, and by whose touch. If the
/// title's code touches most of them, nothing is gained (a fault and a map
/// where a map was).
///
/// With it one thread maps (`VICTORY_MAP_THREADS` counts as 1): mapping
/// side by side maps views of the host's.
fn soft_views() -> u8 {
    static ON: LazyLock<u8> = LazyLock::new(|| {
        let which = match std::env::var("VICTORY_SOFT_VIEWS").as_deref().map(str::trim) {
            Ok("1") => SOFT_POOL | SOFT_COPIES,
            Ok("pool") => SOFT_POOL,
            Ok("copies") => SOFT_COPIES,
            _ => 0,
        };
        if which != 0 {
            use_soft_views();
            let said = std::thread::Builder::new().name("victory-soft-views".into()).spawn(|| {
                let mut before = ([0; SOFT_FIELDS], [0; 2]);
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(10));
                    if let Some(line) = soft_line(&mut before, 10) {
                        tracing::info!("{line}");
                    }
                }
            });
            tracing::info!(
                pool = which & SOFT_POOL != 0,
                copies = which & SOFT_COPIES != 0,
                line = said.is_ok(),
                "title views are kept in the books alone until the title's CPU touches them (VICTORY_SOFT_VIEWS)"
            );
        }
        which
    });
    *ON
}

/// Tells the GPU side how views in our books alone are read, asked about
/// and made real ([`soft_views`]).
fn use_soft_views() {
    victory_gpu::use_soft_views(victory_gpu::SoftViews {
        materialize: |at, len| materialize_for(at, len, Touch::Asked),
        fault: |at, code| materialize_for(at, 1, Touch::Fault(code)),
        read: soft_read,
        runs: soft_runs,
    });
}

/// The views in our books that are no host mapping yet: address, bytes and
/// what they show. Written with [`PHYSICAL`] held (after it); read without
/// it, so that the many questions and reads of the GPU side about title
/// memory cost no wait behind a mapping call.
static LAZY: LazyLock<RwLock<BTreeMap<usize, (usize, Slice)>>> = LazyLock::new(Default::default);

/// How many views [`LAZY`] holds: none, and nothing is asked of it.
static LAZY_N: AtomicUsize = AtomicUsize::new(0);

/// How many views in [`LAZY`] touch each 256 MiB of the first 2^40 bytes
/// (where the title's memory is): what lies in a piece with none (the
/// title's heaps, which the GPU side reads far more often than its views)
/// is no question to [`LAZY`], which costs a lock and a search.
static LAZY_AT: [std::sync::atomic::AtomicU32; 1 << 12] = [const { std::sync::atomic::AtomicU32::new(0) }; 1 << 12];

/// The pieces of [`LAZY_AT`], as a shift of the address.
const LAZY_PIECE: u32 = 28;

/// Notes in [`LAZY_AT`] that a view at `[base, base + len)` is in [`LAZY`]
/// (`there`), or no more.
fn lazy_at(base: usize, len: usize, there: bool) {
    for piece in base >> LAZY_PIECE..=(base + len.max(1) - 1) >> LAZY_PIECE {
        match LAZY_AT.get(piece) {
            Some(n) if there => n.fetch_add(1, Ordering::AcqRel),
            Some(n) => n.fetch_sub(1, Ordering::AcqRel),
            None => break,
        };
    }
}

/// Whether a view in [`LAZY`] may overlap `[at, at + len)`.
fn maybe_lazy(at: usize, len: usize) -> bool {
    if LAZY_N.load(Ordering::Acquire) == 0 {
        return false;
    }
    let (first, last) = (at >> LAZY_PIECE, at.saturating_add(len.max(1) - 1) >> LAZY_PIECE);
    // (A range over many pieces, or past them: [`LAZY`] says.)
    last - first >= 16 || last >= LAZY_AT.len() || LAZY_AT[first..=last].iter().any(|n| n.load(Ordering::Acquire) != 0)
}

/// What is counted of the views in our books alone, since the start: the
/// fields of the streaming log's M line after the mapping costs, in this
/// order (there since the last line), then how many there are now.
#[derive(Clone, Copy)]
enum Soft {
    /// Views noted with no view of the host's.
    Noted = 0,
    /// Let go before anything touched them: no map, no unmap.
    Gone = 1,
    /// Made views of the host's.
    Real = 2,
    /// Of the noted: by the title's own mapping calls.
    NotedPool = 3,
    /// By the GPU's page-mapping copies.
    NotedCopies = 4,
    /// Of those made real: by a fault of code in the title's main image.
    FaultTitle = 5,
    /// By a fault of other code (ours, a library's, the system's).
    FaultOther = 6,
    /// Asked for by the GPU side ahead of a touch through the kernel.
    Asked = 7,
    /// By a call of the title's about the memory.
    TitleCall = 8,
    /// Reads of the GPU side served from the pages.
    Reads = 9,
    /// Their bytes.
    ReadBytes = 10,
}

const SOFT_FIELDS: usize = 11;

static SOFT_N: [AtomicU64; SOFT_FIELDS] = [const { AtomicU64::new(0) }; SOFT_FIELDS];

fn count(what: Soft, n: u64) {
    SOFT_N[what as usize].fetch_add(n, Ordering::Relaxed);
}

/// [`SOFT_N`] since `before` held it, which holds it now.
fn soft_since(before: &mut [u64; SOFT_FIELDS]) -> [u64; SOFT_FIELDS] {
    let now: [u64; SOFT_FIELDS] = std::array::from_fn(|i| SOFT_N[i].load(Ordering::Relaxed));
    let since = std::array::from_fn(|i| now[i].wrapping_sub(before[i]));
    *before = now;
    since
}

/// The last access that made a view real by a fault: its address and the
/// code's, for a fault of the title's main image and for one of other code
/// (0: none yet). Said in the log's line, not from the fault handler.
static LAST_FAULT: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];

/// The log's line about the views in our books alone over the last
/// `seconds` (since `before` held the counts), or `None` if there was
/// nothing to say.
fn soft_line(before: &mut ([u64; SOFT_FIELDS], [u64; 2]), seconds: u64) -> Option<String> {
    let n = soft_since(&mut before.0);
    let guards = victory_gpu::soft_view_guards();
    let guarded = [guards[0].wrapping_sub(before.1[0]), guards[1].wrapping_sub(before.1[1])];
    before.1 = guards;
    let now = LAZY_N.load(Ordering::Relaxed);
    if n.iter().all(|&n| n == 0) && now == 0 {
        return None;
    }
    let of = |what: Soft| n[what as usize];
    let image = crate::runtime::main_image().unwrap_or(0);
    let last = |i: usize| {
        let (at, code) = (LAST_FAULT[i].load(Ordering::Relaxed), LAST_FAULT[i + 1].load(Ordering::Relaxed));
        match (at, i) {
            (0, _) => String::new(),
            (_, 0) => format!(" (the last at {at:#x}, code title+{:#x})", code.wrapping_sub(image)),
            _ => format!(" (the last at {at:#x}, code {code:#x})"),
        }
    };
    Some(format!(
        "title views kept in the books alone (VICTORY_SOFT_VIEWS), last {seconds} s: {} noted with no view of the host's ({} by the title's mapping calls, {} by page-mapping copies), \
         {} let go untouched (no map, no unmap); {} made views of the host's: {} by a fault of the title's code{}, {} by a fault of other code{}, \
         {} asked for by the GPU side, {} by a call of the title's; {} reads of the GPU side served from the pages ({} MB); \
         guarded in the books: {} blocks, {} more as other views of guarded pages; {now} such views now",
        of(Soft::Noted),
        of(Soft::NotedPool),
        of(Soft::NotedCopies),
        of(Soft::Gone),
        of(Soft::Real),
        of(Soft::FaultTitle),
        last(0),
        of(Soft::FaultOther),
        last(2),
        of(Soft::Asked),
        of(Soft::TitleCall),
        of(Soft::Reads),
        of(Soft::ReadBytes) >> 20,
        guarded[0],
        guarded[1],
    ))
}

/// Takes the view at `at` out of [`LAZY`]; whether it was lazy.
fn unlazy(at: usize) -> bool {
    if LAZY_N.load(Ordering::Acquire) == 0 {
        return false;
    }
    let gone = LAZY.write().unwrap_or_else(|e| e.into_inner()).remove(&at);
    if let Some((size, _)) = &gone {
        lazy_at(at, *size, false);
        LAZY_N.fetch_sub(1, Ordering::AcqRel);
    }
    gone.is_some()
}

/// [`map`], in the books alone ([`lazy_views`], [`soft_views`]): the
/// addresses become one placeholder of their own, as the view would leave
/// them, and the view is noted and told of; no host view yet. Where they
/// cannot be made one placeholder, the view is mapped now, as [`map`] does.
/// `who`: whose view it is, for the counts (`None`: what stays of one that
/// was cut).
fn map_lazy(physical: &mut Physical, base: usize, len: usize, slice: Slice, who: Option<Soft>) -> bool {
    // The pages are committed now, as mapping a view commits them: the GPU
    // side reads and writes them through views of its own of the section
    // (ours, [`soft_read`]; its own, where it puts bytes in beside a guard),
    // and a page nothing has written yet would fault there. Through the
    // section's view, once a page ([`Section::window`]); without that view
    // (`VICTORY_SECTION_WINDOW=0`) a view of the host's, as before.
    if slice.section.window(slice.index, len / PAGE).is_none() {
        return map(physical, base, len, slice);
    }
    let own = physical.holes.remove(&base) == Some(len);
    if !own {
        split(base, len);
        if !one_placeholder_there(base, len) {
            return map(physical, base, len, slice);
        }
    }
    // Known as in the books alone before the GPU side is told of the view:
    // a refresh that guards it in between would find a placeholder of the
    // host's, take the block for not there, and leave it out of its copies
    // until the next mapping there.
    lazy_at(base, len, true);
    match LAZY.write().unwrap_or_else(|e| e.into_inner()).insert(base, (len, slice.clone())) {
        // (None was there: `unmap` took it out. Counted right all the same.)
        Some((before, _)) => lazy_at(base, before, false),
        None => {
            LAZY_N.fetch_add(1, Ordering::AcqRel);
        }
    }
    shown_mut().note(base, len, &slice);
    victory_gpu::title_memory_remapped(base, len);
    victory_gpu::title_memory_view(base, len, slice.section.handle as usize, (slice.index * PAGE) as u64);
    physical.views.insert(base, (len, slice));
    if let Some(who) = who {
        count(Soft::Noted, 1);
        count(who, 1);
    }
    true
}

/// [`map`], or [`map_lazy`] for `lazy`.
fn place(physical: &mut Physical, base: usize, len: usize, slice: Slice, lazy: Option<Soft>) -> bool {
    match lazy {
        Some(who) => map_lazy(physical, base, len, slice, Some(who)),
        None => map(physical, base, len, slice),
    }
}

/// For the GPU side (`victory_gpu::SoftViews::read`): if a view in our
/// books alone holds `at`, its bytes from there on, to its end or `len` at
/// most, are copied from the pages to `to`: `(true, bytes copied)`. Else
/// `(false, n)`: the next `n` bytes, `len` at most, are in no such view.
/// (A view whose section has no view of ours, [`Section::window`], is made
/// a mapping of the host's and answered as the second.)
fn soft_read(at: usize, to: *mut u8, len: usize) -> (bool, usize) {
    if len == 0 || !maybe_lazy(at, len) {
        return (false, len);
    }
    let found = {
        let lazy = LAZY.read().unwrap_or_else(|e| e.into_inner());
        match lazy.range(..=at).next_back().filter(|(base, view)| at < **base + view.0) {
            Some((&base, (size, slice))) => Ok((base, *size, slice.clone())),
            None => Err(lazy.range(at..).next().map_or(len, |(&next, _)| (next - at).min(len))),
        }
    };
    let (base, size, slice) = match found {
        Ok(view) => view,
        Err(n) => return (false, n),
    };
    let n = (base + size - at).min(len);
    let (first, within) = ((at - base) / PAGE, (at - base) % PAGE);
    // Committed, as the view would be when mapped: a page nothing wrote
    // reads as zeros, as it would there. (The section is held: its view
    // stands while the bytes are copied, whatever the title unmaps.)
    let Some(window) = slice.section.window(slice.index + first, (within + n).div_ceil(PAGE)) else {
        materialize_for(at, n, Touch::Asked);
        return (false, n);
    };
    // SAFETY: `n` committed bytes of the section's view; the caller's `to`
    // holds as many. The title's writes to the pages race as on the console.
    unsafe { std::ptr::copy_nonoverlapping((window + within) as *const u8, to, n) };
    count(Soft::Reads, 1);
    count(Soft::ReadBytes, n as u64);
    (true, n)
}

/// For the GPU side (`victory_gpu::SoftViews::runs`): the parts of
/// `[at, at + len)` that views in our books alone show, in order, those
/// that touch as one: (address, bytes).
fn soft_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    if len == 0 || !maybe_lazy(at, len) {
        return runs;
    }
    let end = at.saturating_add(len);
    let lazy = LAZY.read().unwrap_or_else(|e| e.into_inner());
    let first = lazy.range(..=at).next_back().filter(|(base, view)| **base + view.0 > at).map(|(&base, view)| (base, view.0));
    let rest = lazy.range(at.saturating_add(1)..end.max(at.saturating_add(1))).map(|(&base, view)| (base, view.0));
    for (base, size) in first.into_iter().chain(rest) {
        let (from, to) = (base.max(at), (base + size).min(end));
        match runs.last_mut() {
            Some((start, bytes)) if *start + *bytes == from => *bytes += to - from,
            _ => runs.push((from, to - from)),
        }
    }
    runs
}

/// What made a view in our books alone a view of the host's.
#[derive(Clone, Copy)]
enum Touch {
    /// An access that faulted, of the code at this address.
    Fault(usize),
    /// The GPU side, ahead of a touch through the kernel.
    Asked,
    /// A call of the title's about the memory.
    TitleCall,
}

/// Whether `code` lies in the title's main image.
fn title_code(code: usize) -> bool {
    static SIZE: AtomicUsize = AtomicUsize::new(0);
    let Some(base) = crate::runtime::main_image() else {
        return false;
    };
    let mut size = SIZE.load(Ordering::Relaxed);
    if size == 0 {
        // SAFETY: a mapped image: its headers are there (the DOS header's
        // offset of the PE header, and that header's size of the image).
        size = unsafe {
            let pe = base + ((base + 0x3c) as *const u32).read_unaligned() as usize;
            ((pe + 0x50) as *const u32).read_unaligned() as usize
        };
        SIZE.store(size, Ordering::Relaxed);
    }
    (base..base + size).contains(&code)
}

/// Whether `[base, base + len)` is one placeholder, exactly (Windows asked).
fn one_placeholder_there(base: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::VirtualQuery;
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(base as *const c_void, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == MEM_RESERVE
        && info.AllocationBase as usize == base
        && info.BaseAddress as usize == base
        && info.RegionSize == len
}

/// Makes the lazy views ([`lazy_views`]) that overlap `[at, at + len)` host
/// views; whether there were any and all of them could be made (then an
/// access that faulted there is made again). For the GPU side's fault
/// handler and its other touches of title memory, and the title's calls
/// below. Not on a thread that holds the views (one of our mapping calls
/// touching title memory: never, by design).
fn materialize(at: usize, len: usize) -> bool {
    materialize_for(at, len, Touch::Asked)
}

/// [`materialize`]; `touch`: what asks, for the counts.
fn materialize_for(at: usize, len: usize, touch: Touch) -> bool {
    if !maybe_lazy(at, len.max(1)) {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    let overlapping = |lazy: &BTreeMap<usize, (usize, Slice)>| -> Vec<usize> {
        lazy.range(..end).rev().take_while(|&(&base, view)| base + view.0 > at).map(|(&base, _)| base).collect()
    };
    {
        let lazy = LAZY.read().unwrap_or_else(|e| e.into_inner());
        if lazy.is_empty() || overlapping(&lazy).is_empty() {
            return false;
        }
    }
    if HOLDING.get() {
        return false;
    }
    let physical = physical();
    let bases = overlapping(&LAZY.read().unwrap_or_else(|e| e.into_inner()));
    let mut all = !bases.is_empty();
    for base in bases {
        let Some((size, slice)) = physical.views.get(&base).cloned() else {
            unlazy(base);
            all = false;
            continue;
        };
        // Its own placeholder is there ([`map_lazy`]).
        let made = show(base, size, &slice, true);
        unlazy(base);
        // Read-write, and there: the title writes through it from now on
        // with no fault. What the GPU side guarded of it in its books, and
        // the other views of its pages with it, counts as written.
        victory_gpu::title_memory_made_real(base, size);
        count(Soft::Real, 1);
        match touch {
            Touch::Fault(code) => {
                let title = title_code(code);
                count(if title { Soft::FaultTitle } else { Soft::FaultOther }, 1);
                let last = if title { 0 } else { 2 };
                LAST_FAULT[last].store(at, Ordering::Relaxed);
                LAST_FAULT[last + 1].store(code, Ordering::Relaxed);
            }
            Touch::Asked => count(Soft::Asked, 1),
            Touch::TitleCall => count(Soft::TitleCall, 1),
        }
        all &= made;
    }
    drop(physical);
    all
}

/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The title's budget and our process's commit as what it uses. No tools
/// memory: a retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "system" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    let (gpu_optimal, standard) = victory_gpu::console::current().title_memory();
    let stats = WorkingSet {
        title_limit: gpu_optimal + standard - TRANSFERRED.load(Ordering::Relaxed),
        title_used: counters.PagefileUsage,
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    // What the title is told, logged at the first asking and at every
    // 1,024th: "used" is all the process has committed, the layer's own
    // memory and the card's included (27 GB in run 60's gameplay against a
    // limit of 13.5 GB). A title that budgets its streaming from these two
    // figures believes it is far over its limit.
    // shortcut: the figure is not yet the title's own memory alone (its
    // heaps and the pages it mapped); count those if this line shows the
    // title asking.
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    if asked.is_multiple_of(1024) {
        tracing::info!(
            asked = asked + 1,
            which = _which,
            limit_mb = stats.title_limit >> 20,
            used_mb = stats.title_used >> 20,
            "the title asks how much memory it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::info!(kind, size, "XMemTransferMemory");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = victory_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

/// The title's own `VirtualFree`. What the GPU side noted of the memory goes
/// first: the address may be other memory's the moment it is free.
extern "system" fn title_virtual_free(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    const MEM_COALESCE_PLACEHOLDERS: u32 = 1;
    // A lazy view there is a view to the title (whose calls on it then fail
    // as they did), not the placeholder the host has.
    materialize_for(address as usize, size, Touch::TitleCall);
    // Splitting and joining placeholders changes nothing they show.
    if kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) == 0 {
        victory_gpu::title_memory_freed(address as usize, size);
    }
    // SAFETY: the title's own arguments.
    let ok = slow::timed(slow::What::TitleFree, address as usize, size, || unsafe { VirtualFree(address, size, kind) }).0;
    // Placeholders joined: the memory is to be replaced, as new.
    if ok != 0
        && kind & MEM_COALESCE_PLACEHOLDERS != 0
        && victory_gpu::gpu_ro_noting()
        && let Some((page_at, page_size)) = page_aligned_range(address as usize, size)
    {
        victory_gpu::title_memory_gpu_writable(page_at, page_size);
    }
    ok
}

/// The title's own `VirtualQuery`, while views are kept in the books alone
/// ([`soft_views`]): such a view at the address is a view to the title, not
/// the placeholder the host has.
extern "system" fn title_virtual_query(address: *const c_void, out: *mut MEMORY_BASIC_INFORMATION, size: usize) -> usize {
    use windows_sys::Win32::System::Memory::VirtualQuery;
    materialize_for(address as usize, 1, Touch::TitleCall);
    // SAFETY: the title's own arguments.
    unsafe { VirtualQuery(address, out, size) }
}

/// The title's own `VirtualProtect`, as [`title_virtual_query`].
extern "system" fn title_virtual_protect(address: *const c_void, size: usize, protect: u32, old: *mut u32) -> BOOL {
    use windows_sys::Win32::System::Memory::VirtualProtect;
    materialize_for(address as usize, size, Touch::TitleCall);
    // SAFETY: the title's own arguments.
    let ok = slow::timed(slow::What::Protect, address as usize, size, || unsafe { VirtualProtect(address, size, protect, old) }).0;
    if ok != 0 {
        note_gpu_protection(address as usize, size, protect);
    }
    ok
}

pub(crate) fn module() -> HleModule {
    // The memory calls' watcher, before the title's images attach (their
    // thread-attach code then does not run on it).
    slow::start();
    // The switches of memory read-only for the card, read now: not later on
    // the title's thread inside one of its memory calls (whose last error
    // the title may ask for next).
    victory_gpu::gpu_ro_warm();
    // (Asked of the environment here, not of [`soft_views`], which says what
    // it does to a log that is not open yet.)
    let soft = std::env::var_os("VICTORY_SOFT_VIEWS").is_some_and(|v| v != "0");
    let asks = [
        crate::HleExport { name: "VirtualQuery", address: title_virtual_query as *const () as usize },
        crate::HleExport { name: "VirtualProtect", address: title_virtual_protect as *const () as usize },
    ];
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll", "kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"],
        exports: soft.then_some(asks).into_iter().flatten().chain([
            crate::HleExport { name: "VirtualFree", address: title_virtual_free as *const () as usize },
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ])
        .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query(address: *const c_void) -> BasicInformation {
        // SAFETY: plain data; zero is a valid value.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: a pseudo handle needs no closing.
        let process = unsafe { GetCurrentProcess() };
        assert_eq!(XMemVirtualQuery(process, address, &mut info), 1);
        info
    }

    /// The first free region that holds the size from an aligned start, in
    /// the window: taken regions and gaps too small are passed over, the
    /// start is aligned up, and nothing past the window's end is used.
    #[test]
    fn our_own_search_takes_the_first_aligned_room_in_the_window() {
        const M2: usize = 2 << 20;
        let regions = [
            (0x1_0000_0000, 0x1000_0000, false), // taken
            (0x1_1000_0000, 0x10_0000, true),    // 1 MiB free: too small
            (0x1_1010_0000, 0x1000_0000, false), // taken
            (0x1_2010_0000, 0x4000_0000, true),  // 1 GiB free, not 2 MiB aligned
        ];
        let fit = |from, highest, size, align| first_fit(regions, from, highest, size, align);
        // 64 KiB (or no alignment asked): the second free region, at its start.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x2000_0000, PAGE), Some(0x1_2010_0000));
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x2000_0000, 0), Some(0x1_2010_0000));
        // 2 MiB: its start rounded up.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x2000_0000, M2), Some(0x1_2020_0000));
        // The 1 MiB gap holds 512 KiB.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x8_0000, PAGE), Some(0x1_1000_0000));
        // Bigger than any free region: nothing.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x8000_0000, PAGE), None);
        // A window that ends inside the free region: only what fits before its end.
        assert_eq!(fit(0x1_0000_0000, 0x1_2010_0000 + 0x2000_0000 - 1, 0x2000_0000, PAGE), Some(0x1_2010_0000));
        assert_eq!(fit(0x1_0000_0000, 0x1_2010_0000 + 0x1000_0000 - 1, 0x2000_0000, PAGE), None);
        // Searching on from further in (a retry): past the first place.
        assert_eq!(fit(0x1_2010_0000 + PAGE, usize::MAX, 0x2000_0000, PAGE), Some(0x1_2011_0000));
    }

    /// Ours: an alignment far above the page (1 GiB) moves the start to the
    /// next such boundary and still needs the whole size after it; one that is
    /// not a power of two is taken as the next that is.
    #[test]
    fn our_own_search_honours_an_alignment_larger_than_the_page() {
        const G1: usize = 1 << 30;
        let regions = [(0x1_2010_0000, 0x8000_0000, true)]; // 2 GiB free, ends at 0x1_A010_0000
        let fit = |size, align| first_fit(regions, 0x1_0000_0000, usize::MAX, size, align);
        assert_eq!(fit(0x1000_0000, G1), Some(0x1_4000_0000));
        // From the boundary to the region's end: 0x6010_0000 bytes, no more.
        assert_eq!(fit(0x6010_0000, G1), Some(0x1_4000_0000));
        assert_eq!(fit(0x6020_0000, G1), None);
        // 3 MiB is read as 4 MiB.
        assert_eq!(fit(PAGE, 3 << 20), Some(0x1_2040_0000));
    }

    /// Ours: a window with no free room asks nothing of the system; a place
    /// taken between the walk and the call is tried past (one alignment step
    /// on), at most four times, then the system's search is left to it.
    #[test]
    fn our_own_search_tries_past_a_place_taken_and_gives_up_on_a_full_window() {
        const M2: usize = 2 << 20;
        let (lowest, highest) = (0x1_0000_0000, 0x1_FFFF_FFFF);
        // Full: every region taken.
        let mut asked = 0;
        let full = |_| [(lowest, 0x8000_0000, false), (lowest + 0x8000_0000, 0x8000_0000, false)];
        let got = place_first_fit(lowest, highest, M2, M2, full, |_| {
            asked += 1;
            std::ptr::null_mut()
        });
        assert!(got.is_none() && asked == 0);
        // One free region; the first place found is taken before the call.
        let free = |_| [(lowest, 0x1_0000_0000, true)];
        let mut tried = Vec::new();
        let got = place_first_fit(lowest, highest, 8 * M2, M2, free, |at| {
            tried.push(at);
            if tried.len() == 1 { std::ptr::null_mut() } else { at as *mut c_void }
        });
        assert_eq!(tried, [lowest, lowest + M2]);
        assert_eq!(got, Some((lowest + M2) as *mut c_void));
        // Refused every time: four tries, each further on, then nothing.
        tried.clear();
        let got = place_first_fit(lowest, highest, 8 * M2, M2, free, |at| {
            tried.push(at);
            std::ptr::null_mut()
        });
        assert!(got.is_none());
        assert_eq!(tried, [lowest, lowest + M2, lowest + 2 * M2, lowest + 3 * M2]);
        // The 32-bit window (from 0): never address 0, the system's "anywhere".
        let low = |_| [(0, 0x1000_0000, true)];
        let got = place_first_fit(0, u32::MAX as usize, PAGE, 0, low, |at| at as *mut c_void);
        assert_eq!(got, Some(PAGE as *mut c_void));
    }

    /// On this process's own addresses: a reservation lands in the window,
    /// aligned, at the first room the walk finds, and one made after it at
    /// that room is placed elsewhere. A window with no room gives nothing
    /// (the system's search is asked then).
    #[test]
    fn our_own_search_places_reservations_in_the_window() {
        const M2: usize = 2 << 20;
        let (lowest, highest) = address_range(0);
        let release = |p: *mut c_void| {
            // SAFETY: a reservation of this test's, nothing in it.
            assert!(unsafe { VirtualFree(p, 0, MEM_RELEASE) } != 0);
        };
        let reserve = |size| reserve_first_fit(lowest, highest, size, M2, MEM_RESERVE, PAGE_NOACCESS);
        let a = reserve(8 * M2).expect("room in the title's window");
        let at = a as usize;
        assert!(at >= lowest && at + 8 * M2 - 1 <= highest && at.is_multiple_of(M2), "{at:#x}");
        // The walk sees it taken: a window that is only `a` has no room.
        assert_eq!(regions(at, at).next(), Some((at, 8 * M2, false)));
        assert!(reserve_first_fit(at, at + 8 * M2 - 1, M2, M2, MEM_RESERVE, PAGE_NOACCESS).is_none());
        let b = reserve(8 * M2).expect("more room in the title's window");
        assert!(b as usize >= at + 8 * M2 || (b as usize) + 8 * M2 <= at, "{b:p} overlaps {a:p}");
        release(b);
        release(a);
    }

    #[test]
    fn alloc_honours_alignment_and_frees() {
        for (field, align) in [(0, 16), (4, 16), (0xc, 4096), (0x10, 64 * 1024)] {
            let attributes = field << ALIGNMENT_SHIFT | 1 << 29; // a graphics type
            let p = XMemAlloc(100, attributes);
            assert!(!p.is_null());
            assert_eq!(p as usize % align, 0, "field {field:#x}");
            // SAFETY: 100 bytes were allocated.
            unsafe { p.cast::<u8>().write_bytes(0xab, 100) };
            XMemFree(p, attributes);
        }
        let p = XMemAlloc(4096, ALLOC_32BIT);
        assert!(!p.is_null() && (p as usize) < 1 << 32);
        XMemFree(p, ALLOC_32BIT);
    }

    #[test]
    fn virtual_alloc_meets_console_constraints() {
        const GPU_READ_WRITE: u32 = 0x2000;
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * MIB,
            PAGES_2M | MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | 7 << 12, // 40-bit addresses
            PAGE_READWRITE | GPU_READ_WRITE,
        );
        assert!(!p.is_null());
        assert_eq!(p as usize % (2 * MIB), 0);
        assert!((p as usize) < 1 << 40);
        let info = query(p);
        assert_eq!(info.host.State, MEM_COMMIT);
        assert_eq!(info.host.Protect, PAGE_READWRITE);
        assert_eq!(info.flags & GRAPHICS, GRAPHICS);
        // Write-watched, for the GPU side's copies.
        let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
        // SAFETY: room for `count` addresses.
        let watched = unsafe {
            windows_sys::Win32::System::Memory::GetWriteWatch(
                0,
                p,
                4 * MIB,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        };
        assert_eq!(watched, 0);
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
        assert_eq!(query(p).flags, 0);
        // No address field: above the 32-bit range and below 2^40, where
        // the console keeps it.
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            16 << 30,
            MEM_RESERVE,
            GRAPHICS,
            PAGE_NOACCESS,
        );
        assert!(!p.is_null() && (p as usize) >= 1 << 32, "{p:p}");
        assert!((p as usize) + (16 << 30) <= 1 << 40, "{p:p}");
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn transfers_shrink_the_title_budget() {
        let mut before = WorkingSet::default();
        assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, &mut before), 1);
        assert!(before.title_used > 0);
        assert_eq!(XMemTransferMemory(0, 128 * MIB - 1), 1);
        assert_eq!(XMemTransferMemory(2, MIB), 0, "no tools memory");
        let standard = victory_gpu::console::current().title_memory().1;
        assert_eq!(XMemTransferMemory(0, standard), 0, "over budget");
        let mut after = WorkingSet::default();
        XMemGetWorkingSetStatistics(0x2000_0001, &mut after);
        assert_eq!(before.title_limit - after.title_limit, 128 * MIB);
    }

    #[test]
    fn statistics_have_the_console_layout() {
        assert_eq!(size_of::<WorkingSet>(), 0x50);
        assert_eq!(size_of::<BasicInformation>(), 0x40);
        assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
    }

    #[test]
    fn commit_limit_report_includes_request_and_system_commit() {
        let error = std::io::Error::from_raw_os_error(ERROR_COMMITMENT_LIMIT as i32);
        let info = PERFORMANCE_INFORMATION {
            CommitTotal: 512,
            CommitLimit: 768,
            PageSize: 4096,
            ..Default::default()
        };
        let report = commit_limit_message(4 * MIB, "physical pages", &error, Some(&info));
        assert!(report.contains("4194304 bytes of physical pages"));
        assert!(report.contains("2 MiB of 3 MiB in use"));
        let fallback = commit_limit_message(4 * MIB, "virtual memory", &error, None);
        assert!(fallback.contains("4194304 bytes of virtual memory"));
        for report in [&report, &fallback] {
            assert!(report.contains("os error 1455"));
            assert!(report.contains("Windows paging file size"));
        }
        assert!(!fallback.contains("System commit:"));
    }

    #[test]
    fn the_32_bit_heap_gets_its_slices_in_address_order() {
        // As the title's heap: a 32-bit reservation of 64 KiB pages, all of
        // its pages from one call, mapped piece by piece in another order.
        // The title's own kind: reserve and 0x40000, no 64 KiB page bits.
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, GRAPHICS | ADDRESS_32BIT, PAGE_NOACCESS);
        assert!(!base.is_null() && (base as usize) < 1 << 32);
        assert!(LOW_RESERVATIONS.lock().unwrap().iter().any(|r| r.0 == base as usize), "the reservation is known");
        let pages = allocate(4);
        let index = |number: usize| page_table().get_page(number).map(|s| s.index);
        let at = |page: usize| base.wrapping_byte_add(page * PAGE);
        // The last two pages' place first, from the array's start.
        arrange(at(2) as usize, &pages[..2]);
        assert_eq!(XMemMapPhysicalPages(at(2), 2, pages.as_ptr()), at(2));
        arrange(base as usize, &pages[2..]);
        assert_eq!(XMemMapPhysicalPages(base, 2, pages[2..].as_ptr()), base);
        assert_eq!([index(pages[0]), index(pages[1]), index(pages[2]), index(pages[3])], [Some(2), Some(3), Some(0), Some(1)]);
        // Mapped already: nothing moves any more.
        arrange(base as usize, &pages[..2]);
        assert_eq!(index(pages[0]), Some(2));
        // SAFETY: mapped read-write.
        unsafe { at(3).cast::<u32>().write(7) };
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    #[test]
    fn page_numbers_freed_are_given_again_past_the_title_s_21_bits() {
        let mut table = Pages {
            next_page: PAGE_LIMIT - 2 * FRAMES,
            pages: HashMap::new(),
            fast_slots: Vec::new(),
            fast: false,
        };
        // The last numbers that fit, as before.
        assert_eq!(table.take(2), Some(PAGE_LIMIT - 2 * FRAMES));
        assert_eq!(table.next_page, PAGE_LIMIT);
        // Then the lowest free run, still packed into 21 bits.
        assert_eq!(table.take(3), Some(FIRST_PAGE));
        assert_eq!(table.take(usize::MAX), None);
        let f = |k: usize| FIRST_PAGE + k * FRAMES;
        assert_eq!(free_run([f(0), f(1), f(3)], FRAMES), Some(f(2)));
        assert_eq!(free_run([f(0), f(1), f(3)], 2 * FRAMES), Some(f(4)));
        assert_eq!(free_run([], PAGE_LIMIT - FIRST_PAGE), Some(FIRST_PAGE));
        assert_eq!(free_run([f(0)], PAGE_LIMIT - FIRST_PAGE), None);
        assert_eq!(free_run([], PAGE_LIMIT - FIRST_PAGE + FRAMES), None);
        let p = free_run([PAGE_LIMIT - FRAMES], FRAMES).unwrap();
        assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
    }

    #[test]
    fn physical_pages_map_alias_and_unmap() {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(n, 3);
        // Packed into 21 bits as `number >> 4`, as the title keeps them.
        for p in pages {
            assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
        }
        // Reservations of 64 KiB pages, as titles make them for mapping.
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);

        // The same page at a second address shows the same bytes.
        assert_eq!(
            XMemMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()),
            at(b, 1)
        );
        // SAFETY: both pages are mapped read-write.
        unsafe {
            at(a, 2).cast::<u8>().write(7);
            assert_eq!(at(b, 1).cast::<u8>().read(), 7);
            a.cast::<u8>().write(1);
        }
        // Writes into pages (DirectStorage's) show through their views.
        assert!(write_physical(&pages[2..], 1, &[9]));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(b, 1).cast::<u8>().add(1).read() }, 9);

        // Unmapping the middle page keeps its neighbours.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
            at(a, 1)
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(at(a, 2)).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 7);

        // A scattered page lands in the hole.
        let addresses = [at(a, 1)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages.as_ptr()),
            1
        );
        // SAFETY: page 0 is now mapped at both `a` and `a + PAGE`.
        assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 1);
        // Page number 0 unmaps.
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, [0usize].as_ptr()),
            1
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        // The GPU's page-mapping copy: what `a + 2 pages` shows, at `b`.
        assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 7);
        assert!(map_alias(b as u64, 0, PAGE as u64));
        assert_eq!(query(b).host.State, MEM_RESERVE);
        assert!(!map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        assert_eq!(XMemIsToolsMemAvailable(), 0);
    }

    /// A remap that cannot be served (a page number not in the table, as one
    /// a list kept after `XMemFreePhysicalPages`) changes nothing: the
    /// buffer goes on showing what it showed, readable. A page-mapping copy
    /// whose source is not all mapped leaves its destination as it was too,
    /// and one whose source overlaps its destination keeps the source's pages.
    #[test]
    fn a_remap_that_cannot_be_served_changes_nothing() {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 3 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let b = XMemVirtualAlloc(std::ptr::null_mut(), 3 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe {
            a.cast::<u8>().write(11);
            at(a, 1).cast::<u8>().write(22);
        }
        // The second number is unknown: null, and `a` shows what it showed.
        let unknown = 0x7ff_fff0usize;
        let bad = [pages[2], unknown];
        assert!(XMemMapPhysicalPages(a, 2, bad.as_ptr()).is_null());
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(at(a, 1)).host.State, MEM_COMMIT);
        // SAFETY: still mapped, as before the call.
        assert_eq!(unsafe { (a.cast::<u8>().read(), at(a, 1).cast::<u8>().read()) }, (11, 22));
        // A copy from a source with a hole (page 2 of `a` is not mapped):
        // false, and what `b` showed stays.
        assert_eq!(XMemMapPhysicalPages(b, 1, pages[2..].as_ptr()), b);
        // SAFETY: mapped read-write.
        unsafe { b.cast::<u8>().write(33) };
        assert!(!map_alias(b as u64, at(a, 1) as u64, 2 * PAGE as u64));
        assert_eq!(query(b).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 33);
        // A copy onto itself, two pages shifted by one: the source's second
        // page lies in the destination, and survives its unmapping.
        assert!(map_alias(at(a, 1) as u64, a as u64, 2 * PAGE as u64));
        // SAFETY: mapped read-write.
        let shown = unsafe { (a.cast::<u8>().read(), at(a, 1).cast::<u8>().read(), at(a, 2).cast::<u8>().read()) };
        assert_eq!(shown, (11, 11, 22));
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemMapPhysicalPages(b, 1, std::ptr::null()), b);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// A source is there when its turn comes if it is mapped now or an
    /// earlier entry maps it, and not if an earlier entry unmaps it.
    #[test]
    fn a_source_counts_as_the_entries_before_it_leave_it() {
        let mapped = |page: usize| page == 0x10000;
        let len = PAGE as u64;
        assert_eq!(missing_source(&[(0x30000, 0x10000, len)], mapped), None);
        assert_eq!(missing_source(&[(0x30000, 0x20000, len)], mapped), Some(0x20000));
        assert_eq!(missing_source(&[(0x20000, 0x10000, len), (0x30000, 0x20000, len)], mapped), None);
        assert_eq!(missing_source(&[(0x10000, 0, len), (0x30000, 0x10000, len)], mapped), Some(0x10000));
    }

    /// The batched page-mapping copies (`VICTORY_MAP_THREADS` above 1): one
    /// whose source is not all mapped changes no destination; one whose
    /// source an earlier range of the same call maps is served.
    #[test]
    fn batched_copies_that_cannot_be_served_change_nothing() {
        if side_by_side() <= 1 {
            return;
        }
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 3 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let b = XMemVirtualAlloc(std::ptr::null_mut(), 3 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE) as u64;
        assert_eq!(XMemMapPhysicalPages(a, 1, pages.as_ptr()), a);
        assert_eq!(XMemMapPhysicalPages(b, 1, pages[1..].as_ptr()), b);
        // SAFETY: both pages are mapped read-write.
        unsafe {
            a.cast::<u8>().write(44);
            b.cast::<u8>().write(55);
        }
        // `a`'s second page is not mapped: neither range is done.
        assert!(!map_aliases(&[(at(b, 1), at(a, 0), PAGE as u64), (at(b, 0), at(a, 1), PAGE as u64)]));
        assert_eq!(query(b).host.State, MEM_COMMIT);
        assert_eq!(query(at(b, 1) as *mut c_void).host.State, MEM_RESERVE);
        // SAFETY: still mapped.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 55);
        // The second range's source is what the first one maps.
        assert!(map_aliases(&[(at(b, 1), at(a, 0), PAGE as u64), (at(b, 2), at(b, 1), PAGE as u64)]));
        // SAFETY: mapped read-write.
        let shown = unsafe { ((at(b, 1) as *const u8).read(), (at(b, 2) as *const u8).read()) };
        assert_eq!(shown, (44, 44));
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemMapPhysicalPages(b, 3, std::ptr::null()), b);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// Lazy views (`VICTORY_LAZY_VIEWS`): mapped in the books, told of, a
    /// placeholder of their own on the host until touched; a touch (a read
    /// that faults, the GPU side's or the title's own questions) maps them,
    /// with the pages' bytes; one never touched goes with no host view, and
    /// what stays of a lazy view cut in two stays lazy.
    #[test]
    fn lazy_views_are_mapped_when_touched() {
        victory_gpu::use_lazy_views(materialize);
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let reserve = || XMemVirtualAlloc(std::ptr::null_mut(), 3 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let (a, b, c, d) = (reserve(), reserve(), reserve(), reserve());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        let lazy = |p: *mut c_void| LAZY.read().unwrap().contains_key(&(p as usize));
        // What the host has there, not asking the runtime (which maps lazy views).
        let host = |p: *mut c_void| {
            use windows_sys::Win32::System::Memory::VirtualQuery;
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(p, &mut info, size_of_val(&info)) };
            info.State
        };
        // The bytes, through a view mapped at once.
        assert_eq!(map_pages(a, 3, pages.as_ptr(), false), a);
        for k in 0..3 {
            // SAFETY: mapped read-write.
            unsafe { at(a, k).cast::<u8>().write(20 + k as u8) };
        }

        // Lazy: in the books, not on the host.
        assert_eq!(map_pages(b, 3, pages.as_ptr(), true), b);
        assert!(lazy(b));
        assert_eq!(host(b), MEM_RESERVE);
        assert_eq!(physical().views.get(&(b as usize)).map(|v| v.0), Some(3 * PAGE));
        // A read faults, and the handler maps it: the pages' bytes.
        // SAFETY: mapped in the title's eyes; the fault handler maps it.
        assert_eq!(unsafe { at(b, 1).cast::<u8>().read_volatile() }, 21);
        assert!(!lazy(b));
        assert_eq!(host(at(b, 2)), MEM_COMMIT);
        // A write through it lands in the pages.
        // SAFETY: mapped now.
        unsafe { at(b, 2).cast::<u8>().write_volatile(42) };
        // SAFETY: mapped.
        assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 42);

        // Never touched, let go: no host view was there, and the addresses
        // take a view again.
        assert_eq!(map_pages(c, 3, pages.as_ptr(), true), c);
        assert!(lazy(c));
        assert_eq!(map_pages(c, 3, std::ptr::null(), true), c);
        assert!(!lazy(c));
        assert!(!physical().views.contains_key(&(c as usize)));
        assert_eq!(host(c), MEM_RESERVE);
        assert_eq!(map_pages(c, 3, pages.as_ptr(), false), c);
        // SAFETY: mapped.
        assert_eq!(unsafe { c.cast::<u8>().read() }, 20);

        // Cut in two: the ends stay lazy, the middle is unmapped; asked
        // through the runtime's hook, an end is mapped with its bytes.
        assert_eq!(map_pages(d, 3, pages.as_ptr(), true), d);
        assert_eq!(map_pages(at(d, 1), 1, std::ptr::null(), true), at(d, 1));
        assert!(lazy(d) && lazy(at(d, 2)));
        assert!(!physical().views.contains_key(&(at(d, 1) as usize)));
        assert!(materialize(at(d, 2) as usize, 1));
        assert!(!lazy(at(d, 2)) && lazy(d));
        // SAFETY: mapped now.
        assert_eq!(unsafe { at(d, 2).cast::<u8>().read() }, 42);
        assert_eq!(host(at(d, 1)), MEM_RESERVE);
        // The title's question about a lazy view: committed memory.
        // SAFETY: room for the answer.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: as above.
        assert_eq!(XMemVirtualQuery(unsafe { GetCurrentProcess() }, d, &mut info), 1);
        assert_eq!(info.host.State, MEM_COMMIT);
        assert!(!lazy(d));
        // Nothing lazy there: the hook says so.
        assert!(!materialize(d as usize, PAGE));

        for p in [a, b, c, d] {
            map_pages(p, 3, std::ptr::null(), true);
        }
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// Views kept in the books alone (`VICTORY_SOFT_VIEWS`), the title's own
    /// and the page-mapping copies': the host has a placeholder, the GPU
    /// side's reads take the bytes from the pages and are told where such
    /// views are; mapped anew or unmapped they change with no view of the
    /// host's; a touch of the CPU's maps one with its pages' bytes, and it is
    /// a view as any other from then on.
    #[test]
    fn views_in_the_books_alone_are_read_from_their_pages() {
        use_soft_views();
        let counted = |what: Soft| SOFT_N[what as usize].load(Ordering::Relaxed);
        let before = [Soft::Noted, Soft::NotedPool, Soft::NotedCopies, Soft::Gone, Soft::Real, Soft::FaultOther, Soft::Reads].map(counted);
        let mut pages = [0usize; 4];
        let mut n = 4;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let reserve = || XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let (pool, heap) = (reserve(), reserve());
        let lazy = |at: usize| LAZY.read().unwrap().contains_key(&at);
        // What the host has there, not asking the runtime.
        let host = |at: usize| {
            use windows_sys::Win32::System::Memory::VirtualQuery;
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
            info.State
        };
        let read = |at: usize, len: usize| {
            let mut out = vec![0xeeu8; len];
            let answer = soft_read(at, out.as_mut_ptr(), len);
            (answer, out)
        };
        let alias = |to: usize, from: usize| alias_as(to as u64, from as u64, PAGE as u64, false, true);
        // The title maps its pool a call a page, DirectStorage fills the
        // pages by number, and the GPU maps them into the heap out of order.
        for k in 0..4 {
            assert_eq!(map_pages((pool + k * PAGE) as *mut c_void, 1, pages[k..].as_ptr(), true) as usize, pool + k * PAGE);
            assert!(write_physical(&pages[k..k + 1], 0, &vec![k as u8 + 1; PAGE]));
        }
        for (to, from) in [(0, 2), (1, 0), (2, 3)] {
            assert!(alias(heap + to * PAGE, pool + from * PAGE));
        }
        for k in 0..4 {
            assert!(lazy(pool + k * PAGE));
            assert_eq!(host(pool + k * PAGE), MEM_RESERVE);
            assert_eq!(lazy(heap + k * PAGE), k < 3);
            assert_eq!(host(heap + k * PAGE), MEM_RESERVE);
        }
        // Where such views are: those that touch as one, cut to the range.
        assert_eq!(soft_runs(heap, 4 * PAGE), [(heap, 3 * PAGE)]);
        assert_eq!(soft_runs(heap + PAGE / 2, PAGE), [(heap + PAGE / 2, PAGE)]);
        assert!(soft_runs(heap + 3 * PAGE, PAGE).is_empty());
        // Their bytes, a view at a time; from inside one, to its end.
        for (k, byte) in [(0, 3), (1, 1), (2, 4)] {
            let ((from_pages, n), out) = read(heap + k * PAGE, 3 * PAGE);
            assert!(from_pages);
            assert_eq!(n, PAGE);
            assert!(out[..PAGE].iter().all(|&b| b == byte) && out[PAGE..].iter().all(|&b| b == 0xee), "page {k}");
        }
        let (answer, out) = read(heap + PAGE - 4, 8);
        assert_eq!((answer, &out[..]), ((true, 4), &[3, 3, 3, 3, 0xee, 0xee, 0xee, 0xee][..]));
        // No such view there: as much as was asked (or up to the next one,
        // below).
        assert_eq!(read(heap + 3 * PAGE, PAGE).0, (false, PAGE));
        // None of that made a view of the host's.
        assert!((0..3).all(|k| lazy(heap + k * PAGE) && host(heap + k * PAGE) == MEM_RESERVE));
        // Mapped anew in the books: the other page's bytes.
        assert!(alias(heap, pool + PAGE));
        assert!(lazy(heap) && host(heap) == MEM_RESERVE);
        assert_eq!(read(heap, 1), ((true, 1), vec![2]));
        // Unmapped: gone, with no view of the host's ever there.
        assert!(alias_as((heap + PAGE) as u64, 0, PAGE as u64, false, true));
        assert!(!lazy(heap + PAGE) && !physical().views.contains_key(&(heap + PAGE)));
        assert_eq!(soft_runs(heap, 4 * PAGE), [(heap, PAGE), (heap + 2 * PAGE, PAGE)]);
        assert_eq!(read(heap + PAGE, 2 * PAGE).0, (false, PAGE));
        // The CPU touches one: the handler maps it with its page's bytes,
        // and a write through it lands in the page, which the pool's view of
        // it (in the books still) shows.
        // SAFETY: mapped in the title's eyes; the fault handler maps it.
        assert_eq!(unsafe { ((heap + 2 * PAGE) as *const u8).read_volatile() }, 4);
        assert!(!lazy(heap + 2 * PAGE));
        assert_eq!(host(heap + 2 * PAGE), MEM_COMMIT);
        // SAFETY: mapped now.
        unsafe { ((heap + 2 * PAGE) as *mut u8).write_volatile(77) };
        assert_eq!(read(pool + 3 * PAGE, 2), ((true, 2), vec![77, 4]));
        assert_eq!(read(heap + 2 * PAGE, 1).0, (false, 1));
        // The pool lets go of the page: the heap keeps showing it.
        assert_eq!(map_pages((pool + 3 * PAGE) as *mut c_void, 1, std::ptr::null(), true) as usize, pool + 3 * PAGE);
        assert!(!lazy(pool + 3 * PAGE));
        // SAFETY: mapped.
        assert_eq!(unsafe { ((heap + 2 * PAGE) as *const u8).read_volatile() }, 77);
        // Counted (other tests count too: at least these).
        let after = [Soft::Noted, Soft::NotedPool, Soft::NotedCopies, Soft::Gone, Soft::Real, Soft::FaultOther, Soft::Reads].map(counted);
        for (i, least) in [8, 4, 4, 3, 1, 1, 6].into_iter().enumerate() {
            assert!(after[i] - before[i] >= least, "count {i}: {} to {}", before[i], after[i]);
        }
        let line = soft_line(&mut ([0; SOFT_FIELDS], [0; 2]), 10).expect("something to say");
        assert!(line.contains("noted with no view of the host's") && line.contains("by a fault of other code (the last at"), "{line}");
        assert!(alias_as(heap as u64, 0, 4 * PAGE as u64, false, true));
        map_pages(pool as *mut c_void, 4, std::ptr::null(), true);
        assert_eq!(host(heap + 2 * PAGE), MEM_RESERVE);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// A reader of title memory in place (holding the runtime's reading
    /// lock, as the GPU side's texture refresh does) that faults into a lazy
    /// view gets it mapped while a mapping call waits for that lock: the
    /// call takes the lock before the views, so neither waits for the other
    /// for good.
    #[test]
    fn a_reader_in_place_faults_into_a_lazy_view_while_a_mapping_waits() {
        victory_gpu::use_lazy_views(materialize);
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let reserve = || XMemVirtualAlloc(std::ptr::null_mut(), 2 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let (a, b, c) = (reserve(), reserve(), reserve());
        assert_eq!(map_pages(a as *mut c_void, 2, pages.as_ptr(), false) as usize, a);
        // SAFETY: mapped read-write.
        unsafe { (a as *mut u8).write(9) };
        assert_eq!(map_pages(b as *mut c_void, 2, pages.as_ptr(), true) as usize, b);
        let (reading, read) = (std::sync::Barrier::new(2), std::sync::atomic::AtomicU8::new(0));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let _reading = victory_gpu::title_memory_reading();
                reading.wait();
                // Let the mapping call below begin to wait for the lock.
                std::thread::sleep(std::time::Duration::from_millis(50));
                // SAFETY: mapped in the title's eyes; the fault handler maps it.
                read.store(unsafe { (b as *const u8).read_volatile() }, std::sync::atomic::Ordering::Relaxed);
            });
            reading.wait();
            assert_eq!(map_pages(c as *mut c_void, 2, pages.as_ptr(), true) as usize, c);
        });
        assert_eq!(read.load(std::sync::atomic::Ordering::Relaxed), 9);
        for p in [a, b, c] {
            map_pages(p as *mut c_void, 2, std::ptr::null(), true);
        }
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// A page-mapping copy of pages that are consecutive pages of one
    /// allocation shows the same bytes through one view as through a view a
    /// page, and a single page of it unmapped later leaves the others.
    #[test]
    fn a_copy_of_consecutive_pages_shows_them_through_one_view() {
        let mut pages = [0usize; 4];
        let mut n = 4;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let reserve = || XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let (a, b, c) = (reserve(), reserve(), reserve());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        // Pages 0-2 in one call and page 3 in another: still one run of
        // four consecutive section pages.
        let order = [pages[0], pages[1], pages[2]];
        assert_eq!(XMemMapPhysicalPages(a, 3, order.as_ptr()), a);
        assert_eq!(XMemMapPhysicalPages(at(a, 3), 1, pages[3..].as_ptr()), at(a, 3));
        for k in 0..4 {
            // SAFETY: mapped read-write.
            unsafe { at(a, k).cast::<u8>().write(10 + k as u8) };
        }
        let runs = {
            let physical = physical();
            let slices: Vec<Slice> = (0..4).map(|k| physical.slice_at(at(a, k) as usize).unwrap()).collect();
            runs_of(&slices)
        };
        assert_eq!(runs, vec![4]);
        for (to, in_one) in [(b, false), (c, true)] {
            assert!(alias_as(to as u64, a as u64, 4 * PAGE as u64, in_one, false));
            for k in 0..4 {
                // SAFETY: mapped read-write.
                assert_eq!(unsafe { at(to, k).cast::<u8>().read() }, 10 + k as u8);
            }
        }
        assert_eq!(physical().views.get(&(c as usize)).map(|v| v.0), Some(4 * PAGE));
        assert_eq!(physical().views.get(&(b as usize)).map(|v| v.0), Some(PAGE));
        // Mapped again in one view where four views of a page were: their
        // holes are joined into one placeholder. (With `VICTORY_REMAP_SAME=1`,
        // pages that already show what is asked are left alone, so move one
        // page of `b` first.)
        assert!(map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert!(alias_as(b as u64, a as u64, 4 * PAGE as u64, true, false));
        assert_eq!(physical().views.get(&(b as usize)).map(|v| v.0), Some(4 * PAGE));
        for k in 0..4 {
            // SAFETY: mapped read-write.
            assert_eq!(unsafe { at(b, k).cast::<u8>().read() }, 10 + k as u8);
        }
        // One page of the run unmapped: the rest stay, with their bytes.
        assert!(map_alias(at(c, 1) as u64, 0, PAGE as u64));
        assert_eq!(query(at(c, 1)).host.State, MEM_RESERVE);
        for k in [0, 2, 3] {
            // SAFETY: still mapped.
            assert_eq!(unsafe { at(c, k).cast::<u8>().read() }, 10 + k as u8);
        }
        // A source page not mapped: the destination keeps what it showed, as
        // the failed copy leaves it.
        assert!(XMemMapPhysicalPages(at(a, 2), 1, std::ptr::null()) == at(a, 2));
        assert!(!alias_as(c as u64, a as u64, 4 * PAGE as u64, true, false));
        assert_eq!(query(at(c, 1)).host.State, MEM_RESERVE);
        for k in [0, 2, 3] {
            assert_eq!(query(at(c, k)).host.State, MEM_COMMIT);
            // SAFETY: still mapped.
            assert_eq!(unsafe { at(c, k).cast::<u8>().read() }, 10 + k as u8);
        }
        for p in [a, b, c] {
            XMemMapPhysicalPages(p, 4, std::ptr::null());
        }
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// A remap that cannot serve every page number leaves the title's memory
    /// as it was: the pages it showed stay mapped, with their bytes. A title's
    /// list can hold a number `XMemFreePhysicalPages` has already taken (or a
    /// page whose allocation was late); it keeps the buffer it showed on a
    /// remap that failed.
    #[test]
    fn a_remap_with_an_unknown_page_leaves_the_pages_it_showed() {
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe {
            a.cast::<u8>().write(0x5a);
            a.wrapping_byte_add(PAGE).cast::<u8>().write(0xa5);
        }
        // The second number is no longer a physical page.
        assert_eq!(XMemFreePhysicalPages(1, pages[1..].as_ptr()), 1);
        // The first page is one this call could map; the second cannot be
        // served, so nothing is mapped and the call fails.
        assert!(XMemMapPhysicalPages(a, 2, pages.as_ptr()).is_null());
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(a.wrapping_byte_add(PAGE)).host.State, MEM_COMMIT);
        // SAFETY: both pages are still the ones mapped above; a title reads
        // the buffer it kept after the failure.
        unsafe {
            assert_eq!(a.cast::<u8>().read(), 0x5a);
            assert_eq!(a.wrapping_byte_add(PAGE).cast::<u8>().read(), 0xa5);
        }
        assert_eq!(XMemMapPhysicalPages(a, 2, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(1, pages[..1].as_ptr()), 1);
    }

    /// A GPU page-mapping copy (`map_alias`) whose source page is not mapped
    /// physical memory fails without taking away what the destination showed:
    /// the title keeps its pool page and reads it after the failure.
    #[test]
    fn a_failed_alias_leaves_the_destination_it_showed() {
        let mut pages = [0usize; 1];
        let mut n = 1;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        let b = XMemVirtualAlloc(
            std::ptr::null_mut(),
            PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        // Reserved and never mapped: it shows no page at all.
        let empty = XMemVirtualAlloc(
            std::ptr::null_mut(),
            PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null() && !b.is_null() && !empty.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 1, pages.as_ptr()), a);
        assert_eq!(XMemMapPhysicalPages(b, 1, pages.as_ptr()), b);
        // SAFETY: both pages are mapped read-write.
        unsafe {
            a.cast::<u8>().write(0x11);
            b.cast::<u8>().write(0x77);
        }
        // The source is not mapped physical memory: the copy cannot find it.
        assert!(!map_alias(b as u64, empty as u64, PAGE as u64));
        assert_eq!(query(b).host.State, MEM_COMMIT);
        // SAFETY: still the page mapped above.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 0x77);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemMapPhysicalPages(b, 1, std::ptr::null()), b);
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
    }

    /// An alias of a page over itself is the copy the GPU's page mapping makes
    /// when the pool page and the target are the same page: it keeps the page
    /// it showed, where the unmap used to take it away first.
    #[test]
    fn an_alias_of_a_page_over_itself_keeps_it() {
        let mut pages = [0usize; 1];
        let mut n = 1;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 1, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        unsafe { a.cast::<u8>().write(0x5a) };
        assert!(map_alias(a as u64, a as u64, PAGE as u64));
        assert_eq!(query(a).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 0x5a);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
    }

    /// An alias that overlaps its own source (a shift by a page) still uses
    /// the pages shown before the call, even though the unmap took their
    /// views away.
    #[test]
    fn an_alias_that_shifts_over_its_source_keeps_both_pages() {
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        unsafe {
            a.cast::<u8>().write(0x11);
            a.wrapping_byte_add(PAGE).cast::<u8>().write(0x22);
        }
        // Pages 0 and 1, one page higher: page 1's source lies inside the
        // range the call replaces.
        assert!(map_alias(
            a.wrapping_byte_add(PAGE) as u64,
            a as u64,
            (2 * PAGE) as u64
        ));
        // SAFETY: mapped read-write.
        unsafe {
            assert_eq!(a.wrapping_byte_add(PAGE).cast::<u8>().read(), 0x11);
            assert_eq!(a.wrapping_byte_add(2 * PAGE).cast::<u8>().read(), 0x22);
        }
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// A thread that reads a mapped page in place, as the GPU side reads a
    /// texture, never meets the moment in which the runtime has taken the
    /// page's view away to map it again: mapping the same pages at the same
    /// address unmaps the view and maps a new one, and without the lock the
    /// reader faults on a page "reserved, never committed" (the crashes of
    /// runs 71 and 74).
    #[test]
    fn a_read_in_place_never_meets_the_gap_of_a_remapping() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        unsafe {
            a.cast::<u8>().write(1);
            a.wrapping_byte_add(PAGE).cast::<u8>().write(1);
        }
        let first = a as usize;
        // With `VICTORY_REMAP_SAME=1` the same pages at the same address are
        // left alone, so swap two pages that both start with byte 1.
        let (swapped, swapped_again) = ([pages[1], pages[0], pages[2]], [pages[0], pages[2], pages[1]]);
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let reader = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut reads = 0u64;
                // (Once at least: the mapping thread may be done before this
                // one's first turn.)
                while reads == 0 || !stop.load(Ordering::Relaxed) {
                    let _reading = victory_gpu::title_memory_reading();
                    // SAFETY: the page is mapped whenever no change of
                    // mapping is under way, and none is while `_reading`
                    // is held.
                    assert_eq!(unsafe { (first as *const u8).read_volatile() }, 1);
                    reads += 1;
                }
                reads
            })
        };
        for _ in 0..2000 {
            // The view goes and comes back, with the same first byte.
            assert_eq!(XMemMapPhysicalPages(a, 3, swapped.as_ptr()), a);
            assert_eq!(XMemMapPhysicalPages(a, 3, swapped_again.as_ptr()), a);
        }
        stop.store(true, Ordering::Relaxed);
        assert!(reader.join().expect("the reader never faulted") > 0);
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// A title thread that reads and writes a page of a view while other
    /// pages of the view are unmapped and mapped again, as the console lets
    /// it: the page was never given up.
    #[test]
    fn a_title_thread_goes_on_using_the_rest_of_a_view() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let pages = allocate(4);
        for _ in 0..200 {
            // A new reservation each time: the pieces of a view cut up stay
            // cut up.
            let a = XMemVirtualAlloc(
                std::ptr::null_mut(),
                4 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            );
            assert!(!a.is_null());
            assert_eq!(XMemMapPhysicalPages(a, 4, pages.as_ptr()), a);
            let (first, stop) = (a as usize, AtomicBool::new(false));
            // SAFETY: mapped read-write.
            unsafe { (first as *mut u64).write_volatile(0) };
            std::thread::scope(|s| {
                let title = s.spawn(|| {
                    let mut n = 0u64;
                    // SAFETY (the block): the first page is the title's all
                    // the time; a fault would end the process.
                    unsafe {
                        while !stop.load(Ordering::Relaxed) {
                            assert_eq!((first as *const u64).read_volatile(), n);
                            n += 1;
                            (first as *mut u64).write_volatile(n);
                        }
                    }
                    n
                });
                // SAFETY: as above.
                while !title.is_finished() && unsafe { (first as *const u64).read_volatile() } < 100 {}
                for page in [3, 2, 1] {
                    let at = a.wrapping_byte_add(page * PAGE);
                    assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
                    assert_eq!(XMemMapPhysicalPages(at, 1, pages[page..].as_ptr()), at);
                }
                stop.store(true, Ordering::Relaxed);
                assert!(title.join().expect("the title's thread never faulted") > 0);
            });
            assert_eq!(XMemMapPhysicalPages(a, 4, std::ptr::null()), a);
        }
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// Many pages in one call: mapped, moved over each other's addresses,
    /// given twice in one list, copied by the GPU's mappings and unmapped.
    #[test]
    fn a_scatter_of_many_pages_is_what_one_after_the_other_is() {
        const N: usize = 200;
        let pages = allocate(N);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 2 * N * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let at = |k: usize| (a + k * PAGE) as *mut c_void;
        let first = |k: usize| at(k).cast::<u64>();
        for round in 0..4_usize {
            // Every address shows another page each round.
            let to: Vec<*mut c_void> = (0..N).map(|i| at((i + 7 * round) % N)).collect();
            assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), N, pages.as_ptr()), 1);
            for i in 0..N {
                // SAFETY: mapped read-write.
                unsafe {
                    if round > 0 {
                        assert_eq!(first((i + 7 * round) % N).read(), (1000 * (round - 1) + i) as u64);
                    }
                    first((i + 7 * round) % N).write((1000 * round + i) as u64);
                }
            }
        }
        // The GPU's copies of the mappings, in ranges and one by one; a page
        // mapped from one the same call has mapped shows the same.
        let half = (N / 2 * PAGE) as u64;
        let (from, to) = (a as u64, at(N) as u64);
        assert!(map_aliases(&[(to, from, half), (to + half, to, half)]));
        for k in 0..N / 2 {
            // SAFETY: mapped read-write.
            unsafe {
                assert_eq!(first(N + k).read(), first(k).read());
                assert_eq!(first(N + N / 2 + k).read(), first(k).read());
                first(N + k).write(5);
                assert_eq!(first(k).read(), 5);
            }
        }
        // An address twice: the last one counts; page 0 unmaps.
        let to = [at(0), at(1), at(0), at(2), at(3), at(0)];
        let what = [pages[5], pages[6], 0, 0, pages[7], pages[8]];
        assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), 6, what.as_ptr()), 1);
        assert_eq!(query(at(2)).host.State, MEM_RESERVE);
        // SAFETY: mapped read-write; the same page at both.
        unsafe {
            first(0).write(77);
            assert_eq!(XMemMapPhysicalPagesScatter([at(2), at(4), at(6)].as_ptr(), 3, [pages[8]; 3].as_ptr()), 1);
            assert_eq!((first(2).read(), first(4).read(), first(6).read()), (77, 77, 77));
        }
        // A page the title does not own.
        assert_eq!(XMemMapPhysicalPagesScatter([at(0), at(1)].as_ptr(), 2, [pages[0], 1].as_ptr()), 0);
        // All gone, also parts of a larger view.
        assert_eq!(XMemMapPhysicalPages(at(0), 4, std::ptr::null()), at(0));
        // SAFETY: placeholders of ours, nothing mapped in them.
        unsafe { VirtualFree(at(0), 4 * PAGE, MEM_RELEASE | 1 /* MEM_COALESCE_PLACEHOLDERS */) };
        assert_eq!(XMemMapPhysicalPages(at(0), 4, pages.as_ptr()), at(0));
        assert!(map_aliases(&[(a as u64, 0, (2 * N * PAGE) as u64)]));
        assert!((0..2 * N).all(|k| query(at(k)).host.State == MEM_RESERVE));
        assert!(physical().views.range(a..a + 2 * N * PAGE).next().is_none());
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
    }

    /// A GPU page-mapping copy of many ranges (the batched path of
    /// `map_aliases`, taken with `VICTORY_MAP_THREADS` over 1) whose source
    /// page is not mapped physical memory fails before it unmaps any of its
    /// destinations, the group before that page's included: the title keeps
    /// the buffer it showed, as after one copy alone
    /// (`a_failed_alias_leaves_the_destination_it_showed`).
    #[test]
    fn a_batched_copy_with_an_unknown_source_leaves_every_destination_it_showed() {
        let physical_pages = allocate(4);
        let reserve = |n: usize| {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                n * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        // The pool page the copy would show, three destination pages of its
        // own, and a reservation no page was ever mapped at.
        let (pool, heap, empty) = (reserve(1), reserve(3), reserve(1));
        assert!(!pool.is_null() && !heap.is_null() && !empty.is_null());
        assert_eq!(XMemMapPhysicalPages(pool, 1, physical_pages[..1].as_ptr()), pool);
        assert_eq!(XMemMapPhysicalPages(heap, 3, physical_pages[1..].as_ptr()), heap);
        let at = |k: usize| heap.wrapping_byte_add(k * PAGE);
        // SAFETY: mapped read-write.
        unsafe {
            pool.cast::<u8>().write(0x5a);
            at(0).cast::<u8>().write(0x11);
            at(1).cast::<u8>().write(0x22);
            at(2).cast::<u8>().write(0x33);
        }
        // The pages of the batched path, in order: the second is mapped from
        // the first (a group would take away the page it is mapped from, so
        // the two are changed in two groups), the third's source is not
        // mapped physical memory.
        let ranges = [
            (heap as u64, pool as u64, PAGE as u64),
            (at(1) as u64, heap as u64, PAGE as u64),
            (at(2) as u64, empty as u64, PAGE as u64),
        ];
        assert!(!map_aliases_batched(&ranges));
        // Neither the group before the source the copy cannot serve nor its
        // own page was unmapped: every destination still holds exactly the
        // bytes it showed.
        for k in 0..3 {
            assert_eq!(query(at(k)).host.State, MEM_COMMIT);
            // SAFETY: still mapped, as after a copy that failed.
            assert_eq!(unsafe { at(k).cast::<u8>().read() }, [0x11, 0x22, 0x33][k]);
        }
        assert_eq!(XMemMapPhysicalPages(heap, 3, std::ptr::null()), heap);
        assert_eq!(XMemMapPhysicalPages(pool, 1, std::ptr::null()), pool);
        assert_eq!(XMemFreePhysicalPages(4, physical_pages.as_ptr()), 1);
    }

    #[test]
    fn batched_shift_preserves_sources_across_groups() {
        let n = GROUP + 1;
        let pages = allocate(n);
        let base = XMemVirtualAlloc(std::ptr::null_mut(), (n + 1) * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!base.is_null());
        let at = |i: usize| base.wrapping_byte_add(i * PAGE);
        assert_eq!(XMemMapPhysicalPages(base, n, pages.as_ptr()), base);
        for i in 0..n {
            // SAFETY: the source pages are mapped read-write.
            unsafe { at(i).cast::<u8>().write(i as u8) };
        }
        assert!(map_aliases_batched(&[(at(1) as u64, base as u64, (n * PAGE) as u64)]));
        for i in 0..n {
            assert_eq!(query(at(i + 1)).host.State, MEM_COMMIT);
            // SAFETY: the copy mapped this destination.
            assert_eq!(unsafe { at(i + 1).cast::<u8>().read() }, i as u8);
        }
        assert_eq!(XMemMapPhysicalPages(base, n + 1, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(n, pages.as_ptr()), 1);
    }

    #[test]
    fn batched_shift_rejects_missing_source_in_later_group() {
        let n = GROUP + 1;
        let pages = allocate(n);
        let base = XMemVirtualAlloc(std::ptr::null_mut(), (n + 1) * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!base.is_null());
        let at = |i: usize| base.wrapping_byte_add(i * PAGE);
        assert_eq!(XMemMapPhysicalPages(base, GROUP, pages.as_ptr()), base);
        assert_eq!(XMemMapPhysicalPages(at(n), 1, pages[GROUP..].as_ptr()), at(n));
        // The last source is a hole. It is also the last destination in the first group.
        for i in (0..GROUP).chain([n]) {
            // SAFETY: all but the hole are mapped read-write.
            unsafe { at(i).cast::<u8>().write(i as u8) };
        }
        assert!(!map_aliases_batched(&[(at(1) as u64, base as u64, (n * PAGE) as u64)]));
        assert_eq!(query(at(GROUP)).host.State, MEM_RESERVE);
        for i in (0..GROUP).chain([n]) {
            assert_eq!(query(at(i)).host.State, MEM_COMMIT);
            // SAFETY: this page is still mapped.
            assert_eq!(unsafe { at(i).cast::<u8>().read() }, i as u8);
        }
        assert_eq!(XMemMapPhysicalPages(base, n + 1, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(n, pages.as_ptr()), 1);
    }

    /// Pages keep what they hold however often they are mapped, moved and
    /// unmapped without a commit or a split of their own.
    #[test]
    fn pages_mapped_again_hold_what_they_held() {
        let pages = allocate(3);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 8 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null());
        let at = |k: usize| a.wrapping_byte_add(k * PAGE);
        for round in 0..6_usize {
            for (k, page) in pages.iter().enumerate() {
                let to = at((round + 2 * k) % 8);
                assert_eq!(XMemMapPhysicalPages(to, 1, page), to);
                let first = to.cast::<u64>();
                // SAFETY: mapped read-write; the far end of the page too.
                unsafe {
                    if round > 0 {
                        assert_eq!(first.read(), (round * 16 + k - 16) as u64);
                        assert_eq!(first.add(PAGE / 8 - 1).read(), k as u64);
                    }
                    first.write((round * 16 + k) as u64);
                    first.add(PAGE / 8 - 1).write(k as u64);
                }
            }
            for k in 0..pages.len() {
                let to = at((round + 2 * k) % 8);
                assert_eq!(XMemMapPhysicalPages(to, 1, std::ptr::null()), to);
                assert_eq!(query(to).host.State, MEM_RESERVE);
            }
            // The title joins what it unmapped: the next view splits it anew.
            if round == 3 {
                // SAFETY: placeholders of ours, nothing mapped in them.
                unsafe {
                    VirtualFree(a, 8 * PAGE, MEM_RELEASE | 1 /* MEM_COALESCE_PLACEHOLDERS */)
                };
            }
        }
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_no_pages_changes_nothing() {
        let pages = allocate(2);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe { a.cast::<u8>().write(5) };
        let second = a.wrapping_byte_add(PAGE);

        // A count of 0 at the start of a view, inside it and past it: with
        // pages, without (an unmap), and as the GPU's page-mapping copy.
        for at in [a, second, a.wrapping_byte_add(2 * PAGE)] {
            assert_eq!(XMemMapPhysicalPages(at, 0, pages.as_ptr()), at);
            assert_eq!(XMemMapPhysicalPages(at, 0, std::ptr::null()), at);
            assert!(map_alias(at as u64, a as u64, 0));
            assert!(map_alias(at as u64, 0, 0));
        }

        // The view is still the one view it was.
        let view = physical().views.get(&(a as usize)).map(|v| v.0);
        assert_eq!(view, Some(2 * PAGE));
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(second).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 5);

        // A count of 1 still unmaps that page alone.
        assert_eq!(XMemMapPhysicalPages(second, 1, std::ptr::null()), second);
        assert_eq!(query(second).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// What a title that maps and unmaps pages all the time costs the
    /// workers that write others: 24 threads look pages up, fill one and
    /// tell of it, as a request does, while one maps.
    /// `cargo test --release -p victory-hle --lib map_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "a benchmark"]
    fn map_bench() {
        use std::sync::atomic::AtomicU64;
        use std::time::{Duration, Instant};
        let pages = allocate(1024);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 1024 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        for mapping in [false, true] {
            let (done, waited, worst, maps) =
                (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
            let until = Instant::now() + Duration::from_secs(3);
            std::thread::scope(|s| {
                if mapping {
                    s.spawn(|| {
                        let at: Vec<*mut c_void> = (0..256).map(|i| (a + i * PAGE) as *mut c_void).collect();
                        while Instant::now() < until {
                            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 256, pages.as_ptr()), 1);
                            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 256, std::ptr::null()), 1);
                            maps.fetch_add(512, Ordering::Relaxed);
                        }
                    });
                }
                for t in 0..24 {
                    let (pages, done, waited, worst) = (&pages, &done, &waited, &worst);
                    s.spawn(move || {
                        let mut i = 256 + t * 16;
                        while Instant::now() < until {
                            let page = &pages[i..=i];
                            i = if i == 256 + t * 16 + 15 { 256 + t * 16 } else { i + 1 };
                            let began = Instant::now();
                            assert!(pages_known(page, 0, PAGE));
                            let mut window = page_window(page, 0, PAGE).unwrap();
                            let looked = began.elapsed();
                            window.bytes().fill(t as u8);
                            let began = Instant::now();
                            pages_written(page, 0, PAGE);
                            let took = (looked + began.elapsed()).as_nanos() as u64;
                            waited.fetch_add(took, Ordering::Relaxed);
                            worst.fetch_max(took, Ordering::Relaxed);
                            done.fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
            });
            let n = done.load(Ordering::Relaxed).max(1);
            println!(
                "mapping {mapping}: {:.0} requests/s, {:.1} us of each on lookups and notices (worst {:.1} ms); {:.0} maps/s",
                n as f64 / 3.0,
                waited.load(Ordering::Relaxed) as f64 / n as f64 / 1e3,
                worst.load(Ordering::Relaxed) as f64 / 1e6,
                maps.load(Ordering::Relaxed) as f64 / 3.0
            );
        }
        assert_eq!(XMemFreePhysicalPages(1024, pages.as_ptr()), 1);
    }

    /// `n` pages of one new allocation.
    fn allocate(n: usize) -> Vec<usize> {
        let (mut pages, mut given) = (vec![0; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        assert_eq!(given, n);
        pages
    }

    /// The bytes of one page, through a view of our own.
    fn page_bytes(page: usize) -> Vec<u8> {
        let slice = page_table().get_page(page).cloned().expect("known page");
        View::map(&slice, 1).expect("mapped").bytes().to_vec()
    }

    #[test]
    fn runs_group_consecutive_pages_of_one_allocation() {
        let (a, b) = (allocate(3), allocate(1));
        let lengths = |pages: &[usize], offset, len| {
            runs(pages, offset, len).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>())
        };
        assert_eq!(lengths(&a, 0, 3 * PAGE), Some(vec![3]));
        // Only the pages the bytes reach.
        assert_eq!(lengths(&a, PAGE + 5, 10), Some(vec![1]));
        assert_eq!(lengths(&a, PAGE - 1, 2), Some(vec![2]));
        assert_eq!(lengths(&a, 0, 0), Some(vec![]));
        // Out of order, or across allocations: one run each.
        assert_eq!(
            lengths(&[a[0], a[2], a[1]], 0, 3 * PAGE),
            Some(vec![1, 1, 1])
        );
        assert_eq!(lengths(&[a[1], a[2], b[0]], 0, 3 * PAGE), Some(vec![2, 1]));
        // A slice that follows on in another section starts a run.
        assert_eq!(lengths(&[b[0], a[1]], 0, 2 * PAGE), Some(vec![1, 1]));
        // Too few pages for the bytes, or an unknown one.
        assert_eq!(lengths(&a, 0, 3 * PAGE + 1), None);
        assert_eq!(lengths(&[a[0], 0x10], 0, 2 * PAGE), None);
        assert_eq!(lengths(&a, usize::MAX, 2), None);
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn writes_cross_runs_and_allocations() {
        let (a, b) = (allocate(2), allocate(1));
        let pages = [a[0], a[1], b[0]];
        let data: Vec<u8> = (0..2 * PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
        let offset = PAGE - 32;
        // Past the third page: the second run is too short.
        assert!(!write_physical(&pages, offset, &data));
        assert!(write_physical(&pages, offset, &data[..2 * PAGE]));
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert!(seen[..offset].iter().all(|&b| b == 0), "before the offset");
        assert_eq!(seen[offset..offset + 2 * PAGE], data[..2 * PAGE]);
        assert!(seen[offset + 2 * PAGE..].iter().all(|&b| b == 0), "after");
        assert!(
            !write_physical(&[a[0], 0x10], 0, &data[..PAGE + 1]),
            "unknown page"
        );
        assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// Pages say where the title has them mapped, byte for byte (after
    /// fork PR #571's test; its runs are whole pages).
    #[test]
    fn pages_say_where_they_are_mapped() {
        let pages = allocate(3);
        let reserve = |n: usize| {
            let at = XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
            assert!(!at.is_null());
            at
        };
        // `b` keeps a page unmapped at either end, so that no run at `b`
        // ever touches one at `a`, wherever the host puts the two.
        let (a, b) = (reserve(3), reserve(4));
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty(), "mapped nowhere");
        // All three at `a`; the last two at `b`, from its second page on.
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        let second = b.wrapping_byte_add(PAGE);
        assert_eq!(XMemMapPhysicalPages(second, 2, pages[1..].as_ptr()), second);
        let (a, second) = (a as usize, second as usize);
        let sorted = |mut runs: Vec<(usize, usize)>| {
            runs.sort_unstable();
            runs
        };
        assert_eq!(shown_at(&pages, 0, PAGE), vec![(a, PAGE)]);
        // A request for part of a page names those bytes alone.
        assert_eq!(shown_at(&pages, 0x4000, 0x3000), vec![(a + 0x4000, 0x3000)]);
        // Across two pages, shown at two addresses each: one run at each.
        assert_eq!(
            shown_at(&pages, PAGE + 1, PAGE),
            sorted(vec![(a + PAGE + 1, PAGE), (second + 1, PAGE)])
        );
        // A page unmapped in the middle of a view: the rest still shows.
        let middle = (a + PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(middle, 1, std::ptr::null()), middle);
        assert_eq!(
            shown_at(&pages, 0, 3 * PAGE),
            sorted(vec![(a, PAGE), (a + 2 * PAGE, PAGE), (second, 2 * PAGE)])
        );
        // Too few pages for the bytes: nothing (the write fails too).
        assert!(shown_at(&pages, 0, 3 * PAGE + 1).is_empty());
        for (at, n) in [(a, 3), (second, 2)] {
            let at = at as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(at, n, std::ptr::null()), at);
        }
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty());
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_is_busy_from_a_quarter_of_the_time_to_a_twentieth() {
        let ms = std::time::Duration::from_millis;
        assert!(!busy_after(false, ms(60), ms(250)) && busy_after(false, ms(70), ms(250)));
        assert!(busy_after(true, ms(15), ms(250)) && !busy_after(true, ms(12), ms(250)));
        // A window without a call, then one short one.
        assert!(!busy_after(true, ms(5), ms(4000)));
    }

    #[test]
    fn page_windows_cover_one_run_in_place() {
        let (a, b) = (allocate(3), allocate(1));
        let mut window = page_window(&a, PAGE + 3, PAGE).expect("one run");
        assert_eq!(window.bytes().len(), PAGE);
        window.bytes().fill(0x5a);
        drop(window);
        let (second, third) = (page_bytes(a[1]), page_bytes(a[2]));
        assert!(second[..3].iter().all(|&b| b == 0));
        assert!(second[3..].iter().all(|&b| b == 0x5a));
        assert!(third[..3].iter().all(|&b| b == 0x5a));
        assert!(third[3..].iter().all(|&b| b == 0));
        // Several runs, or an unknown page: no window.
        assert!(page_window(&[a[0], b[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[a[1], a[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[0x10], 0, 1).is_none());
        // One page of several is still one run.
        assert!(page_window(&[a[0], b[0]], 0, PAGE).is_some());
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn gpu_protection_page_alignment() {
        assert_eq!(page_aligned_range(0, 0x1000), None);
        assert_eq!(page_aligned_range(0x1_0000, 0), None);
        assert_eq!(page_aligned_range(0x1_0000, 0x1000), Some((0x1_0000, 0x1000)));
        // Part of a page: the whole page.
        assert_eq!(page_aligned_range(0x1_0123, 1), Some((0x1_0000, 0x1000)));
        // Across a page boundary: both pages.
        assert_eq!(page_aligned_range(0x1_0f00, 0x200), Some((0x1_0000, 0x2000)));
        // Overflow: none, no wrap.
        assert_eq!(page_aligned_range(usize::MAX - 0x10, 0x100), None);
    }

    #[test]
    fn gpu_protection_classes() {
        use GpuProtection::{Clear, Keep, ReadOnly};
        assert_eq!(classify_gpu_protection(PAGE_READWRITE | PAGE_GRAPHICS_READONLY), ReadOnly);
        assert_eq!(classify_gpu_protection(PAGE_READWRITE | PAGE_GRAPHICS_EXECUTE), ReadOnly);
        assert_eq!(classify_gpu_protection(PAGE_READWRITE | PAGE_GRAPHICS_EXECUTE_READ), ReadOnly);
        assert_eq!(classify_gpu_protection(PAGE_READWRITE | PAGE_GRAPHICS_READWRITE), Clear);
        assert_eq!(classify_gpu_protection(PAGE_READWRITE | PAGE_GRAPHICS_EXECUTE_READWRITE), Clear);
        // Read-only and writable bits together: writable.
        assert_eq!(classify_gpu_protection(PAGE_READWRITE | PAGE_GRAPHICS_READONLY | PAGE_GRAPHICS_READWRITE), Clear);
        // No bits for the card: a plain protection clears.
        assert_eq!(classify_gpu_protection(PAGE_READWRITE), Clear);
        // An empty placeholder's protection neither marks nor clears.
        assert_eq!(classify_gpu_protection(PAGE_NOACCESS | PAGE_GRAPHICS_NOACCESS), Keep);
    }

    /// The protection of the memory at `at`, as Windows reports it.
    fn protection(at: *mut c_void) -> u32 {
        use windows_sys::Win32::System::Memory::VirtualQuery;
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: valid out pointer of the right size.
        assert!(unsafe { VirtualQuery(at, &mut info, size_of_val(&info)) } != 0);
        info.Protect
    }

    /// Every new switch in the xmem streaming page-mapping pack is OFF when
    /// unset so unset = `rel/v2.1-rc2` path exactly.
    #[test]
    fn xmem_pack_switches_default_off() {
        if std::env::var_os("VICTORY_XMEM_SAFE").is_none() {
            assert!(!xmem_safe());
        }
        if std::env::var_os("VICTORY_REMAP_SAME").is_none() {
            assert!(!remap_same());
        }
        if std::env::var_os("VICTORY_MAP_ONCE").is_none() {
            assert!(!map_once());
        }
        if std::env::var_os("VICTORY_REMAP_TIMING").is_none() {
            assert!(!remap_timing());
        }
    }

    /// `63986c3` (PR #150): once sequential page numbers run short past 21
    /// bits, `VICTORY_XMEM_SAFE=1` (`clamp_next = true`) moves `next_page` to
    /// `PAGE_LIMIT` so later smaller takes come from free runs only and never
    /// hand out the same page number twice. Unset (`clamp_next = false`) keeps
    /// the prior `rel/v2.1-rc2` behaviour.
    #[test]
    fn page_numbers_past_21_bits_come_from_free_runs_only() {
        // Unset behaviour (`clamp_next = false`): leaves `next_page` below `PAGE_LIMIT`.
        let mut legacy = Pages {
            next_page: PAGE_LIMIT - 2 * FRAMES,
            pages: HashMap::new(),
            fast_slots: Vec::new(),
            fast: false,
        };
        assert_eq!(legacy.take_with(3, false), Some(FIRST_PAGE));
        assert_eq!(legacy.next_page, PAGE_LIMIT - 2 * FRAMES);
        assert_eq!(legacy.take_with(1, false), Some(PAGE_LIMIT - 2 * FRAMES));

        // Enabled (`clamp_next = true`): clamps `next_page` to `PAGE_LIMIT`.
        let mut table = Pages {
            next_page: PAGE_LIMIT - 2 * FRAMES,
            pages: HashMap::new(),
            fast_slots: Vec::new(),
            fast: false,
        };
        assert_eq!(table.take_with(3, true), Some(FIRST_PAGE));
        assert_eq!(table.next_page, PAGE_LIMIT);
        assert_eq!(table.take_with(1, true), Some(FIRST_PAGE), "from the free runs, not past them");
    }

    /// `b03c8817d` (fixes `#1049`): under `VICTORY_XMEM_SAFE=1`, a failed
    /// `commit()` trims spare upload chunks and retries once; when unset, it
    /// surfaces the failure immediately without touching spares.
    #[test]
    fn commit_retry_drops_spares_once_when_enabled() {
        // Unset: never calls trim_spares, fails immediately.
        let mut trims = 0usize;
        let mut attempts = 0usize;
        assert!(commit_with_retry(
            false,
            || {
                attempts += 1;
                false
            },
            || {
                trims += 1;
                64 * MIB as u64
            },
        )
        .is_err());
        assert_eq!((attempts, trims), (1, 0));

        // Enabled + first commit succeeds: no trim.
        let mut trims = 0usize;
        assert_eq!(
            commit_with_retry(
                true,
                || true,
                || {
                    trims += 1;
                    64 * MIB as u64
                },
            ),
            Ok(0)
        );
        assert_eq!(trims, 0);

        // Enabled + first fails, spares freed, retry succeeds.
        let mut attempts = 0usize;
        let mut trims = 0usize;
        assert_eq!(
            commit_with_retry(
                true,
                || {
                    attempts += 1;
                    attempts == 2
                },
                || {
                    trims += 1;
                    128 * MIB as u64
                },
            ),
            Ok(128 * MIB as u64)
        );
        assert_eq!((attempts, trims), (2, 1));

        // Enabled + spares empty (freed == 0): no second commit attempt.
        let mut attempts = 0usize;
        assert!(commit_with_retry(
            true,
            || {
                attempts += 1;
                false
            },
            || 0,
        )
        .is_err());
        assert_eq!(attempts, 1);

        // Enabled + spares freed but retry still fails: retries at most once.
        let mut attempts = 0usize;
        assert!(commit_with_retry(
            true,
            || {
                attempts += 1;
                false
            },
            || 32 * MIB as u64,
        )
        .is_err());
        assert_eq!(attempts, 2);
    }

    /// `d311ef0c4`: placing a single-page alias directly (`single_fast = true`)
    /// matches the general path, shares physical backing, preserves destination
    /// on missing source, and handles self-alias (`to == from`).
    #[test]
    fn single_page_alias_direct_preserves_lifetimes() {
        let pages = allocate(2);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 2 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let b = XMemVirtualAlloc(std::ptr::null_mut(), 2 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 1, pages.as_ptr()), a);
        assert_eq!(XMemMapPhysicalPages(b, 1, pages[1..].as_ptr()), b);
        // SAFETY: mapped read-write.
        unsafe {
            a.cast::<u8>().write(0x41);
            b.cast::<u8>().write(0x77);
        }
        {
            let _changing = victory_gpu::title_memory_remapping();
            let mut phys = physical();
            // Missing source (unmapped page `a + PAGE`) fails and leaves `b` intact.
            assert!(!alias_held(&mut phys, b as usize, at(a, 1) as usize, PAGE, false, None, false, true));
            // SAFETY: `b` remained mapped.
            assert_eq!(unsafe { b.cast::<u8>().read() }, 0x77);
            // Valid single-page alias copies mapping directly.
            assert!(alias_held(&mut phys, b as usize, a as usize, PAGE, false, None, false, true));
            // SAFETY: `b` now aliases `a`.
            assert_eq!(unsafe { b.cast::<u8>().read() }, 0x41);
            // Self-alias (`to == from`) succeeds and keeps bytes.
            assert!(alias_held(&mut phys, b as usize, b as usize, PAGE, false, None, false, true));
            // SAFETY: still mapped.
            assert_eq!(unsafe { b.cast::<u8>().read() }, 0x41);
        }
        // Mutations through `a` show through `b` (shared physical backing).
        // SAFETY: both mapped read-write.
        unsafe {
            a.cast::<u8>().write(0x55);
            assert_eq!(b.cast::<u8>().read(), 0x55);
        }
        assert_eq!(XMemMapPhysicalPages(a, 2, std::ptr::null()), a);
        assert_eq!(XMemMapPhysicalPages(b, 2, std::ptr::null()), b);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// `9ac7f7a` (PR #195): a read-only alias source check acquires `PHYSICAL`
    /// without `title_memory_remapping()`, so it never stalls behind a
    /// concurrent GPU `title_memory_reading()` holder.
    #[test]
    fn read_only_source_check_does_not_block_on_gpu_reader() {
        let pages = allocate(1);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 1, pages.as_ptr()), a);
        // Hold a GPU read lock on this thread; taking `title_memory_remapping()`
        // here would deadlock, whereas the PR #195 read-only pre-check succeeds.
        let _reading = victory_gpu::title_memory_reading();
        let phys = physical();
        assert_eq!(missing_source(&[(a as u64, a as u64, PAGE as u64)], |p| phys.slice_at(p).is_some()), None);
        drop(phys);
        drop(_reading);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
    }

    /// `b2dfede2a` (`VICTORY_REMAP_SAME=1`): mapping pages already shown at
    /// their addresses leaves views and guards (`PAGE_READONLY`) intact across
    /// `map_pages_as`, `alias_held`, and multi-threaded `change_as`; when
    /// unset (`skip_same = false`) the views are remapped anew (`PAGE_READWRITE`).
    #[test]
    fn remap_same_leaves_views_and_guards_intact_while_unset_remaps() {
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
        let pages = allocate(3);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 3 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let b = XMemVirtualAlloc(std::ptr::null_mut(), 3 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null() && !b.is_null());
        assert_eq!(map_pages_as(a, 2, pages.as_ptr(), false, true), a);
        // Write distinct markers to verify physical page identity after partial remaps.
        // SAFETY: mapped read-write.
        unsafe {
            a.cast::<u8>().write(0x11);
            a.wrapping_byte_add(PAGE).cast::<u8>().write(0x22);
        }
        assert!(write_physical(&pages[2..], 0, &[0x33]));

        // Unset (`skip_same = false`): remapping the same pages replaces the
        // view and clears `PAGE_READONLY` back to `PAGE_READWRITE`.
        let mut old = 0;
        // SAFETY: `a` is mapped for 2 pages.
        assert!(unsafe { VirtualProtect(a, 2 * PAGE, PAGE_READONLY, &mut old) } != 0);
        assert_eq!(map_pages_as(a, 2, pages.as_ptr(), false, false), a);
        assert_eq!(protection(a), PAGE_READWRITE);

        // Enabled (`skip_same = true`): `map_pages_as` skips the no-op remap
        // and keeps `PAGE_READONLY` intact.
        let saved = REMAP_SAVED[0].load(Ordering::Relaxed);
        // SAFETY: `a` is mapped for 2 pages.
        assert!(unsafe { VirtualProtect(a, 2 * PAGE, PAGE_READONLY, &mut old) } != 0);
        assert_eq!(map_pages_as(a, 2, pages.as_ptr(), false, true), a);
        assert_eq!(protection(a), PAGE_READONLY);
        assert!(REMAP_SAVED[0].load(Ordering::Relaxed) > saved, "no-op remap counted");

        // Alias copy (`alias_held`) with `skip_same = true` keeps guard intact.
        {
            let _changing = victory_gpu::title_memory_remapping();
            let mut phys = physical();
            assert!(alias_held(&mut phys, b as usize, a as usize, 2 * PAGE, false, None, true, false));
            // SAFETY: `b` is mapped for 2 pages.
            assert!(unsafe { VirtualProtect(b, PAGE, PAGE_READONLY, &mut old) } != 0);
            assert!(alias_held(&mut phys, b as usize, a as usize, 2 * PAGE, false, None, true, false));
            assert_eq!(protection(b), PAGE_READONLY);

            // Multi-threaded `change_as` path: all-same ops skip without touching guard.
            let s0 = phys.slice_at(a as usize).unwrap();
            let s1 = phys.slice_at(a.wrapping_byte_add(PAGE) as usize).unwrap();
            assert!(change_as(&mut phys, vec![Op::new(b as usize, Some(s0.clone())), Op::new(b.wrapping_byte_add(PAGE) as usize, Some(s1.clone()))], true));
            assert_eq!(protection(b), PAGE_READONLY);

            // Multi-threaded `change_as` path: partial diff over a 2-page view at `a`
            // updates page 0 to `pages[2]` while keeping page 1 showing `pages[1]`.
            let s2 = page_table().get_page(pages[2]).cloned().unwrap();
            assert!(change_as(
                &mut phys,
                vec![
                    Op::new(a as usize, Some(s2)),
                    Op::new(a.wrapping_byte_add(PAGE) as usize, Some(s1)),
                ],
                true,
            ));
        }
        // SAFETY: `a` mapped for 2 pages.
        unsafe {
            assert_eq!(a.cast::<u8>().read(), 0x33);
            assert_eq!(a.wrapping_byte_add(PAGE).cast::<u8>().read(), 0x22);
        }

        // One page differing in `map_pages_as` remaps the whole call anew.
        // SAFETY: `b` mapped.
        assert!(unsafe { VirtualProtect(b, PAGE, PAGE_READONLY, &mut old) } != 0);
        assert_eq!(map_pages_as(b, 2, [pages[0], pages[2]].as_ptr(), false, true), b);
        assert_eq!(protection(b), PAGE_READWRITE);
        // SAFETY: mapped.
        assert_eq!(unsafe { b.wrapping_byte_add(PAGE).cast::<u8>().read() }, 0x33);

        // Unknown page is never skipped and leaves `b` intact.
        assert!(map_pages_as(b, 1, [usize::MAX].as_ptr(), false, true).is_null());
        for at in [a, b] {
            assert_eq!(XMemMapPhysicalPages(at, 3, std::ptr::null()), at);
            assert_eq!(query(at).host.State, MEM_RESERVE);
        }
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// `59605c930` (`VICTORY_MAP_ONCE=1`): consecutive single-page aliases from
    /// one constant pool page join into a single `constant = true` range.
    #[test]
    fn pages_from_one_constant_page_join_into_one_range() {
        let p = PAGE as u64;
        let (to, pool) = (0x10_0000_0000u64, 0x20_0000_0000u64);
        let joined = aliases_of(&[
            // Three pages from one pool page, side by side.
            (to, pool, p),
            (to + p, pool, p),
            (to + 2 * p, pool, p),
            // Another page: a range of its own.
            (to + 3 * p, pool + p, p),
            // Unmapped pages never join.
            (to + 4 * p, 0, p),
            (to + 5 * p, 0, p),
            // A range of many pages stays as it was, and nothing joins it.
            (to + 6 * p, pool, 2 * p),
            (to + 8 * p, pool, p),
        ]);
        let got: Vec<(usize, usize, usize, bool)> = joined.iter().map(|a| (a.to, a.from, a.len, a.constant)).collect();
        let (to, pool) = (to as usize, pool as usize);
        assert_eq!(
            got,
            [
                (to, pool, 3 * PAGE, true),
                (to + 3 * PAGE, pool + PAGE, PAGE, false),
                (to + 4 * PAGE, 0, PAGE, false),
                (to + 5 * PAGE, 0, PAGE, false),
                (to + 6 * PAGE, pool, 2 * PAGE, false),
                (to + 8 * PAGE, pool, PAGE, false),
            ]
        );
    }

    /// `59605c930` (`VICTORY_MAP_ONCE=1`) + `b2dfede2a` (`VICTORY_REMAP_SAME=1`):
    /// `alias_all` maps constant-source runs, mixed ranges, unmaps, and
    /// self-overlapping constant runs under one lock hold while preserving
    /// guards on unchanged pages inside constant runs.
    #[test]
    fn alias_all_maps_constant_runs_and_preserves_guards() {
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
        let pages = allocate(3);
        let pool = XMemVirtualAlloc(std::ptr::null_mut(), 3 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let dst = XMemVirtualAlloc(std::ptr::null_mut(), 6 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!pool.is_null() && !dst.is_null());
        let at = |base: *mut c_void, i: usize| base.wrapping_byte_add(i * PAGE);
        assert_eq!(XMemMapPhysicalPages(pool, 3, pages.as_ptr()), pool);
        // SAFETY: mapped read-write.
        unsafe {
            at(pool, 0).cast::<u8>().write(0xaa);
            at(pool, 1).cast::<u8>().write(0xbb);
            at(pool, 2).cast::<u8>().write(0xcc);
        }
        let p = PAGE as u64;
        let ranges = [
            // 4-page constant-source run from pool[0]
            (at(dst, 0) as u64, at(pool, 0) as u64, p),
            (at(dst, 1) as u64, at(pool, 0) as u64, p),
            (at(dst, 2) as u64, at(pool, 0) as u64, p),
            (at(dst, 3) as u64, at(pool, 0) as u64, p),
            // 2-page normal alias from pool[1..3]
            (at(dst, 4) as u64, at(pool, 1) as u64, 2 * p),
        ];
        assert!(alias_all(&ranges, false, false, true));
        // SAFETY: all 6 pages mapped.
        unsafe {
            for i in 0..4 {
                assert_eq!(at(dst, i).cast::<u8>().read(), 0xaa);
            }
            assert_eq!(at(dst, 4).cast::<u8>().read(), 0xbb);
            assert_eq!(at(dst, 5).cast::<u8>().read(), 0xcc);
        }
        // Protect pages 0 and 2 of the constant run; remap with pages 0,2 same
        // and pages 1,3 changed to pool[1]: guards on 0 and 2 must survive.
        let mut old = 0;
        // SAFETY: mapped.
        unsafe {
            assert!(VirtualProtect(at(dst, 0), PAGE, PAGE_READONLY, &mut old) != 0);
            assert!(VirtualProtect(at(dst, 2), PAGE, PAGE_READONLY, &mut old) != 0);
        }
        let partial = [
            (at(dst, 0) as u64, at(pool, 0) as u64, p),
            (at(dst, 1) as u64, at(pool, 1) as u64, p),
            (at(dst, 2) as u64, at(pool, 0) as u64, p),
            (at(dst, 3) as u64, at(pool, 1) as u64, p),
        ];
        assert!(alias_all(&partial, false, false, true));
        assert_eq!(protection(at(dst, 0)), PAGE_READONLY);
        assert_eq!(protection(at(dst, 2)), PAGE_READONLY);
        assert_eq!(protection(at(dst, 1)), PAGE_READWRITE);
        assert_eq!(protection(at(dst, 3)), PAGE_READWRITE);
        // SAFETY: mapped.
        unsafe {
            assert_eq!(at(dst, 1).cast::<u8>().read(), 0xbb);
            assert_eq!(at(dst, 3).cast::<u8>().read(), 0xbb);
        }
        // Re-running a full constant run of pool[0] over [0..4] skips 0 & 2
        // (keeping PAGE_READONLY) and remaps 1 & 3 back to pool[0].
        assert!(alias_all(&ranges[..4], false, false, true));
        assert_eq!(protection(at(dst, 0)), PAGE_READONLY);
        assert_eq!(protection(at(dst, 2)), PAGE_READONLY);
        // SAFETY: mapped.
        unsafe {
            assert_eq!(at(dst, 1).cast::<u8>().read(), 0xaa);
            assert_eq!(at(dst, 3).cast::<u8>().read(), 0xaa);
        }
        // Unmapping via `from = 0` inside `alias_all`.
        assert!(alias_all(&[(at(dst, 0) as u64, 0, 6 * p)], false, false, true));
        for i in 0..6 {
            assert_eq!(query(at(dst, i)).host.State, MEM_RESERVE);
        }
        assert_eq!(XMemMapPhysicalPages(pool, 3, std::ptr::null()), pool);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// Offline CPU microbenchmark for the XMem streaming page-mapping pack.
    /// Run via build lane with `-- --ignored --nocapture bench_xmem_remap_pack_cpu`.
    #[test]
    #[ignore]
    fn bench_xmem_remap_pack_cpu() {
        const N_PAGES: usize = 32;
        const ITERS_SAME: usize = 200;
        const ITERS_ONCE: usize = 100;
        const ITERS_SINGLE: usize = 500;
        let pages = allocate(N_PAGES);
        let pool = XMemVirtualAlloc(std::ptr::null_mut(), N_PAGES * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let dst = XMemVirtualAlloc(std::ptr::null_mut(), N_PAGES * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!pool.is_null() && !dst.is_null());
        let at = |base: *mut c_void, i: usize| base.wrapping_byte_add(i * PAGE);
        assert_eq!(XMemMapPhysicalPages(pool, N_PAGES, pages.as_ptr()), pool);
        assert_eq!(XMemMapPhysicalPages(dst, N_PAGES, pages.as_ptr()), dst);

        // 1. No-op XMemMapPhysicalPages: unset (`skip_same = false`) vs REMAP_SAME (`skip_same = true`).
        let t0 = std::time::Instant::now();
        for _ in 0..ITERS_SAME {
            assert_eq!(map_pages_as(dst, N_PAGES, pages.as_ptr(), false, false), dst);
        }
        let d_base_map = t0.elapsed();
        let t1 = std::time::Instant::now();
        for _ in 0..ITERS_SAME {
            assert_eq!(map_pages_as(dst, N_PAGES, pages.as_ptr(), false, true), dst);
        }
        let d_same_map = t1.elapsed();

        // 2. No-op multi-threaded `change_as` (CopyPageMappingsBatchX batched path): unset vs REMAP_SAME.
        let slices: Vec<Slice> = {
            let phys = physical();
            (0..N_PAGES).map(|i| phys.slice_at(at(pool, i) as usize).unwrap()).collect()
        };
        let t2 = std::time::Instant::now();
        for _ in 0..ITERS_SAME {
            let _c = victory_gpu::title_memory_remapping();
            let mut phys = physical();
            let ops = (0..N_PAGES).map(|i| Op::new(at(dst, i) as usize, Some(slices[i].clone()))).collect();
            assert!(change_as(&mut phys, ops, false));
        }
        let d_base_change = t2.elapsed();
        let t3 = std::time::Instant::now();
        for _ in 0..ITERS_SAME {
            let _c = victory_gpu::title_memory_remapping();
            let mut phys = physical();
            let ops = (0..N_PAGES).map(|i| Op::new(at(dst, i) as usize, Some(slices[i].clone()))).collect();
            assert!(change_as(&mut phys, ops, true));
        }
        let d_same_change = t3.elapsed();

        // 3. Multi-range constant-source CopyPageMappings: per-range `alias_as` vs `alias_all` (MAP_ONCE).
        let p = PAGE as u64;
        let const_a: Vec<(u64, u64, u64)> = (0..N_PAGES).map(|i| (at(dst, i) as u64, at(pool, 0) as u64, p)).collect();
        let const_b: Vec<(u64, u64, u64)> = (0..N_PAGES).map(|i| (at(dst, i) as u64, at(pool, 1) as u64, p)).collect();
        let t4 = std::time::Instant::now();
        for iter in 0..ITERS_ONCE {
            let batch = if iter % 2 == 0 { &const_a } else { &const_b };
            assert!(batch.iter().all(|&(to, from, len)| alias_as(to, from, len, false, false)));
        }
        let d_base_aliases = t4.elapsed();
        let t5 = std::time::Instant::now();
        for iter in 0..ITERS_ONCE {
            let batch = if iter % 2 == 0 { &const_a } else { &const_b };
            assert!(alias_all(batch, false, false, false));
        }
        let d_once_aliases = t5.elapsed();

        // 4. Single-page `alias_held`: baseline vs `d311ef0c4` (`single_fast = true`).
        let t6 = std::time::Instant::now();
        {
            let _c = victory_gpu::title_memory_remapping();
            let mut phys = physical();
            for iter in 0..ITERS_SINGLE {
                let src = at(pool, iter % 2) as usize;
                assert!(alias_held(&mut phys, dst as usize, src, PAGE, false, None, false, false));
            }
        }
        let d_base_single = t6.elapsed();
        let t7 = std::time::Instant::now();
        {
            let _c = victory_gpu::title_memory_remapping();
            let mut phys = physical();
            for iter in 0..ITERS_SINGLE {
                let src = at(pool, iter % 2) as usize;
                assert!(alias_held(&mut phys, dst as usize, src, PAGE, false, None, false, true));
            }
        }
        let d_fast_single = t7.elapsed();

        println!(
            "BENCH_XMEM_REMAP_SAME_MAP_PAGES: base={:.2} us/call ({:.2} ms total)  remap_same={:.2} us/call ({:.2} ms total)  speedup={:.1}x",
            d_base_map.as_secs_f64() * 1e6 / ITERS_SAME as f64,
            d_base_map.as_secs_f64() * 1e3,
            d_same_map.as_secs_f64() * 1e6 / ITERS_SAME as f64,
            d_same_map.as_secs_f64() * 1e3,
            d_base_map.as_secs_f64() / d_same_map.as_secs_f64().max(1e-9),
        );
        println!(
            "BENCH_XMEM_REMAP_SAME_CHANGE:    base={:.2} us/call ({:.2} ms total)  remap_same={:.2} us/call ({:.2} ms total)  speedup={:.1}x",
            d_base_change.as_secs_f64() * 1e6 / ITERS_SAME as f64,
            d_base_change.as_secs_f64() * 1e3,
            d_same_change.as_secs_f64() * 1e6 / ITERS_SAME as f64,
            d_same_change.as_secs_f64() * 1e3,
            d_base_change.as_secs_f64() / d_same_change.as_secs_f64().max(1e-9),
        );
        println!(
            "BENCH_XMEM_MAP_ONCE_CONST32:     base={:.2} us/batch ({:.2} ms total)  map_once={:.2} us/batch ({:.2} ms total)  speedup={:.2}x",
            d_base_aliases.as_secs_f64() * 1e6 / ITERS_ONCE as f64,
            d_base_aliases.as_secs_f64() * 1e3,
            d_once_aliases.as_secs_f64() * 1e6 / ITERS_ONCE as f64,
            d_once_aliases.as_secs_f64() * 1e3,
            d_base_aliases.as_secs_f64() / d_once_aliases.as_secs_f64().max(1e-9),
        );
        println!(
            "BENCH_XMEM_SINGLE_ALIAS:         base={:.2} us/call ({:.2} ms total)  single_fast={:.2} us/call ({:.2} ms total)  speedup={:.2}x",
            d_base_single.as_secs_f64() * 1e6 / ITERS_SINGLE as f64,
            d_base_single.as_secs_f64() * 1e3,
            d_fast_single.as_secs_f64() * 1e6 / ITERS_SINGLE as f64,
            d_fast_single.as_secs_f64() * 1e3,
            d_base_single.as_secs_f64() / d_fast_single.as_secs_f64().max(1e-9),
        );

        assert_eq!(XMemMapPhysicalPages(dst, N_PAGES, std::ptr::null()), dst);
        assert_eq!(XMemMapPhysicalPages(pool, N_PAGES, std::ptr::null()), pool);
        assert_eq!(XMemFreePhysicalPages(N_PAGES, pages.as_ptr()), 1);
    }

    #[test]
    fn fast_pages_and_shown_match_legacy_and_survive_mt_stress() {
        // Dummy sections (null handle -> Drop skips CloseHandle since handle is checked? Wait:
        // create real small pagefile mappings so Drop closes cleanly).
        let make_section = |pages: usize| -> Arc<Section> {
            let size = pages * PAGE;
            // SAFETY: small valid anonymous mapping.
            let handle = unsafe {
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    std::ptr::null(),
                    PAGE_READWRITE | SEC_RESERVE,
                    0,
                    size as u32,
                    std::ptr::null(),
                )
            };
            assert!(!handle.is_null());
            Arc::new(Section {
                handle,
                pages,
                window: std::sync::OnceLock::new(),
                committed: (0..pages.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            })
        };

        // 1. Differential test: Pages(fast=false) vs Pages(fast=true) including 21-bit wraparound.
        let s1 = make_section(64);
        let s2 = make_section(32);
        let mut p_leg = Pages {
            next_page: FIRST_PAGE,
            pages: HashMap::new(),
            fast_slots: Vec::new(),
            fast: false,
        };
        let mut p_fast = Pages {
            next_page: FIRST_PAGE,
            pages: HashMap::new(),
            fast_slots: Vec::new(),
            fast: true,
        };
        let f1_l = p_leg.take_with(64, true).unwrap();
        let f1_f = p_fast.take_with(64, true).unwrap();
        assert_eq!(f1_l, f1_f);
        p_leg.insert_contiguous(f1_l, &s1, 64);
        p_fast.insert_contiguous(f1_f, &s1, 64);

        // Free a hole in the middle [10..20) and force 21-bit wraparound.
        for k in 10..20 {
            let p = f1_l + k * FRAMES;
            assert!(p_leg.remove_page(p).is_some());
            assert!(p_fast.remove_page(p).is_some());
        }
        p_leg.next_page = PAGE_LIMIT - 2 * FRAMES;
        p_fast.next_page = PAGE_LIMIT - 2 * FRAMES;
        assert_eq!(p_leg.take_with(5, true), p_fast.take_with(5, true));
        assert_eq!(p_leg.take_with(5, true), Some(f1_l + 10 * FRAMES));
        assert_eq!(p_fast.take_with(5, true), Some(f1_f + 10 * FRAMES));
        assert_eq!(p_leg.take_with(12, true), p_fast.take_with(12, true));

        // Check every page matches across get_page / contains_page.
        for k in 0..80 {
            let num = FIRST_PAGE + k * FRAMES;
            assert_eq!(p_leg.contains_page(num), p_fast.contains_page(num));
            assert_eq!(
                p_leg.get_page(num).map(|s| s.index),
                p_fast.get_page(num).map(|s| s.index)
            );
        }
        // Invalid/unaligned/out-of-range page numbers return None on both.
        for bad in [0usize, FIRST_PAGE - FRAMES, FIRST_PAGE + 1, PAGE_LIMIT, usize::MAX] {
            assert!(p_leg.get_page(bad).is_none());
            assert!(p_fast.get_page(bad).is_none());
        }

        // 2. Differential test: Shown(fast=false) vs Shown(fast=true) across 1/2/3/5 aliases & long views.
        let mut sh_leg = Shown::new(false);
        let mut sh_fast = Shown::new(true);
        let sl0 = Slice { section: s1.clone(), index: 0 };
        let sl1 = Slice { section: s2.clone(), index: 3 };
        for (base, len, sl) in [
            (0x1_0000_0000usize, 4 * PAGE, &sl0),
            (0x2_0000_0000, 2 * PAGE, &sl0),
            (0x3_0000_0000, PAGE, &sl0),
            (0x4_0000_0000, PAGE, &sl0),
            (0x5_0000_0000, (SHORT + 4) * PAGE, &sl0),
            (0x6_0000_0000, PAGE, &sl1),
        ] {
            sh_leg.note(base, len, sl);
            sh_fast.note(base, len, sl);
        }
        let check_shown = |l: &Shown, f: &Shown| {
            for idx in 0..6 {
                let s = Slice { section: s1.clone(), index: idx };
                let mut a = l.at(&s);
                let mut b = f.at(&s);
                a.sort_unstable();
                b.sort_unstable();
                assert_eq!(a, b, "mismatch at slice {idx}");
            }
        };
        check_shown(&sh_leg, &sh_fast);
        // Partial unmaps exercising Many -> Two -> One -> empty transitions.
        for (base, len) in [(0x3_0000_0000, PAGE), (0x4_0000_0000, PAGE), (0x2_0000_0000, 2 * PAGE)] {
            sh_leg.forget(base, len, &sl0);
            sh_fast.forget(base, len, &sl0);
            check_shown(&sh_leg, &sh_fast);
        }
        sh_leg.forget(0x5_0000_0000, (SHORT + 4) * PAGE, &sl0);
        sh_fast.forget(0x5_0000_0000, (SHORT + 4) * PAGE, &sl0);
        check_shown(&sh_leg, &sh_fast);

        // 3. Multi-threaded 8-reader + 2-writer stress test on FastRwLock<Shown>.
        let lock_shown = Arc::new(FastRwLock::new(Shown::new(true), true));
        for k in 0..32usize {
            let sl = Slice { section: s1.clone(), index: k };
            lock_shown.write().note(0x7_0000_0000 + k * PAGE, PAGE, &sl);
        }
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let sec_ptr = Arc::as_ptr(&s1) as usize;
        let readers: Vec<_> = (0..8)
            .map(|tid| {
                let sh = lock_shown.clone();
                let st = stop.clone();
                std::thread::spawn(move || {
                    let mut buf = Vec::with_capacity(8);
                    let mut n = 0u64;
                    while !st.load(Ordering::Relaxed) {
                        buf.clear();
                        let idx = (tid + n as usize) & 31;
                        sh.read().push_slice_range(sec_ptr, idx, 0, PAGE, &mut buf);
                        assert!(buf.contains(&(0x7_0000_0000 + idx * PAGE, PAGE)));
                        n += 1;
                    }
                    n
                })
            })
            .collect();
        let writers: Vec<_> = (0..2)
            .map(|w| {
                let sh = lock_shown.clone();
                let s = s2.clone();
                std::thread::spawn(move || {
                    for round in 0..500usize {
                        let sl = Slice { section: s.clone(), index: (round + w * 16) & 31 };
                        let addr = 0x8_0000_0000 + w * 0x1000_0000 + (round & 31) * PAGE;
                        sh.write().note(addr, PAGE, &sl);
                        sh.write().forget(addr, PAGE, &sl);
                    }
                })
            })
            .collect();
        for w in writers {
            w.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        for r in readers {
            assert!(r.join().unwrap() > 0);
        }
    }
}

#[cfg(test)]
pub(crate) fn bench_xmem_lookup_pair() -> (f64, f64) {
    // 8-thread concurrent `shown_at`-style lookup (Pages + Shown):
    // Legacy: std::sync::RwLock + HashMap + Slice clone + Vec per page.
    // Fast: 16-stripe FastRwLock + flat `fast_slots` + FxHashMap<ShownAddrs> + zero Arc clones.
    const N_PAGES: usize = 256;
    let size = N_PAGES * PAGE;
    // SAFETY: small anonymous mapping for benchmark.
    let handle = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE | SEC_RESERVE,
            0,
            size as u32,
            std::ptr::null(),
        )
    };
    assert!(!handle.is_null());
    let section = Arc::new(Section {
        handle,
        pages: N_PAGES,
        window: std::sync::OnceLock::new(),
        committed: (0..N_PAGES.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
    });
    let mut p_leg = Pages { next_page: FIRST_PAGE, pages: HashMap::new(), fast_slots: Vec::new(), fast: false };
    let mut p_fast = Pages { next_page: FIRST_PAGE, pages: HashMap::new(), fast_slots: Vec::new(), fast: true };
    let mut sh_leg = Shown::new(false);
    let mut sh_fast = Shown::new(true);
    let first = p_leg.take_with(N_PAGES, true).unwrap();
    let _ = p_fast.take_with(N_PAGES, true).unwrap();
    p_leg.insert_contiguous(first, &section, N_PAGES);
    p_fast.insert_contiguous(first, &section, N_PAGES);
    for k in 0..N_PAGES {
        let sl = Slice { section: section.clone(), index: k };
        sh_leg.note(0x1_0000_0000 + k * PAGE, PAGE, &sl);
        sh_leg.note(0x2_0000_0000 + k * PAGE, PAGE, &sl);
        sh_fast.note(0x1_0000_0000 + k * PAGE, PAGE, &sl);
        sh_fast.note(0x2_0000_0000 + k * PAGE, PAGE, &sl);
    }
    let leg_pages = Arc::new(FastRwLock::new(p_leg, false));
    let leg_shown = Arc::new(FastRwLock::new(sh_leg, false));
    let fast_pages = Arc::new(FastRwLock::new(p_fast, true));
    let fast_shown = Arc::new(FastRwLock::new(sh_fast, true));
    let nums: Vec<usize> = (0..N_PAGES).map(|k| first + k * FRAMES).collect();

    const THREADS: usize = 8;
    const OPS: usize = 25_000;
    let t0 = std::time::Instant::now();
    let hs: Vec<_> = (0..THREADS)
        .map(|tid| {
            let lp = leg_pages.clone();
            let ls = leg_shown.clone();
            let ns = nums.clone();
            std::thread::spawn(move || {
                let mut acc = 0usize;
                for i in 0..OPS {
                    let base = ((tid * 17 + i) % (N_PAGES - 4)) as usize;
                    let touched = &ns[base..base + 4];
                    let slices: Vec<Option<Slice>> = {
                        let t = lp.read();
                        touched.iter().map(|p| t.get_page(*p).cloned()).collect()
                    };
                    let mut pieces = Vec::new();
                    {
                        let sh = ls.read();
                        for s in slices.iter().flatten() {
                            pieces.extend(sh.at(s));
                        }
                    }
                    acc = acc.wrapping_add(pieces.len());
                }
                std::hint::black_box(acc);
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    let leg_ns = t0.elapsed().as_secs_f64() * 1e9 / (THREADS * OPS) as f64;

    let t1 = std::time::Instant::now();
    let hs: Vec<_> = (0..THREADS)
        .map(|tid| {
            let fp = fast_pages.clone();
            let fs = fast_shown.clone();
            let ns = nums.clone();
            std::thread::spawn(move || {
                let mut pieces = Vec::with_capacity(16);
                let mut acc = 0usize;
                for i in 0..OPS {
                    let base = ((tid * 17 + i) % (N_PAGES - 4)) as usize;
                    let touched = &ns[base..base + 4];
                    pieces.clear();
                    {
                        let t = fp.read();
                        let sh = fs.read();
                        for &p in touched {
                            if let Some(sl) = t.get_page(p) {
                                sh.push_slice_range(Arc::as_ptr(&sl.section) as usize, sl.index, 0, PAGE, &mut pieces);
                            }
                        }
                    }
                    acc = acc.wrapping_add(pieces.len());
                }
                std::hint::black_box(acc);
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    let fast_ns = t1.elapsed().as_secs_f64() * 1e9 / (THREADS * OPS) as f64;
    (leg_ns, fast_ns)
}
