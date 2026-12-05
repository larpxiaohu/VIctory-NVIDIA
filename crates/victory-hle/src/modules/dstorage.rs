//! The console's DirectStorage (`XCRDAPI.dll`): a factory that opens files
//! and creates request queues and status arrays the title polls. Its
//! interfaces have grown since 2020 (new interface ids, new slots); the
//! slots here are the ones the title calls, read from its call
//! sites. Slots nobody has needed yet log their offset.
//!
//! A request starts once it is submitted, not before: the title maps the
//! pages a batch is read into, and fills in their page lists, in its own
//! submit (`submit`).
//!
//! Submitted requests of every queue run on one pool of workers, as the
//! console's hardware runs them: in parallel, started in queue order,
//! queues served by weighted round robin over their priorities (about 10x
//! per level, counted in bytes), with at most the staging buffer's worth of
//! compressed source in flight. Each request reads its source (a file or
//! memory), inflates zlib data and/or unpacks BCPack data, and writes the
//! destination (an address, or physical pages). Completion is what stays
//! in order: a status entry is written once every request enqueued before
//! it on its queue has finished, with the first failure (in queue order)
//! since the previous status entry, or success.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ffi::{CStr, c_char, c_void};
use std::os::windows::fs::FileExt;
use std::os::windows::io::FromRawHandle;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::System::Threading::{CreateEventW, ResetEvent, SetEvent};

use victory_formats::bcpack::{self, Tables};
use victory_formats::bcpack_fast;

use super::xasync::{E_INVALIDARG, E_NOTIMPL, E_PENDING};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put};
use crate::{HleModule, hle_export};

/// The factory interface the title asks for.
const FACTORY: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)`: the source ends early.
const END_OF_FILE: HRESULT = 0x8007_0026_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`: a bad compressed stream.
const INVALID_DATA: HRESULT = 0x8007_000D_u32 as i32;

type Out = *mut *mut c_void;

static FACTORY_OBJECT: Object = Object::new("dstorage factory", &FACTORY_VTABLE);

pub extern "system" fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: the title passes a GUID (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == FACTORY => {
            put(out, std::ptr::from_ref(&FACTORY_OBJECT).cast_mut().cast())
        }
        iid => {
            tracing::warn!(iid = ?iid.map(Guid::to_string), "DStorageGetFactory: unknown interface");
            no_interface(out)
        }
    }
}

/// `IUnknown`.
const IUNKNOWN: Guid = Guid::new(0, 0, 0, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);

/// A failed `QueryInterface`: `*out` null, as COM callers expect.
fn no_interface(out: Out) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null_mut()) };
    }
    E_NOINTERFACE
}

/// The factory's `QueryInterface`: itself for `IUnknown` and the factory's
/// id. (The ids of the factory's older levels are not public.)
extern "system" fn query_factory(this: Factory, iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: the title passes a GUID (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == FACTORY || iid == IUNKNOWN => put(out, this.cast_mut().cast()),
        _ => no_interface(out),
    }
}

/// `QueryInterface` of our other objects: itself, with a reference, for
/// `IUnknown`. (Their interface ids are not public.)
extern "system" fn query_instance<T>(this: *const Instance<T>, iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: as above.
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == IUNKNOWN => {
            add_ref_instance(this);
            put(out, this.cast_mut().cast())
        }
        _ => no_interface(out),
    }
}

/// Method `slot` (byte offset) of one of the title's COM objects (a
/// D3D12 fence).
fn com<F: Copy>(object: usize, slot: usize) -> F {
    assert_eq!(size_of::<F>(), size_of::<usize>());
    // SAFETY: a live COM object: its first field is its method table, which
    // has the slot.
    unsafe { std::mem::transmute_copy(&*(*(object as *const *const usize)).add(slot / 8)) }
}

/// One of our objects with state: the runtime's object header (method
/// table first), a reference count, then `T`.
#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            state,
        }))
        .cast()
    }
}

extern "system" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    // SAFETY: an instance we created and the title still holds.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

fn iid_text(iid: *const Guid) -> String {
    // SAFETY: the title passes a GUID (null tolerated).
    unsafe { iid.as_ref() }.map_or_else(|| "null".into(), Guid::to_string)
}

/// `HRESULT_FROM_WIN32` of a host error.
fn from_win32(error: &std::io::Error) -> HRESULT {
    error
        .raw_os_error()
        .map_or(E_INVALIDARG, |e| (0x8007_0000 | (e as u32 & 0xffff)) as i32)
}

// The factory.

type Factory = *const Object;

/// Opens `path` for reading; the file object owns the handle.
extern "system" fn open_file(_: Factory, path: *const u16, iid: *const Guid, out: Out) -> HRESULT {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    if path.is_null() {
        return E_INVALIDARG;
    }
    // Goes through `files`, so paths on our virtual drives work too.
    let handle = super::files::CreateFileW(
        path,
        GENERIC_READ,
        FILE_SHARE_READ,
        std::ptr::null(),
        OPEN_EXISTING,
        0,
        std::ptr::null_mut(),
    );
    // SAFETY: the title passes a NUL-terminated path.
    let name = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(path, len))
    };
    if handle as isize == -1 {
        let error = std::io::Error::last_os_error();
        tracing::warn!(path = name, %error, "dstorage: opening a file failed");
        return from_win32(&error);
    }
    let kept = name.clone();
    tracing::info!(path = name, iid = iid_text(iid), "dstorage: file opened");
    // SAFETY: a handle we just opened and nobody else owns.
    let file = unsafe { std::fs::File::from_raw_handle(handle) };
    let files = Files::new(file, Io::chosen());
    let path_utf16 = kept.encode_utf16().collect();
    let file = Instance::create(
        Object::new("dstorage file", &FILE_VTABLE),
        File {
            files,
            path: path_utf16,
            path_utf8: kept.clone(),
        },
    );
    if stream_log::on() {
        stream_log::line(format_args!("F\t{:x}\t{kept}", file as usize));
    }
    WALLS_FILES.lock().unwrap_or_else(|e| e.into_inner()).push((file as usize, kept));
    put(out, file)
}

/// `(capacity, name, iid, out)`.
extern "system" fn create_status_array(
    _: Factory,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    tracing::info!(
        capacity,
        name = text(name),
        iid = iid_text(iid),
        "dstorage: status array"
    );
    let entries = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    let written = (0..capacity).map(|_| AtomicU64::new(0)).collect();
    let array = Instance::create(
        Object::new("dstorage status array", &STATUS_VTABLE),
        StatusArray { entries, written },
    );
    put(out, array)
}

/// Reliability and pacing switch (`VICTORY_DSTORAGE_STEADY=1`; unset = off,
/// identical to `stable-v2.0.2`). Enables:
/// - `69f82ff09` (fuzeofficial): retain COM file references across queued reads.
/// - `4d601719c` (ACSchafer): reopened file handles share write and delete.
/// - `edb0b5c91` (James): full 656-byte `DSTORAGE_ERROR_RECORD` and per-queue
///   error event set on failure.
/// - `2ef1a7ea4` (James): queue options (`AutoSubmitDisabled`), `Query1`,
///   `EnqueueSetEvent`, `CancelRequestsWithTag`, factory affinity/debug/stats.
/// - `3825c0a` (Darner contributors): clear ERROR once per damaged compressed file.
/// - Opt-in pacing switches `VICTORY_DSTORAGE_STAGING_NEXT=1` (off by default,
///   matching Darner) and `VICTORY_DSTORAGE_POLL_WAIT_US` (default 0, up to
///   2000 us).
fn steady_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_DSTORAGE_STEADY").is_some_and(|v| v == "1");
        if on {
            tracing::info!("dstorage: reliability and pacing fixes on (VICTORY_DSTORAGE_STEADY=1)");
        }
        on
    })
}

/// `DSTORAGE_QUEUE_DESC1`: source type, capacity, priority, name, options.
/// `DSTORAGE_QUEUE_DESC` (2020, `CreateQueue`) is the same without `options`.
#[repr(C)]
#[derive(Clone, Copy)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    /// `DSTORAGE_QUEUE_OPTIONS`.
    options: u64,
}

/// `DSTORAGE_QUEUE_OPTIONS::AutoSubmitDisabled`: the queue never submits
/// itself once half full; the title submits it (ours sets this).
const AUTO_SUBMIT_DISABLED: u64 = 1;

extern "system" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    // SAFETY: the title passes its description (null tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    new_queue_with(desc, iid, out, steady_on())
}

fn new_queue_with(desc: QueueDesc, iid: *const Guid, out: Out, steady: bool) -> HRESULT {
    let name = text(desc.name);
    let auto_submit = steady && (desc.options & AUTO_SUBMIT_DISABLED == 0);
    tracing::info!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name,
        options = desc.options,
        auto_submit,
        iid = iid_text(iid),
        "dstorage: queue"
    );
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    let error_event = if steady {
        // SAFETY: plain unnamed manual-reset event, owned by Queue/Lane.
        unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) as usize }
    } else {
        0
    };
    let mut lane = Lane::new(desc.priority, desc.capacity);
    lane.auto_submit = auto_submit;
    lane.error_event = error_event;
    lane.steady = steady;
    lanes.lanes.insert(id, lane);
    drop(lanes);
    let queue = Queue {
        id,
        desc,
        error_event,
        steady,
    };
    put(
        out,
        Instance::create(Object::new("dstorage queue", &QUEUE_VTABLE), queue),
    )
}

/// `IDStorageFactoryX::CreateQueue`: `DSTORAGE_QUEUE_DESC` is the newer
/// description without its options (the first 0x18 bytes), so the queue
/// has the default options (0).
extern "system" fn create_queue_legacy(
    _: Factory,
    desc: *const u8,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: zero is a valid description (null name, no options).
    let mut full: QueueDesc = unsafe { std::mem::zeroed() };
    // SAFETY: the title passes a DSTORAGE_QUEUE_DESC, 0x18 bytes.
    unsafe { desc.copy_to_nonoverlapping((&raw mut full).cast::<u8>(), 0x18) };
    new_queue_with(full, iid, out, steady_on())
}

/// The console pins its workers; ours are the host's to place (`2ef1a7ea4`).
extern "system" fn set_cpu_affinity(this: Factory, affinity: u64) -> HRESULT {
    if !steady_on() {
        return missing::<6>(this.cast());
    }
    tracing::debug!(affinity = format_args!("{affinity:#x}"), "dstorage: CPU affinity (not applied)");
    S_OK
}

extern "system" fn set_debug_flags(this: Factory, flags: u32) -> HRESULT {
    if !steady_on() {
        return missing::<7>(this.cast());
    }
    tracing::debug!(flags = format_args!("{flags:#x}"), "dstorage: debug flags (not applied)");
    S_OK
}

/// `DSTORAGE_STATS`: 0x100 bytes of counters, all zero here (`2ef1a7ea4`).
extern "system" fn get_stats(this: Factory, out: *mut [u8; 0x100]) -> HRESULT {
    if !steady_on() {
        return missing::<9>(this.cast());
    }
    if !out.is_null() {
        // SAFETY: the title passes room for the structure.
        unsafe { out.write([0; 0x100]) };
    }
    S_OK
}

/// Whether another lane may start when the leading lane's head does not fit
/// in staging (`VICTORY_DSTORAGE_STAGING_NEXT=1`; off by default, matching
/// Darner, even when `VICTORY_DSTORAGE_STEADY=1`). When on, a request gives
/// its staging back once its source is read, not when decode finishes, and
/// fitting lanes can run past a full head.
fn staging_next_for(val: Option<&str>) -> bool {
    matches!(val.map(str::trim), Some("1"))
}

fn staging_next() -> bool {
    static NEXT: OnceLock<bool> = OnceLock::new();
    *NEXT.get_or_init(|| {
        let raw = std::env::var("VICTORY_DSTORAGE_STAGING_NEXT").ok();
        let on = staging_next_for(raw.as_deref());
        if on {
            tracing::info!(on, "dstorage: other lanes past a full staging (VICTORY_DSTORAGE_STAGING_NEXT)");
        }
        on
    })
}

/// Whether fitting lanes may dispatch past a head read that does not fit in
/// remaining staging bytes. Always on for `VICTORY_DSTORAGE_STAGING_NEXT=1`,
/// off for `VICTORY_DSTORAGE_STAGING_NEXT=0`, and automatically enabled when
/// the staging cap is tight (`<= 128 MiB`, e.g. Mode 16's 64 MiB cap, or
/// pressure-tightened staging) so one large compressed chunk cannot stall
/// every other worker/texture lane.
fn staging_bypass_for(val: Option<&str>, staging_mb: Option<u64>, pressure_staging: bool) -> bool {
    match val.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => pressure_staging || staging_mb.is_some_and(|mb| mb <= 128),
    }
}

/// Optional explicit floor for the staging buffer (`VICTORY_DSTORAGE_STAGING_MB`).
/// `None` when unset (default 256 MiB, tightened under tight physical RAM when
/// `VICTORY_DSTORAGE_BUFFERS=1`).
fn staging_mb_override() -> Option<u64> {
    static OVERRIDE: OnceLock<Option<u64>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_STAGING_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    })
}

/// The title asks for 32 MiB and stops if this fails. Give PC worker threads
/// enough staging headroom (default 256 MiB) so multi-MB RPF chunks don't
/// starve the remaining cores.
extern "system" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    let floor = staging_mb_override().unwrap_or(256) << 20;
    tracing::info!(size, floor, "dstorage: staging buffer size");
    if let Some(scheduler) = scheduler() {
        scheduler.lock().staging = u64::from(size).max(floor);
    }
    S_OK
}

fn text(name: *const c_char) -> String {
    if name.is_null() {
        return String::new();
    }
    // SAFETY: a NUL-terminated name from the title.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

static FACTORY_VTABLE: Methods<16> = Methods([
    query_factory as *const (),
    add_ref as *const (),
    add_ref as *const (),
    create_queue_legacy as *const (),     // 0x18 CreateQueue
    open_file as *const (),               // 0x20
    create_status_array as *const (),     // 0x28
    set_cpu_affinity as *const (),        // 0x30 (2020: CPU affinity)
    set_debug_flags as *const (),         // 0x38 (2020: debug flags)
    set_staging_buffer_size as *const (), // 0x40
    get_stats as *const (),               // 0x48
    create_queue as *const (),            // 0x50 CreateQueue1
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

// Files.

struct File {
    files: Files,
    /// The path as the title named it (UTF-16), for error records.
    path: Vec<u16>,
    /// UTF-8 copy for diagnostics (`damaged_file`).
    path_utf8: String,
}

/// How files are read (`VICTORY_DSTORAGE_IO`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Io {
    /// `one`: all workers through the one handle, as before. The host does
    /// the reads of a handle one after the other.
    One,
    /// `handles`: a handle for each worker.
    Handles,
    /// `overlapped`: one handle, whose reads the host does side by side.
    Overlapped,
    /// `direct`: a handle for each worker, past the host's file cache.
    Direct,
}

impl Io {
    fn chosen() -> Io {
        static CHOSEN: OnceLock<Io> = OnceLock::new();
        *CHOSEN.get_or_init(|| {
            let io = match std::env::var("VICTORY_DSTORAGE_IO").as_deref().map(str::trim) {
                Ok("one") => Io::One,
                Ok("handles") => Io::Handles,
                Ok("overlapped") => Io::Overlapped,
                Ok("direct") => Io::Direct,
                _ => Io::DEFAULT,
            };
            tracing::info!(?io, "dstorage: how files are read (VICTORY_DSTORAGE_IO)");
            io
        })
    }

    const DEFAULT: Io = Io::Handles;
}

/// A file as the workers read it: the handle the title opened, and those
/// made from it when a worker first reads.
struct Files {
    first: std::fs::File,
    others: Box<[OnceLock<Option<std::fs::File>>]>,
    io: Io,
}

impl Files {
    fn new(first: std::fs::File, io: Io) -> Files {
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get());
        let others = match io {
            Io::One => 0,
            Io::Overlapped => 1,
            Io::Handles | Io::Direct => workers,
        };
        Files { first, others: (0..others).map(|_| OnceLock::new()).collect(), io }
    }

    #[cfg(test)]
    fn open_for_test(path: &str, io: Io) -> Files {
        Files::new(std::fs::File::open(path).unwrap(), io)
    }

    /// Reads at `offset`; as [`FileExt::seek_read`].
    fn read_at(&self, out: &mut [u8], offset: u64) -> std::io::Result<usize> {
        use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED};
        let flags = match self.io {
            Io::One | Io::Handles => 0,
            Io::Overlapped => FILE_FLAG_OVERLAPPED,
            Io::Direct => FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING,
        };
        let other = match self.others.len() {
            0 => None,
            n => self.others[this_thread() % n].get_or_init(|| reopen(&self.first, flags)).as_ref(),
        };
        match (other, self.io) {
            (Some(file), Io::Overlapped) => read_overlapped(file, out, offset),
            (Some(file), Io::Direct) => read_direct(file, out, offset),
            (file, _) => file.unwrap_or(&self.first).seek_read(out, offset),
        }
    }
}

/// A number for this thread: 0 for the first that asks, and so on.
fn this_thread() -> usize {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    thread_local! {
        static NUMBER: usize = NEXT.fetch_add(1, Ordering::Relaxed) as usize;
    }
    NUMBER.with(|n| *n)
}

/// Another handle to `file`, for reading; `None` if the host gives none
/// (then the first one is used).
///
/// With `VICTORY_DSTORAGE_STEADY=1` (`4d601719c`, ACSchafer), shares writing
/// and deleting as well as reading: a new handle must share every access
/// another open handle already has, avoiding os error 32 sharing violations
/// that forced workers back onto the single first handle.
fn reopen(file: &std::fs::File, flags: u32) -> Option<std::fs::File> {
    reopen_with(file, flags, steady_on())
}

fn reopen_with(file: &std::fs::File, flags: u32, share_all: bool) -> Option<std::fs::File> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{GENERIC_READ, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, ReOpenFile,
    };
    let share = if share_all {
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
    } else {
        FILE_SHARE_READ
    };
    // SAFETY: a file we hold open.
    let handle = unsafe { ReOpenFile(file.as_raw_handle(), GENERIC_READ, share, flags) };
    if handle == INVALID_HANDLE_VALUE {
        tracing::warn!(error = %std::io::Error::last_os_error(), flags, "dstorage: a file could not be opened again");
        return None;
    }
    // SAFETY: a handle just opened, ours alone.
    Some(unsafe { std::fs::File::from_raw_handle(handle) })
}

/// A read through a handle opened for overlapped reads, waited for.
fn read_overlapped(file: &std::fs::File, out: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{CloseHandle, ERROR_HANDLE_EOF, ERROR_IO_PENDING, HANDLE};
    use windows_sys::Win32::Storage::FileSystem::ReadFile;
    use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};
    use windows_sys::Win32::System::Threading::CreateEventW;
    /// Set when this thread's read is done.
    struct Event(HANDLE);
    impl Drop for Event {
        fn drop(&mut self) {
            // SAFETY: our own event.
            unsafe { CloseHandle(self.0) };
        }
    }
    thread_local! {
        static DONE: Event =
            // SAFETY: a plain manual-reset event.
            Event(unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) });
    }
    DONE.with(|done| {
        if done.0.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let mut overlapped = OVERLAPPED { hEvent: done.0, ..Default::default() };
        overlapped.Anonymous.Anonymous.Offset = offset as u32;
        overlapped.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
        let len = out.len().min(1 << 30) as u32;
        let mut n = 0;
        // SAFETY: `out` and `overlapped` stay until the read is done, which
        // is waited for.
        let mut read = unsafe {
            ReadFile(file.as_raw_handle(), out.as_mut_ptr(), len, std::ptr::null_mut(), &mut overlapped)
        } != 0;
        let mut error = std::io::Error::last_os_error();
        if read || error.raw_os_error() == Some(ERROR_IO_PENDING as i32) {
            // SAFETY: as above.
            read = unsafe { GetOverlappedResult(file.as_raw_handle(), &overlapped, &mut n, 1) } != 0;
            error = std::io::Error::last_os_error();
        }
        match error.raw_os_error() {
            _ if read => Ok(n as usize),
            Some(code) if code == ERROR_HANDLE_EOF as i32 => Ok(0),
            _ => Err(error),
        }
    })
}

/// A read past the file cache: of the whole sectors around the bytes, into
/// a buffer of this thread's, unless `out` takes them as they are.
fn read_direct(file: &std::fs::File, out: &mut [u8], offset: u64) -> std::io::Result<usize> {
    /// Every disk's sectors are at most this; offsets, sizes and addresses
    /// are multiples of it.
    const SECTOR: usize = 4096;
    /// Read at a time.
    const MOST: usize = 1 << 20;
    let sector = SECTOR as u64;
    if offset.is_multiple_of(sector) && out.len().is_multiple_of(SECTOR) && (out.as_ptr() as usize).is_multiple_of(SECTOR) {
        return read_overlapped(file, out, offset);
    }
    thread_local! {
        static BUFFER: std::cell::RefCell<Vec<u8>> = std::cell::RefCell::new(vec![0; MOST + SECTOR]);
    }
    BUFFER.with_borrow_mut(|buffer| {
        let skip = buffer.as_ptr().align_offset(SECTOR);
        let before = (offset % sector) as usize;
        let len = (before + out.len()).next_multiple_of(SECTOR).min(MOST);
        let aligned = &mut buffer[skip..skip + len];
        let read = read_overlapped(file, aligned, offset - before as u64)?;
        let n = read.saturating_sub(before).min(out.len());
        out[..n].copy_from_slice(&aligned[before..before + n]);
        Ok(n)
    })
}

/// Padded past the slots known, so a later interface's method logs
/// instead of jumping through whatever follows the table.
static FILE_VTABLE: Methods<12> = Methods([
    query_instance::<File> as *const (),
    add_ref_instance::<File> as *const (),
    release::<File> as *const (),
    missing::<3> as *const (),
    missing::<4> as *const (),
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
    missing::<8> as *const (),
    missing::<9> as *const (),
    missing::<10> as *const (),
    missing::<11> as *const (),
]);

// Status arrays.

struct StatusArray {
    entries: Box<[AtomicI32]>,
    /// For the log: when each entry was written ([`stream_log::now`]); 0
    /// once the title has seen it.
    written: Box<[AtomicU64]>,
}

type Array = *mut Instance<StatusArray>;

/// The result of the requests before entry `index`: pending, the first
/// failure, or success.
extern "system" fn status_result(this: Array, index: u32) -> HRESULT {
    // SAFETY: an array we created and the title still holds.
    let entries = &unsafe { &*this }.state.entries;
    entries
        .get(index as usize)
        .map_or(E_INVALIDARG, |e| e.load(Ordering::Acquire))
}

/// The title polls this (entry 0, a `Sleep(1)` loop) and never
/// reads the result itself.
extern "system" fn is_complete(this: Array, index: u32) -> bool {
    let mut done = status_result(this, index) != E_PENDING;
    if !done && poll_wait() > 0 {
        done = wait_written(this, index, poll_wait());
    }
    if done && stream_log::on() {
        // SAFETY: as above.
        let written = &unsafe { &*this }.state.written;
        if let Some(at) = written.get(index as usize).map(|w| w.swap(0, Ordering::Relaxed)).filter(|&at| at != 0) {
            stream_log::line(format_args!("P\t{:x}\t{at}\t{}", this as usize, stream_log::now()));
        }
    }
    done
}

/// `VICTORY_DSTORAGE_POLL_WAIT_US=<n>` (0 by default, off; at most 2000):
/// a poll of a pending entry waits up to `n` us for it to be written, so a
/// batch that lands just after the poll is seen now and not a `Sleep(1)`
/// later.
fn poll_wait() -> u64 {
    static WAIT: OnceLock<u64> = OnceLock::new();
    *WAIT.get_or_init(|| {
        let us = std::env::var("VICTORY_DSTORAGE_POLL_WAIT_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0)
            .min(2000);
        if us > 0 {
            tracing::info!(us, "dstorage: a pending status poll waits (VICTORY_DSTORAGE_POLL_WAIT_US)");
        }
        us
    })
}

/// Woken at each status entry written, while [`poll_wait`] is on.
static WRITTEN: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

fn wake_pollers() {
    // Taken first, so a poll between its check and its wait is not missed.
    drop(WRITTEN.0.lock());
    WRITTEN.1.notify_all();
}

/// Waits up to `us` microseconds for entry `index` to be written; whether it was.
fn wait_written(this: Array, index: u32, us: u64) -> bool {
    let until = std::time::Instant::now() + std::time::Duration::from_micros(us);
    let mut guard = WRITTEN.0.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if status_result(this, index) != E_PENDING {
            return true;
        }
        let left = until.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return false;
        }
        guard = WRITTEN.1.wait_timeout(guard, left).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// Padded as `FILE_VTABLE`.
static STATUS_VTABLE: Methods<8> = Methods([
    query_instance::<StatusArray> as *const (),
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    is_complete as *const (),   // 0x18
    status_result as *const (), // 0x20
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
]);

// Queues.

/// A queue object: its lane in the scheduler, its description for `Query`,
/// and (when `steady`) its own error event.
struct Queue {
    id: u64,
    desc: QueueDesc,
    error_event: usize,
    steady: bool,
}

impl Drop for Queue {
    fn drop(&mut self) {
        close_lane(self.id);
        if self.steady && self.error_event != 0 {
            // SAFETY: our own event; once closed no request finishes.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(self.error_event as HANDLE) };
        }
    }
}

/// `DSTORAGE_ERROR_RECORD` (`edb0b5c91`, James), its `FirstFailure` flattened:
/// the HRESULT, the command type, then the arm of its union for a request
/// (`EnqueueRequest`'s parameters), the only command that fails here.
#[repr(C)]
#[derive(Clone, Copy)]
struct ErrorRecord {
    /// Failed requests since the last `RetrieveErrorRecord`.
    failure_count: u32,
    _pad: u32,
    hresult: HRESULT,
    /// `DSTORAGE_COMMAND_TYPE`.
    command_type: i32,
    options: u64,
    destination: *mut c_void,
    destination_size: u32,
    /// For a file source, the file's path (`MAX_PATH`).
    filename: [u16; 260],
    file_offset: u64,
    /// For a memory source.
    source: *const c_void,
    source_size: u32,
    tag: u64,
    /// `DSTORAGE_REQUEST_MAX_NAME`.
    name: [u8; 64],
}

/// `DSTORAGE_COMMAND_TYPE_NONE` and `_REQUEST`.
const COMMAND_NONE: i32 = -1;
const COMMAND_REQUEST: i32 = 0;

impl ErrorRecord {
    /// No failure: a zero count and no command.
    fn none() -> ErrorRecord {
        // SAFETY: plain data; zero (null pointers) is a valid value.
        let mut record: ErrorRecord = unsafe { std::mem::zeroed() };
        record.command_type = COMMAND_NONE;
        record
    }

    /// The record of a failed request, read while it has not completed:
    /// its name and file are still valid (file retained by [`HeldFile`]).
    fn of(request: &Request, hresult: HRESULT) -> ErrorRecord {
        let mut record = ErrorRecord {
            hresult,
            command_type: COMMAND_REQUEST,
            options: request.options,
            destination: request.destination,
            destination_size: request.destination_size,
            source_size: request.source_size,
            tag: request.tag,
            ..ErrorRecord::none()
        };
        if request.options & MEMORY_SOURCE != 0 {
            record.source = request.source;
        } else if !request.source.is_null() {
            // SAFETY: a file object we created; held alive until after this call.
            let file = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
            let path = &file.path;
            let n = path.len().min(record.filename.len() - 1);
            record.filename[..n].copy_from_slice(&path[..n]);
            record.file_offset = request.offset;
        }
        if !request.name.is_null() {
            // SAFETY: the title's NUL-terminated name, valid until completion.
            let name = unsafe { CStr::from_ptr(request.name) }.to_bytes();
            let n = name.len().min(record.name.len() - 1);
            record.name[..n].copy_from_slice(&name[..n]);
        }
        record
    }
}

type QueueRef = *const Instance<Queue>;

/// Every queue's requests, run by a pool of workers.
struct Scheduler {
    lanes: Mutex<Lanes>,
    /// Requests to start, or staging space freed.
    work: Condvar,
    /// A request finished (for full queues and `close`).
    finished: Condvar,
}

/// Priority weights per class (low, normal, high and real-time), as the
/// console's: about 10x per level, counted against request sizes.
const COST: [u64; 3] = [100, 10, 1];
/// The console's default staging buffer.
const STAGING: u64 = 32 << 20;

/// Maximum consecutive compressed-read bypasses past a blocked leading head
/// before letting `staged` drain so a large or oversized (`> staging`) head
/// chunk is guaranteed to launch without starvation.
const MAX_HEAD_BYPASSES: u32 = 8;

struct Lanes {
    lanes: HashMap<u64, Lane>,
    next_id: u64,
    /// Submission order over all queues.
    next_seq: u64,
    /// Bytes of staging held by running requests, and the limit.
    staged: u64,
    staging: u64,
    /// When `buffers_on()` is on and `VICTORY_DSTORAGE_STAGING_MB` is unset,
    /// tighten the effective staging limit under tight physical RAM so several
    /// large compressed chunks do not stack transient decode buffers at peak.
    pressure_staging: bool,
    /// A start waited for staging space since the last finish.
    starved: bool,
    /// When `staging_next()` or tight staging bypass is on: start the next
    /// fitting lane past a full head.
    next: bool,
    /// Consecutive compressed reads started past a blocked head read; resets
    /// whenever the leading head runs or `staged` drains to 0.
    head_bypasses: u32,
    /// Weighted round robin: each class's virtual time (bytes × cost), and
    /// the time of the last start; within a class, the lane clock of the
    /// last start.
    clock: [u64; 3],
    now: u64,
    lane_now: [u64; 3],
    /// Since the last debug summary: requests, bytes written, time spent
    /// running them.
    done: (u64, u64, std::time::Duration),
    refused: u64,
    /// BCPack bytes written and time spent on them.
    bcpack: (u64, std::time::Duration),
    since: Option<std::time::Instant>,
    /// Multicore burst-scaling pool state (`VICTORY_DSTORAGE_MT=1`).
    /// When unset, `steady_workers == burst_workers` so all workers behave
    /// identically to baseline.
    steady_workers: usize,
    burst_workers: usize,
    idle_workers: usize,
    decode_helpers: VecDeque<Box<dyn FnOnce() + Send>>,
    /// Diagnostic counters under `VICTORY_DSTORAGE_MT=1`: `(burst_jobs, helper_dispatches)`.
    mt_stats: (u64, u64),
    /// Threads currently waiting on `Scheduler::finished` (`VICTORY_HLE_FAST=1` skips
    /// `finished.notify_all()` when 0).
    finished_waiters: usize,
}

/// A queue's requests in the scheduler.
struct Lane {
    class: usize,
    capacity: usize,
    /// Bytes started, for round robin among the lanes of a class.
    clock: u64,
    /// Failures since the error record was last retrieved, and the first;
    /// the error event (made on creation when `steady`, on first ask otherwise)
    /// is set at each.
    errors: u32,
    first_error: HRESULT,
    first_record: Option<(u64, Box<ErrorRecord>)>,
    error_event: usize,
    steady: bool,
    /// Enqueued, not yet submitted.
    unsubmitted: Vec<Command>,
    /// Submitted, by sequence number: reads not started, status entries
    /// not written, reads running, and failures not yet reported.
    reads: VecDeque<(u64, Read)>,
    statuses: VecDeque<(u64, Notice)>,
    running: BTreeSet<u64>,
    failures: BTreeMap<u64, HRESULT>,
    closed: bool,
    /// Submits itself once half full (`2ef1a7ea4` when `steady` and options
    /// do not set `AUTO_SUBMIT_DISABLED`).
    auto_submit: bool,
}

// SAFETY: the title keeps its buffers valid until completion; queued file
// and status array references are counted atomically.
unsafe impl Send for Lane {}

/// A read a worker runs.
struct Job {
    lane: u64,
    seq: u64,
    request: Request,
    note: Note,
    file: HeldFile,
    staging: u64,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}

/// The scheduler, with its workers started on first use; `None` if not
/// even one worker could start.
fn scheduler() -> Option<&'static Scheduler> {
    static SCHEDULER: OnceLock<Option<Scheduler>> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let scheduler = SCHEDULER
        .get_or_init(|| {
            let staging_mb = staging_mb_override();
            let pressure_staging = buffers_on() && staging_mb.is_none();
            let raw_next = std::env::var("VICTORY_DSTORAGE_STAGING_NEXT").ok();
            let next = staging_bypass_for(raw_next.as_deref(), staging_mb, pressure_staging);
            if next && !staging_next() {
                tracing::info!(
                    staging_mb = ?staging_mb,
                    pressure_staging,
                    max_head_bypasses = MAX_HEAD_BYPASSES,
                    "dstorage: bounded fitting-lane bypass active for tight staging"
                );
            }
            Some(Scheduler {
                lanes: Mutex::new(Lanes {
                    lanes: HashMap::new(),
                    next_id: 0,
                    next_seq: 0,
                    staged: 0,
                    staging: STAGING,
                    pressure_staging,
                    starved: false,
                    next,
                    head_bypasses: 0,
                    clock: [0; 3],
                    now: 0,
                    lane_now: [0; 3],
                    done: Default::default(),
                    refused: 0,
                    bcpack: Default::default(),
                    since: None,
                    steady_workers: 0,
                    burst_workers: 0,
                    idle_workers: 0,
                    decode_helpers: VecDeque::new(),
                    mt_stats: (0, 0),
                    finished_waiters: 0,
                }),
                work: Condvar::new(),
                finished: Condvar::new(),
            })
        })
        .as_ref()?;
    STARTED.call_once(|| {
        // As many workers as processors, those of the half that is not the frame's where the
        // process was placed (`VICTORY_DSTORAGE_WORKERS=<n>`: that many), below
        // normal priority (`VICTORY_DSTORAGE_PRIORITY=<-2..2>`, 0: normal, as before
        // 2026-11-27). While a scene streams in, all of them unpack at once: in a crowded
        // cutscene (timeline tl5, 176 s into a new game, 62 ms a frame) 16 workers ran 10 ms
        // a frame each beside 8 listing threads of 20 ms, and the threads a frame waits for
        // stood "woken, not running yet" for 9.5 ms of each frame's chain. Below them in
        // priority the workers take the processors nobody of the frame wants. The process
        // runs above normal (`runtime::ahead_of_other_programs`), so they still come before
        // other programs' threads.
        let number = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<i32>().ok());
        let configured_workers = match number("VICTORY_DSTORAGE_WORKERS") {
            Some(n) if n > 0 => n as usize,
            _ => victory_gpu::off_the_frames_cores(),
        };
        let configured_priority = number("VICTORY_DSTORAGE_PRIORITY").map_or(-1, |p| p.clamp(-2, 2));
        let (steady, workers, priority) = if let Some(explicit_cap) = dstorage_mt_cap() {
            let hw = std::thread::available_parallelism().map_or(8, |n| n.get());
            let (steady, burst) = mt_worker_counts(hw, configured_workers, explicit_cap);
            // Keep decode/burst workers strictly below the frame threads' priority.
            let mt_priority = configured_priority.min(-1);
            (steady, burst, mt_priority)
        } else {
            (configured_workers, configured_workers, configured_priority)
        };
        {
            let mut lanes = scheduler.lock();
            lanes.steady_workers = steady;
            lanes.burst_workers = workers;
        }
        let started = (0..workers)
            .filter(|&i| {
                std::thread::Builder::new()
                    .name(format!("dstorage {i}"))
                    .spawn(move || {
                        #[cfg(windows)]
                        victory_gpu::keep_off_the_frames_cores("dstorage");
                        #[cfg(windows)]
                        if priority != 0 {
                            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
                            // SAFETY: this thread's own priority.
                            unsafe { SetThreadPriority(GetCurrentThread(), priority) };
                        }
                        work(scheduler, i)
                    })
                    .is_ok()
            })
            .count();
        tracing::info!(workers = started, priority, "dstorage: workers (VICTORY_DSTORAGE_WORKERS, VICTORY_DSTORAGE_PRIORITY)");
        if dstorage_mt_on() {
            tracing::info!(
                steady,
                burst = started,
                priority,
                "dstorage: multicore burst decode and strip pipelining on (VICTORY_DSTORAGE_MT)"
            );
        }
        // Registered once the scheduler is made, so that asking never makes it.
        #[cfg(windows)]
        victory_gpu::last_file_streaming(in_flight);
    });
    Some(scheduler)
}

/// Submitted reads running now and waiting to start, and the staging bytes
/// held: kept by the scheduler under its lock where they change, read by
/// [`in_flight`] without it (the last-submissions file's writer never holds
/// a lock the title's threads take).
static IN_FLIGHT: [std::sync::atomic::AtomicI64; 2] = [const { std::sync::atomic::AtomicI64::new(0) }; 2];
static STAGED: AtomicU64 = AtomicU64::new(0);

/// The requests in flight now, in one line, for the last-submissions file
/// (`VICTORY_LAST_FILE=1`): atomics only.
fn in_flight() -> String {
    let [running, waiting] = [0, 1].map(|i| IN_FLIGHT[i].load(Ordering::Relaxed));
    in_flight_line(running, waiting, STAGED.load(Ordering::Relaxed))
}

fn in_flight_line(running: i64, waiting: i64, staged: u64) -> String {
    format!(
        "{} requests in flight ({running} running, {waiting} waiting to start), {:.1} MB staged",
        running + waiting,
        staged as f64 / (1 << 20) as f64
    )
}

impl Scheduler {
    fn lock(&self) -> MutexGuard<'_, Lanes> {
        self.lanes.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Dispatches a Stage B BCPack reconstruction helper onto an already-warm
    /// idle `dstorage` worker if and only if no queued reads are waiting and at
    /// least one other worker is parked idle. Guaranteed deadlock-free because
    /// waking workers always drain `decode_helpers` before pulling new reads.
    fn try_dispatch_helper(
        &self,
        task: Box<dyn FnOnce() + Send>,
    ) -> Result<(), Box<dyn FnOnce() + Send>> {
        if IN_FLIGHT[1].load(Ordering::Relaxed) > 0 {
            return Err(task);
        }
        let mut lanes = self.lock();
        if lanes.burst_workers <= 1
            || lanes.idle_workers <= lanes.decode_helpers.len()
            || IN_FLIGHT[1].load(Ordering::Relaxed) > 0
        {
            return Err(task);
        }
        lanes.decode_helpers.push_back(task);
        lanes.mt_stats.1 += 1;
        self.work.notify_one();
        Ok(())
    }
}

/// The walls trace (`VICTORY_WALLS_TRACE`): 0 or unset: off; 1: a line for
/// every read request that fails, with its file; 2: for every request (the
/// list of a launch's reads, by file and offset, is what a launch with the
/// first room's walls and one without are compared by).
fn walls_trace() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_WALLS_TRACE").ok().and_then(|v| v.trim().parse::<u8>().ok()).unwrap_or(0)
    })
}

/// The files opened, by the address of our file object, with their paths
/// (for the walls trace: a request names its file by that address).
static WALLS_FILES: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());

/// The walls trace's line for a request that is done.
fn walls_request(request: &Request, result: &Result<(), HRESULT>, started: std::time::Instant) {
    let level = walls_trace();
    if level == 0 || (level == 1 && result.is_ok()) {
        return;
    }
    let file = if request.options & MEMORY_SOURCE != 0 {
        "memory".to_string()
    } else {
        let files = WALLS_FILES.lock().unwrap_or_else(|e| e.into_inner());
        let source = request.source as usize;
        files.iter().find(|f| f.0 == source).map_or_else(|| "?".to_string(), |f| f.1.clone())
    };
    let hr = match result {
        Ok(()) => 0,
        Err(hr) => *hr as u32,
    };
    tracing::info!(
        file,
        offset = request.offset,
        source_size = request.source_size,
        destination_size = request.destination_size,
        to_pages = request.options & PAGE_DESTINATION != 0,
        options = format_args!("{:#x}", request.options),
        ms = started.elapsed().as_millis() as u64,
        ok = result.is_ok(),
        hr = format_args!("{hr:#010x}"),
        "walls trace: a read request is done"
    );
}

/// The streaming log (`VICTORY_DSTORAGE_LOG=<file>`): a line for every
/// request (`R`: queue, number, file, offset, source bytes, destination
/// bytes, options, when enqueued, submitted, started, done, result), every
/// status entry written (`S`: array, number, when enqueued, when written),
/// the title's first look at it after (`P`: array, when written, when
/// seen), every file opened (`F`), and each second what the title's mapping
/// calls cost (`M`, `xmem::map_costs`). Times are milliseconds since the
/// Unix epoch.
pub(crate) mod stream_log {
    use super::*;
    use std::io::Write;

    type Log = Mutex<std::io::BufWriter<std::fs::File>>;

    fn log() -> Option<&'static Log> {
        static LOG: OnceLock<Option<Log>> = OnceLock::new();
        LOG.get_or_init(|| {
            let path = std::env::var_os("VICTORY_DSTORAGE_LOG")?;
            let file = std::fs::File::create(&path).ok()?;
            std::thread::spawn(|| {
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(1));
                    if let Some(costs) = super::super::xmem::map_costs() {
                        line(format_args!("M\t{}\t{costs}", now()));
                    }
                    if let Some(log) = log() {
                        let _ = log.lock().unwrap_or_else(|e| e.into_inner()).flush();
                    }
                }
            });
            Some(Mutex::new(std::io::BufWriter::with_capacity(1 << 20, file)))
        })
        .as_ref()
    }

    pub(crate) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_DSTORAGE_LOG").is_some())
    }

    /// Milliseconds since the Unix epoch.
    pub(super) fn now() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |t| t.as_millis() as u64)
    }

    pub(super) fn line(text: std::fmt::Arguments) {
        if let Some(log) = log() {
            let _ = writeln!(log.lock().unwrap_or_else(|e| e.into_inner()), "{text}");
        }
    }

    pub(super) fn request(job: &Job, started: std::time::Instant, result: &Result<(), HRESULT>) {
        if !on() {
            return;
        }
        let now = now();
        let ago = |t: Option<std::time::Instant>| now - t.map_or(0, |t| t.elapsed().as_millis() as u64);
        let r = &job.request;
        line(format_args!(
            "R\t{}\t{}\t{:x}\t{}\t{}\t{}\t{:x}\t{}\t{}\t{}\t{now}\t{:x}",
            job.lane,
            job.seq,
            r.source as usize,
            r.offset,
            r.source_size,
            r.destination_size,
            r.options,
            ago(job.note.enqueued),
            ago(job.note.submitted),
            ago(Some(started)),
            result.err().unwrap_or(0)
        ));
    }
}

/// A worker: runs Stage B decode helpers (when idle) or the next read of the
/// most deserving queue.
fn work(scheduler: &'static Scheduler, worker_idx: usize) {
    let mut lanes = scheduler.lock();
    loop {
        // Always drain pending Stage B BCPack strip-reconstruction helpers first
        // so dispatched helpers never deadlock behind queued reads.
        if let Some(helper) = lanes.decode_helpers.pop_front() {
            drop(lanes);
            helper();
            lanes = scheduler.lock();
            continue;
        }
        let waiting = IN_FLIGHT[1].load(Ordering::Relaxed).max(0) as usize;
        let loading = victory_gpu::frames_presented() < 60;
        let job = if lanes.allow_worker(worker_idx, waiting, loading) {
            let started = lanes.start();
            if started.is_some() && worker_idx >= lanes.steady_workers {
                lanes.mt_stats.0 += 1;
            }
            started
        } else {
            None
        };
        let Some(mut job) = job else {
            lanes.idle_workers += 1;
            if buffers_on() && has_spares() {
                let (guard, wait) = scheduler
                    .work
                    .wait_timeout(lanes, std::time::Duration::from_secs(2))
                    .unwrap_or_else(|e| e.into_inner());
                lanes = guard;
                lanes.idle_workers -= 1;
                if wait.timed_out() {
                    drop(lanes);
                    drain_spares();
                    lanes = scheduler.lock();
                }
            } else {
                lanes = scheduler.work.wait(lanes).unwrap_or_else(|e| e.into_inner());
                lanes.idle_workers -= 1;
            }
            continue;
        };
        let early_staging_release = lanes.next;
        drop(lanes);
        let fast = crate::fast::enabled();
        let started = (!fast || walls_trace() > 0 || stream_log::on() || tracing::enabled!(tracing::Level::DEBUG))
            .then(std::time::Instant::now);
        let traced = Traced::start(&job);
        let reading = victory_gpu::timeline::span("streaming: a request");
        // Release `lanes.staged` as soon as the source file bytes have landed
        // whenever `staging_next()` OR pressure/tight staging (`lanes.next`)
        // is active, so decompression/page-write never holds tight staging and
        // collapses worker concurrency under < 2 GiB available RAM.
        let (staging, mut released) = (job.staging, false);
        let release_early = staging > 0 && (staging_next() || early_staging_release);
        let result = execute_with_scheduler(&job.request, Some(scheduler), || {
            if release_early {
                let wake = {
                    let mut lanes = scheduler.lock();
                    lanes.staged -= staging;
                    STAGED.store(lanes.staged, Ordering::Relaxed);
                    std::mem::take(&mut lanes.starved)
                };
                if wake {
                    scheduler.work.notify_all();
                }
                released = true;
            }
        });
        if released {
            job.staging = 0;
        }
        reading.end();
        if let Some(started) = started {
            walls_request(&job.request, &result, started);
            stream_log::request(&job, started, &result);
        }
        if let Some(traced) = traced {
            traced.end(&job, &result);
        }
        lanes = scheduler.lock();
        if let Some(started) = started {
            lanes.count(&job, started);
        }
        lanes.finish(job, result);
        if std::mem::take(&mut lanes.starved) {
            scheduler.work.notify_all();
        }
        if !fast || lanes.finished_waiters > 0 {
            scheduler.finished.notify_all();
        }
    }
}

impl Lanes {
    /// Whether worker `worker_idx` may pull a queued read right now.
    /// Steady workers (`0..steady_workers`) always run; burst workers ramp in
    /// progressively as backlog grows (2 waiting reads per extra worker) or
    /// immediately during initial pre-gameplay loading (`loading`).
    fn allow_worker(&self, worker_idx: usize, waiting: usize, loading: bool) -> bool {
        if worker_idx < self.steady_workers || self.steady_workers == 0 {
            return true;
        }
        if loading && waiting > 0 {
            return true;
        }
        let extra = worker_idx - self.steady_workers + 1;
        waiting >= extra * 2
    }

    /// Counts a finished request; every 5 s a debug line sums them up.
    fn count(&mut self, job: &Job, started: std::time::Instant) {
        let (requests, bytes, busy) = &mut self.done;
        *requests += 1;
        *bytes += u64::from(job.request.destination_size);
        *busy += started.elapsed();
        if job.request.options & BCPACK != 0 {
            self.bcpack.0 += u64::from(job.request.destination_size);
            self.bcpack.1 += started.elapsed();
        }
        let since = *self.since.get_or_insert(started);
        let elapsed = since.elapsed();
        if elapsed.as_secs() >= 5 {
            let waiting: usize = self.lanes.values().map(|l| l.reads.len()).sum();
            let reading = READING.swap(0, Ordering::Relaxed) as f64 / 1e9;
            let (mt_burst, mt_helpers) = std::mem::take(&mut self.mt_stats);
            tracing::debug!(
                requests = *requests,
                mb_per_s = format_args!("{:.1}", *bytes as f64 / elapsed.as_secs_f64() / 1e6),
                busy_workers = format_args!("{:.2}", busy.as_secs_f64() / elapsed.as_secs_f64()),
                reading_workers = format_args!("{:.2}", reading / elapsed.as_secs_f64()),
                staging_waits = std::mem::take(&mut self.refused),
                bcpack_mb = self.bcpack.0 / 1_000_000,
                bcpack_workers = format_args!("{:.2}", self.bcpack.1.as_secs_f64() / elapsed.as_secs_f64()),
                mt_burst,
                mt_helpers,
                waiting,
                "dstorage: last {:.1} s",
                elapsed.as_secs_f64()
            );
            self.done = Default::default();
            self.bcpack = Default::default();
            self.since = None;
        }
    }

    /// Starts the next read of the class with the least virtual time, from
    /// its lane that has started the fewest bytes, if the staging buffer
    /// has room for it (or nothing else holds any).
    fn start(&mut self) -> Option<Job> {
        let busy = || self.lanes.iter().filter(|(_, l)| !l.reads.is_empty());
        let (_, class) = busy().map(|(_, l)| (self.clock[l.class], l.class)).min()?;
        let (_, _, mut id) = busy()
            .filter(|(_, l)| l.class == class)
            .filter_map(|(&id, l)| Some((l.clock, l.reads.front()?.0, id)))
            .min()?;
        let mut bypassed = false;
        if self.next && !self.fits(id) {
            // Uncompressed / memory-source reads (`staging == 0`) always bypass
            // a blocked compressed head without delaying `staged` draining to 0.
            // Compressed fitting lanes may bypass up to `MAX_HEAD_BYPASSES`
            // times before we let `staged` drain so a large or oversized head
            // chunk is guaranteed to launch without starvation.
            let zero_only = self.head_bypasses >= MAX_HEAD_BYPASSES;
            if let Some(other) = self.fitting_where(zero_only) {
                // The head left behind is tried again at the next finish.
                self.starved = true;
                id = other;
                bypassed = true;
            }
        }
        let limit = self.staging_limit();
        let lane = self.lanes.get_mut(&id)?;
        let class = lane.class;
        let (_, read) = lane.reads.front()?;
        let staging = staging_bytes(&read.request);
        if self.staged > 0 && self.staged + staging > limit {
            self.starved = true;
            self.refused += 1;
            return None;
        }
        if bypassed {
            if staging > 0 {
                self.head_bypasses = self.head_bypasses.saturating_add(1);
            }
        } else {
            self.head_bypasses = 0;
        }
        let (seq, Read { request, note, file }) = lane.reads.pop_front()?;
        lane.running.insert(seq);
        self.staged += staging;
        STAGED.store(self.staged, Ordering::Relaxed);
        IN_FLIGHT[1].fetch_sub(1, Ordering::Relaxed);
        IN_FLIGHT[0].fetch_add(1, Ordering::Relaxed);
        let size = u64::from(request.destination_size.max(request.source_size)).max(1);
        self.now = self.clock[class];
        self.clock[class] += size * COST[class];
        self.lane_now[class] = lane.clock;
        lane.clock += size;
        Some(Job {
            lane: id,
            seq,
            request,
            note,
            file,
            staging,
        })
    }

    /// Effective staging byte cap for [`Self::start`] and [`Self::fits`].
    fn staging_limit(&self) -> u64 {
        if !self.pressure_staging {
            return self.staging;
        }
        effective_staging_limit(self.staging, avail_phys_bytes())
    }

    /// Whether a lane's head read has room in staging.
    fn fits(&self, id: u64) -> bool {
        let Some((_, read)) = self.lanes.get(&id).and_then(|l| l.reads.front()) else {
            return false;
        };
        self.staged == 0 || self.staged + staging_bytes(&read.request) <= self.staging_limit()
    }

    /// The lane `start` would pick among those whose head fits (optionally
    /// restricting to `staging == 0` uncompressed/memory reads when letting
    /// `staged` drain for a blocked head).
    fn fitting_where(&self, zero_only: bool) -> Option<u64> {
        self.lanes
            .iter()
            .filter_map(|(&id, l)| {
                let (seq, read) = l.reads.front()?;
                if zero_only && staging_bytes(&read.request) != 0 {
                    return None;
                }
                Some(((self.clock[l.class], l.class, l.clock, *seq), id))
            })
            .filter(|&(_, id)| self.fits(id))
            .min()
            .map(|(_, id)| id)
    }

    fn finish(&mut self, job: Job, result: Result<(), HRESULT>) {
        let Job {
            lane: id,
            seq,
            request,
            file,
            staging,
            ..
        } = job;
        let steady = self.lanes.get(&id).is_some_and(|l| l.steady);
        let error = result.err().map(|hr| {
            let record = steady.then(|| Box::new(ErrorRecord::of(&request, hr)));
            (hr, record)
        });
        // Release the held file reference before publishing completion,
        // signalling the error event, or waking close (`69f82ff09`).
        drop(file);
        self.staged -= staging;
        if self.staged == 0 {
            self.head_bypasses = 0;
        }
        STAGED.store(self.staged, Ordering::Relaxed);
        if let Some(lane) = self.lanes.get_mut(&id) {
            if lane.running.remove(&seq) {
                IN_FLIGHT[0].fetch_sub(1, Ordering::Relaxed);
            }
            if let Some((hr, record)) = error {
                lane.failures.insert(seq, hr);
                lane.failed(seq, hr, record);
            }
            lane.flush();
        }
    }

    /// Moves a queue's enqueued commands to the workers; `early` when the
    /// title has not asked for it ([`queue`]).
    fn submit(&mut self, id: u64, early: bool) {
        let Some(class) = self.lanes.get(&id).map(|l| l.class) else {
            return;
        };
        // A class that had nothing waiting starts from now, not from the
        // credit it left behind.
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return;
        };
        if lane.reads.is_empty() {
            lane.clock = lane.clock.max(self.lane_now[class]);
        }
        trace_batch(id, &lane.unsubmitted, early);
        if crate::fast::enabled() {
            for command in lane.unsubmitted.drain(..) {
                let seq = self.next_seq;
                self.next_seq += 1;
                match command {
                    Command::Read(mut read) => {
                        read.note.submitted(&read.request, early);
                        lane.reads.push_back((seq, read));
                        IN_FLIGHT[1].fetch_add(1, Ordering::Relaxed);
                    }
                    Command::Status(status) => lane.statuses.push_back((seq, Notice::Status(status))),
                    Command::Signal(signal) => lane.statuses.push_back((seq, Notice::Signal(signal))),
                    Command::Event(event) => lane.statuses.push_back((seq, Notice::Event(event))),
                }
            }
            if lane.unsubmitted.capacity() > 4096 {
                lane.unsubmitted.shrink_to(4096);
            }
        } else {
            for command in std::mem::take(&mut lane.unsubmitted) {
                let seq = self.next_seq;
                self.next_seq += 1;
                match command {
                    Command::Read(mut read) => {
                        read.note.submitted(&read.request, early);
                        lane.reads.push_back((seq, read));
                        IN_FLIGHT[1].fetch_add(1, Ordering::Relaxed);
                    }
                    Command::Status(status) => lane.statuses.push_back((seq, Notice::Status(status))),
                    Command::Signal(signal) => lane.statuses.push_back((seq, Notice::Signal(signal))),
                    Command::Event(event) => lane.statuses.push_back((seq, Notice::Event(event))),
                }
            }
        }
        lane.flush();
    }
}

impl Lane {
    fn new(priority: i8, capacity: u16) -> Lane {
        Lane {
            class: priority.clamp(-1, 1).wrapping_add(1) as usize,
            capacity: usize::from(capacity),
            clock: 0,
            errors: 0,
            first_error: S_OK,
            first_record: None,
            error_event: 0,
            steady: false,
            unsubmitted: Vec::new(),
            reads: VecDeque::new(),
            statuses: VecDeque::new(),
            running: BTreeSet::new(),
            failures: BTreeMap::new(),
            closed: false,
            auto_submit: false,
        }
    }

    /// Requests and status entries held, submitted or not.
    fn entries(&self) -> usize {
        self.unsubmitted.len() + self.reads.len() + self.statuses.len() + self.running.len()
    }

    /// Writes the status entries whose earlier reads have all finished.
    fn flush(&mut self) {
        while let Some(&(seq, _)) = self.statuses.front() {
            let waiting = self.reads.front().map(|r| r.0);
            if waiting.into_iter().chain(self.running.first().copied()).any(|s| s < seq) {
                return;
            }
            let Some((_, notice)) = self.statuses.pop_front() else {
                return;
            };
            let status = match notice {
                Notice::Status(status) => status,
                // A fence closes the failure window too: a status entry
                // reports failures since the "previous status entry or
                // fence" (`IDStorageStatusArrayX::GetHResult`).
                Notice::Signal(signal) => {
                    let later = self.failures.split_off(&seq);
                    self.failures = later;
                    signal_later(signal);
                    continue;
                }
                Notice::Event(event) => {
                    // SAFETY: an event handle the title passed and keeps open.
                    unsafe { SetEvent(event as HANDLE) };
                    continue;
                }
            };
            let later = self.failures.split_off(&seq);
            let first = std::mem::replace(&mut self.failures, later)
                .into_values()
                .next();
            if stream_log::on() {
                let at = stream_log::now();
                stream_log::line(format_args!("S\t{:x}\t{seq}\t{}\t{at}", status.array as usize, status.enqueued));
                status.written().store(at, Ordering::Relaxed);
            }
            status
                .entry()
                .store(first.unwrap_or(S_OK), Ordering::Release);
            if poll_wait() > 0 {
                wake_pollers();
            }
        }
    }

    /// A request failed: counted for the error record, and the error event
    /// is set.
    fn failed(&mut self, seq: u64, hr: HRESULT, record: Option<Box<ErrorRecord>>) {
        if self.errors == 0 {
            self.first_error = hr;
        }
        self.errors = self.errors.saturating_add(1);
        if let Some(record) = record
            && self.first_record.as_ref().is_none_or(|(first_seq, _)| seq < *first_seq)
        {
            self.first_record = Some((seq, record));
        }
        if self.error_event != 0 {
            // SAFETY: our event, open while the lane is.
            unsafe { SetEvent(self.error_event as HANDLE) };
        }
    }
}

impl Drop for Lane {
    fn drop(&mut self) {
        if !self.steady && self.error_event != 0 {
            // SAFETY: our event; the queue is gone (when steady, Queue owns it).
            unsafe { windows_sys::Win32::Foundation::CloseHandle(self.error_event as HANDLE) };
        }
    }
}

/// Fences are signalled on a thread of ours, in the order their turns come,
/// not under the scheduler's lock: a signal runs what GPU queues held behind
/// the fence.
fn signal_later(signal: Signal) {
    static LINE: OnceLock<std::sync::mpsc::Sender<Signal>> = OnceLock::new();
    let line = LINE.get_or_init(|| {
        let (line, signals) = std::sync::mpsc::channel::<Signal>();
        let _ = std::thread::Builder::new()
            .name("dstorage signals".into())
            .spawn(move || {
                for signal in signals {
                    // ID3D12Fence::Signal; the reference goes with `signal`.
                    com::<extern "system" fn(usize, u64) -> HRESULT>(signal.fence, 0x50)(signal.fence, signal.value);
                }
            });
        line
    });
    // Without the thread the signal is dropped, and its reference with it.
    let _ = line.send(signal);
}

/// Staging bytes a request holds while it runs: what it buffers between
/// the file and the destination. Raw reads go straight to their
/// destination, memory sources need none (as on the console).
fn staging_bytes(request: &Request) -> u64 {
    let buffered = request.options & (ZLIB | BCPACK | PAGE_DESTINATION) != 0;
    if buffered && request.options & MEMORY_SOURCE == 0 {
        u64::from(request.source_size)
    } else {
        0
    }
}

/// Ends a queue: what was not started is dropped, and this waits for the
/// reads already running (they write title memory).
fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.closed = true;
    lane.unsubmitted.clear();
    IN_FLIGHT[1].fetch_sub(lane.reads.len() as i64, Ordering::Relaxed);
    lane.reads.clear();
    lane.statuses.clear(); // releases their arrays
    while lanes.lanes.get(&id).is_some_and(|l| !l.running.is_empty()) {
        lanes.finished_waiters += 1;
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
        lanes.finished_waiters -= 1;
    }
    lanes.lanes.remove(&id);
    if !crate::fast::enabled() || lanes.finished_waiters > 0 {
        scheduler.finished.notify_all();
    }
}

/// A read request as the title builds it, 0x48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers.
    destination: *mut c_void,
    /// With `PAGE_DESTINATION`, the low 16 bits are where in the first page
    /// the destination starts.
    page_offset: u64,
    destination_size: u32,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    source: *const c_void,
    offset: u64,
    source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    intermediate_size: u32,
    /// Matched by cancellation; the title leaves it 0.
    tag: u64,
    name: *const c_char,
}

// Request options.
/// Inflate zlib (RFC 1950) data.
const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data of this BC format number (0: none).
const BCPACK: u64 = 0xf << 1;
const PAGE_DESTINATION: u64 = 1 << 21;
const MEMORY_SOURCE: u64 = 1 << 22;
// Bits 5-20 select a further transform, bit 23 a source in physical pages;
// The title's packages need neither, so requests with them fail.

const PAGE: usize = 64 * 1024;

enum Command {
    Read(Read),
    Status(Status),
    Signal(Signal),
    /// `EnqueueSetEvent`: an event handle, as an integer (`2ef1a7ea4`).
    Event(usize),
}

/// Owns a COM reference to a file-backed request's `Instance<File>` until the
/// queued or running read drops (`69f82ff09`, fuzeofficial).
struct HeldFile(Option<NonNull<Instance<File>>>);

impl HeldFile {
    fn new_with(request: &Request, retain: bool) -> Self {
        let file = if retain && request.options & MEMORY_SOURCE == 0 {
            NonNull::new(request.source.cast_mut().cast::<Instance<File>>())
        } else {
            None
        };
        if let Some(file) = file {
            add_ref_instance(file.as_ptr());
        }
        Self(file)
    }
}

impl Drop for HeldFile {
    fn drop(&mut self) {
        if let Some(file) = self.0 {
            release(file.as_ptr());
        }
    }
}

/// An enqueued request, and what the trace knows of it. Owns a reference to
/// its file when `VICTORY_DSTORAGE_STEADY=1`.
struct Read {
    request: Request,
    note: Note,
    file: HeldFile,
}

impl Read {
    #[cfg(test)]
    fn new(request: Request, note: Note) -> Self {
        Self::new_with(request, note, steady_on())
    }

    fn new_with(request: Request, note: Note, retain: bool) -> Self {
        let file = HeldFile::new_with(&request, retain);
        Self { request, note, file }
    }
}

/// The streaming trace (`VICTORY_DSTORAGE_TRACE`): 0 or unset: off; 1: a
/// line for every batch, and for every request whose page list, or whose
/// pages' mapping, changed when it should not have, or whose bytes another
/// running request writes too; 2: a line for every request.
fn trace() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_TRACE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
    })
}

/// When a request was enqueued and submitted, and what its page list held
/// then (a hash; 0 without a list). Only filled in for the trace, but for
/// `early`.
#[derive(Clone, Copy, Default)]
struct Note {
    enqueued: Option<std::time::Instant>,
    at_enqueue: u64,
    submitted: Option<std::time::Instant>,
    at_submit: u64,
    /// Started before the title's submit.
    early: bool,
}

impl Note {
    fn enqueued(request: &Request) -> Note {
        match trace() {
            0 if stream_log::on() => Note { enqueued: Some(std::time::Instant::now()), ..Note::default() },
            0 => Note::default(),
            _ => Note {
                enqueued: Some(std::time::Instant::now()),
                at_enqueue: list_hash(request),
                ..Note::default()
            },
        }
    }

    fn submitted(&mut self, request: &Request, early: bool) {
        self.early = early;
        if trace() > 0 || stream_log::on() {
            self.submitted = Some(std::time::Instant::now());
        }
        if trace() > 0 {
            self.at_submit = list_hash(request);
        }
    }
}

/// A hash of the page numbers a request's list holds now; 0 without one.
fn list_hash(request: &Request) -> u64 {
    list_of(request).map_or(0, |pages| {
        // FNV-1a; never 0.
        pages.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &p| (h ^ p as u64).wrapping_mul(0x100_0000_01b3)) | 1
    })
}

/// The page numbers a request's list holds now.
fn list_of(request: &Request) -> Option<Vec<usize>> {
    (request.options & PAGE_DESTINATION != 0 && !request.destination.is_null()).then(|| {
        let (offset, len) = Traced::bytes(request);
        read_list(request.destination.cast(), offset, len)
    })
}

/// The trace's line for a batch: how much of it goes to pages, and how many
/// of those lists the title filled in since it enqueued them (its protocol:
/// most of them; a batch started `early` runs on what they held before).
fn trace_batch(queue: u64, commands: &[Command], early: bool) {
    if trace() == 0 {
        return;
    }
    let reads = || {
        commands.iter().filter_map(|c| match c {
            Command::Read(read) => Some(read),
            Command::Status(_) | Command::Signal(_) | Command::Event(_) => None,
        })
    };
    let (mut to_pages, mut filled, mut empty) = (0, 0, 0);
    for read in reads().filter(|r| r.request.options & PAGE_DESTINATION != 0) {
        to_pages += 1;
        filled += usize::from(list_hash(&read.request) != read.note.at_enqueue);
        empty += usize::from(list_of(&read.request).is_some_and(|l| l.contains(&0)));
    }
    tracing::info!(
        queue,
        early,
        commands = commands.len(),
        to_pages,
        lists_filled_since_enqueued = filled,
        lists_not_filled = empty,
        oldest_ms = reads().next().and_then(|r| r.note.enqueued).map_or(0, |t| t.elapsed().as_millis() as u64),
        "dstorage trace: a batch"
    );
}

/// The bytes of pages that running requests write, for the trace: by page
/// number, the request and its bytes in the page.
type Writers = HashMap<usize, Vec<(u64, usize, usize)>>;
static WRITERS: Mutex<Option<Writers>> = Mutex::new(None);

/// A running request in the trace.
struct Traced {
    pages: Vec<usize>,
    at_start: u64,
    shown: Vec<(usize, usize)>,
}

impl Traced {
    fn start(job: &Job) -> Option<Traced> {
        if trace() == 0 {
            return None;
        }
        let at_start = list_hash(&job.request);
        let pages = list_of(&job.request).unwrap_or_default();
        let (offset, len) = Traced::bytes(&job.request);
        {
            let mut writers = WRITERS.lock().unwrap_or_else(|e| e.into_inner());
            let writers = writers.get_or_insert_with(Writers::new);
            for (i, &page) in pages.iter().enumerate().filter(|(_, p)| **p != 0) {
                let from = offset.max(i * PAGE) - i * PAGE;
                let to = (offset + len).min((i + 1) * PAGE) - i * PAGE;
                let others = writers.entry(page).or_default();
                for &(other, a, b) in others.iter().filter(|&&(_, a, b)| a < to && from < b) {
                    tracing::warn!(
                        page,
                        from,
                        to,
                        seq = job.seq,
                        other,
                        other_from = a,
                        other_to = b,
                        "dstorage trace: two running requests write the same bytes of a page"
                    );
                }
                others.push((job.seq, from, to));
            }
        }
        let shown = super::xmem::pages_shown(&pages, offset, len);
        Some(Traced { pages, at_start, shown })
    }

    /// Where in its first page a request's destination starts, and its size.
    fn bytes(request: &Request) -> (usize, usize) {
        ((request.page_offset & 0xffff) as usize, request.destination_size as usize)
    }

    fn end(self, job: &Job, result: &Result<(), HRESULT>) {
        let (offset, len) = Traced::bytes(&job.request);
        let at_end = list_hash(&job.request);
        let moved = super::xmem::pages_shown(&self.pages, offset, len) != self.shown;
        {
            let mut writers = WRITERS.lock().unwrap_or_else(|e| e.into_inner());
            let writers = writers.get_or_insert_with(Writers::new);
            for page in &self.pages {
                if let Some(others) = writers.get_mut(page) {
                    others.retain(|w| w.0 != job.seq);
                    if others.is_empty() {
                        writers.remove(page);
                    }
                }
            }
        }
        let note = &job.note;
        // A request of the title's submit: its list is filled in by then,
        // and stays.
        let late = note.at_submit != self.at_start || self.at_start != at_end;
        if trace() < 2 && !late && !moved && !note.early && result.is_ok() {
            return;
        }
        let since = |t: Option<std::time::Instant>| t.map_or(0, |t| t.elapsed().as_millis() as u64);
        tracing::info!(
            seq = job.seq,
            queue = job.lane,
            early = note.early,
            list = format_args!("{:p}", job.request.destination),
            page_offset = job.request.page_offset,
            size = len,
            enqueued_ms_ago = since(note.enqueued),
            submitted_ms_ago = since(note.submitted),
            at_enqueue = format_args!("{:016x}", note.at_enqueue),
            at_submit = format_args!("{:016x}", note.at_submit),
            at_start = format_args!("{:016x}", self.at_start),
            at_end = format_args!("{at_end:016x}"),
            list_changed_late = late,
            mapping_changed = moved,
            first_page = self.pages.first().copied().unwrap_or(0),
            ok = result.is_ok(),
            "dstorage trace: a request"
        );
    }
}

/// What completes in queue order once every earlier read is done.
enum Notice {
    Status(Status),
    Signal(Signal),
    Event(usize),
}

/// A fence to signal (the title's `ID3D12Fence`), holding a reference on it.
struct Signal {
    fence: usize,
    value: u64,
}

impl Drop for Signal {
    fn drop(&mut self) {
        com::<extern "system" fn(usize) -> u32>(self.fence, 0x10)(self.fence);
    }
}

/// A status entry to write, holding a reference on its array.
struct Status {
    array: Array,
    index: u32,
    /// For the log.
    enqueued: u64,
}

impl Drop for Status {
    fn drop(&mut self) {
        release(self.array);
    }
}

impl Status {
    fn entry(&self) -> &AtomicI32 {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state.entries[self.index as usize]
    }

    fn written(&self) -> &AtomicU64 {
        // SAFETY: as above.
        &unsafe { &*self.array }.state.written[self.index as usize]
    }
}

extern "system" fn enqueue_request(this: QueueRef, request: *const Request) {
    // SAFETY: the title passes its request (null tolerated).
    let Some(&request) = (unsafe { request.as_ref() }) else {
        return;
    };
    let retain = unsafe { &*this }.state.steady;
    let note = Note::enqueued(&request);
    queue(this, Command::Read(Read::new_with(request, note, retain)));
}

extern "system" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(entries) = (unsafe { array.as_ref() }).map(|a| &a.state.entries) else {
        return;
    };
    let Some(entry) = entries.get(index as usize) else {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    };
    entry.store(E_PENDING, Ordering::Release);
    add_ref_instance(array);
    let enqueued = if crate::fast::enabled() && !stream_log::on() { 0 } else { stream_log::now() };
    queue(this, Command::Status(Status { array, index, enqueued }));
}

/// Whether a queue submits itself once half of it is enqueued
/// (`VICTORY_DSTORAGE_HALF=1`), as DirectStorage for the PC does and as ours
/// did. The title's batches (up to 4,095 requests, in queues of 4,159) hold
/// more than half now and then, and it maps the pages they go to and fills
/// in their page lists in its own submit, after it has enqueued them all
/// (image +0xe88f0: the batch's mapping list first, at +0xf2c470, which
/// writes the page lists at +0x55aa6a0; then the status entry; then our
/// submit). So 2,079 requests, three or four times a load, ran on lists of
/// page 0, or, worse, of the pages the addresses had shown before: their
/// data went into whatever those pages belonged to by then, and the pages it
/// was for stayed as they were.
fn half_submits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DSTORAGE_HALF").is_some_and(|v| v == "1"))
}

/// Adds a command to the queue; blocks while the queue is full. A queue
/// that is full of commands nobody submitted submits itself, since nothing
/// else could make room.
fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    loop {
        let Some(lane) = lanes.lanes.get(&id).filter(|l| !l.closed) else {
            return; // closed: dropped (a status releases its array)
        };
        // One slot stays free, as the console's count of empty slots says.
        if lane.entries() + 1 < lane.capacity.max(2) {
            break;
        }
        if !lane.unsubmitted.is_empty() && lane.reads.is_empty() && lane.running.is_empty() {
            tracing::warn!(
                queue = id,
                commands = lane.unsubmitted.len(),
                "dstorage: a queue full of commands that are not submitted submits itself"
            );
            lanes.submit(id, true);
            scheduler.work.notify_all();
            continue;
        }
        lanes.finished_waiters += 1;
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
        lanes.finished_waiters -= 1;
    }
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.unsubmitted.push(command);
    let auto = half_submits() || lane.auto_submit;
    if auto && lane.unsubmitted.len() >= (lane.capacity / 2).max(1) {
        lanes.submit(id, true);
        scheduler.work.notify_all();
    }
}

/// The title's submit, where its page lists become valid ([`half_submits`]):
/// the pages are mapped just before, also those under addresses without a
/// list (memory only the CPU sees).
extern "system" fn submit(this: QueueRef) {
    let _called = victory_gpu::timeline::span("the title's DirectStorage Submit");
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let pending = lanes.lanes.get(&id).map_or(0, |l| l.unsubmitted.len());
    tracing::debug!(commands = pending, "dstorage: submit");
    lanes.submit(id, false);
    scheduler.work.notify_all();
}

/// Ends the queue whatever its reference count: what was not started never
/// completes, and this returns once the reads already running have
/// finished. The title calls this, not `Release`.
extern "system" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}

/// `EnqueueSignal`: the fence is signalled with `value` "when all requests
/// enqueued before the fence complete" ([`Notice`]).
extern "system" fn enqueue_signal(this: QueueRef, fence: *mut c_void, value: u64) {
    if fence.is_null() {
        return;
    }
    let fence = fence as usize;
    com::<extern "system" fn(usize) -> u32>(fence, 0x08)(fence);
    queue(this, Command::Signal(Signal { fence, value }));
}

/// `EnqueueSetEvent` (`2ef1a7ea4`): sets the event once every read enqueued
/// before has finished.
extern "system" fn enqueue_set_event(this: QueueRef, event: HANDLE) -> HRESULT {
    // SAFETY: a queue we created and the title still holds.
    if !unsafe { &*this }.state.steady {
        return missing::<12>(this.cast());
    }
    if !event.is_null() {
        queue(this, Command::Event(event as usize));
    }
    S_OK
}

/// `CancelRequestsWithTag` (`2ef1a7ea4`).
extern "system" fn cancel_with_tag(this: QueueRef, mask: u64, value: u64) -> HRESULT {
    // SAFETY: a queue we created and the title still holds.
    if !unsafe { &*this }.state.steady {
        return missing::<7>(this.cast());
    }
    tracing::warn!(
        mask = format_args!("{mask:#x}"),
        value = format_args!("{value:#x}"),
        "dstorage: cancel by tag (the requests run to completion)"
    );
    S_OK
}

/// `GetErrorEvent`: an event set when a request of the queue fails.
extern "system" fn error_event(this: QueueRef) -> *mut c_void {
    // SAFETY: a queue we created and the title still holds.
    let queue = &unsafe { &*this }.state;
    if queue.steady {
        return queue.error_event as *mut c_void;
    }
    let id = queue.id;
    let Some(scheduler) = scheduler() else {
        return std::ptr::null_mut();
    };
    let mut lanes = scheduler.lock();
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return std::ptr::null_mut();
    };
    if lane.error_event == 0 {
        // SAFETY: a manual-reset event, set already if a request failed.
        let event = unsafe {
            CreateEventW(std::ptr::null(), 1, i32::from(lane.errors > 0), std::ptr::null())
        };
        lane.error_event = event as usize;
    }
    lane.error_event as *mut c_void
}

/// `RetrieveErrorRecord`: the number of failures since the last call and the
/// first failure; the error event is reset. With `VICTORY_DSTORAGE_STEADY=1`
/// (`edb0b5c91`), writes the full 656-byte `DSTORAGE_ERROR_RECORD`.
extern "system" fn error_record(this: QueueRef, record: *mut u8) {
    if record.is_null() {
        return;
    }
    // SAFETY: as above.
    let queue = &unsafe { &*this }.state;
    let id = queue.id;
    if queue.steady {
        let (count, first) = scheduler()
            .and_then(|scheduler| {
                let mut lanes = scheduler.lock();
                let lane = lanes.lanes.get_mut(&id)?;
                if lane.error_event != 0 {
                    // SAFETY: the queue's own event; under the lock, so a failure
                    // now sets it again.
                    unsafe { ResetEvent(lane.error_event as HANDLE) };
                }
                let count = std::mem::take(&mut lane.errors);
                lane.first_error = S_OK;
                let first = lane.first_record.take();
                Some((count, first))
            })
            .unwrap_or((0, None));
        let mut full = first.map_or_else(ErrorRecord::none, |(_, r)| *r);
        full.failure_count = count;
        if count > 0 {
            tracing::warn!(
                count,
                hr = format_args!("{:#010x}", full.hresult as u32),
                "dstorage: the title retrieves its queue's failures"
            );
        }
        // SAFETY: checked non-null; the title passes room for DSTORAGE_ERROR_RECORD.
        unsafe { record.cast::<ErrorRecord>().write_unaligned(full) };
        return;
    }
    let (count, first) = scheduler()
        .and_then(|scheduler| {
            let mut lanes = scheduler.lock();
            let lane = lanes.lanes.get_mut(&id)?;
            if lane.error_event != 0 {
                // SAFETY: our event.
                unsafe { ResetEvent(lane.error_event as HANDLE) };
            }
            Some((std::mem::take(&mut lane.errors), std::mem::replace(&mut lane.first_error, S_OK)))
        })
        .unwrap_or((0, S_OK));
    let command: i32 = if count == 0 { -1 } else { 0 };
    // SAFETY: the title passes its record, larger than these 16 bytes.
    unsafe {
        record.cast::<u32>().write_unaligned(count);
        record.add(4).cast::<u32>().write_unaligned(0);
        record.add(8).cast::<HRESULT>().write_unaligned(first);
        record.add(12).cast::<i32>().write_unaligned(command);
    }
}

/// `DSTORAGE_QUEUE_INFO`: the description (`DSTORAGE_QUEUE_DESC`, 0x18
/// bytes), then the empty slots and the entries still to enqueue before the
/// queue submits itself (a 16-bit count each). The layout is DirectStorage
/// for the PC's with the console's description.
#[repr(C)]
struct QueueInfo {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    empty_slots: u16,
    until_auto_submit: u16,
}

fn queue_info(this: QueueRef) -> (QueueDesc, u16, u16) {
    // SAFETY: as above.
    let queue = &unsafe { &*this }.state;
    let (empty_slots, until_auto_submit) = scheduler()
        .and_then(|scheduler| {
            let lanes = scheduler.lock();
            let lane = lanes.lanes.get(&queue.id)?;
            // One slot stays free ([`queue`]).
            let empty = lane.capacity.max(2).saturating_sub(lane.entries() + 1);
            let until = if !queue.steady || lane.auto_submit || half_submits() {
                (lane.capacity / 2).max(1).saturating_sub(lane.unsubmitted.len())
            } else {
                empty + 1
            };
            Some((
                u16::try_from(empty).unwrap_or(u16::MAX),
                u16::try_from(until).unwrap_or(u16::MAX),
            ))
        })
        .unwrap_or((0, 0));
    (queue.desc, empty_slots, until_auto_submit)
}

/// `Query`.
extern "system" fn query_queue(this: QueueRef, out: *mut QueueInfo) {
    let (desc, empty_slots, until_auto_submit) = queue_info(this);
    put(
        out,
        QueueInfo {
            source_type: desc.source_type,
            capacity: desc.capacity,
            priority: desc.priority,
            name: desc.name,
            empty_slots,
            until_auto_submit,
        },
    );
}

/// `Query1`: `DSTORAGE_QUEUE_INFO1` (`2ef1a7ea4`, a `DSTORAGE_QUEUE_DESC1`,
/// then the two counts at 0x20 and 0x22).
extern "system" fn query1(this: QueueRef, out: *mut u8) -> HRESULT {
    // SAFETY: a queue we created and the title still holds.
    if !unsafe { &*this }.state.steady {
        return missing::<13>(this.cast());
    }
    if out.is_null() {
        return S_OK;
    }
    let (desc, empty, until) = queue_info(this);
    // SAFETY: the title passes room for the 0x28-byte structure.
    unsafe {
        out.cast::<QueueDesc>().write_unaligned(desc);
        out.add(0x20).cast::<u16>().write(empty);
        out.add(0x22).cast::<u16>().write(until);
    }
    S_OK
}

/// The path of a file-backed request for diagnostics (`3825c0a`).
fn source_path(request: &Request) -> &str {
    if request.options & MEMORY_SOURCE != 0 || request.source.is_null() {
        return "memory";
    }
    // SAFETY: a file object we created; valid while the request runs.
    &unsafe { &*request.source.cast::<Instance<File>>() }.state.path_utf8
}

/// A compressed block of a game file that does not decompress: said once per
/// file as an ERROR a player sees (`3825c0a`, Darner contributors). At most 16
/// files are named.
fn damaged_file(path: &str, offset: u64) {
    static TOLD: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut told = TOLD.lock().unwrap_or_else(|e| e.into_inner());
    if told.iter().any(|p| p == path) || told.len() >= 16 {
        return;
    }
    told.push(path.to_owned());
    tracing::error!(
        file = path,
        offset,
        "a game file looks damaged: a compressed part of it does not unpack (the same place fails every run). Check or replace your copy of this file; the game can crash or freeze after this"
    );
}

/// Reads, inflates and/or unpacks, and writes one request.
/// `landed` is called once the source of a decoded read is read.
#[cfg(test)]
fn execute(request: &Request, landed: impl FnOnce()) -> Result<(), HRESULT> {
    execute_with_scheduler(request, None, landed)
}

fn execute_with_scheduler(
    request: &Request,
    scheduler: Option<&'static Scheduler>,
    landed: impl FnOnce(),
) -> Result<(), HRESULT> {
    let options = request.options;
    let fail = |hr: HRESULT, why: &str| {
        tracing::warn!(
            options = format_args!("{options:#x}"),
            offset = request.offset,
            source_size = request.source_size,
            destination_size = request.destination_size,
            intermediate_size = request.intermediate_size,
            tag = request.tag,
            name = text(request.name),
            hr = format_args!("{:#010x}", hr as u32),
            "dstorage: request failed: {why}"
        );
        if steady_on() && hr == INVALID_DATA {
            damaged_file(source_path(request), request.offset);
        }
        hr
    };
    if options & !(ZLIB | BCPACK | PAGE_DESTINATION | MEMORY_SOURCE) != 0 {
        return Err(fail(E_NOTIMPL, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_INVALIDARG, "source larger than destination"));
        }
        let size = request.source_size as usize;
        return into_destination(request, size, |out| read_into(request, out).map(|()| size))
            .map_err(|hr| fail(hr, "copying"));
    }
    enum BcTables {
        Baseline(&'static Tables),
        Fast(&'static bcpack_fast::Tables),
    }
    let use_mt = dstorage_mt_on();
    let tables = if bc != 0 {
        if bcpack_fast_on() || use_mt {
            Some(BcTables::Fast(bcpack_fast_tables()?))
        } else {
            Some(BcTables::Baseline(bcpack_tables()?))
        }
    } else {
        None
    };
    let source = read_source(request).map_err(|hr| fail(hr, "reading the source"))?;
    landed();
    // The console's order: zlib first, then BCPack.
    let source = if bc != 0 && options & ZLIB != 0 {
        let mut packed = Scratch::zeroed(request.intermediate_size as usize);
        let n = inflate(&source, &mut packed).map_err(|hr| fail(hr, "zlib"))?;
        packed.truncate(n);
        Held::Scratch(packed)
    } else {
        source
    };
    into_destination(request, size, |out| match tables {
        Some(BcTables::Baseline(tables)) => bcpack::decode(bc, &source, out, tables)
            .map(|()| out.len())
            .map_err(|e| fail(INVALID_DATA, &e.to_string())),
        Some(BcTables::Fast(tables)) => {
            let res = if use_mt {
                if let Some(sched) = scheduler {
                    bcpack_fast::decode_pipelined(
                        bc,
                        &source,
                        out,
                        tables,
                        bcpack_fast::PIPELINE_MIN_BLOCKS,
                        |task| sched.try_dispatch_helper(task),
                    )
                } else {
                    bcpack_fast::decode(bc, &source, out, tables)
                }
            } else {
                bcpack_fast::decode(bc, &source, out, tables)
            };
            res.map(|()| out.len())
                .map_err(|e| fail(INVALID_DATA, &e.to_string()))
        }
        None => inflate(&source, out).map_err(|hr| fail(hr, "zlib")),
    })?;
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(())
}

/// Inflates a zlib stream into `out`, returning the bytes written. A stream
/// that ends short of `out` passes: the title's chunks fill it exactly, and
/// nothing says that is required.
fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    thread_local! {
        static INFLATE: std::cell::RefCell<zlib_rs::Inflate> =
            std::cell::RefCell::new(zlib_rs::Inflate::new(true, 15));
    }
    INFLATE.with_borrow_mut(|state| {
        state.reset(true);
        // `Inflate::decompress` cannot distinguish a valid empty stream from
        // an insufficient buffer when `avail_out == 0`, so use a 1-byte scratch
        // destination and verify `written <= out_len` afterward.
        let out_len = out.len();
        let mut scratch = [0u8; 1];
        let dest = if out_len == 0 { &mut scratch[..] } else { out };
        let (mut in_pos, mut out_pos) = (0usize, 0usize);
        let status = loop {
            match state.decompress(
                &source[in_pos..],
                &mut dest[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            ) {
                Ok(zlib_rs::Status::StreamEnd) => break Ok(zlib_rs::Status::StreamEnd),
                Ok(zlib_rs::Status::Ok) => {
                    let next_in = state.total_in() as usize;
                    let next_out = state.total_out() as usize;
                    if next_in == in_pos && next_out == out_pos {
                        break Ok(zlib_rs::Status::BufError);
                    }
                    in_pos = next_in;
                    out_pos = next_out;
                }
                other => break other,
            }
        };
        let written = state.total_out() as usize;
        match status {
            Ok(zlib_rs::Status::StreamEnd) if written <= out_len => Ok(written),
            other => {
                tracing::debug!(?other, "dstorage: zlib stream");
                Err(INVALID_DATA)
            }
        }
    })
}

/// `VICTORY_DSTORAGE_MT` (off by default; unset or `0` = exact `rel/v2.1-rc2`
/// path). When set to `1`, enables burst-scaling DirectStorage workers up to
/// half the hardware threads (`available_parallelism() / 2`, clamped to
/// `[steady, 16]`) at `THREAD_PRIORITY_BELOW_NORMAL (-1)` off the frame cores,
/// fast zero-alloc BCPack decode (`bcpack_fast`), and 2-stage strip pipelining
/// on large textures when another worker is idle. A value `>= 2` sets an
/// explicit burst worker cap (still `>= steady`, `<= 16`).
fn dstorage_mt_cap() -> Option<Option<usize>> {
    static CAP: OnceLock<Option<Option<usize>>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let raw = std::env::var("VICTORY_DSTORAGE_MT").ok()?;
        let n = raw.trim().parse::<usize>().ok()?;
        match n {
            0 => None,
            1 => Some(None),
            k => Some(Some(k.min(16))),
        }
    })
}

#[cfg(not(test))]
fn dstorage_mt_on() -> bool {
    dstorage_mt_cap().is_some()
}

#[cfg(test)]
static TEST_DSTORAGE_MT: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
fn dstorage_mt_on() -> bool {
    TEST_DSTORAGE_MT.load(Ordering::Relaxed) || dstorage_mt_cap().is_some()
}

/// Computes `(steady_workers, burst_workers)` from logical CPU count `hw`,
/// configured base worker count `base` (4 in v2.1 launchers), and optional
/// explicit burst cap. Never exceeds half the hardware threads (unless `base`
/// itself was set higher) and never drops below `base` / 4 on 6-core CPUs.
fn mt_worker_counts(hw: usize, base: usize, explicit_cap: Option<usize>) -> (usize, usize) {
    let steady = base.max(1);
    let half = (hw / 2).clamp(4, 16);
    let target = explicit_cap.map_or(half, |c| c.clamp(1, 16).min(half.max(steady)));
    let burst = steady.max(target);
    (steady, burst)
}

/// Whether to use the ported fast/fixed BCPack decoder (`VICTORY_BCPACK_FAST=1`,
/// off by default; unset = baseline `victory_formats::bcpack` untouched).
#[cfg(not(test))]
fn bcpack_fast_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_BCPACK_FAST").is_some_and(|v| v == "1");
        if on {
            tracing::info!("dstorage: fast BCPack decoder on (VICTORY_BCPACK_FAST=1)");
        }
        on
    })
}

#[cfg(test)]
static TEST_BCPACK_FAST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
fn bcpack_fast_on() -> bool {
    TEST_BCPACK_FAST.load(Ordering::Relaxed) > 0
}

/// The BCPack format's constant tables for the fast/fixed decoder
/// (`VICTORY_BCPACK_FAST=1`), parsed once for the process.
fn bcpack_fast_tables() -> Result<&'static bcpack_fast::Tables, HRESULT> {
    static TABLES: OnceLock<Result<bcpack_fast::Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_fast_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: fast BCPack requests fail: {why} (more at debug)");
            Err(E_NOTIMPL)
        }
        Err(_) => {
            tracing::debug!("dstorage: fast BCPack request failed: no tables");
            Err(E_NOTIMPL)
        }
    }
}

#[cfg(not(test))]
fn load_bcpack_fast_tables() -> Result<bcpack_fast::Tables, String> {
    bcpack_fast::Tables::builtin().map_err(|e| format!("the built-in BCPack tables: {e}"))
}

#[cfg(test)]
fn load_bcpack_fast_tables() -> Result<bcpack_fast::Tables, String> {
    let dir = BCPACK_DIR.get().ok_or("no folder set for the test tables")?;
    let bytes = std::fs::read(dir.join("tables.bin")).map_err(|e| e.to_string())?;
    bcpack_fast::Tables::parse(&bytes).map_err(|e| e.to_string())
}

/// The BCPack format's constant tables, parsed once for the process. If
/// they do not parse every BCPack request fails: one warning, then debug.
fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: BCPack requests fail: {why} (more at debug)");
            Err(E_NOTIMPL)
        }
        Err(_) => {
            tracing::debug!("dstorage: BCPack request failed: no tables");
            Err(E_NOTIMPL)
        }
    }
}

/// The tables VIctory ships with.
#[cfg(not(test))]
fn load_bcpack_tables() -> Result<Tables, String> {
    Tables::builtin().map_err(|e| format!("the built-in BCPack tables: {e}"))
}

/// Tests decode streams made against tables of their own, from this folder.
#[cfg(test)]
static BCPACK_DIR: OnceLock<std::path::PathBuf> = OnceLock::new();

#[cfg(test)]
fn use_bcpack_tables(dir: std::path::PathBuf) {
    let _ = BCPACK_DIR.set(dir);
}

#[cfg(test)]
fn load_bcpack_tables() -> Result<Tables, String> {
    let dir = BCPACK_DIR.get().ok_or("no folder set for the test tables")?;
    let bytes = std::fs::read(dir.join("tables.bin")).map_err(|e| e.to_string())?;
    Tables::parse(&bytes).map_err(|e| e.to_string())
}

/// A compressed request's source: borrowed from memory, or read from the
/// file.
fn read_source(request: &Request) -> Result<Held, HRESULT> {
    let size = request.source_size as usize;
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `size` bytes until completion.
        let bytes = unsafe { std::slice::from_raw_parts(request.source.cast(), size) };
        return Ok(Held::Borrowed(bytes));
    }
    let mut bytes = Scratch::for_read(size);
    read_into(request, &mut bytes)?;
    Ok(Held::Scratch(bytes))
}

/// A request's source bytes: the title's own memory, or a buffer.
enum Held {
    Borrowed(&'static [u8]),
    Scratch(Scratch),
}

impl std::ops::Deref for Held {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Held::Borrowed(bytes) => bytes,
            Held::Scratch(bytes) => bytes,
        }
    }
}

/// Buffers a worker keeps between requests (`VICTORY_DSTORAGE_BUFFERS=1`;
/// unset = off, identical to `rel/v2.1`). Ported from upstream
/// `5b7ce88b3` (mizzied) with RAM-peak bounding: a worker keeps up to
/// `SPARE_COUNT` buffers of at most `SPARE_MAX` bytes, zeroed before reuse,
/// within a shared global budget (`VICTORY_DSTORAGE_BUFFER_BUDGET`, default
/// 64 MiB when on; `0` for unbounded), tightened under tight host RAM and
/// drained back to the OS once a worker sits idle for 2 s.
struct Scratch {
    bytes: Vec<u8>,
    keep: bool,
}

const SPARE_COUNT: usize = 3;
const SPARE_MAX: usize = 16 << 20;

/// Cached available physical RAM on the host in bytes, refreshed at most once
/// every 250 ms via `GlobalMemoryStatusEx`.
fn avail_phys_bytes() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{
        GetTickCount64, GlobalMemoryStatusEx, MEMORYSTATUSEX,
    };
    const REFRESH_MS: u64 = 250;
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static CACHED: AtomicU64 = AtomicU64::new(u64::MAX);
    // SAFETY: plain tick query.
    let now = unsafe { GetTickCount64() };
    let last = LAST_MS.load(Ordering::Relaxed);
    let cached = CACHED.load(Ordering::Relaxed);
    if cached != u64::MAX && now.saturating_sub(last) < REFRESH_MS {
        return Some(cached);
    }
    // SAFETY: plain data filled by GlobalMemoryStatusEx.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: sized structure.
    if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
        let avail = m.ullAvailPhys.min(u64::MAX - 1);
        CACHED.store(avail, Ordering::Relaxed);
        LAST_MS.store(now, Ordering::Relaxed);
        Some(avail)
    } else {
        None
    }
}

/// Rounds a scratch allocation for reuse: power-of-two buckets up to 1 MiB,
/// then 1 MiB steps up to `SPARE_MAX` (avoids 2x slack on multi-MB chunks).
fn scratch_capacity(len: usize) -> usize {
    const MIB: usize = 1 << 20;
    if len <= MIB {
        len.next_power_of_two().clamp(64 << 10, MIB)
    } else {
        len.next_multiple_of(MIB).min(SPARE_MAX)
    }
}

/// Effective `(spare_budget_bytes, max_retained_buffer_bytes)` given configured
/// `budget` (`0` = unbounded) and host available physical RAM.
fn effective_spare_limits(budget: u64, avail_phys: Option<u64>) -> (u64, usize) {
    const GIB: u64 = 1 << 30;
    let cap = |limit: u64| if budget == 0 { 0 } else { budget.min(limit) };
    match avail_phys {
        Some(avail) if avail < GIB => (cap(24 << 20), 4 << 20),
        Some(avail) if avail < 2 * GIB => (cap(32 << 20), 8 << 20),
        _ => (budget, SPARE_MAX),
    }
}

/// Effective in-flight compressed staging cap when `VICTORY_DSTORAGE_BUFFERS=1`
/// and `VICTORY_DSTORAGE_STAGING_MB` is unset: keeps 256 MiB headroom when RAM
/// is comfortable and steps down to 64 / 32 MiB under tight RAM so several
/// large compressed chunks do not stack decode buffers simultaneously at peak.
fn effective_staging_limit(staging: u64, avail_phys: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    match avail_phys {
        Some(avail) if avail < GIB => staging.min(32 << 20),
        Some(avail) if avail < 2 * GIB => staging.min(64 << 20),
        _ => staging,
    }
}

/// The bytes all workers together keep in spare buffers
/// (`VICTORY_DSTORAGE_BUFFER_BUDGET`: megabytes, 64 unless set; `0`: no
/// bound).
fn spare_budget() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        let mb = std::env::var("VICTORY_DSTORAGE_BUFFER_BUDGET")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(64);
        tracing::info!(
            mb,
            "dstorage: spare buffers kept by the workers, all together, at most (VICTORY_DSTORAGE_BUFFER_BUDGET; 0: no bound)"
        );
        mb
    }) << 20
}

/// The bytes of spare buffers the workers keep now, and the buffers a
/// request made that were let go for the budget (for the log).
static KEPT: AtomicU64 = AtomicU64::new(0);
static LET_GO: AtomicU64 = AtomicU64::new(0);

/// Whether `more` bytes fit under `budget` beside `kept` (0: no bound).
fn within(kept: u64, more: u64, budget: u64) -> bool {
    budget == 0 || kept.saturating_add(more) <= budget
}

/// A spare buffer of `capacity` bytes may be kept if that leaves at most
/// `budget` bytes kept in all (0: no bound). True: it is counted as kept and
/// the caller keeps it; [`scratch_left`] is called when it leaves the spare
/// ones.
fn scratch_keep(kept: &AtomicU64, capacity: u64, budget: u64) -> bool {
    let mut now = kept.load(Ordering::Relaxed);
    loop {
        if !within(now, capacity, budget) {
            return false;
        }
        match kept.compare_exchange_weak(now, now + capacity, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(seen) => now = seen,
        }
    }
}

/// A spare buffer of `capacity` bytes that [`scratch_keep`] counted is not
/// kept any more (taken for a request, or dropped with its thread).
fn scratch_left(kept: &AtomicU64, capacity: u64) {
    kept.fetch_sub(capacity, Ordering::Relaxed);
}

/// A worker's spare buffers; those it still holds when its thread ends are
/// let go of in the count of the bytes kept.
struct Spares(Vec<Vec<u8>>);

impl Drop for Spares {
    fn drop(&mut self) {
        for b in &self.0 {
            scratch_left(&KEPT, b.capacity() as u64);
        }
    }
}

thread_local! {
    static SPARE: std::cell::RefCell<Spares> = const { std::cell::RefCell::new(Spares(Vec::new())) };
}

fn has_spares() -> bool {
    SPARE.with_borrow(|s| !s.0.is_empty())
}

fn drain_spares() {
    SPARE.with_borrow_mut(|s| {
        for b in s.0.drain(..) {
            scratch_left(&KEPT, b.capacity() as u64);
        }
    });
}

fn buffers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_DSTORAGE_BUFFERS").is_some_and(|v| v == "1");
        if on {
            let budget_mb = spare_budget() >> 20;
            tracing::info!(
                budget_mb,
                "dstorage: worker scratch buffer reuse on (VICTORY_DSTORAGE_BUFFERS=1)"
            );
        }
        on
    })
}

/// Proactively evicts oversized (`capacity > max_keep`) and over-budget
/// (`kept > budget`) buffers from a worker's TLS `SPARE` list so tightening
/// RAM pressure (`< 2 GiB` / `< 1 GiB`) never leaves stale multi-MB spares
/// locking out the shared scratch pool mid-stream.
fn evict_excess_spares(spare: &mut Vec<Vec<u8>>, kept: &AtomicU64, budget: u64, max_keep: usize) {
    let mut i = 0;
    while i < spare.len() {
        if spare[i].capacity() > max_keep {
            let b = spare.swap_remove(i);
            scratch_left(kept, b.capacity() as u64);
        } else {
            i += 1;
        }
    }
    if budget > 0 {
        while kept.load(Ordering::Relaxed) > budget && !spare.is_empty() {
            if let Some((idx, _)) = spare.iter().enumerate().max_by_key(|(_, b)| b.capacity()) {
                let b = spare.swap_remove(idx);
                scratch_left(kept, b.capacity() as u64);
            } else {
                break;
            }
        }
    }
}

impl Scratch {
    /// `len` zero bytes.
    fn zeroed(len: usize) -> Scratch {
        Self::acquire_with(len, buffers_on(), true)
    }

    /// `len` initialized bytes for callers (`read_source`) that immediately
    /// overwrite `0..len`: avoids redundant `memset(0)` on reused TLS spares.
    fn for_read(len: usize) -> Scratch {
        Self::acquire_with(len, buffers_on(), false)
    }

    #[cfg(test)]
    fn zeroed_with(len: usize, on: bool) -> Scratch {
        Self::acquire_with(len, on, true)
    }

    fn acquire_with(len: usize, on: bool, zero: bool) -> Scratch {
        if !on || len > SPARE_MAX {
            return Scratch {
                bytes: vec![0; len],
                keep: false,
            };
        }
        let (budget, max_keep) = effective_spare_limits(spare_budget(), avail_phys_bytes());
        let spare = SPARE.with_borrow_mut(|spare| {
            let spare = &mut spare.0;
            // Proactively trim stale oversized/over-budget TLS buffers first so
            // tight-RAM transitions immediately release excess `KEPT` bytes.
            evict_excess_spares(spare, &KEPT, budget, max_keep);
            let best = (0..spare.len())
                .filter(|&i| spare[i].capacity() >= len)
                .min_by_key(|&i| spare[i].capacity());
            best.map(|i| spare.swap_remove(i))
        });
        if let Some(bytes) = &spare {
            scratch_left(&KEPT, bytes.capacity() as u64);
        }
        let (bytes, keep) = if let Some(mut bytes) = spare {
            if zero {
                bytes.clear();
                bytes.resize(len, 0);
            } else if bytes.len() >= len {
                bytes.truncate(len);
            } else {
                bytes.resize(len, 0);
            }
            (bytes, true)
        } else {
            if len > max_keep {
                return Scratch {
                    bytes: vec![0; len],
                    keep: false,
                };
            }
            // Room for the next larger request too, without 2x slack above 1 MiB.
            let mut bytes = Vec::with_capacity(scratch_capacity(len).min(max_keep));
            bytes.resize(len, 0);
            (bytes, true)
        };
        Scratch { bytes, keep }
    }

    fn truncate(&mut self, len: usize) {
        self.bytes.truncate(len);
    }
}

impl std::ops::Deref for Scratch {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

impl std::ops::DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.bytes
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if self.keep {
            let bytes = std::mem::take(&mut self.bytes);
            let (budget, max_keep) = effective_spare_limits(spare_budget(), avail_phys_bytes());
            // A thread that is ending has nowhere to keep it: dropped.
            let _ = SPARE.try_with(|spare| {
                let mut spare = spare.borrow_mut();
                // Always trim stale oversized/over-budget buffers on this worker
                // before attempting `scratch_keep` (even when `bytes` itself
                // exceeds `max_keep`) so `KEPT` never stays locked above `budget`.
                evict_excess_spares(&mut spare.0, &KEPT, budget, max_keep);
                if bytes.capacity() > max_keep {
                    return;
                }
                if spare.0.len() < SPARE_COUNT && scratch_keep(&KEPT, bytes.capacity() as u64, budget) {
                    spare.0.push(bytes);
                } else if spare.0.len() < SPARE_COUNT {
                    let n = LET_GO.fetch_add(1, Ordering::Relaxed) + 1;
                    if n == 1 || n.is_power_of_two() {
                        tracing::info!(
                            let_go = n,
                            kept_mb = KEPT.load(Ordering::Relaxed) >> 20,
                            "dstorage: a spare buffer was let go: the workers' spare buffers are at their budget (VICTORY_DSTORAGE_BUFFER_BUDGET)"
                        );
                    }
                }
            });
        }
    }
}

/// Nanoseconds workers spent reading files, for the debug summary.
static READING: AtomicU64 = AtomicU64::new(0);

/// How often a read the host refuses is tried again (about 0.25 s in all).
const READ_RETRIES: u32 = 8;

/// Fills `out` (the source size) from the request's file or memory.
fn read_into(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    if request.source.is_null() {
        return Err(E_INVALIDARG);
    }
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len()` bytes until completion.
        out.copy_from_slice(unsafe { std::slice::from_raw_parts(request.source.cast(), out.len()) });
        return Ok(());
    }
    // SAFETY: a file object we created; held alive by HeldFile when steady.
    let files = &unsafe { &*request.source.cast::<Instance<File>>() }
        .state
        .files;
    let started = (!crate::fast::enabled() || tracing::enabled!(tracing::Level::DEBUG))
        .then(std::time::Instant::now);
    let (mut done, mut tries) = (0, 0);
    let result = loop {
        if done == out.len() {
            break Ok(());
        }
        let error = match files.read_at(&mut out[done..], request.offset + done as u64) {
            Ok(0) => break Err(END_OF_FILE),
            Ok(n) => {
                done += n;
                continue;
            }
            Err(error) => error,
        };
        // Title memory the GPU side guards again in the moment between our
        // opening it and the kernel's write fails the read (and a busy host
        // can refuse one): opened again and tried again, since the title
        // never learns of a failed read.
        tracing::warn!(
            %error,
            offset = request.offset,
            size = out.len(),
            done,
            tries,
            "dstorage: a read of the file failed"
        );
        if tries == READ_RETRIES {
            break Err(from_win32(&error));
        }
        std::thread::sleep(std::time::Duration::from_millis(1 << tries));
        tries += 1;
        victory_gpu::kernel_will_write(out.as_ptr() as usize + done, out.len() - done);
    };
    if let Some(started) = started {
        READING.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    result
}

/// Runs `fill` on the destination's first `len` bytes; `fill` returns how
/// many it produced. GPU-visible destinations are host memory like the
/// rest (GPU address = CPU address), so an address is written in place;
/// physical pages are too when they are consecutive pages of one
/// allocation, and otherwise go through a buffer.
fn into_destination(
    request: &Request,
    len: usize,
    mut fill: impl FnMut(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    if request.options & PAGE_DESTINATION == 0 {
        // Raw reads land through the kernel, which does not fault into the
        // GPU side's guard on title buffers; open them first, and until the
        // bytes are there.
        let writing = victory_gpu::kernel_writing(request.destination as usize, len);
        // SAFETY: the title's destination holds `destination_size` bytes, at
        // least `len`, and nothing else writes it until completion.
        let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
        let filled = fill(out).map(drop);
        drop(writing);
        // Again now that the bytes are there: a texture looked at in between
        // was uploaded without them (`xmem::pages_written`).
        if super::xmem::stream_notice() {
            victory_gpu::stream_memory_written(request.destination as usize, len, false);
        } else {
            victory_gpu::title_memory_written(request.destination as usize, len, false);
        }
        return filled;
    }
    let offset = (request.page_offset & 0xffff) as usize;
    let list = request.destination.cast();
    if crate::fast::enabled() {
        const STACK_PAGES: usize = 32;
        let count = (offset + len).div_ceil(PAGE);
        if count <= STACK_PAGES {
            let mut stack_pages = [0usize; STACK_PAGES];
            let pages = &mut stack_pages[..count];
            read_list_into(list, pages);
            if !super::xmem::pages_known(pages, offset, len) {
                let started = std::time::Instant::now();
                let mut known = false;
                while !known && started.elapsed().as_millis() < 1500 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    read_list_into(list, pages);
                    known = super::xmem::pages_known(pages, offset, len);
                }
                tracing::warn!(
                    ms = started.elapsed().as_millis() as u64,
                    known,
                    "dstorage: a destination's page list was not filled in yet"
                );
            }
            let mut stack_now = [0usize; STACK_PAGES];
            let now = &mut stack_now[..count];
            for _ in 0..3 {
                into_pages(pages, offset, len, &mut fill)?;
                read_list_into(list, now);
                if now == pages || !super::xmem::pages_known(now, offset, len) {
                    break;
                }
                tracing::warn!(
                    list = format_args!("{list:p}"),
                    offset,
                    len,
                    first = pages.first(),
                    first_now = now.first(),
                    "dstorage: a destination's page list changed during the write; written to its new pages too"
                );
                pages.copy_from_slice(now);
            }
            return Ok(());
        }
    }
    let mut pages = page_list(list, offset, len);
    // The title sees its destination through the pages its list names: if
    // it names others by the time the data is written, they get it as well.
    // (Said aloud: by the title's protocol a submitted request's list stays
    // as it is.)
    for _ in 0..3 {
        into_pages(&pages, offset, len, &mut fill)?;
        let now = read_list(list, offset, len);
        if now == pages || !super::xmem::pages_known(&now, offset, len) {
            break;
        }
        tracing::warn!(
            list = format_args!("{list:p}"),
            offset,
            len,
            first = pages.first(),
            first_now = now.first(),
            "dstorage: a destination's page list changed during the write; written to its new pages too"
        );
        pages = now;
    }
    Ok(())
}

/// Runs `fill` on `len` bytes of `pages`, from `offset` into the first.
fn into_pages(
    pages: &[usize],
    offset: usize,
    len: usize,
    mut fill: impl FnMut(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    // Consecutive pages of one allocation (the usual case): written in
    // place through one view.
    if let Some(mut window) = super::xmem::page_window(pages, offset, len) {
        let filled = fill(window.bytes()).map(drop);
        super::xmem::pages_written(pages, offset, len);
        return filled;
    }
    let mut data = Scratch::zeroed(len);
    let n = fill(&mut data)?;
    // A page the title has just made, or a view the host refuses for a moment (commit
    // or address space short while a load maps many at once), can come right a little
    // later: tried again before the request fails (`VICTORY_DSTORAGE_RETRIES`, default 12,
    // about 1.5 s in all).
    static RETRIES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let retries = *RETRIES.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_RETRIES").ok().and_then(|v| v.parse().ok()).unwrap_or(12)
    });
    let mut written = super::xmem::write_physical(pages, offset, &data[..n]);
    let mut tries = 0;
    while !written && tries < retries {
        std::thread::sleep(std::time::Duration::from_millis((2u64 << tries.min(6)).min(128)));
        tries += 1;
        written = super::xmem::write_physical(pages, offset, &data[..n]);
    }
    if written {
        super::xmem::pages_written(pages, offset, n);
        if tries > 0 {
            tracing::info!(offset, len, tries, "dstorage: a destination's physical pages written after a retry");
        }
        Ok(())
    } else {
        let known = super::xmem::pages_known(pages, offset, len);
        tracing::warn!(known, last_error = std::io::Error::last_os_error().raw_os_error(), "dstorage: retries used up");
        // Said aloud: the title never reads a request's result
        // (it only polls for completion), so a destination left unwritten
        // is a model or texture that silently holds whatever its pages
        // held before.
        tracing::warn!(
            offset,
            len,
            pages = pages.len(),
            "dstorage: a destination's physical pages could not be written (unknown page or a host failure); its request fails"
        );
        Err(E_INVALIDARG)
    }
}

/// Reads `out.len()` volatile page numbers from `list` into `out` without allocating.
#[inline]
fn read_list_into(list: *const usize, out: &mut [usize]) {
    for (i, slot) in out.iter_mut().enumerate() {
        // SAFETY: the title passes a page number per 64 KiB of destination.
        *slot = unsafe { list.add(i).read_volatile() };
    }
}

/// The page numbers `list` holds now, one per 64 KiB of destination.
fn read_list(list: *const usize, offset: usize, len: usize) -> Vec<usize> {
    (0..(offset + len).div_ceil(PAGE))
        // SAFETY: the title passes a page number per 64 KiB of
        // destination, which holds at least `len` bytes from `offset`;
        // it may be writing them.
        .map(|i| unsafe { list.add(i).read_volatile() })
        .collect()
}

/// The request's page numbers. A list is the part of the title's own page
/// table (one number per 64 KiB of its address range) that describes the
/// destination, filled in when the title submits the batch, so it is valid
/// here. It is only ever overwritten: an address the title unmapped keeps
/// the number of the page it had, which the title maps elsewhere soon after,
/// so a number the title owns says nothing about whether it is the right
/// one ([`half_submits`]). Page 0 does (an address never mapped yet): a list
/// with a page the title does not own is read again for a while, up to
/// 1.5 s; what it holds then is used as it is.
fn page_list(list: *const usize, offset: usize, len: usize) -> Vec<usize> {
    let mut pages = read_list(list, offset, len);
    if super::xmem::pages_known(&pages, offset, len) {
        return pages;
    }
    // Timed from here: what took long before was the lock on the page table
    // (which the title's mapping calls hold), not the list.
    let started = std::time::Instant::now();
    let mut known = false;
    while !known && started.elapsed().as_millis() < 1500 {
        std::thread::sleep(std::time::Duration::from_millis(1));
        pages = read_list(list, offset, len);
        known = super::xmem::pages_known(&pages, offset, len);
    }
    tracing::warn!(
        ms = started.elapsed().as_millis() as u64,
        known,
        "dstorage: a destination's page list was not filled in yet"
    );
    pages
}

/// Slots by the 2020 order, which the argument shapes at
/// the title's call sites match (0x18, 0x20, 0x30 and 0x40 are called).
/// Padded past them, so a later interface's method (`EnqueueSetEvent`)
/// logs instead of jumping through whatever follows the table.
static QUEUE_VTABLE: Methods<16> = Methods([
    query_instance::<Queue> as *const (),
    add_ref_instance::<Queue> as *const (),
    release::<Queue> as *const (),
    enqueue_request as *const (),   // 0x18
    enqueue_status as *const (),    // 0x20
    enqueue_signal as *const (),    // 0x28
    submit as *const (),            // 0x30
    cancel_with_tag as *const (),   // 0x38 (2020: cancel by tag)
    close as *const (),             // 0x40
    error_event as *const (),       // 0x48
    error_record as *const (),      // 0x50
    query_queue as *const (),       // 0x58
    enqueue_set_event as *const (), // 0x60 (X1: event)
    query1 as *const (),            // 0x68 (X2: Query1)
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod tests {
    use std::os::windows::ffi::OsStrExt;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::modules::xgameruntime::method;

    fn call<F: Copy>(object: *mut c_void, slot: usize) -> F {
        // SAFETY: every object here starts with the runtime header.
        method(unsafe { &*object.cast::<Object>() }, slot)
    }

    fn factory() -> *mut c_void {
        let mut factory = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&FACTORY, &mut factory), S_OK);
        factory
    }

    fn open(path: &std::path::Path) -> *mut c_void {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let open: extern "system" fn(*mut c_void, *const u16, *const Guid, Out) -> HRESULT =
            call(factory(), 0x20);
        let mut file = std::ptr::null_mut();
        assert_eq!(
            open(factory(), wide.as_ptr(), std::ptr::null(), &mut file),
            S_OK
        );
        file
    }

    fn status_array(capacity: u32) -> *mut c_void {
        let create: extern "system" fn(
            *mut c_void,
            u32,
            *const c_char,
            *const Guid,
            Out,
        ) -> HRESULT = call(factory(), 0x28);
        let mut array = std::ptr::null_mut();
        let name = c"test".as_ptr();
        assert_eq!(
            create(factory(), capacity, name, std::ptr::null(), &mut array),
            S_OK
        );
        array
    }

    fn new_queue(source_type: u64) -> *mut c_void {
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type,
            capacity: 0x80,
            priority: 0,
            name: c"test".as_ptr(),
            options: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        queue
    }

    fn request(
        options: u64,
        destination: *mut c_void,
        destination_size: usize,
        source: *const c_void,
        offset: u64,
        source_size: usize,
    ) -> Request {
        Request {
            options,
            destination,
            page_offset: 0,
            destination_size: destination_size as u32,
            source,
            offset,
            source_size: source_size as u32,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn enqueue(queue: *mut c_void, request: &Request) {
        let f: extern "system" fn(*mut c_void, *const Request) = call(queue, 0x18);
        f(queue, request);
    }

    fn enqueue_status(queue: *mut c_void, array: *mut c_void, index: u32) {
        let f: extern "system" fn(*mut c_void, *mut c_void, u32) = call(queue, 0x20);
        f(queue, array, index);
    }

    fn void(object: *mut c_void, slot: usize) {
        let f: extern "system" fn(*mut c_void) = call(object, slot);
        f(object);
    }

    fn result(array: *mut c_void, index: u32) -> HRESULT {
        let f: extern "system" fn(*mut c_void, u32) -> HRESULT = call(array, 0x20);
        f(array, index)
    }

    /// Polls as the title does, then returns the entry's result.
    fn wait(array: *mut c_void, index: u32) -> HRESULT {
        let done: extern "system" fn(*mut c_void, u32) -> bool = call(array, 0x18);
        let start = Instant::now();
        while !done(array, index) {
            assert!(start.elapsed() < Duration::from_secs(10), "never completed");
            std::thread::sleep(Duration::from_millis(1));
        }
        result(array, index)
    }

    fn file_with(bytes: &[u8]) -> (tempfile::TempDir, *mut c_void) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, bytes).unwrap();
        let file = open(&path);
        (dir, file)
    }

    fn pattern(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 7 + i / 251) as u8).collect()
    }

    #[test]
    fn request_layout_is_the_titles() {
        assert_eq!(size_of::<Request>(), 0x48);
        assert_eq!(std::mem::offset_of!(Request, destination_size), 0x18);
        assert_eq!(std::mem::offset_of!(Request, source), 0x20);
        assert_eq!(std::mem::offset_of!(Request, source_size), 0x30);
        assert_eq!(std::mem::offset_of!(Request, name), 0x40);
        assert_eq!(std::mem::offset_of!(QueueDesc, options), 0x18);
    }

    fn compress_zlib(plain: &[u8]) -> Vec<u8> {
        let mut buf = vec![0u8; zlib_rs::compress_bound(plain.len())];
        let (packed, rc) =
            zlib_rs::compress_slice(&mut buf, plain, zlib_rs::DeflateConfig::new(6));
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        packed.to_vec()
    }

    #[test]
    fn raw_and_zlib_reads_from_a_file() {
        let plain = pattern(300_000);
        let packed = compress_zlib(&plain);
        let mut contents = plain.clone();
        contents.extend_from_slice(&packed);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));

        let mut raw = vec![0u8; 1000];
        let mut inflated = vec![0u8; plain.len()];
        let at = |b: &mut Vec<u8>| b.as_mut_ptr().cast();
        enqueue(queue, &request(0, at(&mut raw), 1000, file, 5000, 1000));
        let offset = plain.len() as u64;
        let zlib = request(
            ZLIB,
            at(&mut inflated),
            plain.len(),
            file,
            offset,
            packed.len(),
        );
        enqueue(queue, &zlib);
        enqueue_status(queue, array, 0);
        assert_eq!(result(array, 0), E_PENDING, "pending until done");
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(raw, plain[5000..6000]);
        assert_eq!(inflated, plain);
        void(queue, 0x40);
    }

    #[test]
    fn memory_sources_inflate_too() {
        let plain = pattern(70_000);
        let packed = compress_zlib(&plain);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut out = vec![0u8; plain.len()];
        let options = ZLIB | MEMORY_SOURCE;
        let r = request(
            options,
            out.as_mut_ptr().cast(),
            out.len(),
            packed.as_ptr().cast(),
            0,
            packed.len(),
        );
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, plain);
    }

    #[test]
    fn statuses_complete_in_order_with_the_first_failure() {
        let contents = pattern(4096);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(3));
        // Requests in flight together run in any order, so none of them
        // shares a destination (failed ones leave theirs undefined).
        let mut buffers = [[0u8; 16]; 5];
        let [failed, failed_too, out, other, bcpack] = buffers.each_mut().map(|b| b.as_mut_ptr().cast());

        // Segment 0: a read past the end, then a bad stream; the first wins.
        enqueue(queue, &request(0, failed, 16, file, 4090, 16));
        enqueue(queue, &request(ZLIB, failed_too, 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        // Segment 1: two reads.
        enqueue(queue, &request(0, other, 16, file, 0, 16));
        enqueue(queue, &request(0, out, 16, file, 100, 16));
        enqueue_status(queue, array, 1);
        void(queue, 0x30);
        // Segment 2: a BCPack request (BC7) whose stream is empty fails.
        with_test_tables();
        enqueue(queue, &request(7 << 1, bcpack, 16, file, 0, 0));
        enqueue_status(queue, array, 2);
        void(queue, 0x30);

        assert_eq!(wait(array, 2), INVALID_DATA);
        assert_eq!(result(array, 0), END_OF_FILE);
        assert_eq!(result(array, 1), S_OK);
        assert_eq!(buffers[2], contents[100..116]);
        assert_eq!(buffers[3], contents[..16]);
    }

    #[test]
    fn half_a_queue_waits_for_the_submit() {
        use crate::modules::xmem;
        // Two pages the title owns: the one its list still names from
        // earlier, and the one it maps for this batch when it submits.
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let [stale, right] = pages;
        let plain = pattern(64);
        let mut list = [stale];
        let (queue, array) = (new_queue(1), status_array(1));
        // More than half of the queue's 128.
        for i in 0..100 {
            let mut r = request(
                PAGE_DESTINATION | MEMORY_SOURCE,
                list.as_mut_ptr().cast(),
                plain.len(),
                plain.as_ptr().cast(),
                0,
                plain.len(),
            );
            r.page_offset = i * 64;
            enqueue(queue, &r);
        }
        std::thread::sleep(Duration::from_millis(50));
        // SAFETY: our own list, which a worker may be reading.
        unsafe { std::ptr::write_volatile(list.as_mut_ptr(), right) };
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        let bytes = |page: usize| -> Vec<u8> {
            xmem::page_window(&[page], 0, 6400).unwrap().bytes().to_vec()
        };
        assert!(bytes(stale) == [0; 6400], "written to the page the list named before");
        assert!(bytes(right) == plain.repeat(100), "not written to the page the list names");
    }

    #[test]
    fn a_full_queue_submits_itself() {
        let (_dir, file) = file_with(&pattern(64));
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type: 0,
            capacity: 4,
            priority: 1,
            name: c"small".as_ptr(),
            options: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        let array = status_array(1);
        let mut outs = [[0u8; 16]; 4];
        for out in &mut outs[..2] {
            enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 8, 16));
        }
        enqueue_status(queue, array, 0);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(result(array, 0), E_PENDING, "three of four: not submitted");
        // One more than fits: would wait for good.
        for out in &mut outs[2..] {
            enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 8, 16));
        }
        assert_eq!(wait(array, 0), S_OK);
        void(queue, 0x40);
        assert!(outs[..2].iter().all(|out| out[..] == pattern(64)[8..24]));
    }

    #[test]
    fn a_list_that_changes_during_the_write_has_its_new_pages_written() {
        use crate::modules::xmem;
        let mut pages = [0usize; 4];
        let mut n = 4;
        assert_eq!(xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        // In place (consecutive pages) and through a buffer.
        for old in [[pages[0], pages[1]], [pages[1], pages[0]]] {
            let new = [pages[3], pages[2]];
            let mut list = old;
            let at = list.as_mut_ptr();
            let len = PAGE + 100;
            let r = request(PAGE_DESTINATION, at.cast(), len, std::ptr::null(), 0, len);
            let mut runs = 0;
            let written = into_destination(&r, len, |out| {
                runs += 1;
                out.fill(0xa5);
                // SAFETY: our own list.
                unsafe { at.cast::<[usize; 2]>().write_volatile(new) };
                Ok(out.len())
            });
            assert_eq!((written, runs), (Ok(()), 2));
            assert!(xmem::page_window(&new[..1], 0, PAGE).unwrap().bytes().iter().all(|&b| b == 0xa5));
            assert!(xmem::page_window(&new[1..], 0, 100).unwrap().bytes().iter().all(|&b| b == 0xa5));
            for page in new {
                xmem::page_window(&[page], 0, PAGE).unwrap().bytes().fill(0);
            }
        }
    }

    #[test]
    fn a_read_into_memory_guarded_for_a_moment_is_tried_again() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, PAGE_READONLY, VirtualAlloc, VirtualProtect,
        };
        let plain = pattern(3 * 4096);
        let (_dir, file) = file_with(&plain);
        // SAFETY: a fresh allocation; its middle page is read-only until the
        // thread opens it, as a guard of the GPU side's would be.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), plain.len(), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        assert_ne!(at, 0);
        let protect = move |to| {
            let mut old = 0;
            // SAFETY: as above.
            unsafe { VirtualProtect((at + 4096) as *const _, 4096, to, &mut old) }
        };
        assert_ne!(protect(PAGE_READONLY), 0);
        let opener = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            protect(PAGE_READWRITE)
        });
        let r = request(0, at as *mut c_void, plain.len(), file, 0, plain.len());
        assert_eq!(execute(&r, || {}), Ok(()));
        assert_ne!(opener.join().unwrap(), 0);
        // SAFETY: as above, all of it readable.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, plain.len()) }, plain);
    }

    /// What ways of reading a file give, at `VICTORY_BENCH_FILE` (a file of
    /// the title's, only read): 24 threads, requests of 48 KiB at random,
    /// first from places nobody read lately, then the same once more.
    /// `VICTORY_BENCH_FILE=... cargo test --release -p victory-hle --lib
    /// read_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "a benchmark"]
    fn read_bench() {
        const THREADS: usize = 24;
        const SIZE: usize = 48 << 10;
        const READS: usize = 12_000;
        let path = std::env::var("VICTORY_BENCH_FILE").expect("VICTORY_BENCH_FILE");
        let len = std::fs::metadata(&path).unwrap().len();
        let mut seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64 | 1;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..2 {
            for mode in [Io::One, Io::Handles, Io::Overlapped, Io::Direct] {
                let file = Files::open_for_test(&path, mode);
                let at: Vec<u64> = (0..READS).map(|_| (random() % (len - SIZE as u64)) & !15).collect();
                for pass in ["cold", "again"] {
                    let next = std::sync::atomic::AtomicUsize::new(0);
                    let busy = AtomicU64::new(0);
                    let start = Instant::now();
                    std::thread::scope(|s| {
                        for _ in 0..THREADS {
                            s.spawn(|| {
                                let mut out = vec![0u8; SIZE];
                                while let Some(&at) = at.get(next.fetch_add(1, Ordering::Relaxed)) {
                                    let began = Instant::now();
                                    let mut done = 0;
                                    while done < SIZE {
                                        done += file.read_at(&mut out[done..], at + done as u64).unwrap();
                                    }
                                    busy.fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
                                }
                            });
                        }
                    });
                    let took = start.elapsed().as_secs_f64();
                    println!(
                        "{round} {mode:?} {pass}: {:.0} MB/s, {:.2} ms a read",
                        (READS * SIZE) as f64 / took / 1e6,
                        busy.load(Ordering::Relaxed) as f64 / READS as f64 / 1e3
                    );
                }
            }
        }
    }

    /// Every way of reading a file gives its bytes, also past its end.
    #[test]
    fn every_way_of_reading_gives_the_same_bytes() {
        let plain = pattern(300_001);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, &plain).unwrap();
        for mode in [Io::One, Io::Handles, Io::Overlapped, Io::Direct] {
            let file = Files::open_for_test(path.to_str().unwrap(), mode);
            for (at, len) in [(0, 4096), (1, 100), (4095, 2), (8192, 200_000), (12_345, 250_000), (299_990, 11), (300_000, 1)] {
                let mut out = vec![0u8; len];
                let mut done = 0;
                while done < len {
                    let n = file.read_at(&mut out[done..], (at + done) as u64).unwrap();
                    assert_ne!(n, 0, "{mode:?} {at} {len}");
                    done += n;
                }
                assert!(out == plain[at..at + len], "{mode:?} {at} {len}");
            }
            let mut out = [0u8; 16];
            assert_eq!(file.read_at(&mut out, 299_999).unwrap(), 2, "{mode:?}");
            assert_eq!(file.read_at(&mut out, 300_001).unwrap(), 0, "{mode:?}");
            assert_eq!(file.read_at(&mut out, 400_000).unwrap(), 0, "{mode:?}");
        }
    }

    /// Lanes without workers: what `start` picks, and when statuses land.
    fn lanes(staging: u64) -> Lanes {
        Lanes {
            lanes: HashMap::new(),
            next_id: 0,
            next_seq: 0,
            staged: 0,
            staging,
            pressure_staging: false,
            starved: false,
            next: false,
            head_bypasses: 0,
            clock: [0; 3],
            now: 0,
            lane_now: [0; 3],
            done: Default::default(),
            refused: 0,
            bcpack: Default::default(),
            since: None,
            steady_workers: 0,
            burst_workers: 0,
            idle_workers: 0,
            decode_helpers: VecDeque::new(),
            mt_stats: (0, 0),
            finished_waiters: 0,
        }
    }

    fn read(lanes: &mut Lanes, id: u64, options: u64, size: u32) {
        let mut r = request(options, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0);
        (r.destination_size, r.source_size) = (size, size);
        let lane = lanes.lanes.get_mut(&id).unwrap();
        let note = Note::default();
        lane.unsubmitted.push(Command::Read(Read::new(r, note)));
    }

    #[test]
    fn priorities_share_by_bytes_about_tenfold() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 4096));
        l.lanes.insert(1, Lane::new(1, 4096));
        l.lanes.insert(2, Lane::new(2, 4096)); // real-time: as high
        for _ in 0..400 {
            for id in 0..3 {
                read(&mut l, id, 0, 4096);
            }
        }
        (0..3).for_each(|id| l.submit(id, false));
        let mut started = [0u32; 3];
        for _ in 0..330 {
            let job = l.start().unwrap();
            started[job.lane as usize] += 1;
            l.finish(job, Ok(()));
        }
        // Normal gets about a tenth of what high and real-time get together.
        assert_eq!(started[1] + started[2], 300, "{started:?}");
        assert_eq!(started[0], 30, "{started:?}");
        assert!(started[1].abs_diff(started[2]) <= 1, "{started:?}");
    }

    #[test]
    fn staging_bounds_compressed_bytes_in_flight() {
        let mut l = lanes(100);
        l.lanes.insert(0, Lane::new(0, 64));
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, 0, 1000); // raw: straight to its destination
        l.submit(0, false);
        let first = l.start().unwrap();
        assert!(l.start().is_none(), "60 + 60 > 100");
        l.finish(first, Ok(()));
        let second = l.start().unwrap();
        let raw = l.start().unwrap();
        assert_eq!((second.staging, raw.staging), (60, 0));
        // Alone, a request larger than the buffer still runs.
        read(&mut l, 0, ZLIB, 500);
        l.submit(0, false);
        assert!(l.start().is_none());
        l.finish(second, Ok(()));
        assert!(l.start().is_some());
    }

    #[test]
    fn a_status_waits_for_every_earlier_read() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(2).cast::<Instance<StatusArray>>();
        let status = |index| {
            add_ref_instance(array);
            Command::Status(Status { array, index, enqueued: 0 })
        };
        read(&mut l, 0, 0, 16);
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(0));
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(1));
        // SAFETY: an array we created.
        for entry in unsafe { &(*array).state.entries }.iter() {
            entry.store(E_PENDING, Ordering::Release);
        }
        l.submit(0, false);
        let [first, second, last] = std::array::from_fn(|_| l.start().unwrap());
        // The last read and the first finish; the second then fails.
        l.finish(last, Ok(()));
        l.finish(first, Ok(()));
        let results = || (result(array.cast(), 0), result(array.cast(), 1));
        assert_eq!(results(), (E_PENDING, E_PENDING));
        l.finish(second, Err(INVALID_DATA));
        assert_eq!(results(), (INVALID_DATA, S_OK));
    }

    #[test]
    fn zlib_then_bcpack() {
        with_test_tables();
        let packed = compress_zlib(&BC4_STREAM);
        let (_dir, file) = file_with(&packed);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        let options = ZLIB | 4 << 1;
        let mut r = request(options, out.as_mut_ptr().cast(), 16, file, 0, packed.len());
        r.intermediate_size = BC4_STREAM.len() as u32;
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    /// BCPack tables we made (uniform models; BC4 index pairs: low 3 bits,
    /// next 3 bits), in a folder kept for the test process.
    fn with_test_tables() {
        static DIR: OnceLock<()> = OnceLock::new();
        DIR.get_or_init(|| {
            let mut t = Vec::new();
            for m in 0..128 {
                let g = m / 16;
                for b in 0..9 {
                    let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
                    t.extend_from_slice(&f.to_le_bytes());
                }
            }
            t.extend([0; 256 + 64 + 256]);
            t.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4));
            t.resize(bcpack::TABLES_SIZE, 0);
            let dir = tempfile::tempdir().unwrap().keep();
            std::fs::write(dir.join("tables.bin"), t).unwrap();
            use_bcpack_tables(dir);
        });
    }

    /// Two BC4 blocks from the format's test encoder: endpoints 10, -3 with
    /// indices p -> p & 7, then the same block plus 1 everywhere.
    const BC4_STREAM: [u8; 88] = [
        0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 4, 4, 4, 4, 1, 1, 1, 1, 0x10, 0x10, 0x10, 0x10, 2, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 0x14, 5, 0x20, 0x68, 0xb0, 0xf8, 3, 3, 2, 2, 0x24, 0x24, 0x24,
        0x24, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 0x10, 0x10, 0x10, 0x10, 0, 0, 0, 0,
        0x20, 0x68, 0xb0, 0xf8, 0x24, 0x24, 0x24, 0x24, 0, 0, 0, 0, 0, 0, 0, 0,
    ];

    /// What `BC4_STREAM` unpacks to.
    fn bc4_blocks() -> [u8; 16] {
        let code = [0u64, 2, 3, 4, 5, 6, 7, 1];
        let block = |e0: u64, e1: u64, add: usize| {
            let bits = (0..16).fold(0, |a, p| a | code[(p + add) & 7] << (16 + 3 * p));
            (e0 | e1 << 8 | bits).to_le_bytes()
        };
        let mut out = [0; 16];
        out[..8].copy_from_slice(&block(138, 125, 0));
        out[8..].copy_from_slice(&block(139, 126, 1));
        out
    }

    #[test]
    fn bcpack_requests_unpack_into_the_destination() {
        with_test_tables();
        let mut contents = pattern(100);
        contents.extend_from_slice(&BC4_STREAM);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(queue, &request(4 << 1, out.as_mut_ptr().cast(), 16, file, 100, 88));
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    /// One synthetic BC2 block: zero predictor/residuals, explicit alpha 8,
    /// black endpoints and rank-zero colour indices (code 2 for every pixel).
    /// Encoded with uniform test models, independently of the built-in tables.
    /// Adapted from wish131400 (`b5327115a`), exercised under `VICTORY_BCPACK_FAST=1`.
    #[test]
    fn bc2_requests_support_file_memory_and_zlib_sources() {
        with_test_tables();
        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                TEST_BCPACK_FAST.fetch_sub(1, Ordering::Relaxed);
            }
        }
        TEST_BCPACK_FAST.fetch_add(1, Ordering::Relaxed);
        let _guard = Guard;
        let packed = [
            0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4,
            1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
            2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 4,
            4, 4, 4, 4, 5, 5, 1, 1, 4, 16, 4, 1, 1, 0, 0, 1,
            8, 1, 2, 2, 2, 2, 0, 0, 0, 0, 0, 1, 1, 2, 9, 2,
            3, 3, 2, 2, 5, 17, 5, 2, 2, 0, 0,
        ];
        let expected = [
            0x88u8, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0, 0, 0, 0, 0xaa, 0xaa, 0xaa, 0xaa,
        ];
        for memory in [false, true] {
            for zlib in [false, true] {
                let source = if zlib {
                    compress_zlib(&packed)
                } else {
                    packed.to_vec()
                };
                let (_dir, file) = file_with(&source);
                let (queue, array) = (new_queue(u64::from(memory)), status_array(1));
                let mut out = [0xa5u8; 16];
                let options = (2 << 1)
                    | if memory { MEMORY_SOURCE } else { 0 }
                    | if zlib { ZLIB } else { 0 };
                let origin = if memory { source.as_ptr().cast() } else { file };
                let mut r = request(
                    options,
                    out.as_mut_ptr().cast(),
                    out.len(),
                    origin,
                    0,
                    source.len(),
                );
                r.intermediate_size = packed.len() as u32;
                enqueue(queue, &r);
                enqueue_status(queue, array, 0);
                void(queue, 0x30);
                assert_eq!(wait(array, 0), S_OK, "memory={memory} zlib={zlib}");
                assert_eq!(out, expected, "memory={memory} zlib={zlib}");
            }
        }
    }

    #[test]
    fn bcpack_fast_matches_baseline_on_bc4_stream() {
        with_test_tables();
        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                TEST_BCPACK_FAST.fetch_sub(1, Ordering::Relaxed);
            }
        }
        TEST_BCPACK_FAST.fetch_add(1, Ordering::Relaxed);
        let _guard = Guard;
        let mut contents = pattern(100);
        contents.extend_from_slice(&BC4_STREAM);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(queue, &request(4 << 1, out.as_mut_ptr().cast(), 16, file, 100, 88));
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    #[test]
    fn mt_worker_counts_scale_within_half_cores_and_never_below_base() {
        // 4c/8t: steady 4, burst 4 (half = 4)
        assert_eq!(mt_worker_counts(8, 4, None), (4, 4));
        // 6c/12t: steady 4, burst 6 (half = 6, never below today's 4)
        assert_eq!(mt_worker_counts(12, 4, None), (4, 6));
        // 8c/16t (9800X3D): steady 4, burst 8 (half = 8)
        assert_eq!(mt_worker_counts(16, 4, None), (4, 8));
        // 12c/24t: steady 4, burst 12 (half = 12)
        assert_eq!(mt_worker_counts(24, 4, None), (4, 12));
        // 16c/32t: steady 4, burst 16 (half = 16)
        assert_eq!(mt_worker_counts(32, 4, None), (4, 16));
        // 32c/64t: capped at 16
        assert_eq!(mt_worker_counts(64, 4, None), (4, 16));
        // Explicit cap respects steady floor and half-core bound
        assert_eq!(mt_worker_counts(16, 4, Some(6)), (4, 6));
        assert_eq!(mt_worker_counts(16, 4, Some(2)), (4, 4));
        assert_eq!(mt_worker_counts(16, 4, Some(12)), (4, 8));
    }

    #[test]
    fn allow_worker_ramps_burst_workers_progressively_and_during_load() {
        let mut l = lanes(STAGING);
        l.steady_workers = 4;
        l.burst_workers = 8;
        // Steady workers 0..4 always allowed.
        for w in 0..4 {
            assert!(l.allow_worker(w, 1, false));
        }
        // During gameplay (loading = false), burst workers 4..8 ramp at 2, 4, 6, 8 waiting.
        assert!(!l.allow_worker(4, 1, false));
        assert!(l.allow_worker(4, 2, false));
        assert!(!l.allow_worker(5, 3, false));
        assert!(l.allow_worker(5, 4, false));
        assert!(!l.allow_worker(7, 7, false));
        assert!(l.allow_worker(7, 8, false));
        // During initial world load (loading = true), all burst workers engage on any backlog.
        for w in 4..8 {
            assert!(l.allow_worker(w, 1, true));
            assert!(!l.allow_worker(w, 0, true));
        }
        // Unset mode (steady == burst == 4): all workers allowed unconditionally.
        l.steady_workers = 4;
        l.burst_workers = 4;
        for w in 0..4 {
            assert!(l.allow_worker(w, 0, false));
        }
    }

    #[test]
    fn dstorage_mt_defaults_off_and_decodes_bc4_identically() {
        assert!(!dstorage_mt_on());
        with_test_tables();
        struct Guard(bool);
        impl Drop for Guard {
            fn drop(&mut self) {
                TEST_DSTORAGE_MT.store(self.0, Ordering::Relaxed);
            }
        }
        let _guard = Guard(TEST_DSTORAGE_MT.swap(true, Ordering::Relaxed));
        let mut contents = pattern(100);
        contents.extend_from_slice(&BC4_STREAM);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(queue, &request(4 << 1, out.as_mut_ptr().cast(), 16, file, 100, 88));
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    #[test]
    fn a_closed_queue_completes_nothing() {
        let (_dir, file) = file_with(&pattern(64));
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        void(queue, 0x40);
        void(queue, 0x30);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(result(array, 0), E_PENDING);
        assert_eq!(out, [0; 16]);
    }

    #[test]
    fn physical_page_destinations() {
        use crate::modules::xmem;
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()),
            1
        );
        // Where the title would see them: a reservation of 64 KiB pages.
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(
            xmem::XMemMapPhysicalPages(mapped, 2, pages.as_ptr()),
            mapped
        );

        let plain = pattern(100);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            pages.as_mut_ptr().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        r.page_offset = (PAGE - 40) as u64; // across the page boundary
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        // SAFETY: both pages are mapped read-write.
        let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>().add(PAGE - 40), 100) };
        assert_eq!(seen, plain);
    }
    #[test]
    fn zlib_into_pages_in_place_and_across_allocations() {
        use crate::modules::xmem;
        let allocate = |n: usize| {
            let (mut pages, mut given) = (vec![0usize; n], n);
            assert_eq!(
                xmem::XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
                1
            );
            pages
        };
        let (a, b) = (allocate(3), allocate(1));
        let plain = pattern(2 * PAGE + 100);
        let packed = compress_zlib(&plain);
        // One allocation's pages in order (one window), then pages of two
        // (through a buffer), both from 50 bytes into the first.
        let mut destinations = [a.clone(), vec![a[0], a[1], b[0]]];
        let (queue, array) = (new_queue(1), status_array(1));
        for pages in &mut destinations {
            let mut r = request(
                ZLIB | PAGE_DESTINATION | MEMORY_SOURCE,
                pages.as_mut_ptr().cast(),
                plain.len(),
                packed.as_ptr().cast(),
                0,
                packed.len(),
            );
            r.page_offset = 50;
            enqueue(queue, &r);
        }
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        for pages in &destinations {
            let mapped = xmem::XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                0x2000 | 0x2040_0000, // reserve, 64 KiB pages
                0,
                0x04,
            );
            assert!(!mapped.is_null());
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, pages.as_ptr()),
                mapped
            );
            // SAFETY: all three pages are mapped read-write.
            let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), 3 * PAGE) };
            assert!(seen[..50].iter().all(|&b| b == 0));
            assert_eq!(seen[50..50 + plain.len()], plain);
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, std::ptr::null()),
                mapped
            );
        }
        assert_eq!(xmem::XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(xmem::XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn zlib_inflate_handles_short_exact_empty_and_bad_streams() {
        let plain = pattern(65_537);
        let packed = compress_zlib(&plain);

        // Exact fit.
        let mut exact = vec![0u8; plain.len()];
        assert_eq!(inflate(&packed, &mut exact), Ok(plain.len()));
        assert_eq!(exact, plain);

        // Short stream into a larger buffer passes and returns bytes written;
        // guard bytes outside the slice passed to `inflate` stay untouched.
        let mut larger = vec![0xAA; plain.len() + 64];
        assert_eq!(
            inflate(&packed, &mut larger[..plain.len() + 32]),
            Ok(plain.len())
        );
        assert_eq!(&larger[..plain.len()], &plain[..]);
        assert!(larger[plain.len() + 32..].iter().all(|&b| b == 0xAA));

        // Empty valid stream passes for empty or non-empty destinations.
        let empty = compress_zlib(&[]);
        assert_eq!(inflate(&empty, &mut []), Ok(0));
        let mut scratch = [0x55u8; 4];
        assert_eq!(inflate(&empty, &mut scratch), Ok(0));

        // Oversized stream (destination too small, including empty) fails.
        let mut small = vec![0u8; plain.len() - 1];
        assert_eq!(inflate(&packed, &mut small), Err(INVALID_DATA));
        assert_eq!(inflate(&packed, &mut []), Err(INVALID_DATA));

        // Truncated stream (missing trailer or payload bytes) fails.
        let mut out = vec![0u8; plain.len()];
        assert_eq!(
            inflate(&packed[..packed.len() - 1], &mut out),
            Err(INVALID_DATA)
        );
        assert_eq!(
            inflate(&packed[..packed.len() / 2], &mut out),
            Err(INVALID_DATA)
        );
        assert_eq!(inflate(&[], &mut out), Err(INVALID_DATA));

        // Corrupt Adler-32 trailer fails.
        let mut bad_adler = packed.clone();
        *bad_adler.last_mut().unwrap() ^= 1;
        assert_eq!(inflate(&bad_adler, &mut out), Err(INVALID_DATA));

        // Corrupt header/payload fails, and subsequent valid inflate on the
        // same thread still succeeds (verifies thread-local state reset).
        let mut bad_body = packed.clone();
        bad_body[2] ^= 0xFF;
        assert_eq!(inflate(&bad_body, &mut out), Err(INVALID_DATA));
        assert_eq!(inflate(&packed, &mut out), Ok(plain.len()));
        assert_eq!(out, plain);
    }

    /// A D3D12 fence of ours, as the title's device makes it.
    fn d3d12_fence() -> usize {
        type CreateFence = extern "system" fn(usize, u64, u32, *const [u8; 16], *mut usize) -> HRESULT;
        let mut device = std::ptr::null();
        let version = victory_gpu::device::CHECKED_VERSION;
        assert_eq!(victory_gpu::device::create(std::ptr::null(), &version, &victory_gpu::device::IID, &mut device), S_OK);
        let device = device as usize;
        // ID3D12Fence.
        let iid = victory_gpu::object::guid(0x0a753dcf, 0xc4d8, 0x4b91, [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76]);
        let mut fence = 0;
        assert_eq!(com::<CreateFence>(device, 0x120)(device, 0, 0, &iid, &mut fence), S_OK);
        fence
    }

    fn completed(fence: usize) -> u64 {
        com::<extern "system" fn(usize) -> u64>(fence, 0x40)(fence)
    }

    /// The tables reach past every slot a title is known to call, so a
    /// newer method logs instead of jumping through what follows them.
    #[test]
    fn method_tables_are_padded() {
        assert!(QUEUE_VTABLE.0.len() >= 16);
        assert!(FILE_VTABLE.0.len() >= 12);
        assert!(STATUS_VTABLE.0.len() >= 8);
        let queue = new_queue(1);
        let set_event: extern "system" fn(*mut c_void, *mut c_void) -> HRESULT = call(queue, 0x60);
        assert_eq!(set_event(queue, std::ptr::null_mut()), E_NOTIMPL);
        void(queue, 0x40);
    }

    /// EnqueueSignal sets the fence once every request enqueued before it is
    /// done, in queue order, and closes the failure window as a status
    /// entry does.
    #[test]
    fn a_signal_is_set_once_the_reads_before_it_are_done() {
        let data = pattern(64);
        let (_dir, file) = file_with(&data);
        let fence = d3d12_fence();
        let (queue, array) = (new_queue(0), status_array(1));
        let signal: extern "system" fn(*mut c_void, usize, u64) = call(queue, 0x28);
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 0, 16));
        // Past the end of the file: fails.
        let mut bad = [0u8; 16];
        enqueue(queue, &request(0, bad.as_mut_ptr().cast(), 16, file, 1 << 20, 16));
        signal(queue, fence, 5);
        enqueue_status(queue, array, 0);
        assert_eq!(completed(fence), 0, "not before the submit");
        void(queue, 0x30);
        let start = Instant::now();
        while completed(fence) < 5 {
            assert!(start.elapsed() < Duration::from_secs(10), "never signalled");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(out, data[..16]);
        // The failure was before the fence: not this entry's.
        assert_eq!(wait(array, 0), S_OK);
        void(queue, 0x40);
        com::<extern "system" fn(usize) -> u32>(fence, 0x10)(fence);
    }

    /// GetErrorEvent, RetrieveErrorRecord and Query answer through their
    /// real signatures.
    #[test]
    fn errors_are_reported_and_the_queue_described() {
        let data = pattern(64);
        let (_dir, file) = file_with(&data);
        let (queue, array) = (new_queue(0), status_array(1));
        let event: extern "system" fn(*mut c_void) -> *mut c_void = call(queue, 0x48);
        let record: extern "system" fn(*mut c_void, *mut [u32; 8]) = call(queue, 0x50);
        let query: extern "system" fn(*mut c_void, *mut QueueInfo) = call(queue, 0x58);
        let handle = event(queue);
        assert!(!handle.is_null());
        assert_eq!(event(queue), handle, "the queue's one event");
        // SAFETY (below): our event.
        let set = || unsafe { windows_sys::Win32::System::Threading::WaitForSingleObject(handle, 0) } == 0;
        assert!(!set());
        let mut r = [0xffff_ffff_u32; 8];
        record(queue, &mut r);
        assert_eq!((r[0], r[2], r[3] as i32), (0, 0, -1), "no failure");

        let mut info: QueueInfo = unsafe { std::mem::zeroed() };
        enqueue(queue, &request(0, std::ptr::null_mut(), 16, file, 1 << 20, 16));
        query(queue, &mut info);
        assert_eq!((info.source_type, info.capacity), (0, 0x80));
        assert_eq!(text(info.name), "test");
        assert_eq!(info.empty_slots, 0x80 - 2);

        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        let failed = wait(array, 0);
        assert!(failed < 0);
        assert!(set(), "set at the failure");
        record(queue, &mut r);
        assert_eq!((r[0], r[2] as i32, r[3]), (1, failed, 0));
        assert!(!set(), "reset by the retrieve");
        record(queue, &mut r);
        assert_eq!(r[0], 0);
        void(queue, 0x40);
        assert!(event(queue).is_null(), "closed");
    }

    /// The legacy CreateQueue (factory 0x18) takes the description without
    /// options; QueryInterface answers for IUnknown and nulls `*out`
    /// otherwise, and so does DStorageGetFactory for an unknown id.
    #[test]
    fn the_legacy_queue_creation_and_query_interface() {
        let data = pattern(64);
        let (_dir, file) = file_with(&data);
        let create: extern "system" fn(*mut c_void, *const u8, *const Guid, Out) -> HRESULT = call(factory(), 0x18);
        // DSTORAGE_QUEUE_DESC: source type, capacity, priority, name.
        let mut desc = [0u8; 0x18];
        desc[8..10].copy_from_slice(&64u16.to_le_bytes());
        desc[16..].copy_from_slice(&(c"old".as_ptr() as usize).to_le_bytes());
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), desc.as_ptr(), std::ptr::null(), &mut queue), S_OK);
        let array = status_array(1);
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, data[..16]);

        type Query = extern "system" fn(*mut c_void, *const Guid, Out) -> HRESULT;
        let other = Guid::new(1, 2, 3, [4; 8]);
        for object in [factory(), queue, array] {
            let mut found = std::ptr::null_mut();
            assert_eq!(call::<Query>(object, 0)(object, &IUNKNOWN, &mut found), S_OK);
            assert_eq!(found, object);
            let mut found = object;
            assert_eq!(call::<Query>(object, 0)(object, &other, &mut found), E_NOINTERFACE);
            assert!(found.is_null());
        }
        let mut found = factory();
        assert_eq!(call::<Query>(found, 0)(found, &FACTORY, &mut found), S_OK);
        assert_eq!(found, factory());
        let mut f = factory();
        assert_eq!(DStorageGetFactory(&other, &mut f), E_NOINTERFACE);
        assert!(f.is_null());
        void(queue, 0x40);
        void(queue, 0x10); // the reference QueryInterface took
    }

    /// The streaming line of the last-submissions file.
    #[test]
    fn requests_in_flight_in_one_line() {
        assert_eq!(in_flight_line(3, 5, 3 << 20), "8 requests in flight (3 running, 5 waiting to start), 3.0 MB staged");
        assert_eq!(in_flight_line(0, 0, 0), "0 requests in flight (0 running, 0 waiting to start), 0.0 MB staged");
    }

    // --- Tests for VICTORY_DSTORAGE_BUFFERS (5b7ce88b3, mizzied) ---

    #[test]
    fn spare_buffers_are_kept_within_the_budget() {
        assert!(within(0, 100, 0), "no budget: no bound");
        assert!(within(900, 100, 1000));
        assert!(!within(901, 100, 1000));
        assert!(!within(u64::MAX, 100, 1000), "no wraparound");
        let kept = AtomicU64::new(10);
        let budget = 260;
        assert!(scratch_keep(&kept, 100, budget));
        assert!(scratch_keep(&kept, 100, budget));
        assert!(!scratch_keep(&kept, 100, budget), "a third does not fit");
        assert_eq!(kept.load(Ordering::Relaxed), 210, "and is not counted");
        scratch_left(&kept, 100);
        assert!(scratch_keep(&kept, 100, budget), "room again");
        assert!(scratch_keep(&kept, 1 << 40, 0), "no budget, no bound");
        scratch_left(&kept, 1 << 40);
        scratch_left(&kept, 200);
        assert_eq!(kept.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn a_spare_buffer_is_reused_zeroed_and_counted_while_kept() {
        let spare = || SPARE.with_borrow(|s| s.0.len());
        std::thread::spawn(move || {
            // Disabled path never retains a buffer.
            let off = Scratch::zeroed_with(100_000, false);
            assert!(!off.keep);
            drop(off);
            assert_eq!(spare(), 0);

            let mut first = Scratch::zeroed_with(100_000, true);
            first.fill(0xAB);
            let at = first.as_ptr();
            let capacity = first.bytes.capacity();
            drop(first);
            assert_eq!(spare(), 1, "kept");
            assert!(KEPT.load(Ordering::Relaxed) >= capacity as u64, "and counted");
            let second = Scratch::zeroed_with(90_000, true);
            assert_eq!(second.as_ptr(), at, "the same memory");
            assert_eq!(second.len(), 90_000);
            assert!(second.iter().all(|&b| b == 0), "zeroed again");
            assert_eq!(spare(), 0, "in use, not spare");
            drop(second);
            // Larger than any spare one: another buffer, and both are kept.
            let big = Scratch::zeroed_with(capacity + 1, true);
            assert!(big.iter().all(|&b| b == 0));
            drop(big);
            assert_eq!(spare(), 2);
            // Past the most a worker keeps: made and let go, never kept.
            let huge = Scratch::zeroed_with(SPARE_MAX + 1, true);
            assert!(!huge.keep);
            drop(huge);
            assert_eq!(spare(), 2);
        })
        .join()
        .expect("the worker");
    }

    #[test]
    fn a_worker_keeps_three_spare_buffers_at_most() {
        std::thread::spawn(|| {
            let held: Vec<Scratch> = (0..SPARE_COUNT + 2)
                .map(|_| Scratch::zeroed_with(70_000, true))
                .collect();
            drop(held);
            assert_eq!(SPARE.with_borrow(|s| s.0.len()), SPARE_COUNT);
        })
        .join()
        .expect("the worker");
    }

    // --- Tests for VICTORY_DSTORAGE_STEADY (69f82ff09, 4d601719c, edb0b5c91, 2ef1a7ea4, 3825c0a, pacing) ---

    fn new_steady_queue(source_type: u64, capacity: u16, options: u64) -> *mut c_void {
        let desc = QueueDesc {
            source_type,
            capacity,
            priority: 0,
            name: c"steady".as_ptr(),
            options,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(new_queue_with(desc, std::ptr::null(), &mut queue, true), S_OK);
        queue
    }

    #[test]
    fn a_file_another_handle_writes_and_may_delete_is_opened_again() {
        use std::os::windows::fs::{FileExt, OpenOptionsExt};
        use windows_sys::Win32::Foundation::{GENERIC_READ, GENERIC_WRITE};
        use windows_sys::Win32::Storage::FileSystem::{
            DELETE, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
        };
        let every = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("archive.bin");
        std::fs::write(&path, pattern(8192)).unwrap();
        let _writer = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .access_mode(GENERIC_READ | GENERIC_WRITE | DELETE)
            .share_mode(every)
            .open(&path)
            .unwrap();
        let first = std::fs::OpenOptions::new().read(true).share_mode(every).open(&path).unwrap();
        assert!(reopen_with(&first, 0, false).is_none(), "stock share_read fails beside writer");
        let again = reopen_with(&first, 0, true).expect("steady reopen succeeds beside writer");
        let mut out = [0u8; 16];
        assert_eq!(again.seek_read(&mut out, 100).unwrap(), 16);
        assert_eq!(out[..], pattern(8192)[100..116]);
    }

    #[test]
    fn queued_reads_keep_the_file_open_until_completion() {
        let contents = pattern(64);
        let (dir, file) = file_with(&contents);
        let (queue, array) = (new_steady_queue(0, 0x80, AUTO_SUBMIT_DISABLED), status_array(1));
        let mut buffers = [[0u8; 16]; 2];
        for (i, out) in buffers.iter_mut().enumerate() {
            enqueue(
                queue,
                &request(
                    0,
                    out.as_mut_ptr().cast(),
                    out.len(),
                    file,
                    (i * out.len()) as u64,
                    out.len(),
                ),
            );
        }
        enqueue_status(queue, array, 0);
        // Both queued reads retain the file reference.
        assert_eq!(release(file.cast::<Instance<File>>()), 2);

        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        std::fs::remove_file(dir.path().join("data.bin")).unwrap();
        assert_eq!(buffers[0], contents[..16]);
        assert_eq!(buffers[1], contents[16..32]);
        assert_eq!(release(queue.cast::<Instance<Queue>>()), 0);
        assert_eq!(release(array.cast::<Instance<StatusArray>>()), 0);
    }

    #[test]
    fn closing_a_queue_releases_unsubmitted_file_reads() {
        let (dir, file) = file_with(&pattern(64));
        let queue = new_steady_queue(0, 0x80, AUTO_SUBMIT_DISABLED);
        let mut out = [0u8; 16];
        enqueue(
            queue,
            &request(0, out.as_mut_ptr().cast(), out.len(), file, 0, out.len()),
        );
        assert_eq!(release(file.cast::<Instance<File>>()), 1);

        void(queue, 0x40);
        std::fs::remove_file(dir.path().join("data.bin")).unwrap();
        assert_eq!(out, [0; 16]);
        assert_eq!(release(queue.cast::<Instance<Queue>>()), 0);
    }

    #[test]
    fn read_into_rejects_a_null_source() {
        let mut out = [0u8; 1];
        for options in [0, MEMORY_SOURCE] {
            let r = request(options, out.as_mut_ptr().cast(), 1, std::ptr::null(), 0, 1);
            assert_eq!(read_into(&r, &mut out), Err(E_INVALIDARG));
        }
    }

    #[test]
    fn a_failed_request_is_in_the_full_error_record() {
        assert_eq!(size_of::<ErrorRecord>(), 656);
        assert_eq!(std::mem::offset_of!(ErrorRecord, failure_count), 0);
        assert_eq!(std::mem::offset_of!(ErrorRecord, hresult), 8);
        assert_eq!(std::mem::offset_of!(ErrorRecord, command_type), 12);
        assert_eq!(std::mem::offset_of!(ErrorRecord, options), 16);
        assert_eq!(std::mem::offset_of!(ErrorRecord, destination), 24);
        assert_eq!(std::mem::offset_of!(ErrorRecord, destination_size), 32);
        assert_eq!(std::mem::offset_of!(ErrorRecord, filename), 36);
        assert_eq!(std::mem::offset_of!(ErrorRecord, file_offset), 560);
        assert_eq!(std::mem::offset_of!(ErrorRecord, source), 568);
        assert_eq!(std::mem::offset_of!(ErrorRecord, source_size), 576);
        assert_eq!(std::mem::offset_of!(ErrorRecord, tag), 584);
        assert_eq!(std::mem::offset_of!(ErrorRecord, name), 592);

        let contents = pattern(4096);
        let (dir, file) = file_with(&contents);
        let (queue, array) = (new_steady_queue(0, 0x80, AUTO_SUBMIT_DISABLED), status_array(2));
        let get_event: extern "system" fn(*mut c_void) -> HANDLE = call(queue, 0x48);
        let retrieve_fn: extern "system" fn(*mut c_void, *mut ErrorRecord) = call(queue, 0x50);
        let event = get_event(queue);
        assert!(!event.is_null());
        let signaled = || unsafe { windows_sys::Win32::System::Threading::WaitForSingleObject(event, 0) == 0 };

        let mut buffers = [[0u8; 16]; 3];
        let [past_end, bad_stream, fine] = buffers.each_mut().map(|b| b.as_mut_ptr().cast());
        let mut past = request(0, past_end, 16, file, 4090, 16);
        past.tag = 0x1234;
        past.name = c"past the end".as_ptr();
        enqueue(queue, &request(0, fine, 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert!(!signaled(), "nothing failed yet");

        enqueue(queue, &past);
        enqueue(queue, &request(ZLIB, bad_stream, 16, file, 0, 16));
        enqueue_status(queue, array, 1);
        void(queue, 0x30);
        assert_eq!(wait(array, 1), END_OF_FILE);
        assert!(signaled());

        let mut bytes = [0xa5u8; size_of::<ErrorRecord>()];
        retrieve_fn(queue, bytes.as_mut_ptr().cast());
        let record = unsafe { bytes.as_ptr().cast::<ErrorRecord>().read_unaligned() };
        assert_eq!(record.failure_count, 2);
        assert_eq!((record.hresult, record.command_type), (END_OF_FILE, COMMAND_REQUEST));
        assert_eq!(record.options, 0);
        assert_eq!(record.destination, past_end);
        assert_eq!((record.destination_size, record.source_size), (16, 16));
        assert_eq!((record.file_offset, record.tag), (4090, 0x1234));
        assert!(record.source.is_null());
        let len = record.filename.iter().position(|&c| c == 0).unwrap();
        let path = String::from_utf16(&record.filename[..len]).unwrap();
        assert_eq!(std::path::Path::new(&path), dir.path().join("data.bin"));
        let name = CStr::from_bytes_until_nul(&record.name).unwrap();
        assert_eq!(name, c"past the end");

        assert!(!signaled(), "reset after retrieve");
        retrieve_fn(queue, bytes.as_mut_ptr().cast());
        let record = unsafe { bytes.as_ptr().cast::<ErrorRecord>().read_unaligned() };
        assert_eq!((record.failure_count, record.command_type, record.hresult), (0, COMMAND_NONE, 0));
        void(queue, 0x40);
        assert_eq!(release(queue.cast::<Instance<Queue>>()), 0);
        assert_eq!(release(array.cast::<Instance<StatusArray>>()), 0);
        assert_eq!(release(file.cast::<Instance<File>>()), 0);
    }

    #[test]
    fn steady_queue_auto_submits_and_handles_event_and_query1() {
        let data = pattern(64);
        let (_dir, file) = file_with(&data);
        // options = 0 enables auto-submit at half capacity (4 / 2 = 2).
        let queue = new_steady_queue(0, 4, 0);
        let set_event_fn: extern "system" fn(*mut c_void, HANDLE) -> HRESULT = call(queue, 0x60);
        let query1_fn: extern "system" fn(*mut c_void, *mut u8) -> HRESULT = call(queue, 0x68);
        let ev = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!ev.is_null());

        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 0, 16));
        let mut info1 = [0u8; 0x28];
        assert_eq!(query1_fn(queue, info1.as_mut_ptr()), S_OK);
        let empty = u16::from_le_bytes(info1[0x20..0x22].try_into().unwrap());
        let until = u16::from_le_bytes(info1[0x22..0x24].try_into().unwrap());
        assert_eq!((empty, until), (2, 1));

        // Second command reaches half capacity (2) -> auto-submits without explicit Submit!
        assert_eq!(set_event_fn(queue, ev), S_OK);
        let waited = unsafe { windows_sys::Win32::System::Threading::WaitForSingleObject(ev, 5000) };
        assert_eq!(waited, 0, "event set after auto-submit");
        assert_eq!(out, data[..16]);

        unsafe { windows_sys::Win32::Foundation::CloseHandle(ev) };
        void(queue, 0x40);
        assert_eq!(release(queue.cast::<Instance<Queue>>()), 0);
        assert_eq!(release(file.cast::<Instance<File>>()), 0);
    }

    #[test]
    fn staging_next_defaults_off() {
        assert!(!staging_next_for(None));
        assert!(!staging_next_for(Some("")));
        assert!(!staging_next_for(Some("0")));
        assert!(staging_next_for(Some("1")));
        assert!(staging_next_for(Some(" 1 ")));
    }

    #[test]
    fn staging_next_starts_fitting_lane_past_full_head() {
        let mut l = lanes(100);
        l.lanes.insert(0, Lane::new(1, 64)); // high priority (cost 1)
        l.lanes.insert(1, Lane::new(0, 64)); // normal priority (cost 10)
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, ZLIB, 80); // does not fit beside 60 (60+80 > 100)
        read(&mut l, 1, ZLIB, 10); // advances class 1 clock to 100
        read(&mut l, 1, ZLIB, 30); // fits beside 60 (60+30 <= 100)
        l.submit(0, false);
        l.submit(1, false);
        let warmup = l.start().unwrap();
        assert_eq!(warmup.lane, 1);
        l.finish(warmup, Ok(()));
        // Now class 2 clock (0) < class 1 clock (100), so lane 0 leads.
        let first = l.start().unwrap();
        assert_eq!(first.lane, 0);
        // Class 2 clock (60) < class 1 clock (100), head (80) does not fit.
        assert!(l.start().is_none(), "without staging_next, blocked head stops all lanes");
        l.next = true;
        let second = l.start().unwrap();
        assert_eq!(second.lane, 1, "with staging_next, fitting lane runs past blocked head");
        assert!(l.starved);
        l.finish(first, Ok(()));
        l.finish(second, Ok(()));
        let third = l.start().unwrap();
        assert_eq!(third.lane, 0);
        l.finish(third, Ok(()));
    }

    #[test]
    fn wait_written_wakes_when_status_lands() {
        let array = status_array(1).cast::<Instance<StatusArray>>();
        // SAFETY: an array we created.
        unsafe { &(*array).state.entries[0] }.store(E_PENDING, Ordering::Release);
        let arr_addr = array as usize;
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(1));
            let ptr = arr_addr as Array;
            // SAFETY: still alive until join.
            unsafe { &(*ptr).state.entries[0] }.store(S_OK, Ordering::Release);
            wake_pollers();
        });
        assert!(wait_written(array, 0, 50_000));
        t.join().unwrap();
        assert_eq!(release(array), 0);
    }

    #[test]
    fn scratch_capacity_rounds_cleanly() {
        assert_eq!(scratch_capacity(1), 64 << 10);
        assert_eq!(scratch_capacity(64 << 10), 64 << 10);
        assert_eq!(scratch_capacity(100_000), 128 << 10);
        assert_eq!(scratch_capacity(1 << 20), 1 << 20);
        assert_eq!(scratch_capacity((1 << 20) + 1), 2 << 20);
        assert_eq!(scratch_capacity((9 << 20) + 100), 10 << 20);
        assert_eq!(scratch_capacity(SPARE_MAX), SPARE_MAX);
    }

    #[test]
    fn effective_spare_limits_tightens_under_ram_pressure() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(effective_spare_limits(64 * MIB, None), (64 * MIB, SPARE_MAX));
        assert_eq!(effective_spare_limits(64 * MIB, Some(4 * GIB)), (64 * MIB, SPARE_MAX));
        assert_eq!(effective_spare_limits(64 * MIB, Some(1500 * MIB)), (32 * MIB, 8 << 20));
        assert_eq!(effective_spare_limits(64 * MIB, Some(512 * MIB)), (24 * MIB, 4 << 20));
        // Smaller explicit budget is never raised; 0 stays unbounded.
        assert_eq!(effective_spare_limits(8 * MIB, Some(512 * MIB)), (8 * MIB, 4 << 20));
        assert_eq!(effective_spare_limits(0, Some(512 * MIB)), (0, 4 << 20));
    }

    #[test]
    fn evict_excess_spares_prevents_scratch_pool_lockout_under_pressure() {
        const MIB: usize = 1 << 20;
        let kept = AtomicU64::new(0);
        let mut spares: Vec<Vec<u8>> = Vec::new();
        // Simulate pre-existing spares accumulated while RAM > 2 GiB (10 + 8 + 4 = 22 MiB).
        for mb in [10, 8, 4] {
            let v = Vec::with_capacity(mb * MIB);
            assert!(scratch_keep(&kept, v.capacity() as u64, 64 * MIB as u64));
            spares.push(v);
        }
        assert_eq!(kept.load(Ordering::Relaxed), 22 * MIB as u64);
        // Simulate RAM tightening to < 1 GiB (budget 16 MiB, max_keep 4 MiB):
        // oversized 10 MiB and 8 MiB spares must be evicted immediately, dropping
        // KEPT from 22 MiB down to 4 MiB so new 2-4 MiB spares keep reusing!
        evict_excess_spares(&mut spares, &kept, 16 * MIB as u64, 4 * MIB);
        assert_eq!(spares.len(), 1);
        assert_eq!(spares[0].capacity(), 4 * MIB);
        assert_eq!(kept.load(Ordering::Relaxed), 4 * MIB as u64);
        assert!(scratch_keep(&kept, (4 * MIB) as u64, 16 * MIB as u64));
        // Also verify over-budget eviction even when individual capacities <= max_keep.
        let mut s2: Vec<Vec<u8>> = vec![
            Vec::with_capacity(4 * MIB),
            Vec::with_capacity(4 * MIB),
            Vec::with_capacity(4 * MIB),
        ];
        let k2 = AtomicU64::new((12 * MIB) as u64);
        evict_excess_spares(&mut s2, &k2, (8 * MIB) as u64, 4 * MIB);
        assert_eq!(s2.len(), 2);
        assert_eq!(k2.load(Ordering::Relaxed), (8 * MIB) as u64);
    }

    #[test]
    fn scratch_for_read_reuses_buffer_without_rezeroing() {
        std::thread::spawn(|| {
            drain_spares();
            let mut s1 = Scratch::acquire_with(128 << 10, true, false);
            s1[0] = 0xAB;
            s1[100] = 0xCD;
            let ptr1 = s1.as_ptr();
            drop(s1);
            // Re-acquiring via `for_read` (`zero = false`) reuses the same
            // backing allocation without re-zeroing its bytes.
            let s2 = Scratch::acquire_with(64 << 10, true, false);
            assert_eq!(s2.as_ptr(), ptr1);
            assert_eq!(s2.len(), 64 << 10);
            assert_eq!(s2[0], 0xAB);
            assert_eq!(s2[100], 0xCD);
            drop(s2);
            // Re-acquiring via `zeroed` (`zero = true`) still zeroes cleanly.
            let s3 = Scratch::acquire_with(64 << 10, true, true);
            assert_eq!(s3[0], 0);
            assert_eq!(s3[100], 0);
            drop(s3);
            drain_spares();
        })
        .join()
        .expect("the worker");
    }

    #[test]
    fn effective_staging_limit_tightens_under_ram_pressure() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(effective_staging_limit(256 * MIB, None), 256 * MIB);
        assert_eq!(effective_staging_limit(256 * MIB, Some(3 * GIB)), 256 * MIB);
        assert_eq!(effective_staging_limit(256 * MIB, Some(1500 * MIB)), 64 * MIB);
        assert_eq!(effective_staging_limit(256 * MIB, Some(800 * MIB)), 32 * MIB);
        assert_eq!(effective_staging_limit(16 * MIB, Some(800 * MIB)), 16 * MIB);
    }

    #[test]
    fn drain_spares_releases_kept_bytes_back_to_zero() {
        std::thread::spawn(|| {
            let before = KEPT.load(Ordering::Relaxed);
            let s = Scratch::zeroed_with(128 << 10, true);
            let cap = s.bytes.capacity() as u64;
            drop(s);
            assert!(has_spares());
            assert!(KEPT.load(Ordering::Relaxed) >= before + cap);
            drain_spares();
            assert!(!has_spares());
            assert_eq!(KEPT.load(Ordering::Relaxed), before);
        })
        .join()
        .expect("the worker");
    }

    #[test]
    fn tight_staging_64mb_bypasses_blocked_head_without_starving_oversized_chunk() {
        const MIB: u64 = 1 << 20;
        // Automatic bypass policy for tight staging (Mode 16's 64 MiB or pressure staging).
        assert!(staging_bypass_for(None, Some(64), false));
        assert!(staging_bypass_for(None, Some(128), false));
        assert!(!staging_bypass_for(None, Some(256), false));
        assert!(staging_bypass_for(None, None, true));
        assert!(!staging_bypass_for(None, None, false));
        assert!(!staging_bypass_for(Some("0"), Some(64), true));
        assert!(staging_bypass_for(Some("1"), Some(256), false));

        // Simulate Mode 16 64 MiB staging during a cutscene burst:
        // - Lane 0 (high priority): 40 MiB running + 72 MiB oversized (> 64 MiB) head chunk.
        // - Lane 1 (normal priority): 12 x 4 MiB compressed texture reads.
        // - Lane 2 (low priority): uncompressed (`options = 0`, staging = 0) reads.
        let mut l = lanes(64 * MIB);
        l.next = true;
        l.lanes.insert(0, Lane::new(1, 64)); // high priority (class 2, cost 1)
        l.lanes.insert(1, Lane::new(0, 64)); // normal priority (class 1, cost 10)
        l.lanes.insert(2, Lane::new(-1, 64)); // low priority (class 0, cost 100)
        read(&mut l, 0, ZLIB, (40 * MIB) as u32);
        read(&mut l, 0, ZLIB, (72 * MIB) as u32); // oversized > 64 MiB chunk
        for _ in 0..12 {
            read(&mut l, 1, ZLIB, (4 * MIB) as u32);
        }
        for _ in 0..3 {
            read(&mut l, 2, 0, (2 * MIB) as u32); // uncompressed: staging == 0
        }
        for id in 0..3 {
            l.submit(id, false);
        }
        // Advance lower-priority classes' virtual clocks so lane 0 (class 2)
        // leads first, lane 1 (class 1) is next in fitting order, and lane 2
        // (class 0, uncompressed) trails behind lane 1 until compressed
        // bypasses yield.
        l.clock = [1000 * MIB, 100 * MIB, 0];

        // Start leading 40 MiB chunk on lane 0 (class 2 leads at clock 0).
        let first = l.start().expect("first 40 MiB chunk starts");
        assert_eq!(first.lane, 0);
        assert_eq!(l.staged, 40 * MIB);

        // Next head on lane 0 is 72 MiB (doesn't fit beside 40 MiB).
        // Small 4 MiB compressed texture reads on lane 1 bypass cleanly while keeping staged <= 64 MiB.
        let mut bypassed_compressed = Vec::new();
        for _ in 0..MAX_HEAD_BYPASSES {
            if l.staged + 4 * MIB > 64 * MIB {
                // Finish one 4 MiB bypass to keep rolling without draining lane 0's 40 MiB job.
                let done = bypassed_compressed.remove(0);
                l.finish(done, Ok(()));
            }
            let j = l.start().expect("fitting texture lane must bypass blocked head");
            assert_eq!(j.lane, 1);
            assert!(l.staged <= 64 * MIB, "peak compressed staging must stay <= 64 MiB");
            bypassed_compressed.push(j);
        }
        assert_eq!(l.head_bypasses, MAX_HEAD_BYPASSES);

        // Once MAX_HEAD_BYPASSES is reached, uncompressed (`staging == 0`) reads STILL bypass
        // without delaying drain, while additional compressed bypasses pause to let staged drain!
        let raw_job = l.start().expect("zero-staging uncompressed read must bypass even while draining");
        assert_eq!(raw_job.lane, 2);
        assert_eq!(raw_job.staging, 0);
        l.finish(raw_job, Ok(()));
        // Finish the remaining 2 raw reads too.
        for _ in 0..2 {
            let j = l.start().expect("remaining zero-staging reads bypass");
            assert_eq!(j.lane, 2);
            l.finish(j, Ok(()));
        }
        // Now only compressed reads remain on lane 1 -> pauses so lane 0's oversized head never starves!
        assert!(
            l.start().is_none(),
            "compressed bypasses must yield after MAX_HEAD_BYPASSES so oversized head drains and launches"
        );

        // Finish all in-flight jobs -> staged drops to 0 -> 72 MiB oversized head launches immediately!
        l.finish(first, Ok(()));
        for j in bypassed_compressed {
            l.finish(j, Ok(()));
        }
        assert_eq!(l.staged, 0);
        assert_eq!(l.head_bypasses, 0);
        let huge = l.start().expect("oversized > 64 MiB chunk must launch once staged drains to 0");
        assert_eq!(huge.lane, 0);
        assert_eq!(huge.staging, 72 * MIB);
        l.finish(huge, Ok(()));
    }
}
