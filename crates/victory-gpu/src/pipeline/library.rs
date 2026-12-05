//! Compiled host pipelines kept on disk, and the title pipelines worth
//! starting early (decision 0007, "Pipeline cache").
//!
//! 1. Every host pipeline goes into the host's pipeline library, named by
//!    a hash of all that its host description holds (the translated
//!    shaders' code, which changes when a translation does, our root
//!    signature, the graphics state). The library is saved under the cache
//!    folder; the host refuses a library of another adapter or driver, and
//!    an entry whose description differs, so neither is ever used.
//! 2. The title pipelines a run drew or dispatched with are listed by a key
//!    known when the title creates them (their shader containers and
//!    graphics state); the next run hands those to the workers at
//!    creation, during loading.
//!
//! Library calls overlap: the host documents the library as safe to use
//! from several threads ("The pipeline library is thread-safe to use, and
//! will internally synchronize as necessary", `CreatePipelineLibrary`,
//! Thread Safety), with one exception kept here: two loads of the same
//! pipeline are made one after the other ([`same_name`]). Under one lock of
//! ours for every call, the eight workers made pipelines one at a time:
//! 87 to 96 of 110 looks at each worker found it waiting for that lock
//! (run 49), and an earlier run's 2,300 pipelines, all in the library, were
//! still being loaded 46 s into the opening cutscene.
//! `VICTORY_LIBRARY_LOCK=1`: one call at a time, as before.
//!
//! The library's file is mapped, not read into memory ([`Blob`]): the host
//! keeps pointing into the bytes it was made from for as long as it lives,
//! and read into a buffer they were 1,352 MB of the process's own memory
//! for the whole run (run 60), all of it in physical memory. Mapped, the
//! pages are the file's: only those the host reads are in memory, and the
//! system can drop them without writing them anywhere. A save writes the
//! new library through a mapping of the new file in the same way (a buffer
//! of the library's size was made, filled and written out at each save).
//! `VICTORY_LIBRARY_MAP=0`: read and written through buffers, as before.
//!
//! The mapped file's handle stays open for as long as the mapping lives
//! ([`holds`]). A save renames the new library over the file this run has
//! mapped, and with the handle closed Windows then gives up the old file's
//! contents: every page of the mapping that is not in memory at that
//! moment, or leaves memory later (the trim below, or Windows taking pages
//! back), reads as zeros from then on. The host's library reads such pages
//! as stored pipelines; the driver, handed a pipeline of zeros, removes the
//! device with DXGI_ERROR_DRIVER_INTERNAL_ERROR (runs 72, 73 and 82, each
//! within 5 ms of the first library call after a save and a trim; and the
//! library run 77 saved from such pages was refused by run 78). Measured
//! with a 64 MB file written past the system's cache, mapped and replaced:
//! 16,352 of 16,384 pages read zeros with the handle closed, none with it
//! open (the test below). `VICTORY_LIBRARY_HANDLE=0`: closed, as before.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{HSTRING, Interface, PCWSTR};

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps the pipeline library and the early list in `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    DIR.get_or_init(|| {
        if super::shutdown_deadlines() != (0, 0) || tmp_sweep() {
            remove_stale_staging(&dir, std::process::id(), pid_may_be_live);
        }
        dir
    });
}

/// `VICTORY_LIBRARY_TMP_SWEEP=1`: the abandoned `host-pipelines.bin.<pid>.tmp`
/// files of saves cut off (a process ended mid-save: 1 GB each) are removed at
/// the library's load also with both shutdown deadlines at 0; with a deadline
/// on (the default) they are anyway.
fn tmp_sweep() -> bool {
    std::env::var_os("VICTORY_LIBRARY_TMP_SWEEP").is_some_and(|v| v == "1")
}

/// The folder the library is kept in.
pub(super) fn folder() -> Option<PathBuf> {
    DIR.get().cloned()
}

/// Host pipelines created, loaded from the library, and title pipelines
/// started at creation, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);
pub(crate) static EARLY: AtomicU64 = AtomicU64::new(0);
/// For the memory lines: the bytes of the library's file, kept in memory
/// while the library lives, and the bytes the last save wrote (a buffer of
/// that size is made, filled and written every time pipelines were added,
/// at most every 20 s).
pub(crate) static BLOB: AtomicU64 = AtomicU64::new(0);
pub(crate) static SAVED: AtomicU64 = AtomicU64::new(0);
static DEFERRED_STORES: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_LIBRARY_STORE_DEFER=1` (unset: off): when a background
/// `host-pipelines.bin` save holds `library.saving.write()` (1-4 s while
/// serialising >1 GB), workers that finish compiling a new PSO defer
/// `StorePipeline` to a bounded queue and return `Ok(pso)` immediately
/// instead of stalling on the write lock; `save()` also drops the write lock
/// before `replace_library()` and drains deferred stores before and after
/// serialising.
#[cfg(test)]
fn defer_store_for(env: Option<&std::ffi::OsStr>) -> bool {
    env.is_some_and(|v| v == "1")
}

fn defer_store_for_with_rt(env: Option<&std::ffi::OsStr>, hw_rt_perf: bool) -> bool {
    match env {
        Some(v) => v == "1",
        None => hw_rt_perf,
    }
}

fn defer_store() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = defer_store_for_with_rt(
            std::env::var_os("VICTORY_LIBRARY_STORE_DEFER").as_deref(),
            crate::hwrt::perf_on(),
        );
        if on {
            tracing::info!("non-blocking deferred pipeline library stores enabled");
        }
        on
    })
}

const PENDING_STORE_CAP: usize = 4096;

struct PendingStore {
    wide: HSTRING,
    pso: ID3D12PipelineState,
    guarded: bool,
}

// SAFETY: D3D12 pipeline state objects are free-threaded; HSTRING is Send.
unsafe impl Send for PendingStore {}

static PENDING_STORES: Mutex<Vec<PendingStore>> = Mutex::new(Vec::new());
static SAVE_IO: Mutex<()> = Mutex::new(());

fn store_into_library(library: &Library, wide: &HSTRING, pso: &ID3D12PipelineState, guarded: bool) {
    // SAFETY: a live pipeline; a name already stored (a description that
    // differs) is refused, which leaves the library as it was.
    if unsafe { library.library.StorePipeline(PCWSTR(wide.as_ptr()), pso) }.is_ok() {
        library.added.fetch_add(1, Ordering::Relaxed);
        if guarded {
            GUARDED_STORED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Attempts an immediate store under `lock.try_read()`; if a writer holds
/// `lock`, enqueues `item` in `pending` (up to `cap`) and returns `false`
/// without blocking.
fn try_store_or_defer<T>(
    lock: &RwLock<()>,
    pending: &Mutex<Vec<T>>,
    cap: usize,
    item: T,
    store: impl FnOnce(T),
) -> bool {
    match lock.try_read() {
        Ok(_guard) => {
            store(item);
            true
        }
        Err(std::sync::TryLockError::Poisoned(e)) => {
            let _guard = e.into_inner();
            store(item);
            true
        }
        Err(std::sync::TryLockError::WouldBlock) => {
            let mut q = pending.lock().unwrap_or_else(|e| e.into_inner());
            if q.len() < cap {
                q.push(item);
            }
            false
        }
    }
}

fn drain_pending_stores(library: &Library) {
    let items: Vec<PendingStore> = {
        let mut q = PENDING_STORES.lock().unwrap_or_else(|e| e.into_inner());
        if q.is_empty() {
            return;
        }
        std::mem::take(&mut *q)
    };
    let _all = one_call();
    let _stores = library.saving.read().unwrap_or_else(|e| e.into_inner());
    for item in items {
        store_into_library(library, &item.wide, &item.pso, item.guarded);
    }
}

/// Library open outcome for startup/health summaries:
/// 0 = not opened yet, 1 = loaded from disk, 2 = new empty library,
/// 3 = existing file rejected (started empty), 4 = unavailable/disabled.
static STATUS: AtomicU8 = AtomicU8::new(0);

pub(crate) fn status_label() -> &'static str {
    match STATUS.load(Ordering::Relaxed) {
        1 => "loaded",
        2 => "new_empty",
        3 => "rejected_empty",
        4 => "unavailable",
        _ => "pending",
    }
}

/// Whether the library's file is mapped ([`Blob`]) and saved through a
/// mapping. On by default; `VICTORY_LIBRARY_MAP=0` uses buffers, as before.
fn mapped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_MAP").is_none_or(|v| v != "0"))
}

/// Whether the mapped library file's handle is kept open while it is
/// mapped (see the module's notes: without it a save in the same run turns
/// the mapping's pages into zeros as they leave memory). On by default;
/// `VICTORY_LIBRARY_HANDLE=0` closes it after mapping, as before.
fn holds() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_HANDLE").is_none_or(|v| v != "0"))
}

/// A whole file mapped into memory: read-only (the library's file) or
/// writable (the file a save fills). Unmapped when dropped.
struct Mapped {
    at: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    /// The file, for a mapping made by [`Mapped::open`] ([`holds`]): open
    /// until after the view is unmapped, so that the file a rename took
    /// the name from keeps its contents for the view.
    _file: Option<std::fs::File>,
}

impl Mapped {
    /// Maps `file` (`len` bytes, not zero) for reading, or for reading and
    /// writing.
    fn map(file: &std::fs::File, len: usize, write: bool) -> Option<Mapped> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MapViewOfFile, PAGE_READONLY, PAGE_READWRITE,
        };
        if len == 0 {
            return None;
        }
        // SAFETY: a file we hold open; the view keeps the file's pages
        // after the mapping object and the file are closed.
        let at = unsafe {
            let mapping = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                if write { PAGE_READWRITE } else { PAGE_READONLY },
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return None;
            }
            let at = MapViewOfFile(mapping, if write { FILE_MAP_WRITE } else { FILE_MAP_READ }, 0, 0, 0);
            CloseHandle(mapping);
            at
        };
        (!at.Value.is_null()).then_some(Mapped { at, len, _file: None })
    }

    /// The file at `path`, mapped for reading; `None` if it is not there,
    /// is empty or cannot be mapped.
    fn open(path: &std::path::Path) -> Option<Mapped> {
        Mapped::open_holding(path, holds())
    }

    /// As [`Mapped::open`]; `hold` says whether the file stays open with
    /// the mapping.
    fn open_holding(path: &std::path::Path, hold: bool) -> Option<Mapped> {
        // Opened as the standard library opens a file to read: others may
        // read, write, rename and delete it meanwhile, so a save still
        // renames the new library over this one.
        let file = std::fs::File::open(path).ok()?;
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        let mut mapped = Mapped::map(&file, len, false)?;
        if hold {
            mapped._file = Some(file);
        }
        Some(mapped)
    }

    /// Sizes the staging file and maps it for writing.
    fn create(file: &std::fs::File, len: usize) -> Option<Mapped> {
        file.set_len(len as u64).ok()?;
        Mapped::map(file, len, true)
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the view holds `len` readable bytes until dropped.
        unsafe { std::slice::from_raw_parts(self.at.Value.cast(), self.len) }
    }

    /// Only for a view made by [`Mapped::create`].
    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: a writable view of `len` bytes, ours alone.
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: our view.
        unsafe { windows_sys::Win32::System::Memory::UnmapViewOfFile(self.at) };
    }
}

/// The bytes a library is made from: the host reads them for as long as
/// the library lives, so they are kept beside it.
enum Blob {
    /// No file (an empty library).
    None,
    /// The file read into memory (`VICTORY_LIBRARY_MAP=0`, tests, or a file
    /// that could not be mapped).
    Held(Vec<u8>),
    /// The file itself, mapped.
    Mapped(Mapped),
}

impl Blob {
    /// The library file in `dir`: a library a save left beside it
    /// (`next_file`) takes its place first. When `VICTORY_HW_RT_FAST_LOAD` is
    /// active under `VICTORY_HW_RT=1`, uses an RT-isolated library file and
    /// skips loading it if its stamp does not match the current translator +
    /// RT shader-cache key (Darner `34b0ba7`, avoids 8x slow cold compiles).
    fn of(dir: &std::path::Path) -> Blob {
        let (lib_file, next_file, stamp_file) = library_files();
        let path = dir.join(lib_file);
        let next = dir.join(next_file);
        if next.exists() && std::fs::rename(&next, &path).is_err() {
            tracing::warn!("the host pipeline library saved last could not take the old one's place");
        }
        if let Some(stamp) = stamp_file {
            let expected = crate::shader_cache::build_key_hex();
            if !stamp_matches(&dir.join(stamp), &expected) {
                if path.exists() {
                    tracing::info!(
                        file = lib_file,
                        "RT host pipeline library stamp changed: starting an empty library"
                    );
                }
                return Blob::None;
            }
        }
        if mapped()
            && let Some(file) = Mapped::open(&path)
        {
            return Blob::Mapped(file);
        }
        match std::fs::read(&path) {
            Ok(bytes) if !bytes.is_empty() => Blob::Held(bytes),
            _ => Blob::None,
        }
    }

    fn bytes(&self) -> &[u8] {
        match self {
            Blob::None => &[],
            Blob::Held(bytes) => bytes,
            Blob::Mapped(file) => file.bytes(),
        }
    }
}

/// The mapped library file's view (address, bytes; 0: not mapped), when a
/// pipeline was last loaded from the library (`crate::host::now_ms`), and
/// whether the view's pages were let go since ([`trim`]).
static VIEW: [std::sync::atomic::AtomicUsize; 2] = [const { std::sync::atomic::AtomicUsize::new(0) }; 2];
static LOADED_AT: AtomicU64 = AtomicU64::new(0);
static TRIMMED: AtomicBool = AtomicBool::new(false);
/// The bytes of the view let go so far, for the memory line.
pub(crate) static TRIMMED_BYTES: AtomicU64 = AtomicU64::new(0);
/// When the view's pages were last let go (`crate::host::now_ms`), and how
/// often and when a save of this run last renamed a new library over the
/// mapped file: for [`removal_note`].
static TRIMMED_AT: AtomicU64 = AtomicU64::new(0);
static REPLACED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The library calls running now: thread, what (load, make, store,
/// serialise), the pipeline, and since when (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, &'static str, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    /// Whether the pipeline this thread makes has static samplers that keep
    /// it out of the library ([`with_static_samplers`]).
    static STATIC_SAMPLERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether it has static samplers and is in the library by the guard
    /// ([`with_guarded_samplers`]): counted apart.
    static GUARDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Static-sampler pipelines loaded from and stored in the library by the
/// guard, and those the guard kept out (a sampler with no primed line).
pub(crate) static GUARDED_LOADED: AtomicU64 = AtomicU64::new(0);
pub(crate) static GUARDED_STORED: AtomicU64 = AtomicU64::new(0);
pub(crate) static GUARDED_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// The pipelines this thread makes while the guard lives have static
/// samplers that keep them out of the library (`samplers`): they are made,
/// never loaded from or stored in it.
///
/// Why: the card's driver (NVIDIA, 4070 SUPER) keeps static samplers in a
/// table of its own and puts their places in that table into the compiled
/// pipeline. A pipeline loaded from the library in another process keeps the
/// places of the process that stored it; where that process made other
/// static samplers first, they are other samplers. Measured
/// (`examples/lut3d_probe.rs`): a pipeline whose root signature has a point,
/// a linear and a trilinear sampler, stored, then loaded in a process that
/// made ten other static samplers before its own, sampled a 3D table
/// through the linear one unfiltered (every result a table entry); made in
/// that process instead, filtered. In the title, PS_CompositeNMB loaded so
/// read its colour-grading tables unfiltered: posterized light in steps of
/// 0.44 stops with green and magenta fringes (2026-11-26 runs; made in the
/// run, the image was smooth). Every loaded pipeline with static samplers
/// may read through another one's: other filters, address modes, levels
/// and comparisons. By default they are compiled every run (the driver's
/// own cache on disk makes that quick).
///
/// The guard (`VICTORY_LIBRARY_STATIC_SAMPLERS=1`, [`static_sampler_state`]):
/// `samplers::prime` makes the cache's list of static samplers first of all,
/// in its order, in every process, so a sampler `prime` made has the same
/// place everywhere (the same probe: stored and loaded after the same ten
/// samplers, filtered; after three, stepped). A pipeline whose static
/// samplers ALL have a primed label ([`super::samplers::primed_line`]: the
/// place in prime's making order and a digest of the list up to it) goes
/// into the library, its name holding those labels (`|ss:0.1f2e3d4c,5.…`): another
/// list (another cache folder), entries stored before the guard (named
/// without lines) and `VICTORY_SAMPLER_ORDER=0` never match. One with a
/// sampler first met in this run (added to the list after `prime`, behind
/// what Streamline and others made since), refused, or with the order off,
/// is made and kept out, as by default; from the next start, which primes
/// the new line, it is stored. Bare loading (the switch before the guard)
/// is gone: it brought the posterized light back with stored entries from
/// another order.
pub(crate) fn with_static_samplers(samplers: bool) -> StaticSamplers {
    StaticSamplers(STATIC_SAMPLERS.replace(samplers), GUARDED.replace(false))
}

/// The pipelines this thread makes while the guard lives have static
/// samplers that all have primed lines, held in their names: they are loaded
/// from and stored in the library, and counted ([`GUARDED_LOADED`]).
pub(crate) fn with_guarded_samplers() -> StaticSamplers {
    StaticSamplers(STATIC_SAMPLERS.replace(false), GUARDED.replace(true))
}

/// While it lives, the pipelines this thread makes skip the library or are
/// counted as guarded ([`with_static_samplers`], [`with_guarded_samplers`]);
/// the settings before it come back when it is dropped.
pub(crate) struct StaticSamplers(bool, bool);

impl Drop for StaticSamplers {
    fn drop(&mut self) {
        STATIC_SAMPLERS.set(self.0);
        GUARDED.set(self.1);
    }
}

/// `VICTORY_LIBRARY_STATIC_SAMPLERS=1`: the guard is on.
pub(super) fn static_samplers_guarded() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_LIBRARY_STATIC_SAMPLERS").is_some_and(|v| v == "1")
    })
}

/// For a pipeline whose static samplers have the primed labels `lines`
/// (`None`: not primed; `samplers::primed_line`): what its library name's
/// state gets added (`Some("")` with no static samplers: the name as ever),
/// or `None` to keep it out of the library.
pub(crate) fn static_sampler_state(lines: &[Option<String>]) -> Option<String> {
    let state = guarded_state(static_samplers_guarded(), lines);
    if state.is_none() && static_samplers_guarded() {
        GUARDED_SKIPPED.fetch_add(1, Ordering::Relaxed);
    }
    state
}

pub(super) fn guarded_state(guarded: bool, lines: &[Option<String>]) -> Option<String> {
    if lines.is_empty() {
        return Some(String::new());
    }
    if !guarded {
        return None;
    }
    let lines: Option<Vec<&str>> = lines.iter().map(Option::as_deref).collect();
    Some(format!("|ss:{}", lines?.join(",")))
}

/// The library choice for a pipeline with [`static_sampler_state`]'s
/// `state`: kept out (`None`), in by the guard (labels), or in as ever (no
/// static samplers), for as long as the guard it gives lives.
pub(crate) fn sampler_choice(state: Option<&str>) -> StaticSamplers {
    match state {
        None => with_static_samplers(true),
        Some(ss) if !ss.is_empty() => with_guarded_samplers(),
        Some(_) => with_static_samplers(false),
    }
}

/// Names the pipeline this thread makes next.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// A library call of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the library calls
/// running at that moment, whether this run replaced the mapped file and
/// let its pages go, and how many pages of the mapping read as zeros now.
/// A library holds no page of zeros (the 259 MB one of run 83 has no run of
/// 2,048 zero bytes): each such page is one whose contents were lost (see
/// the module's notes), and a pipeline stored there is what the driver was
/// handed.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipeline library: ");
    {
        let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
        if calls.is_empty() {
            text.push_str("no call running");
        }
        for (i, (thread, what, name, since)) in calls.iter().enumerate() {
            let _ = write!(
                text,
                "{}{what} of {name} running for {:.1} ms on thread {thread}",
                if i == 0 { "" } else { ", " },
                now.saturating_sub(*since) as f64 / 1000.0
            );
        }
    }
    let (at, len) = (VIEW[0].load(Ordering::Relaxed), VIEW[1].load(Ordering::Relaxed));
    if at == 0 {
        text.push_str("; its file is not mapped");
        return text;
    }
    let ago = |ms: u64| crate::host::now_ms().saturating_sub(ms) as f64 / 1000.0;
    let _ = write!(
        text,
        "; its file is mapped ({len} bytes), the handle {}",
        if holds() { "kept open" } else { "closed (VICTORY_LIBRARY_HANDLE=0)" }
    );
    match REPLACED[0].load(Ordering::Relaxed) {
        0 => text.push_str("; this run has not replaced the file"),
        n => {
            let _ = write!(
                text,
                "; this run replaced the file under the mapping {n} times, last {:.1} s ago",
                ago(REPLACED[1].load(Ordering::Relaxed))
            );
        }
    }
    if TRIMMED_BYTES.load(Ordering::Relaxed) > 0 {
        let _ = write!(text, "; its pages were last let go {:.1} s ago", ago(TRIMMED_AT.load(Ordering::Relaxed)));
    }
    // Within two seconds: pages not in memory come from the disk.
    let started = std::time::Instant::now();
    // SAFETY: the view lives as long as the library, which is never dropped.
    let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
    let (mut zero, mut looked, mut first) = (0u64, 0u64, None);
    for (n, page) in bytes.chunks(4096).enumerate() {
        if n % 4096 == 0 && started.elapsed() > std::time::Duration::from_secs(2) {
            break;
        }
        looked += 1;
        if page.iter().all(|&b| b == 0) {
            zero += 1;
            if first.is_none() {
                first = Some(n);
            }
        }
    }
    let _ = write!(text, "; {zero} of the {looked} pages looked at read as zeros now");
    if let Some(first) = first {
        let _ = write!(text, " (the first is page {first}): the library's contents were lost there");
    }
    text
}

/// Lets the mapped library file's pages go from the process's memory once
/// no pipeline has been loaded for ten seconds. The host reads nearly the
/// whole file while the early pipelines load (run 65: all 1,490 MB of it
/// were in the process's memory a minute in, and 1,300 MB still at the
/// end, on a PC with 2 GB free); after that it reads the file again only
/// when a new pipeline loads. Pages let go stay in Windows' file cache
/// while nothing else wants the memory, and come back on the next read.
/// Called once a second by the sweep; does its work on a thread of its own
/// (hundreds of thousands of pages), once after each burst of loads.
/// `VICTORY_LIBRARY_TRIM=0`: the pages stay until Windows takes them.
pub(crate) fn trim() {
    static ON: OnceLock<bool> = OnceLock::new();
    let (at, len) = (VIEW[0].load(Ordering::Relaxed), VIEW[1].load(Ordering::Relaxed));
    if at == 0
        || TRIMMED.load(Ordering::Relaxed)
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_TRIM").is_none_or(|v| v != "0"))
    {
        return;
    }
    let quiet_ms = if super::cache_diet() && super::make::waiting() == 0 {
        2_000
    } else {
        crate::host::ram_idle_ms(crate::host::available_physical_ram())
    };
    if crate::host::now_ms() < LOADED_AT.load(Ordering::Relaxed) + quiet_ms
        || TRIMMED.swap(true, Ordering::Relaxed)
    {
        return;
    }
    let work = move || {
        // SAFETY: the view lives as long as the library, which is never
        // dropped. Unlocking pages that are not locked fails, as expected,
        // and takes them out of the working set: the documented way to let
        // pages of a mapped file go.
        unsafe { windows_sys::Win32::System::Memory::VirtualUnlock(at as *const _, len) };
        TRIMMED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
        TRIMMED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
        crate::host::trail(|| format!("pipeline library: the mapped file's pages let go from memory ({len} bytes)"));
    };
    if std::thread::Builder::new().name("victory-library-trim".into()).spawn(work).is_err() {
        TRIMMED.store(false, Ordering::Relaxed);
    }
}

struct Library {
    library: ID3D12PipelineLibrary1,
    /// The blob the library was made from: it must outlive the library.
    _blob: Blob,
    /// Pipelines stored since the last save.
    added: AtomicU64,
    /// Stores share it and a save takes it alone: the size the library
    /// asks for must still be its size when it is written out.
    saving: RwLock<()>,
}

// SAFETY: D3D12 objects are free-threaded, and the library synchronises
// its own calls (see the module's notes); what it does not, two loads of
// one name, is serialised by `same_name`.
unsafe impl Send for Library {}
// SAFETY: as above; the other fields are an atomic and a lock.
unsafe impl Sync for Library {}

/// Held by a load of the pipeline named `name`: loads of the same name
/// wait for each other (the host's one exception to the library's thread
/// safety: such a load may change that pipeline's entry). Names share 64
/// locks, so two different names seldom wait.
fn same_name(name: &str) -> &'static Mutex<()> {
    static LOADING: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];
    let at = name.bytes().fold(0usize, |h, b| h.wrapping_mul(31).wrapping_add(usize::from(b)));
    &LOADING[at % LOADING.len()]
}

/// With `VICTORY_LIBRARY_LOCK=1`: held by every library call, as before.
fn one_call() -> Option<MutexGuard<'static, ()>> {
    static CALLING: Mutex<()> = Mutex::new(());
    serial_calls().then(|| CALLING.lock().unwrap_or_else(|e| e.into_inner()))
}

fn serial_calls() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_LOCK").is_some_and(|v| v == "1"))
}

const LIBRARY_FILE: &str = "host-pipelines.bin";
/// A saved library that could not replace [`LIBRARY_FILE`] while this run
/// had it mapped (a system that refuses to replace a mapped file): the next
/// start renames it over the library first ([`Blob::of`]).
const NEXT_FILE: &str = "host-pipelines.next";
/// RT-isolated pipeline library + stamp used under `VICTORY_HW_RT=1` when
/// `VICTORY_HW_RT_FAST_LOAD` is active, so RT-ON never loads a stale RT-OFF
/// (or old-RT) 1+ GB library and never pollutes the RT-OFF `host-pipelines.bin`.
const RT_LIBRARY_FILE: &str = "host-pipelines-rt.bin";
const RT_NEXT_FILE: &str = "host-pipelines-rt.next";
const RT_STAMP_FILE: &str = "host-pipelines-rt.stamp";
/// The translator ([`crate::shader_key::translator_id`]) of the build that
/// wrote [`LIBRARY_FILE`] beside it, written with every replacement.
const TRANSLATOR_FILE: &str = "host-pipelines.translator";

/// Whether the library in `dir` was written by another build's translator (or
/// by a build before [`TRANSLATOR_FILE`]): its pipelines of changed shaders are
/// never asked for again, but stay in it and slow every load from it (#188: a
/// preload of 80 minutes with an old library, 10 from none).
/// `VICTORY_LIBRARY_KEEP_OLD=1` keeps it, as before.
/// Port of Darner `34b0ba7` & PR #192 `f3840d7` (Darner contributors /
/// `tyr0nsur`, GPL-3.0-or-later).
fn made_by_another_build(dir: &std::path::Path, keep_old: bool) -> bool {
    if keep_old {
        return false;
    }
    if !dir.join(LIBRARY_FILE).exists() && !dir.join(NEXT_FILE).exists() {
        return false;
    }
    let ours = crate::shader_key::translator_id();
    let theirs = std::fs::read_to_string(dir.join(TRANSLATOR_FILE)).unwrap_or_default();
    if theirs.trim() == ours.trim() {
        return false;
    }
    tracing::info!(
        path = %dir.display(),
        "host pipeline library made by another build's translator: starting an empty one (VICTORY_LIBRARY_KEEP_OLD=1 keeps it)"
    );
    true
}

/// Loads the library blob from `dir`, skipping stale libraries from another
/// translator unless `keep_old` (`VICTORY_LIBRARY_KEEP_OLD=1`) is set.
fn load_blob(dir: &std::path::Path, keep_old: bool) -> Blob {
    if !crate::hwrt::fast_load_on() && made_by_another_build(dir, keep_old) {
        return Blob::None;
    }
    Blob::of(dir)
}
const EARLY_FILE: &str = "early-pipelines.txt";

fn library_files() -> (&'static str, &'static str, Option<&'static str>) {
    if crate::hwrt::fast_load_on() {
        (RT_LIBRARY_FILE, RT_NEXT_FILE, Some(RT_STAMP_FILE))
    } else {
        (LIBRARY_FILE, NEXT_FILE, None)
    }
}

fn stamp_matches(stamp_path: &std::path::Path, expected: &str) -> bool {
    std::fs::read_to_string(stamp_path)
        .ok()
        .is_some_and(|s| s.trim() == expected)
}
/// Title pipelines listed for an early start, at most.
const EARLY_MAX: usize = 100_000;

fn library() -> Option<&'static Library> {
    static LIBRARY: OnceLock<Option<Library>> = OnceLock::new();
    LIBRARY
        .get_or_init(|| {
            let device = crate::host::host()?.device.cast::<ID3D12Device1>().ok()?;
            let keep_old = std::env::var_os("VICTORY_LIBRARY_KEEP_OLD").is_some_and(|v| v == "1");
            let blob = DIR.get().map_or(Blob::None, |d| load_blob(d, keep_old));
            let library = open(&device, blob);
            if library.is_none() {
                STATUS.store(4, Ordering::Relaxed);
                tracing::warn!("no host pipeline library: pipelines are not kept");
            }
            // `VICTORY_PRELOAD_AUTO=1`: what this open is for, for the next start's launcher.
            if let Some(dir) = DIR.get() {
                super::known::note_library_open(dir);
            }
            library
        })
        .as_ref()
}

/// vkd3d-proton refuses a zero-length blob whose pointer is not null; a Rust
/// empty slice's pointer never is.
fn null_when_empty(bytes: &[u8]) -> *const std::ffi::c_void {
    if bytes.is_empty() {
        return std::ptr::null();
    }
    bytes.as_ptr().cast()
}

/// The library in `blob`, or an empty one if the host rejects the blob (an
/// adapter or driver change, damage).
fn open(device: &ID3D12Device1, blob: Blob) -> Option<Library> {
    let make = |bytes: &[u8]| -> windows::core::Result<ID3D12PipelineLibrary1> {
        let pointer = null_when_empty(bytes);
        let mut library: Option<ID3D12PipelineLibrary> = None;
        // SAFETY: the bytes outlive the library (kept beside it).
        unsafe {
            (Interface::vtable(device).CreatePipelineLibrary)(
                Interface::as_raw(device),
                pointer,
                bytes.len(),
                &ID3D12PipelineLibrary::IID,
                (&raw mut library).cast(),
            )
            .ok()?;
        }
        library.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_POINTER))?.cast()
    };
    if !blob.bytes().is_empty() {
        match make(blob.bytes()) {
            Ok(library) => {
                let bytes = blob.bytes().len();
                BLOB.store(bytes as u64, Ordering::Relaxed);
                STATUS.store(1, Ordering::Relaxed);
                tracing::info!(bytes, mapped = matches!(blob, Blob::Mapped(_)), "host pipeline library loaded");
                if let Blob::Mapped(file) = &blob {
                    VIEW[1].store(file.len, Ordering::Relaxed);
                    VIEW[0].store(file.at.Value as usize, Ordering::Relaxed);
                    LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
                }
                return Some(Library {
                    library,
                    _blob: blob,
                    added: AtomicU64::new(0),
                    saving: RwLock::new(()),
                });
            }
            Err(e) => {
                STATUS.store(3, Ordering::Relaxed);
                tracing::info!(error = %e, "host pipeline library rejected; starting an empty one");
            }
        }
    } else {
        STATUS.store(2, Ordering::Relaxed);
        tracing::info!("no host pipeline library yet; starting an empty one");
    }
    // The rejected bytes are let go (a mapped file is unmapped) before the
    // empty library is made: nothing reads them any more.
    drop(blob);
    let library = make(&[]).ok()?;
    Some(Library {
        library,
        _blob: Blob::None,
        added: AtomicU64::new(0),
        saving: RwLock::new(()),
    })
}

/// A pipeline's name in the library: the hash of what its host
/// description holds.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root].into_iter().chain(code.iter().copied()).chain([state.as_bytes()]) {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

/// The pipeline named `name`: loaded from the library by `load` if it is
/// there with the same description, else made by `create` and stored.
pub(crate) fn pipeline(
    name: &str,
    load: impl FnOnce(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    create: impl FnOnce() -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    // Diagnostics timeline only (inert in release): a host pipeline loaded or made, on the thread that asked.
    // The turn's long frames sit in seconds with host pipeline results (turn-attr.py, perf squad 30 Nov 2026);
    // the timeline tells whose frame waited for it.
    let _made = crate::timeline::span("a host pipeline made or loaded");
    let wide = HSTRING::from(name);
    let guarded = super::make::guard::on_worker();
    if guarded {
        super::make::guard::test_build(name);
    }
    // Never park a guarded load holding the optional process-wide library lock.
    let uncached = |create| {
        MADE.fetch_add(1, Ordering::Relaxed);
        super::make::guard::driver_call(create)
    };
    let Some(library) = library().filter(|_| !STATIC_SAMPLERS.get() && !(guarded && serial_calls())) else {
        return uncached(create);
    };
    let began = std::time::Instant::now();
    let loaded = {
        let _all = one_call();
        let stripe = same_name(name);
        let _one = if guarded {
            // A driver fault may leave the stripe locked forever. Compile
            // without the library if another load still owns this stripe.
            match stripe.try_lock() {
                Ok(lock) => lock,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => return uncached(create),
            }
        } else {
            stripe.lock().unwrap_or_else(|e| e.into_inner())
        };
        let _call = call("load", name);
        super::make::guard::driver_call(|| load(&library.library, PCWSTR(wide.as_ptr())))
    };
    // The load read the library's file (see `trim`).
    LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
    TRIMMED.store(false, Ordering::Relaxed);
    let refused = match loaded {
        Ok(pso) => {
            LOADED.fetch_add(1, Ordering::Relaxed);
            if GUARDED.get() {
                GUARDED_LOADED.fetch_add(1, Ordering::Relaxed);
            }
            crate::host::trail(|| {
                let label = LABEL.with(|l| l.borrow().clone());
                format!("pipeline library: loaded {label} in {:.1} ms", began.elapsed().as_secs_f64() * 1e3)
            });
            return Ok(pso);
        }
        Err(e) => e,
    };
    // Compiled outside any lock: compiles take up to seconds.
    let pso = {
        let _call = call("make", name);
        super::make::guard::driver_call(create)?
    };
    MADE.fetch_add(1, Ordering::Relaxed);
    crate::host::trail(|| {
        let label = LABEL.with(|l| l.borrow().clone());
        format!(
            "pipeline library: made {label} in {:.1} ms (the library did not load it: {refused})",
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    let _all = one_call();
    if defer_store() && !serial_calls() {
        let guarded = GUARDED.get();
        let stored_now = try_store_or_defer(
            &library.saving,
            &PENDING_STORES,
            PENDING_STORE_CAP,
            PendingStore { wide, pso: pso.clone(), guarded },
            |item| {
                let _call = call("store", name);
                store_into_library(library, &item.wide, &item.pso, item.guarded);
            },
        );
        if !stored_now {
            DEFERRED_STORES.fetch_add(1, Ordering::Relaxed);
        }
        return Ok(pso);
    }
    let _stores = library.saving.read().unwrap_or_else(|e| e.into_inner());
    let _call = call("store", name);
    store_into_library(library, &wide, &pso, GUARDED.get());
    Ok(pso)
}

/// As [`save`], from a worker while more pipelines are still queued.
///
/// Every save serialises the whole library (over a gigabyte once it is warm)
/// and, while it does, holds off every store; in the middle of a burst of new
/// pipelines (a new area, a cutscene) that is exactly when the title is
/// waiting on them, and the write competes with texture streaming for the
/// disk. Saves in a burst are kept to one every `VICTORY_LIBRARY_SAVE_BUSY_S`
/// seconds (default 180; 20 as before); the save when the queue runs dry and
/// the one at exit are as they were.
pub(crate) fn save_while_busy() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    static EVERY: OnceLock<std::time::Duration> = OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        let secs = std::env::var("VICTORY_LIBRARY_SAVE_BUSY_S").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(180);
        std::time::Duration::from_secs(secs)
    });
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        match *last {
            // The first busy save of the run waits a full interval too.
            None => {
                *last = Some(std::time::Instant::now());
                return;
            }
            Some(t) if t.elapsed() < every => return,
            _ => *last = Some(std::time::Instant::now()),
        }
    }
    save(false);
}

/// Writes the library and the early list if pipelines were added since the
/// last save and `SAVE_EVERY` has passed (or `now`).
///
/// Under host memory pressure ([`crate::residency::pressured`]) the interval
/// is `SAVE_EVERY_PRESSURED` instead: the serialised library (over a gigabyte
/// once warm) is written through the PC's memory, and on a 32 GB PC that ran
/// pressured for a whole session (log of 2026-11-27, commit headroom 3.4 GB)
/// those pages pushed the title's own out, and its threads stalled on page
/// faults. The save at exit (`now`) is unchanged, so nothing made is lost
/// unless the process ends without one.
fn should_defer_save(
    now: bool,
    cache_diet: bool,
    pressured: bool,
    last_elapsed: Option<std::time::Duration>,
    added: u64,
) -> bool {
    const SAVE_EVERY: std::time::Duration = std::time::Duration::from_secs(20);
    const SAVE_EVERY_PRESSURED: std::time::Duration = std::time::Duration::from_secs(600);
    if now {
        return false;
    }
    let every = if pressured { SAVE_EVERY_PRESSURED } else { SAVE_EVERY };
    if let Some(elapsed) = last_elapsed {
        return elapsed < every;
    }
    cache_diet && added > 0 && (pressured || added < 64)
}

pub(crate) fn save(now: bool) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let (Some(dir), Some(library)) = (DIR.get(), library()) else { return };
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let diet = super::cache_diet();
        let pressured = crate::residency::pressured();
        let added = library.added.load(Ordering::Relaxed);
        if should_defer_save(now, diet, pressured, last.map(|t| t.elapsed()), added) {
            if diet && last.is_none() {
                *last = Some(std::time::Instant::now());
            }
            return;
        }
        *last = Some(std::time::Instant::now());
    }
    if let Err(e) = std::fs::create_dir_all(dir) {
        tracing::warn!(error = %e, "host pipeline library not saved");
        return;
    }
    let defer = defer_store();
    let _save_io = defer.then(|| SAVE_IO.lock().unwrap_or_else(|e| e.into_inner()));
    if defer {
        // Flush any stores deferred during an earlier save before serialising (critical for exit save).
        drain_pending_stores(library);
    }
    let protected = super::shutdown_deadlines() != (0, 0);
    let tmp = staging_path(dir, protected);
    let mut staged_file: Option<std::fs::File> = None;
    // The bytes of the library written to `tmp`; 0 when no pipeline was
    // added: the library on disk is then what it was, and only the early
    // list is written (a title pipeline first drawn with wrote all 1,352 MB
    // of the library again: run 60's second save).
    let bytes = {
        let _all = one_call();
        // No store between asking the size and writing; loads go on.
        let _alone = library.saving.write().unwrap_or_else(|e| e.into_inner());
        let added = library.added.load(Ordering::Relaxed);
        if !USED_CHANGED.swap(false, Ordering::Relaxed) && added == 0 {
            return;
        }
        if added == 0 {
            0
        } else {
            // SAFETY: a plain query.
            let size = unsafe { library.library.GetSerializedSize() };
            let _call = call("serialise", "the whole library");
            let saved = if protected {
                staging_file(&tmp).and_then(|mut file| {
                    serialise(&library.library, &tmp, Some(&mut file), size)?;
                    if defer {
                        // Keep `file` open until `replace_library` completes outside `library.saving.write()`.
                        staged_file = Some(file);
                        Ok(())
                    } else {
                        replace_library(dir, &tmp)
                    }
                })
            } else {
                serialise(&library.library, &tmp, None, size)
            };
            if let Err(e) = saved {
                tracing::warn!(error = %e, "host pipeline library not saved");
                if !protected {
                    let _ = std::fs::remove_file(&tmp);
                }
                return;
            }
            library.added.store(0, Ordering::Relaxed);
            SAVED.store(size as u64, Ordering::Relaxed);
            if super::cache_diet() {
                let (at, len) = (VIEW[0].load(Ordering::Relaxed), VIEW[1].load(Ordering::Relaxed));
                if at != 0 && len != 0 {
                    // SAFETY: the mapped library view lives for the process lifetime.
                    unsafe { windows_sys::Win32::System::Memory::VirtualUnlock(at as *const _, len) };
                    TRIMMED.store(true, Ordering::Relaxed);
                    TRIMMED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
                    TRIMMED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
                }
            }
            size
        }
    };
    if defer {
        // Store any pipelines compiled while `library.saving.write()` was held.
        drain_pending_stores(library);
    }
    // Through `used`: a process that asked for none yet (`victory shaders`)
    // must not write the earlier runs' list over with nothing.
    let used: Vec<String> = used().iter().flatten().cloned().collect();
    let library_written = if bytes > 0 && (!protected || defer) {
        let res = replace_library(dir, &tmp);
        drop(staged_file);
        res
    } else {
        Ok(())
    };
    if bytes > 0 && library_written.is_ok() {
        let (_, next_file, stamp_file) = library_files();
        if let Some(stamp) = stamp_file {
            let _ = write_atomically(&dir.join(stamp), crate::shader_cache::build_key_hex().as_bytes());
        }
        // In place unless the system refused and the new one waits beside it.
        let in_place = !dir.join(next_file).exists();
        if in_place && VIEW[0].load(Ordering::Relaxed) != 0 {
            REPLACED[1].store(crate::host::now_ms(), Ordering::Relaxed);
            REPLACED[0].fetch_add(1, Ordering::Relaxed);
        }
        crate::host::trail(|| {
            format!(
                "pipeline library: saved {bytes} bytes, {}",
                if in_place { "renamed over the library's file" } else { "left beside the library's file for the next start" }
            )
        });
    }
    let slow: Vec<String> = slow_ones().iter().flatten().map(|(key, ms)| format!("{key} {ms}")).collect();
    let written = library_written
        .and_then(|()| write_atomically(&dir.join(SLOW_FILE), slow.join("\n").as_bytes()))
        .and_then(|()| write_atomically(&dir.join(EARLY_FILE), used.join("\n").as_bytes()));
    match written {
        Ok(()) => tracing::info!(
            bytes,
            early = used.len(),
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            static_guarded_loaded = GUARDED_LOADED.load(Ordering::Relaxed),
            static_guarded_stored = GUARDED_STORED.load(Ordering::Relaxed),
            static_unprimed_made = GUARDED_SKIPPED.load(Ordering::Relaxed),
            deferred_stores = DEFERRED_STORES.load(Ordering::Relaxed),
            "host pipeline library saved"
        ),
        Err(e) => tracing::warn!(error = %e, "host pipeline library not saved"),
    }
}

/// An unguarded writer can still rename its shared .tmp after closing it.
/// Give each guarded process its own path. Startup reads only LIBRARY_FILE
/// and NEXT_FILE, so it ignores a partial file left by a killed writer.
fn staging_path(dir: &std::path::Path, protected: bool) -> PathBuf {
    let (lib_file, _, _) = library_files();
    if protected {
        dir.join(format!("{lib_file}.{}.tmp", std::process::id()))
    } else {
        dir.join(lib_file).with_extension("tmp")
    }
}

fn stale_staging_pid_for(name: &str, own: u32, is_live: impl Fn(u32) -> bool, include_rt: bool) -> Option<u32> {
    let rest = name
        .strip_prefix(LIBRARY_FILE)
        .or_else(|| include_rt.then(|| name.strip_prefix(RT_LIBRARY_FILE)).flatten())?;
    let digits = rest.strip_prefix('.')?.strip_suffix(".tmp")?;
    let pid: u32 = digits.parse().ok()?;
    // Only the canonical decimal names written by staging_path.
    (pid != 0 && digits == pid.to_string() && (pid == own || !is_live(pid))).then_some(pid)
}

#[cfg(test)]
fn stale_staging_pid(name: &str, own: u32, is_live: impl Fn(u32) -> bool) -> Option<u32> {
    stale_staging_pid_for(name, own, is_live, false)
}

fn pid_may_be_live(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, ERROR_INVALID_PARAMETER, GetLastError};
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    // SAFETY: query only. Treat access denied and other uncertain outcomes as live.
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return GetLastError() != ERROR_INVALID_PARAMETER;
        }
        CloseHandle(handle);
        true
    }
}

/// Removes the staging files in `dir` of processes `is_live` says are gone
/// (and this process's own, `own`: it has not started a save yet), each
/// logged with its size.
fn remove_stale_staging(dir: &std::path::Path, own: u32, is_live: impl Fn(u32) -> bool) {
    use std::os::windows::{fs::OpenOptionsExt, io::AsRawHandle};
    use windows_sys::Win32::Storage::FileSystem::{
        DELETE, FILE_DISPOSITION_INFO, FILE_FLAG_OPEN_REPARSE_POINT, FILE_READ_ATTRIBUTES,
        FileDispositionInfo, SetFileInformationByHandle,
    };
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let include_rt = crate::hwrt::perf_on();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid) = name.to_str().and_then(|n| stale_staging_pid_for(n, own, &is_live, include_rt)) else { continue };
        let path = entry.path();
        // Pin the file against writes and renames, then recheck for PID reuse.
        // DIR is still unpublished here, so this process cannot have started a save.
        let Ok(file) = std::fs::File::options().access_mode(DELETE | FILE_READ_ATTRIBUTES)
            .share_mode(0).custom_flags(FILE_FLAG_OPEN_REPARSE_POINT).open(&path) else { continue };
        if pid != own && is_live(pid) { continue }
        let Ok(meta) = file.metadata() else { continue };
        if !meta.is_file() { continue }
        let disposition = FILE_DISPOSITION_INFO { DeleteFile: true };
        // SAFETY: apply the correctly sized disposition to this exclusive handle.
        let deleted = unsafe {
            SetFileInformationByHandle(file.as_raw_handle(), FileDispositionInfo,
                (&raw const disposition).cast(), size_of_val(&disposition) as u32)
        };
        if deleted != 0 {
            drop(file);
            tracing::info!(path = %path.display(), bytes = meta.len(), "removed abandoned pipeline cache staging file");
        }
    }
}

/// Keep this handle until rename. Another saver (including another process)
/// must never truncate a staging file that the first saver can still publish.
/// A killed writer leaves only the reusable .tmp file.
fn staging_file(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_DELETE, FILE_SHARE_READ};
    std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE).open(path)
}

/// Writes the library's `size` serialised bytes to the staging file: through
/// a mapping of that file, so that the bytes are the file's pages and not
/// 1.3 GB more of the process's own memory for the seconds a save takes;
/// through a buffer where the file cannot be mapped (and with
/// `VICTORY_LIBRARY_MAP=0`).
fn serialise(library: &ID3D12PipelineLibrary1, tmp: &std::path::Path, staged: Option<&mut std::fs::File>, size: usize) -> std::io::Result<()> {
    use std::io::Write;
    let failed = |e: windows::core::Error| std::io::Error::other(e.to_string());
    if mapped() {
        let mapping = match staged.as_deref() {
            Some(file) => Mapped::create(file, size),
            None => std::fs::File::options().read(true).write(true).create(true).truncate(true)
                .open(tmp).ok().and_then(|file| Mapped::create(&file, size)),
        };
        if let Some(mut file) = mapping {
            // SAFETY: a buffer of the size the library asks for.
            return unsafe { library.Serialize(file.bytes_mut()) }.map_err(failed);
        }
    }
    let mut bytes = vec![0u8; size];
    // SAFETY: a buffer of the size the library asks for.
    unsafe { library.Serialize(&mut bytes) }.map_err(failed)?;
    match staged {
        Some(file) => file.write_all(&bytes),
        None => std::fs::write(tmp, &bytes),
    }
}

/// Renames the written library `tmp` over the library's file in `dir`. This
/// run may have that file mapped: Windows 11 replaces a mapped file, and
/// the mapping goes on reading the old one for as long as a handle on it
/// is open ([`holds`]; with none, only the pages in memory at that moment
/// stay: the rest read as zeros). Where a system refuses, the new library
/// is left beside it as [`NEXT_FILE`] for the next start.
fn replace_library(dir: &std::path::Path, tmp: &std::path::Path) -> std::io::Result<()> {
    let (lib_file, next_file, stamp_file) = library_files();
    let next = dir.join(next_file);
    // An existing pending save would take precedence over the primary file.
    if next.try_exists()? || std::fs::rename(tmp, dir.join(lib_file)).is_err() {
        std::fs::rename(tmp, next)?;
    }
    if stamp_file.is_none() {
        // Which translator wrote it ([`made_by_another_build`]); a failure only
        // costs the next start an empty library.
        let _ = write_atomically(
            &dir.join(TRANSLATOR_FILE),
            crate::shader_key::translator_id().as_bytes(),
        );
    }
    Ok(())
}

/// Writes `bytes` to a temporary file beside `path`, then renames it over
/// `path`: a reader never sees a part. Serialised so concurrent worker and
/// shutdown saves do not race on the same staging file or target rename.
fn write_atomically(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::sync::atomic::AtomicU64;
    static WRITING: Mutex<()> = Mutex::new(());
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let _guard = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".tmp-{}-{n}", std::process::id()));
    let tmp = path.with_file_name(name);
    let res = std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, path));
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// How long each title pipeline that took long to make took, in ms (beside
/// the early list; a key may be there more than once).
const SLOW_FILE: &str = "slow-pipelines.txt";
/// A pipeline that takes this long is one ([`slow`]).
pub(crate) const SLOW_MS: u64 = 1000;
static SLOW: Mutex<Option<std::collections::HashMap<String, u64>>> = Mutex::new(None);
static SLOW_FAST: RwLock<Option<super::FxHashSet<String>>> = RwLock::new(None);

fn slow_ones() -> std::sync::MutexGuard<'static, Option<std::collections::HashMap<String, u64>>> {
    let mut slow = SLOW.lock().unwrap_or_else(|e| e.into_inner());
    if slow.is_none() {
        let listed = DIR.get().and_then(|d| std::fs::read_to_string(d.join(SLOW_FILE)).ok()).unwrap_or_default();
        *slow = Some(
            listed
                .lines()
                .filter_map(|l| l.split_once(' '))
                .filter_map(|(key, ms)| Some((key.to_owned(), ms.parse().ok()?)))
                .collect(),
        );
    }
    slow
}

/// Whether making the title pipeline with `key` took [`SLOW_MS`] in this or
/// an earlier run.
pub(crate) fn slow(key: &str) -> bool {
    if super::pso_lookup_fast() {
        if let Some(set) = SLOW_FAST.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
            return set.contains(key);
        }
        // Strict lock order: `SLOW` -> `SLOW_FAST` (cold init runs once per process).
        let s = slow_ones();
        let mut fast = SLOW_FAST.write().unwrap_or_else(|e| e.into_inner());
        let set = fast.get_or_insert_with(|| {
            s.as_ref().map(|m| m.keys().cloned().collect()).unwrap_or_default()
        });
        return set.contains(key);
    }
    slow_ones().as_ref().is_some_and(|s| s.contains_key(key))
}

/// The title pipeline with `key` took `ms` to make.
pub(crate) fn note_time(key: &str, ms: u64) {
    if ms < SLOW_MS {
        return;
    }
    let mut slow = slow_ones();
    let map = slow.get_or_insert_default();
    let is_new = !map.contains_key(key);
    let known = map.entry(key.to_owned()).or_insert(0);
    if ms > *known {
        *known = ms;
        // With the next save of the early list.
        USED_CHANGED.store(true, Ordering::Relaxed);
    }
    if is_new && let Some(set) = SLOW_FAST.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
        set.insert(key.to_owned());
    }
}

/// Title pipeline keys requested by draws or dispatches (this run and the last).
static USED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
static USED_FAST: RwLock<Option<super::FxHashSet<String>>> = RwLock::new(None);
static USED_CHANGED: AtomicBool = AtomicBool::new(false);

fn used() -> std::sync::MutexGuard<'static, Option<HashSet<String>>> {
    let mut used = USED.lock().unwrap_or_else(|e| e.into_inner());
    if used.is_none() {
        let listed = DIR
            .get()
            .and_then(|d| std::fs::read_to_string(d.join(EARLY_FILE)).ok())
            .unwrap_or_default();
        let set: HashSet<String> = listed.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect();
        tracing::info!(pipelines = set.len(), "title pipelines to start early");
        *used = Some(set);
    }
    used
}

/// Snapshot of actual draw/dispatch history, excluding EARLY_ALL and the
/// much larger book of pipelines the title merely created.
pub(super) fn warmup_keys() -> (HashSet<String>, HashSet<String>) {
    let used = used().as_ref().cloned().unwrap_or_default();
    let extra = more().iter().flatten().filter(|k| !used.contains(*k)).cloned().collect();
    (used, extra)
}

/// Whether the title pipeline with `key` was requested in this or an earlier run.
///
/// `VICTORY_EARLY_ALL=1`: every title pipeline is started at creation,
/// requested before or not, so that the driver's own cache holds it for
/// later runs.
pub(crate) fn wanted_early(key: &str) -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    if *ALL.get_or_init(|| std::env::var_os("VICTORY_EARLY_ALL").is_some_and(|v| v == "1")) {
        return true;
    }
    if super::pso_lookup_fast() {
        let listed = {
            if let Some(set) = USED_FAST.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
                set.contains(key)
            } else {
                // Strict lock order: `USED` -> `USED_FAST`.
                let u = used();
                let mut fast = USED_FAST.write().unwrap_or_else(|e| e.into_inner());
                let set = fast.get_or_insert_with(|| {
                    u.as_ref().map(|s| s.iter().cloned().collect()).unwrap_or_default()
                });
                set.contains(key)
            }
        };
        if listed {
            return true;
        }
        if early_save_every().is_none() {
            return false;
        }
        if let Some(set) = MORE_FAST.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
            return set.contains(key);
        }
        // Strict lock order: `MORE` -> `MORE_FAST`.
        let m = more();
        let mut fast = MORE_FAST.write().unwrap_or_else(|e| e.into_inner());
        let set = fast.get_or_insert_with(|| {
            m.as_ref().map(|s| s.iter().cloned().collect()).unwrap_or_default()
        });
        return set.contains(key);
    }
    let listed = used().as_ref().is_some_and(|s| s.contains(key));
    listed || (early_save_every().is_some() && more().as_ref().is_some_and(|s| s.contains(key)))
}

/// A draw or dispatch requested the title pipeline with `key`.
pub(crate) fn note_used(key: &str) {
    {
        let mut used = used();
        let set = used.get_or_insert_with(HashSet::new);
        if set.len() < EARLY_MAX && set.insert(key.to_owned()) {
            USED_CHANGED.store(true, Ordering::Relaxed);
            if let Some(fast) = USED_FAST.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
                fast.insert(key.to_owned());
            }
        }
    }
    if early_save_every().is_some() {
        let mut more = more();
        let set = more.get_or_insert_with(HashSet::new);
        if set.len() < EARLY_MAX && set.insert(key.to_owned()) {
            MORE_CHANGED.store(true, Ordering::Relaxed);
            if let Some(fast) = MORE_FAST.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
                fast.insert(key.to_owned());
            }
        }
    }
}

/// The early list of its own that `VICTORY_EARLY_SAVE_S` reads and writes
/// ([`early_save_every`]). Warmup can also read an existing list.
const EARLY_MORE_FILE: &str = "early-pipelines-more.txt";

/// `VICTORY_EARLY_SAVE_S=<seconds>` (default off): the title pipelines
/// requested in a run are also written to a list of their own
/// ([`EARLY_MORE_FILE`]) at most every that many seconds, by a pipeline
/// worker after a pipeline is made, whatever the memory pressure and with
/// the library left alone; runs with the switch on start the pipelines of
/// that list at creation too ([`wanted_early`]).
///
/// Why (perf squad, 30 Nov 2026, offline from the logs): the early list is
/// written only with the library ([`save`]): after the queue runs dry at
/// most every 20 s, or every 600 s while the PC is short of memory
/// (`residency::pressured`, 3 GiB available or less), and at exit. The
/// benchmark runs are ended by `Stop-Process` and spend their play at
/// 1.1-3.7 GiB available, so none wrote its list after loading: the early
/// list stayed at 2,590 keys from 00:14 to 01:35 over a dozen cell runs,
/// and the same 50-63 host pipelines were made on first sight in the first
/// 30 s of every run's camera turn (`bench-vram-c4-ctl1` .. `-c6-soak90`:
/// 45-51 of c4-ctl1's 51 again in each). About 60 % of them have no key in
/// the early list at all (`known-pipelines.bin` by shader set), and their
/// draws waited 5-200 ms each for them (first bind to "host pipeline").
/// In 8 such runs, 475 of the 819 frames over 50 ms (58 %) and 35 of the 60
/// over 100 ms of the turn's first 30 s fall in seconds with one of those
/// unlisted pipelines made. A separate file, read only with the switch on,
/// keeps the controls of an A/B on exactly the stable list.
pub(crate) fn early_save_every() -> Option<std::time::Duration> {
    static EVERY: OnceLock<Option<std::time::Duration>> = OnceLock::new();
    *EVERY.get_or_init(|| {
        let secs: u64 = std::env::var("VICTORY_EARLY_SAVE_S").ok()?.trim().parse().ok().filter(|&s| s > 0)?;
        tracing::info!(secs, file = EARLY_MORE_FILE, "title pipelines asked for also kept in a list of their own");
        Some(std::time::Duration::from_secs(secs))
    })
}

static MORE: Mutex<Option<HashSet<String>>> = Mutex::new(None);
static MORE_FAST: RwLock<Option<super::FxHashSet<String>>> = RwLock::new(None);
static MORE_CHANGED: AtomicBool = AtomicBool::new(false);

fn more() -> std::sync::MutexGuard<'static, Option<HashSet<String>>> {
    let mut more = MORE.lock().unwrap_or_else(|e| e.into_inner());
    if more.is_none() {
        let listed = DIR
            .get()
            .and_then(|d| std::fs::read_to_string(d.join(EARLY_MORE_FILE)).ok())
            .unwrap_or_default();
        let set: HashSet<String> = listed.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect();
        tracing::info!(pipelines = set.len(), "title pipelines to start early from the list of their own");
        *more = Some(set);
    }
    more
}

/// With `VICTORY_EARLY_SAVE_S` on ([`early_save_every`]): writes the list of
/// its own if a key was added and the interval has passed. From the
/// pipeline workers, never from the title's threads.
pub(crate) fn save_more_early() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let Some(every) = early_save_every() else { return };
    let Some(dir) = DIR.get() else { return };
    if !MORE_CHANGED.load(Ordering::Relaxed) {
        return;
    }
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|t| t.elapsed() < every) {
            return;
        }
        *last = Some(std::time::Instant::now());
    }
    MORE_CHANGED.store(false, Ordering::Relaxed);
    let keys: Vec<String> = more().iter().flatten().cloned().collect();
    match write_atomically(&dir.join(EARLY_MORE_FILE), keys.join("\n").as_bytes()) {
        Ok(()) => tracing::info!(early = keys.len(), "title pipelines' list of their own saved"),
        Err(e) => {
            MORE_CHANGED.store(true, Ordering::Relaxed);
            tracing::warn!(error = %e, "title pipelines' list of their own not saved");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_change_with_what_goes_into_the_pipeline() {
        let a = name("graphics", b"root", &[b"vs", b"ps"], "state");
        assert_eq!(a, name("graphics", b"root", &[b"vs", b"ps"], "state"));
        assert_ne!(a, name("graphics", b"root", &[b"vs", b"ps2"], "state"));
        assert_ne!(a, name("graphics", b"root", &[b"vs", b"ps"], "state2"));
        assert_ne!(a, name("graphics", b"root2", &[b"vs", b"ps"], "state"));
        assert_ne!(a, name("mesh", b"root", &[b"vs", b"ps"], "state"));
        // Parts do not run into each other.
        assert_ne!(a, name("graphics", b"root", &[b"vsp", b"s"], "state"));
    }

    /// A pipeline with static samplers is made, not looked up in the library
    /// (with or without a host); the guard gives the setting back.
    #[test]
    fn pipelines_with_static_samplers_skip_the_library() {
        let looked = std::cell::Cell::new(false);
        {
            let _guard = with_static_samplers(true);
            let made = pipeline(
                "with static samplers",
                |_, _| {
                    looked.set(true);
                    Err(windows::core::Error::empty())
                },
                || Err(windows::core::Error::empty()),
            );
            assert!(made.is_err());
            assert!(!looked.get(), "the library was asked");
            {
                let _inner = with_static_samplers(false);
                assert!(!STATIC_SAMPLERS.get());
            }
            assert!(STATIC_SAMPLERS.get());
        }
        assert!(!STATIC_SAMPLERS.get());
    }

    /// The guard's flags (`with_guarded_samplers`): in the library and
    /// counted while it lives; a nested `with_static_samplers` takes both
    /// over and gives them back; both come back on drop. And the three-way
    /// choice pipeline/host.rs makes from `static_sampler_state`.
    #[test]
    fn the_guarded_flags_nest_and_come_back() {
        let flags = || (STATIC_SAMPLERS.get(), GUARDED.get());
        assert_eq!(flags(), (false, false));
        {
            let _guarded = with_guarded_samplers();
            assert_eq!(flags(), (false, true));
            {
                let _kept_out = with_static_samplers(true);
                assert_eq!(flags(), (true, false));
                {
                    let _plain = with_static_samplers(false);
                    assert_eq!(flags(), (false, false));
                }
                assert_eq!(flags(), (true, false));
            }
            assert_eq!(flags(), (false, true));
        }
        assert_eq!(flags(), (false, false));
        {
            let _kept_out = with_static_samplers(true);
            {
                let _guarded = with_guarded_samplers();
                assert_eq!(flags(), (false, true));
            }
            assert_eq!(flags(), (true, false));
        }
        assert_eq!(flags(), (false, false));
        // The choice: unprimed (or guard off) -> kept out; labels -> guarded; none -> as ever.
        for (state, want) in [(None, (true, false)), (Some("|ss:0.ab12cd34"), (false, true)), (Some(""), (false, false))] {
            let _choice = sampler_choice(state);
            assert_eq!(flags(), want, "{state:?}");
        }
        assert_eq!(flags(), (false, false));
    }

    #[test]
    fn a_rejected_blob_gives_an_empty_library() {
        let Some(device) = crate::host::host().and_then(|h| h.device.cast::<ID3D12Device1>().ok()) else {
            return; // no host GPU here
        };
        let library = open(&device, Blob::Held(b"not a pipeline library".repeat(16))).expect("an empty library");
        // SAFETY: a plain query on a live library.
        assert!(unsafe { library.library.GetSerializedSize() } > 0);
        assert!(matches!(library._blob, Blob::None));
    }

    #[test]
    fn stale_staging_selection_keeps_live_and_unrelated_files() {
        let live = HashSet::from([4, 12]);
        let names = ["host-pipelines.bin.4.tmp", "host-pipelines.bin.8.tmp", "host-pipelines.bin.12.tmp",
            "host-pipelines.tmp", LIBRARY_FILE, NEXT_FILE, "host-pipelines.bin.08.tmp",
            "host-pipelines.bin.0.tmp", "host-pipelines.bin.4294967296.tmp", "other.8.tmp"];
        let picked: Vec<_> = names.into_iter()
            .filter(|n| stale_staging_pid(n, 12, |pid| live.contains(&pid)).is_some()).collect();
        assert_eq!(picked, ["host-pipelines.bin.8.tmp", "host-pipelines.bin.12.tmp"]);
    }

    /// The sweep (`VICTORY_LIBRARY_TMP_SWEEP=1`, or a shutdown deadline) in a
    /// folder: only the staging file of a process that is gone goes; a live
    /// process's, the shared one, the library and other files stay.
    #[test]
    fn the_sweep_removes_only_dead_processes_staging_files() {
        let dir = tempfile::tempdir().unwrap();
        let names = ["host-pipelines.bin.4.tmp", "host-pipelines.bin.8.tmp", "host-pipelines.tmp", LIBRARY_FILE,
            "host-pipelines.bin.08.tmp", "other.8.tmp", "host-pipelines.bin.8.tmp.keep"];
        for name in names {
            std::fs::write(dir.path().join(name), b"bytes").unwrap();
        }
        remove_stale_staging(dir.path(), 99, |pid| pid == 4);
        let mut left: Vec<String> = std::fs::read_dir(dir.path()).unwrap().flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        left.sort();
        let mut kept: Vec<String> = names.iter().filter(|n| **n != "host-pipelines.bin.8.tmp").map(|n| n.to_string()).collect();
        kept.sort();
        assert_eq!(left, kept);
    }

    #[test]
    fn interrupted_protected_save_leaves_legacy_staging_intact() {
        let dir = tempfile::tempdir().unwrap();
        let shared = staging_path(dir.path(), false);
        assert_eq!(shared, dir.path().join(LIBRARY_FILE).with_extension("tmp"));
        std::fs::write(&shared, b"complete library").unwrap();
        let private = staging_path(dir.path(), true);
        let stage = staging_file(&private).unwrap();
        replace_library(dir.path(), &shared).unwrap();
        drop(stage); // The interrupted writer never publishes its empty staging file.
        assert!(private.exists());
        assert_eq!(Blob::of(dir.path()).bytes(), b"complete library");
    }

    /// A mapped file reads as the file's bytes, a file written through a
    /// mapping holds what was written, and the library's file can be
    /// replaced while it is mapped (or the new one waits as the next).
    #[test]
    fn the_library_file_is_mapped_and_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(LIBRARY_FILE);
        assert!(matches!(Blob::of(dir.path()), Blob::None), "no file yet");
        std::fs::write(&path, b"").unwrap();
        assert!(matches!(Blob::of(dir.path()), Blob::None), "an empty file");
        let old: Vec<u8> = (0..200_000u32).map(|i| i as u8).collect();
        std::fs::write(&path, &old).unwrap();
        let blob = Blob::of(dir.path());
        assert!(matches!(blob, Blob::Mapped(_)) || !mapped());
        assert_eq!(blob.bytes(), &old[..]);
        // A save while the old file is mapped.
        let tmp = path.with_extension("tmp");
        let new: Vec<u8> = (0..300_000u32).map(|i| (i * 7) as u8).collect();
        {
            let stage = staging_file(&tmp).unwrap();
            let mut file = Mapped::create(&stage, new.len()).expect("a new file, mapped");
            file.bytes_mut().copy_from_slice(&new);
            assert!(staging_file(&tmp).is_err(), "second save cannot truncate the first");
            assert_eq!(Blob::of(dir.path()).bytes(), &old[..]);
            drop(file);
            replace_library(dir.path(), &tmp).unwrap();
        }
        assert!(!tmp.exists());
        // The mapping still reads the old library.
        assert_eq!(blob.bytes(), &old[..]);
        drop(blob);
        // The next start reads the new one, wherever the save left it.
        assert_eq!(Blob::of(dir.path()).bytes(), &new[..]);
        assert!(!dir.path().join(NEXT_FILE).exists());
    }

    /// The bytes at `at` of the pattern the test below writes.
    fn pattern(at: usize, out: &mut [u8]) {
        for (i, word) in out.chunks_exact_mut(4).enumerate() {
            let v = ((at / 4 + i) as u32).wrapping_mul(2_654_435_761).wrapping_add(1);
            word.copy_from_slice(&v.to_le_bytes());
        }
    }

    /// A file of `len` bytes (whole MiB) of [`pattern`], written past the
    /// system's cache: none of its pages is in memory afterwards. False
    /// where the folder's file system does not take such writes.
    fn write_uncached(path: &std::path::Path, len: usize) -> bool {
        use std::io::Write;
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH
        const UNCACHED: u32 = 0x2000_0000 | 0x8000_0000;
        const CHUNK: usize = 1 << 20;
        let Ok(mut file) = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(UNCACHED)
            .open(path)
        else {
            return false;
        };
        // Such writes want a buffer on a sector boundary.
        let mut store = vec![0u8; CHUNK + 4096];
        let start = store.as_ptr().align_offset(4096);
        for at in (0..len).step_by(CHUNK) {
            let chunk = &mut store[start..start + CHUNK];
            pattern(at, chunk);
            if file.write_all(chunk).is_err() {
                return false;
            }
        }
        true
    }

    /// The device loss of runs 72, 73 and 82: the library's file is
    /// replaced while it is mapped, and pages of the mapping that were not
    /// in memory then are read afterwards (in the runs: pages the trim let
    /// go and Windows gave to something else). With the file's handle kept
    /// open they still read as the old file. (With it closed, as before,
    /// all but the first few read as zeros on the PC this was found on.)
    #[test]
    fn a_replaced_library_file_still_reads_from_the_disk() {
        const LEN: usize = 8 << 20;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(LIBRARY_FILE);
        if !write_uncached(&path, LEN) {
            return; // no uncached writes here: nothing to show
        }
        let mapped = Mapped::open_holding(&path, true).expect("the file, mapped");
        // A save: the new library, renamed over the mapped one.
        let tmp = path.with_extension("tmp");
        {
            let stage = staging_file(&tmp).unwrap();
            let mut file = Mapped::create(&stage, LEN).expect("a new file, mapped");
            file.bytes_mut().fill(0xEE);
        }
        replace_library(dir.path(), &tmp).unwrap();
        // Every page of the old mapping, read for the first time now.
        let mut expected = vec![0u8; 4096];
        for (page, bytes) in mapped.bytes().chunks(4096).enumerate() {
            pattern(page * 4096, &mut expected);
            assert!(bytes == &expected[..], "page {page} of the replaced library no longer reads as the old file");
        }
    }

    #[test]
    fn concurrent_write_atomically_never_fails_or_truncates() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("host-pipelines.bin");
        let threads: Vec<_> = (0..4)
            .map(|t| {
                let target = target.clone();
                std::thread::spawn(move || {
                    let payload = vec![b'a' + t as u8; 4096];
                    for _ in 0..30 {
                        write_atomically(&target, &payload).unwrap();
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let final_bytes = std::fs::read(&target).unwrap();
        assert_eq!(final_bytes.len(), 4096);
        assert!(final_bytes.iter().all(|&b| b == final_bytes[0]));
    }

    #[test]
    fn rt_on_stamp_matches_detects_stale_and_current_keys() {
        let dir = tempfile::tempdir().unwrap();
        let stamp = dir.path().join(RT_STAMP_FILE);
        assert!(!stamp_matches(&stamp, "abc123"), "missing stamp must not match");
        std::fs::write(&stamp, "oldkey\n").unwrap();
        assert!(!stamp_matches(&stamp, "abc123"), "stale stamp must not match");
        std::fs::write(&stamp, "abc123\n").unwrap();
        assert!(stamp_matches(&stamp, "abc123"), "matching stamp must pass");
    }

    #[test]
    fn rt_off_v2_library_store_defer_never_blocks_on_save_write_lock() {
        use std::ffi::OsStr;
        assert!(!defer_store_for(None));
        assert!(!defer_store_for(Some(OsStr::new("0"))));
        assert!(defer_store_for(Some(OsStr::new("1"))));

        let lock = RwLock::new(());
        let pending: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let mut stored = Vec::new();

        // Unlocked: stores immediately without touching pending queue.
        assert!(try_store_or_defer(&lock, &pending, 4, 10, |v| stored.push(v)));
        assert_eq!(stored, vec![10]);
        assert!(pending.lock().unwrap().is_empty());

        // Write-locked (simulating 1-4 s host-pipelines.bin serialisation):
        // returns immediately and queues up to cap without blocking!
        let _write = lock.write().unwrap();
        assert!(!try_store_or_defer(&lock, &pending, 2, 20, |v| stored.push(v)));
        assert!(!try_store_or_defer(&lock, &pending, 2, 30, |v| stored.push(v)));
        assert!(!try_store_or_defer(&lock, &pending, 2, 40, |v| stored.push(v)));
        assert_eq!(stored, vec![10]);
        assert_eq!(*pending.lock().unwrap(), vec![20, 30]);
        drop(_write);

        // After write lock drops, deferred stores drain cleanly.
        let drained = std::mem::take(&mut *pending.lock().unwrap());
        for item in drained {
            assert!(try_store_or_defer(&lock, &pending, 2, item, |v| stored.push(v)));
        }
        assert_eq!(stored, vec![10, 20, 30]);
        assert!(pending.lock().unwrap().is_empty());
    }

    #[test]
    fn ram_tex_deep_library_save_deferral_prevents_world_entry_storm() {
        use std::time::Duration;
        // Unset cache_diet: exact baseline behavior (first automatic save runs).
        assert!(!should_defer_save(false, false, true, None, 5));
        assert!(should_defer_save(false, false, true, Some(Duration::from_secs(10)), 5));
        assert!(!should_defer_save(false, false, true, Some(Duration::from_secs(601)), 5));

        // cache_diet=true: defer first automatic save at world entry when pressured or small batch.
        assert!(should_defer_save(false, true, true, None, 5));
        assert!(should_defer_save(false, true, true, None, 200));
        assert!(should_defer_save(false, true, false, None, 10));
        assert!(!should_defer_save(false, true, false, None, 64));
        // Tiny early-pipelines.txt save (added == 0) is not deferred.
        assert!(!should_defer_save(false, true, true, None, 0));
        // Forced exit save (now == true) NEVER defers.
        assert!(!should_defer_save(true, true, true, None, 5));
        assert!(!should_defer_save(true, true, true, Some(Duration::from_secs(1)), 5));
    }

    #[test]
    fn hwrt_perf_pipeline_library_defers_rt_stores_and_sweeps_rt_tmp() {
        use std::ffi::OsStr;
        // Unset hw_rt_perf: exact baseline behavior (OFF when env unset).
        assert!(!defer_store_for_with_rt(None, false));
        assert!(!defer_store_for_with_rt(Some(OsStr::new("0")), false));
        assert!(defer_store_for_with_rt(Some(OsStr::new("1")), false));
        // Under VICTORY_HW_RT_PERF=1: defers host-pipelines-rt.bin stores unless explicitly disabled with =0.
        assert!(defer_store_for_with_rt(None, true));
        assert!(!defer_store_for_with_rt(Some(OsStr::new("0")), true));
        assert!(defer_store_for_with_rt(Some(OsStr::new("1")), true));

        // Abandoned host-pipelines-rt.bin.<pid>.tmp cleanup enabled under VICTORY_HW_RT_PERF=1.
        assert_eq!(stale_staging_pid_for("host-pipelines-rt.bin.1234.tmp", 99, |_| false, false), None);
        assert_eq!(stale_staging_pid_for("host-pipelines-rt.bin.1234.tmp", 99, |_| false, true), Some(1234));
        assert_eq!(stale_staging_pid_for("host-pipelines-rt.bin.1234.tmp", 99, |_| true, true), None);
        assert_eq!(stale_staging_pid_for("host-pipelines.bin.1234.tmp", 99, |_| false, true), Some(1234));
    }

    #[test]
    fn darner_vram_stale_library_skipped_unless_keep_old() {
        let dir = tempfile::tempdir().unwrap();
        // No library: nothing to leave out.
        assert!(!made_by_another_build(dir.path(), false));
        assert!(matches!(load_blob(dir.path(), false), Blob::None));
        // A library from a build before the translator file (both primary and pending).
        for file in [LIBRARY_FILE, NEXT_FILE] {
            let sub = tempfile::tempdir().unwrap();
            std::fs::write(sub.path().join(file), b"old library").unwrap();
            assert!(made_by_another_build(sub.path(), false));
            assert!(matches!(load_blob(sub.path(), false), Blob::None));
            // `keep_old` (`VICTORY_LIBRARY_KEEP_OLD=1`) still reads it.
            assert!(!made_by_another_build(sub.path(), true));
            assert_eq!(load_blob(sub.path(), true).bytes(), b"old library");
        }
        // Another translator marker: skipped unless keep_old.
        std::fs::write(dir.path().join(LIBRARY_FILE), b"old").unwrap();
        std::fs::write(dir.path().join(TRANSLATOR_FILE), b"another 1").unwrap();
        assert!(made_by_another_build(dir.path(), false));
        assert!(matches!(load_blob(dir.path(), false), Blob::None));
        assert_eq!(load_blob(dir.path(), true).bytes(), b"old");
        // A replacement writes ours beside it, so the next open loads it.
        let tmp = dir.path().join("test.tmp");
        std::fs::write(&tmp, b"new").unwrap();
        replace_library(dir.path(), &tmp).unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.path().join(TRANSLATOR_FILE)).unwrap(),
            crate::shader_key::translator_id()
        );
        assert!(!made_by_another_build(dir.path(), false));
        assert_eq!(load_blob(dir.path(), false).bytes(), b"new");
    }

    #[test]
    fn darner_vram_replace_library_supersedes_pending_next() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(LIBRARY_FILE), b"old").unwrap();
        std::fs::write(dir.path().join(NEXT_FILE), b"pending").unwrap();
        let tmp = dir.path().join("fresh.tmp");
        std::fs::write(&tmp, b"newest").unwrap();
        replace_library(dir.path(), &tmp).unwrap();
        assert_eq!(std::fs::read(dir.path().join(NEXT_FILE)).unwrap(), b"newest");
        assert_eq!(load_blob(dir.path(), false).bytes(), b"newest");
    }
}
