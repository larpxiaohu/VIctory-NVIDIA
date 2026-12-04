//! First uploads of textures picked by index on a copy queue of their own
//! (`VICTORY_UPLOAD_AHEAD`): read, detiled and copied by threads of ours as
//! soon as the texture pass has made them, and the slots that wait for them
//! shown when the copy has run. Recorded into the pass's list, as every other
//! upload is, the copy ran with the frame that needs it, so a slot that shows
//! its texture only after its upload ([`crate::descriptor::host::show_after`])
//! was black or grey in that frame, and in the next.
//!
//! Only a texture that no list has used is taken: made in the last second,
//! in the common state, and never asked for an upload before
//! ([`crate::resource::HostTexture::ahead`]). It stays in the common state
//! (a copy queue's copies leave it there), from which the card's shaders read
//! it as any texture.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Threading::CreateEventW;
use windows::core::Interface;

use super::Staging;
use crate::object::This;
use crate::resource::HostTexture;

/// [`HostTexture::ahead`]: no upload was asked for yet; one is on its way
/// here; it has run; one was recorded into a list.
pub(crate) const NONE: u8 = 0;
const PENDING: u8 = 1;
const DONE: u8 = 2;
pub(crate) const LISTED: u8 = 3;

/// Bytes of title memory on their way at most: past it uploads go into the
/// lists, as before.
const MOST: u64 = 96 << 20;
/// Bytes and textures of one submission at most (default and with
/// `VICTORY_UPLOAD_AHEAD_MORE=1`).
const BATCH: (u64, usize) = (16 << 20, 64);
const BATCH_MORE: (u64, usize) = (8 << 20, 48);
const WORKERS_MORE: usize = 4;

/// Whether it is on (`VICTORY_UPLOAD_AHEAD`; off).
pub(crate) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_UPLOAD_AHEAD") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UPLOAD_AHEAD").is_some_and(|v| v != "0"))
}

/// Whether extended copy-queue uploads are on (`VICTORY_UPLOAD_AHEAD_MORE=1`;
/// off by default): routes `shows_other` / `copy.grown` sharp-mip upgrades onto
/// the copy queue without neutral flashes, uses detached staging with
/// worker-side upload-memory zeroing (zero global `STAGING` lock traffic on
/// the pass thread), verifies the copy fence before publishing (after Darner
/// `4e04574` and `cc3a00d`), and pipelines 4 copy-queue workers with a
/// pressure-aware 64 MiB cap on <=32 GiB hosts.
pub(crate) fn more() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_UPLOAD_AHEAD_MORE") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UPLOAD_AHEAD_MORE").is_some_and(|v| v == "1"))
}

fn most_bytes(extended: bool, limited_ram: bool, pressured: bool) -> u64 {
    if !limited_ram {
        MOST
    } else if extended && !pressured {
        64 << 20
    } else {
        32 << 20
    }
}

/// True iff the copy-queue fence reached `expected` without device removal
/// (`u64::MAX`). Ported from Darner `4e04574` (`GraVI`, GPL-3.0-or-later).
fn verify_copy_fence_value(completed: u64, expected: u64) -> bool {
    completed != u64::MAX && completed >= expected
}

/// An upload on its way.
pub(crate) struct Job {
    staging: Arc<Staging>,
    copy: Arc<HostTexture>,
    asked: std::time::Instant,
    /// Claimed under `VICTORY_UPLOAD_AHEAD_MORE=1` (detached staging,
    /// fence-verified completion, `copy.grown` / `levels_changed` support).
    extended: bool,
    /// What to do when it has run; `None`: it has.
    then: Mutex<Option<Vec<Box<dyn FnOnce() + Send>>>>,
}

impl Job {
    /// Calls `f` when the copy has run: now if it has.
    pub(crate) fn then(&self, f: impl FnOnce() + Send + 'static) {
        let mut then = self.then.lock().unwrap_or_else(|e| e.into_inner());
        match then.as_mut() {
            Some(then) => then.push(Box::new(f)),
            None => {
                drop(then);
                f();
            }
        }
    }

    /// The title memory address and byte length this job reads.
    pub(crate) fn memory(&self) -> (u64, u64) {
        let (at, len) = self.staging.memory();
        (at as u64, len as u64)
    }

    /// Bytes of title memory this job uploads.
    pub(crate) fn read_bytes(&self) -> u64 {
        self.staging.read as u64
    }

    /// Whether all title memory for this job is mapped (mirrors `texture::staged`).
    pub(crate) fn is_whole(&self, resource: This, ask: bool) -> bool {
        !ask || super::is_whole(resource, self.staging.memory, self.staging.read)
    }
}

/// What a texture asked for here gets.
pub(crate) enum Taken {
    /// A job of its own, to be [`send`] once what follows it is added.
    New(Arc<Job>),
    /// One already on its way, or that has run.
    Known(Arc<Job>),
}

impl Taken {
    /// `(bytes, whole)` for pass-thread accounting without touching global `STAGING`.
    /// Duplicate slots referencing an already-in-flight job report `(0, true)`
    /// so bytes are not double-counted against the pass budget.
    pub(crate) fn staged_info(&self, resource: This, ask: bool) -> (u64, bool) {
        match self {
            Taken::New(job) => (job.read_bytes(), job.is_whole(resource, ask)),
            Taken::Known(_) => (0, true),
        }
    }

    /// Title memory `(address, len)` for post-upload recheck fingerprinting.
    pub(crate) fn memory(&self) -> (u64, u64) {
        match self {
            Taken::New(job) | Taken::Known(job) => job.memory(),
        }
    }
}

static QUEUE: (Mutex<VecDeque<Arc<Job>>>, Condvar) = (Mutex::new(VecDeque::new()), Condvar::new());
/// Those on their way, by host copy ([`HostTexture::serial`]).
static ON_THEIR_WAY: Mutex<Vec<(u64, Arc<Job>)>> = Mutex::new(Vec::new());
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static LANDED: Condvar = Condvar::new();
static BYTES: AtomicU64 = AtomicU64::new(0);
/// Since the start: uploads, bytes, microseconds from the asking until the
/// copy had run, the longest; askings turned down; waits of lists.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Takes the first upload of `resource`'s levels from `first` on, `there` of
/// whose bytes are mapped (`u64::MAX`: not known). `None`: the list's.
#[allow(dead_code)]
pub(crate) fn take(resource: This, first: u32, there: u64) -> Option<Taken> {
    if on() { claim(resource, first, there) } else { None }
}

/// Like [`take`], taking pass-thread context (`shows_other`, `fresh`) so
/// `VICTORY_UPLOAD_AHEAD_MORE=1` can route `shows_other` / `copy.grown`
/// sharp-mip upgrades onto the copy queue without re-scanning `pool::fresh`.
pub(crate) fn take_slot(resource: This, first: u32, there: u64, shows_other: bool, fresh: bool) -> Option<Taken> {
    if !on() {
        return None;
    }
    let extended = more();
    if shows_other && !extended {
        return None;
    }
    claim_with(resource, first, there, extended, shows_other, Some(fresh))
}

fn claim(resource: This, first: u32, there: u64) -> Option<Taken> {
    claim_with(resource, first, there, false, false, None)
}

fn claim_with(
    resource: This,
    first: u32,
    there: u64,
    extended: bool,
    shows_other: bool,
    fresh_hint: Option<bool>,
) -> Option<Taken> {
    workers()?;
    let turned_down = || {
        STATS[4].fetch_add(1, Relaxed);
        None
    };
    let copy = crate::resource::host_copy(resource)?;
    if copy.ahead.load(Relaxed) == PENDING {
        let way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        return way.iter().find(|(serial, _)| *serial == copy.serial).map(|(_, job)| Taken::Known(job.clone()));
    }
    let grown = copy.grown.load(Relaxed);
    if !extended && (grown || shows_other) {
        return turned_down();
    }
    let most = most_bytes(
        extended,
        crate::residency::limited_host_ram(),
        crate::residency::pressured() || crate::residency::critical_commit(),
    );
    // A `copy.grown` texture is a brand-new `HostTexture` from `want_level`
    // that no slot shows yet, even if it exceeded `TEXTURE_BLOCK` and fell back
    // to a committed resource outside `pool::RECENT`.
    let fresh_ok = (extended && grown) || fresh_hint.unwrap_or_else(|| crate::pool::fresh(&copy.texture));
    if !crate::residency::allow_staging_growth(false)
        || BYTES.load(Relaxed) >= most
        || copy.flags() & 0x7 != 0
        || copy.state.load(Relaxed) != 0
        || copy.tiled.is_some()
        || copy.holds.lock().unwrap_or_else(|e| e.into_inner()).is_some()
        || !fresh_ok
        || super::host_wrote(resource as usize)
        || crate::resource::is_aliased(resource)
    {
        return turned_down();
    }
    if copy.ahead.compare_exchange(NONE, PENDING, Relaxed, Relaxed).is_err() {
        return turned_down();
    }
    super::PICKING.set(Some(there));
    let staging = if extended {
        super::staging_detached(resource, &copy, first)
    } else {
        super::staging(resource, &copy, first)
    };
    super::PICKING.set(None);
    let Some(staging) = staging.filter(|s| {
        !s.on_demand && !s.is_gpu() && s.first == s.level0 && !s.uploaded.load(Relaxed) && s.once.load(Relaxed)
    }) else {
        copy.ahead.store(LISTED, Relaxed);
        return turned_down();
    };
    if super::no_wait() && super::fill_unlocked() {
        staging.expected.store(if there == u64::MAX { super::mapped_bytes(staging.memory, staging.read) } else { there }, Relaxed);
    }
    let job = Arc::new(Job {
        staging,
        copy,
        asked: std::time::Instant::now(),
        extended,
        then: Mutex::new(Some(Vec::new())),
    });
    BYTES.fetch_add(job.staging.read as u64, Relaxed);
    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        way.push((job.copy.serial, job.clone()));
        IN_FLIGHT.store(way.len(), std::sync::atomic::Ordering::Release);
    }
    Some(Taken::New(job))
}

/// Sends a job of [`take`] on its way.
pub(crate) fn send(job: &Arc<Job>) {
    QUEUE.0.lock().unwrap_or_else(|e| e.into_inner()).push_back(job.clone());
    QUEUE.1.notify_one();
}

/// Waits until every upload currently on its way here has finished copying
/// and run its completion callbacks (queuing slot flips into `FLIPS`).
/// Returns how many jobs were waited for.
pub(crate) fn drain() -> usize {
    if IN_FLIGHT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return 0;
    }
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    let waiting = way.len();
    let started = std::time::Instant::now();
    while !way.is_empty() && started.elapsed().as_millis() < 2000 {
        way = LANDED
            .wait_timeout(way, std::time::Duration::from_millis(50))
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    waiting
}

/// A list is about to record an upload into `copy`: one on its way here runs
/// first, and no other is taken after it.
pub(crate) fn listed(copy: &HostTexture) {
    if copy.ahead.compare_exchange(NONE, LISTED, Relaxed, Relaxed) != Err(PENDING) {
        return;
    }
    STATS[5].fetch_add(1, Relaxed);
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    let started = std::time::Instant::now();
    while way.iter().any(|(serial, _)| *serial == copy.serial) && started.elapsed().as_millis() < 1000 {
        way = LANDED.wait_timeout(way, std::time::Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// The copy queue and its threads, made on first use.
fn workers() -> Option<&'static ID3D12CommandQueue> {
    /// Free-threaded.
    struct Queue(ID3D12CommandQueue);
    // SAFETY: a command queue is free-threaded.
    unsafe impl Send for Queue {}
    // SAFETY: as above.
    unsafe impl Sync for Queue {}
    static WORKERS: OnceLock<Option<Queue>> = OnceLock::new();
    WORKERS
        .get_or_init(|| {
            let host = crate::host::host()?;
            // SAFETY: plain object creation.
            let queue: ID3D12CommandQueue = unsafe {
                host.device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY,
                        ..Default::default()
                    })
                    .ok()?
            };
            let count = if more() { WORKERS_MORE } else { 2 };
            for n in 0..count {
                let worker = Worker::new(&host.device, queue.clone()).ok()?;
                std::thread::Builder::new().name(format!("uploads ahead {n}")).spawn(move || worker.work()).ok()?;
            }
            Some(Queue(queue))
        })
        .as_ref()
        .map(|q| &q.0)
}

struct Worker {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    event: windows::core::Owned<HANDLE>,
}

// SAFETY: a worker's objects are its thread's own; the queue is free-threaded.
unsafe impl Send for Worker {}

impl Worker {
    fn new(device: &ID3D12Device, queue: ID3D12CommandQueue) -> windows::core::Result<Worker> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            Ok(Worker {
                queue, allocator, list,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                event: windows::core::Owned::new(CreateEventW(None, false, false, None)?),
            })
        }
    }

    fn work(self) {
        if crate::cores::offload_to_ccd1() {
            crate::cores::keep_off_the_frames_cores("uploads ahead");
        }
        let mut value = 0;
        let batch = if more() { BATCH_MORE } else { BATCH };
        loop {
            let mut jobs = Vec::new();
            {
                let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                while queue.is_empty() {
                    queue = QUEUE.1.wait(queue).unwrap_or_else(|e| e.into_inner());
                }
                let mut bytes = 0;
                while bytes < batch.0 && jobs.len() < batch.1
                    && let Some(job) = queue.pop_front()
                {
                    bytes += job.staging.read as u64;
                    jobs.push(job);
                }
            }
            value += 1;
            let verify = jobs.iter().any(|job| job.extended);
            let ok = match self.copy(&jobs, value) {
                Ok(()) if verify => {
                    // SAFETY: `self.fence` is this worker's live D3D12 fence.
                    let completed = unsafe { self.fence.GetCompletedValue() };
                    if !verify_copy_fence_value(completed, value) {
                        tracing::warn!(completed, expected = value, "uploads ahead copy fence did not complete");
                        false
                    } else {
                        true
                    }
                }
                Ok(()) => true,
                Err(e) => {
                    tracing::warn!(error = %e, "uploads ahead did not run");
                    !verify
                }
            };
            if ok {
                finish(jobs);
            } else {
                abort(jobs);
            }
        }
    }

    fn copy(&self, jobs: &[Arc<Job>], value: u64) -> windows::core::Result<()> {
        for job in jobs {
            job.staging.zero_if_needed();
            job.staging.refresh();
        }
        // SAFETY: this worker's allocator and list, whose last submission has
        // run; the jobs hold what the list names until after the wait.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            for job in jobs {
                job.record(&self.list);
            }
            self.list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.queue.Signal(&self.fence, value)?;
            crate::host::wait_or_poll_host_fence(&self.fence, value, *self.event, "texture upload ahead");
        }
        Ok(())
    }
}

impl Job {
    /// # Safety
    /// `list` is an open copy list, and the job lives until it has run.
    unsafe fn record(&self, list: &ID3D12GraphicsCommandList) {
        let (s, texture) = (&self.staging, &self.copy.texture);
        for (i, footprint) in s.footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: s.first - s.level0 + i as u32 },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(&s.buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: s.base + footprint.Offset, ..*footprint },
                },
            };
            // SAFETY: the caller's.
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
}

/// The jobs' copies failed or did not complete on the card: release their
/// in-flight accounting without marking them uploaded or flipping slots.
fn abort(jobs: Vec<Arc<Job>>) {
    for job in &jobs {
        let _ = job.copy.ahead.compare_exchange(PENDING, NONE, Relaxed, Relaxed);
        BYTES.fetch_sub(job.staging.read as u64, Relaxed);
    }
    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        way.retain(|(serial, _)| !jobs.iter().any(|job| job.copy.serial == *serial));
        IN_FLIGHT.store(way.len(), std::sync::atomic::Ordering::Release);
        LANDED.notify_all();
    }
}

/// The jobs' copies have run.
fn finish(jobs: Vec<Arc<Job>>) {
    for job in &jobs {
        let staging = &job.staging;
        if job.extended {
            let last = staging.last.lock().unwrap_or_else(|e| e.into_inner());
            // Keep pending draw-list refreshes if `listed()` timed out and
            // took over (after Darner `cc3a00d`, `tyr0nsur`, GPL-3.0-or-later).
            if staging.once.load(Relaxed) {
                staging.uploaded.store(true, Relaxed);
                staging.dirty.store(false, Relaxed);
                *staging.holds.lock().unwrap_or_else(|e| e.into_inner()) =
                    last.hash.map(|hash| super::HeldCopy::new(staging.first, hash));
            }
        } else {
            staging.uploaded.store(true, Relaxed);
            staging.dirty.store(false, Relaxed);
            staging.note_held();
        }
        job.copy.ahead.store(DONE, Relaxed);
        if job.extended && staging.first == staging.level0 && job.copy.grown.swap(false, Relaxed) {
            crate::descriptor::host::levels_changed(staging.memory as u64);
        }
        BYTES.fetch_sub(staging.read as u64, Relaxed);
    }
    for job in &jobs {
        let us = job.asked.elapsed().as_micros() as u64;
        let n = STATS[0].fetch_add(1, Relaxed) + 1;
        let bytes = STATS[1].fetch_add(job.staging.read as u64, Relaxed) + job.staging.read as u64;
        let all = STATS[2].fetch_add(us, Relaxed) + us;
        let most = STATS[3].fetch_max(us, Relaxed).max(us);
        if n == 1 || n.is_multiple_of(5000) {
            tracing::info!(
                "textures uploaded ahead of the lists (VICTORY_UPLOAD_AHEAD=1), since the start: {n}, {} MB, {:.1} ms from the asking until they were there, the longest {:.0}; {} turned down, {} waited for by lists",
                bytes >> 20,
                all as f64 / n as f64 / 1e3,
                most as f64 / 1e3,
                STATS[4].load(Relaxed),
                STATS[5].load(Relaxed)
            );
        }
        let then = job.then.lock().unwrap_or_else(|e| e.into_inner()).take();
        for f in then.into_iter().flatten() {
            f();
        }
    }
    // Remove from `ON_THEIR_WAY` only after `job.then` callbacks have queued
    // their `FLIPS` entries so `drain()` observes every flip ready to apply.
    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        way.retain(|(serial, _)| !jobs.iter().any(|job| job.copy.serial == *serial));
        IN_FLIGHT.store(way.len(), std::sync::atomic::Ordering::Release);
        LANDED.notify_all();
    }
    crate::descriptor::host::flip_now();
}

/// Whether `resource`'s host copy was filled here: no list still brings what
/// it shows.
pub(crate) fn there(resource: This) -> bool {
    crate::resource::made_copy(resource).is_some_and(|copy| copy.ahead.load(Relaxed) == DONE)
}

/// The state of [`HostTexture::ahead`] of a new host copy.
pub(crate) fn fresh() -> AtomicU8 {
    AtomicU8::new(NONE)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The texels of a placed texture arrive by the copy queue, all levels of
    /// them, and what waits for them is called then; a second asking finds the
    /// first on its way, and a later one is the list's.
    #[test]
    fn a_placed_texture_is_filled_ahead_of_the_lists() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(host) = crate::host::host() else { return };
        // 256x256 BC7, nine levels.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { (0..whole).for_each(|i| at.add(i).write((i * 13 + i / 509) as u8)) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        if !crate::pool::fresh(&copy.texture) {
            return;
        }
        assert!(!there(texture));
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
        let (told, heard) = std::sync::mpsc::channel();
        let also = told.clone();
        let Some(Taken::Known(same)) = claim(texture, 0, u64::MAX) else { panic!("not known") };
        assert!(Arc::ptr_eq(&job, &same));
        job.then(move || told.send(1).unwrap());
        same.then(move || also.send(2).unwrap());
        send(&job);
        let wait = std::time::Duration::from_secs(20);
        assert_eq!((heard.recv_timeout(wait), heard.recv_timeout(wait)), (Ok(1), Ok(2)));
        assert!(there(texture) && claim(texture, 0, u64::MAX).is_none());
        // Level 0 as the card has it, and as the layout says.
        let layout = crate::resource::texture_memory(texture)
            .and_then(|(_, d)| crate::resource::texture_layout(&d).map(|t| t.planes[0].layout.clone()))
            .unwrap();
        let (pitch, rows) = (1024usize, 64usize);
        let mut expected = vec![0u8; pitch * rows];
        // SAFETY: the memory above.
        let tiled = unsafe { std::slice::from_raw_parts(at, whole) };
        layout.detile(tiled, 0, 0, &mut expected, pitch, pitch * rows).unwrap();
        let back = host.read_back_buffer((pitch * rows) as u64).unwrap();
        let list = host.new_list().unwrap();
        list.close();
        list.reset();
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(98),
                Width: 256,
                Height: 256,
                Depth: 1,
                RowPitch: pitch as u32,
            },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&back) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list, live resources; the mapping spans the buffer.
        unsafe {
            list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.close();
            host.execute(&[&list]);
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            let seen = std::slice::from_raw_parts(data.cast::<u8>(), pitch * rows);
            assert!(seen == expected.as_slice(), "level 0's blocks");
            back.Unmap(0, None);
        }
    }

    #[test]
    fn drain_waits_until_then_callbacks_have_run() {
        use std::sync::atomic::AtomicBool;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(_host) = crate::host::host() else { return };
        let desc = [3u32, 0, 0, 0, 128, 0, 128, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays for the test.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes(at, 0x5a, whole) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        if !crate::pool::fresh(&copy.texture) {
            return;
        }
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
        let ran = Arc::new(AtomicBool::new(false));
        let flag = ran.clone();
        job.then(move || flag.store(true, std::sync::atomic::Ordering::Release));
        send(&job);
        assert!(drain() >= 1);
        assert!(ran.load(std::sync::atomic::Ordering::Acquire), "job.then callback must run before drain() returns");
        assert_eq!(drain(), 0);
    }

    #[test]
    fn unset_switch_preserves_legacy_limits_and_fence_checks() {
        // Default switch state must be off when VICTORY_UPLOAD_AHEAD_MORE is unset.
        if std::env::var_os("VICTORY_UPLOAD_AHEAD_MORE").is_none() {
            assert!(!more());
        }
        assert_eq!(most_bytes(false, true, false), 32 << 20);
        assert_eq!(most_bytes(false, false, false), MOST);
        assert_eq!(most_bytes(true, true, false), 64 << 20);
        assert_eq!(most_bytes(true, true, true), 32 << 20);
        assert_eq!(most_bytes(true, false, true), MOST);
        assert!(verify_copy_fence_value(5, 5));
        assert!(verify_copy_fence_value(7, 5));
        assert!(!verify_copy_fence_value(4, 5));
        assert!(!verify_copy_fence_value(u64::MAX, 5));
    }

    #[test]
    fn grown_texture_is_uploaded_ahead_detached_with_readback() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(host) = crate::host::host() else { return };
        if !crate::resource::held_only() {
            return;
        }
        // 512x512 BC7, 10 levels: start coarse at mip 4, then grow to mip 0.
        let desc = [3u32, 0, 0, 0, 512, 0, 512, 0xA_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays for the test process.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!at.is_null());
        // SAFETY: `whole` committed bytes at `at`.
        unsafe { (0..whole).for_each(|i| at.add(i).write((i.wrapping_mul(29) ^ (i >> 7)) as u8)) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 4);
        let coarse = crate::resource::host_copy(texture).unwrap();
        assert!(coarse.base > 0, "initial host copy should start at a coarse mip");

        // Upgrade to mip 0 -> replaces host copy with a brand-new `copy.grown == true`.
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        assert_eq!(copy.base, 0);
        assert!(copy.grown.load(Relaxed), "upgraded copy must carry grown=true");

        // With extended=false (switch unset), grown copy MUST be rejected (legacy behavior).
        assert!(claim_with(texture, 0, u64::MAX, false, false, None).is_none());
        assert!(claim_with(texture, 0, u64::MAX, false, true, Some(true)).is_none());
        assert_eq!(copy.ahead.load(Relaxed), NONE);

        // With extended=true (VICTORY_UPLOAD_AHEAD_MORE=1), grown copy is accepted
        // without touching global STAGING and deduplicates a second slot via Known.
        let Some(Taken::New(job)) = claim_with(texture, 0, u64::MAX, true, true, Some(false)) else {
            panic!("grown copy should be claimed in extended mode");
        };
        assert!(!crate::texture::is_staged(texture), "detached ahead staging must not enter global STAGING");
        let Some(Taken::Known(same)) = claim_with(texture, 0, u64::MAX, true, true, Some(false)) else {
            panic!("second slot for in-flight grown copy must receive Taken::Known");
        };
        assert!(Arc::ptr_eq(&job, &same));
        let (new_bytes, new_whole) = Taken::New(job.clone()).staged_info(texture, true);
        let (known_bytes, known_whole) = Taken::Known(same.clone()).staged_info(texture, true);
        assert!(new_bytes > 0 && new_whole);
        assert_eq!((known_bytes, known_whole), (0, true));

        let (told, heard) = std::sync::mpsc::channel();
        job.then(move || told.send(1u32).unwrap());
        send(&job);
        assert_eq!(heard.recv_timeout(std::time::Duration::from_secs(20)), Ok(1));
        let _ = drain();
        assert!(there(texture));
        assert!(!copy.grown.load(Relaxed), "finish() must clear copy.grown once level 0 lands");

        // Verify level 0 on the GPU matches CPU detiling bit-for-bit.
        let layout = crate::resource::texture_memory(texture)
            .and_then(|(_, d)| crate::resource::texture_layout(&d).map(|t| t.planes[0].layout.clone()))
            .unwrap();
        let (pitch, rows) = (2048usize, 128usize);
        let mut expected = vec![0u8; pitch * rows];
        // SAFETY: `whole` committed bytes at `at`.
        let tiled = unsafe { std::slice::from_raw_parts(at, whole) };
        layout.detile(tiled, 0, 0, &mut expected, pitch, pitch * rows).unwrap();
        let back = host.read_back_buffer((pitch * rows) as u64).unwrap();
        let list = host.new_list().unwrap();
        list.close();
        list.reset();
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(98),
                Width: 512,
                Height: 512,
                Depth: 1,
                RowPitch: pitch as u32,
            },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer alive across execute.
            pResource: unsafe { std::mem::transmute_copy(&back) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer alive across execute.
            pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: open list, live resources, valid readback buffer mapping.
        let matched = unsafe {
            list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.close();
            host.execute(&[&list]);
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            let seen = std::slice::from_raw_parts(data.cast::<u8>(), pitch * rows);
            let ok = seen == expected.as_slice();
            back.Unmap(0, None);
            ok
        };
        assert!(matched, "grown level 0 readback must match CPU detile bit-for-bit");
    }

    #[test]
    fn abort_resets_pending_without_publishing() {
        use std::sync::atomic::AtomicBool;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(_host) = crate::host::host() else { return };
        let desc = [3u32, 0, 0, 0, 128, 0, 128, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays for the test process.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: `whole` committed bytes at `at`.
        unsafe { std::ptr::write_bytes(at, 0x33, whole) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        if !crate::pool::fresh(&copy.texture) {
            return;
        }
        let Some(Taken::New(job)) = claim_with(texture, 0, u64::MAX, true, false, Some(true)) else {
            panic!("should claim fresh texture");
        };
        let ran = Arc::new(AtomicBool::new(false));
        let flag = ran.clone();
        job.then(move || flag.store(true, std::sync::atomic::Ordering::Release));
        let staging = job.staging.clone();
        abort(vec![job]);
        assert!(!ran.load(std::sync::atomic::Ordering::Acquire), "abort must not run job.then callbacks");
        assert!(!staging.uploaded.load(Relaxed), "abort must not mark staging uploaded");
        assert_eq!(copy.ahead.load(Relaxed), NONE, "abort must restore copy.ahead to NONE for retry");
    }

    /// CPU microbenchmark comparing pass-thread staging overhead:
    /// legacy (`staging` + `staged` + `staged_memory` + `unstage`, 4 `STAGING`
    /// locks + synchronous WC `write_bytes(0)`) vs extended detached ahead
    /// (`staging_detached` + `is_whole` + `memory`, 0 `STAGING` locks +
    /// worker-deferred zeroing).
    #[test]
    #[ignore = "CPU microbenchmark: run with -- --ignored --nocapture"]
    fn bench_ahead_detached_vs_legacy_pass_cpu() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(_host) = crate::host::host() else { return };
        for (label, dim, mips, iters) in [("256x256_BC7_64KB", 256u32, 9u32, 400usize), ("1024x1024_BC7_1MB", 1024u32, 11u32, 200usize)] {
            let desc = [3u32, 0, 0, 0, dim, 0, dim, (mips << 16) | 1, 98, 1, 0, 0x105, 0, 0];
            let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
            // SAFETY: memory of our own that stays for the test process.
            let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            // SAFETY: `whole` bytes committed.
            unsafe { std::ptr::write_bytes(at, 0x42, whole) };
            let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
            crate::resource::want_level(texture, 0);
            let copy = crate::resource::host_copy(texture).unwrap();

            // Warm up staging pool so subsequent iterations reuse pooled pieces (`again == true`).
            for _ in 0..8 {
                super::super::PICKING.set(Some(u64::MAX));
                let s = super::super::staging(texture, &copy, 0);
                super::super::PICKING.set(None);
                super::super::unstage(texture);
                drop(s);
            }

            let t0 = std::time::Instant::now();
            let mut legacy_bytes = 0u64;
            for _ in 0..iters {
                super::super::PICKING.set(Some(u64::MAX));
                let s = super::super::staging(texture, &copy, 0).expect("legacy staging");
                super::super::PICKING.set(None);
                let (b, _) = super::super::staged(texture, true).unwrap_or((0, true));
                let _ = super::super::staged_memory(texture);
                super::super::unstage(texture);
                legacy_bytes += b;
                drop(s);
            }
            let legacy_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let t1 = std::time::Instant::now();
            let mut detached_bytes = 0u64;
            let mut worker_zero_us = 0.0f64;
            for _ in 0..iters {
                super::super::PICKING.set(Some(u64::MAX));
                let s = super::super::staging_detached(texture, &copy, 0).expect("detached staging");
                super::super::PICKING.set(None);
                let _ = super::super::is_whole(texture, s.memory, s.read);
                let _ = s.memory();
                detached_bytes += s.read as u64;
                // Measure deferred zeroing separately (runs on worker thread, not pass thread).
                let tz = std::time::Instant::now();
                s.zero_if_needed();
                worker_zero_us += tz.elapsed().as_secs_f64() * 1e6;
                drop(s);
            }
            let detached_total_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let worker_zero_per_us = worker_zero_us / iters as f64;
            let detached_pass_us = (detached_total_us - worker_zero_per_us).max(0.0);
            assert_eq!(legacy_bytes, detached_bytes);
            println!(
                "MICROBENCH {label} ({iters} iters): legacy_pass={legacy_us:.2} us/tex, detached_pass={detached_pass_us:.2} us/tex, offloaded_wc_zero={worker_zero_per_us:.2} us/tex, pass_saved={:.2} us/tex ({:.1}%)",
                legacy_us - detached_pass_us,
                if legacy_us > 0.0 { (legacy_us - detached_pass_us) / legacy_us * 100.0 } else { 0.0 }
            );
        }
    }
}
