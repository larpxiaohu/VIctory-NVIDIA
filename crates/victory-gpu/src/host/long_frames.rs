//! Measurements between consecutive present completions, 10-second periodic
//! health summaries, and privacy-safe startup hardware/config headers.
//! Counters from other threads are attributed when operations finish; their
//! times can overlap each other.
use super::{
    CARD_CLOCK_US, LATE_WAITED, PREPARING, RELAY_STATS, RESIDENT, SPLIT, SUBMISSION_US, WHY_REMAP,
};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::FILETIME;
use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThreadId, GetProcessTimes, GetSystemTimes, GetThreadTimes,
    OpenThread, THREAD_QUERY_LIMITED_INFORMATION,
};

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::frame_trace::enabled()
            || std::env::var_os("VICTORY_LONG_FRAME_LINES").is_some_and(|v| v == "1")
    })
}

static PRESENT_US: AtomicU64 = AtomicU64::new(0);
static DXGI_US: AtomicU64 = AtomicU64::new(0);
static STREAMLINE_US: AtomicU64 = AtomicU64::new(0);
static EMPTY_TITLE_US: AtomicU64 = AtomicU64::new(0);
static WAITING_FOR_LISTS_US: AtomicU64 = AtomicU64::new(0);
static QUEUE_PRED_US: AtomicU64 = AtomicU64::new(0);
static PIPELINES: AtomicU64 = AtomicU64::new(0);
static PIPELINE_US: AtomicU64 = AtomicU64::new(0);

/// Cached from the existing 5-second host meter lines so the 10-second health
/// summary never takes an extra lock or extra DXGI call.
static CACHED_VRAM_USED_MB: AtomicU64 = AtomicU64::new(0);
static CACHED_VRAM_BUDGET_MB: AtomicU64 = AtomicU64::new(0);
static CACHED_UNSIZED_WIN_COUNT: AtomicU64 = AtomicU64::new(0);
static CACHED_UNSIZED_WIN_MB: AtomicU64 = AtomicU64::new(0);

pub(super) fn note_vram_mb(used_mb: u64, budget_mb: u64) {
    CACHED_VRAM_USED_MB.store(used_mb, Relaxed);
    CACHED_VRAM_BUDGET_MB.store(budget_mb, Relaxed);
}

pub(super) fn note_unsized_windows(count: u64, mb: u64) {
    CACHED_UNSIZED_WIN_COUNT.store(count, Relaxed);
    CACHED_UNSIZED_WIN_MB.store(mb, Relaxed);
}

pub(super) fn present(start: Option<Instant>) {
    if let Some(start) = start {
        PRESENT_US.fetch_add(start.elapsed().as_micros() as u64, Relaxed);
    }
}

pub(super) fn dxgi(start: Option<Instant>) {
    if let Some(start) = start {
        DXGI_US.fetch_add(start.elapsed().as_micros() as u64, Relaxed);
    }
}

pub(super) fn streamline(start: Option<Instant>) {
    if let Some(start) = start {
        STREAMLINE_US.fetch_add(start.elapsed().as_micros() as u64, Relaxed);
    }
}

pub(crate) fn empty_title(start: Option<Instant>) {
    if let Some(start) = start {
        EMPTY_TITLE_US.fetch_add(start.elapsed().as_micros() as u64, Relaxed);
    }
}

pub(crate) fn waiting_for_lists(start: Option<Instant>) {
    if let Some(start) = start {
        WAITING_FOR_LISTS_US.fetch_add(start.elapsed().as_micros() as u64, Relaxed);
    }
}

pub(crate) fn queue_predicate(start: Option<Instant>) {
    if let Some(start) = start {
        QUEUE_PRED_US.fetch_add(start.elapsed().as_micros() as u64, Relaxed);
    }
}

pub(crate) fn pipeline_wait(took: Duration) {
    if enabled() {
        PIPELINES.fetch_add(1, Relaxed);
        PIPELINE_US.fetch_add(took.as_micros() as u64, Relaxed);
    }
}

/// Registered once at worker startup. Retained handles allow one cheap sample
/// per worker per reporting interval, including CPU consumed before an exit.
static WORKERS: Mutex<Vec<std::os::windows::io::OwnedHandle>> = Mutex::new(Vec::new());
pub(crate) fn list_worker() {
    if enabled() {
        // SAFETY: query access to the calling thread. Process-lifetime workers.
        let h = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, GetCurrentThreadId()) };
        if !h.is_null() {
            use std::os::windows::io::{FromRawHandle, OwnedHandle};
            // SAFETY: OpenThread transferred ownership of this valid handle.
            let handle = unsafe { OwnedHandle::from_raw_handle(h) };
            WORKERS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(handle);
        }
    }
}

fn ticks(t: FILETIME) -> u64 {
    u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime)
}

#[derive(Clone, Copy)]
struct Cpu {
    process: u64,
    idle: u64,
    system: u64,
    workers: u64,
    n: usize,
}

/// Process + system CPU ticks only (no `WORKERS` mutex), safe for occasional
/// >50 ms hitch lines and 1-second health ticks.
#[derive(Clone, Copy)]
struct ProcSysCpu {
    process: u64,
    idle: u64,
    system: u64,
}

impl ProcSysCpu {
    fn read() -> Option<Self> {
        let zero = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let (mut created, mut ended, mut kernel, mut user, mut idle) =
            (zero, zero, zero, zero, zero);
        // SAFETY: all output pointers refer to initialized, distinct FILETIMEs.
        unsafe {
            if GetProcessTimes(
                GetCurrentProcess(),
                &mut created,
                &mut ended,
                &mut kernel,
                &mut user,
            ) == 0
            {
                return None;
            }
            let process = ticks(kernel) + ticks(user);
            if GetSystemTimes(&mut idle, &mut kernel, &mut user) == 0 {
                return None;
            }
            let system = ticks(kernel) + ticks(user); // kernel includes idle
            Some(Self {
                process,
                idle: ticks(idle),
                system,
            })
        }
    }
}

/// `(idle_cores, total_cores, bg_steal_cores)` over a wall window of `wall_s`.
fn cpu_steal_cores(from: ProcSysCpu, to: ProcSysCpu, wall_s: f64) -> Option<(f64, f64, f64)> {
    if wall_s < 0.005 {
        return None;
    }
    let s = |end: u64, start: u64| end.saturating_sub(start) as f64 / 1e7;
    let sys_s = s(to.system, from.system);
    if sys_s <= 0.0 {
        return None;
    }
    let idle_s = s(to.idle, from.idle).min(sys_s);
    let proc_s = s(to.process, from.process);
    let total_cores = sys_s / wall_s;
    let idle_cores = idle_s / wall_s;
    let bg_steal = ((sys_s - idle_s) - proc_s).max(0.0) / wall_s;
    Some((idle_cores, total_cores, bg_steal))
}

impl Cpu {
    fn read() -> Option<Self> {
        let base = ProcSysCpu::read()?;
        let zero = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let (mut created, mut ended, mut kernel, mut user) = (zero, zero, zero, zero);
        // SAFETY: all output pointers refer to initialized, distinct FILETIMEs.
        unsafe {
            let handles = WORKERS.lock().unwrap_or_else(|e| e.into_inner());
            let mut workers = 0;
            use std::os::windows::io::AsRawHandle;
            for handle in handles.iter() {
                if GetThreadTimes(
                    handle.as_raw_handle(),
                    &mut created,
                    &mut ended,
                    &mut kernel,
                    &mut user,
                ) == 0
                {
                    return None;
                }
                workers += ticks(kernel) + ticks(user);
            }
            Some(Self {
                process: base.process,
                idle: base.idle,
                system: base.system,
                workers,
                n: handles.len(),
            })
        }
    }
}

#[derive(Clone, Copy, Default)]
struct MemSnapshot {
    ws_mb: u64,
    private_mb: u64,
    page_faults: u32,
    total_phys_mb: u64,
    avail_phys_mb: u64,
    commit_limit_mb: u64,
    commit_avail_mb: u64,
}

impl MemSnapshot {
    fn read() -> Self {
        let mut out = Self::default();
        let mut pmc = PROCESS_MEMORY_COUNTERS {
            cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            ..Default::default()
        };
        // SAFETY: our own process pseudo-handle and a sized structure.
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) } != 0 {
            out.ws_mb = (pmc.WorkingSetSize as u64) >> 20;
            out.private_mb = (pmc.PagefileUsage as u64) >> 20;
            out.page_faults = pmc.PageFaultCount;
        }
        // SAFETY: plain POD struct zeroed and initialized with its byte length.
        let mut ms: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        ms.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut ms) } != 0 {
            out.total_phys_mb = ms.ullTotalPhys >> 20;
            out.avail_phys_mb = ms.ullAvailPhys >> 20;
            out.commit_limit_mb = ms.ullTotalPageFile >> 20;
            out.commit_avail_mb = ms.ullAvailPageFile >> 20;
        }
        out
    }
}

#[derive(Clone, Copy)]
struct Sample {
    draws: u64,
    prep: u64,
    copies: u64,
    textures: u64,
    lists_steps: u64,
    refresh: u64,
    submit_lock: u64,
    descriptors: u64,
    remap: u64,
    card_wait: u64,
    landing: u64,
    idle: u64,
    card_behind: u64,
    empty_title: u64,
    wait_lists: u64,
    queue_pred: u64,
    present: u64,
    dxgi: u64,
    streamline: u64,
    pipelines: u64,
    pipeline_us: u64,
    resident: u64,
}

impl Sample {
    fn read() -> Self {
        Self {
            draws: crate::draw::drawn(),
            prep: SUBMISSIONS.total(&SUBMISSION_US, 0),
            copies: PREP.total(&PREPARING, 0),
            textures: PREP.total(&PREPARING, 2),
            lists_steps: PARTS.total(&SPLIT, 2),
            refresh: PARTS.total(&SPLIT, 6),
            submit_lock: PARTS.total(&SPLIT, 11),
            descriptors: PARTS
                .total(&SPLIT, 14)
                .wrapping_add(PARTS.total(&SPLIT, 15)),
            remap: SETTLES.total(&LATE_WAITED, WHY_REMAP),
            card_wait: SUBMISSIONS.total(&SUBMISSION_US, 1),
            landing: RELAY.total(&RELAY_STATS, 4),
            idle: CLOCK.total(&CARD_CLOCK_US, 0),
            card_behind: CLOCK.total(&CARD_CLOCK_US, 1),
            empty_title: EMPTY_TITLE_US.load(Relaxed),
            wait_lists: WAITING_FOR_LISTS_US.load(Relaxed),
            queue_pred: QUEUE_PRED_US.load(Relaxed),
            present: PRESENT_US.load(Relaxed),
            dxgi: DXGI_US.load(Relaxed),
            streamline: STREAMLINE_US.load(Relaxed),
            pipelines: PIPELINES.load(Relaxed),
            pipeline_us: PIPELINE_US.load(Relaxed),
            resident: RESIDENT[1].load(Relaxed),
        }
    }
}

/// Best available title-wait attribution (ms): exact `queue/behind` empty-lane
/// sleep time when async submit is active, else card-clock idle time not spent
/// behind our own submitting thread.
fn resolve_title_wait_ms(empty_title_ms: f64, card_idle_ms: f64, card_behind_ms: f64) -> f64 {
    if empty_title_ms > 0.0 {
        empty_title_ms
    } else {
        (card_idle_ms - card_behind_ms).max(0.0)
    }
}

#[derive(Default)]
struct Cap {
    shown: u32,
    suppressed: u32,
}
impl Cap {
    fn admit(&mut self) -> bool {
        if self.shown < 4 {
            self.shown += 1;
            true
        } else {
            self.suppressed += 1;
            false
        }
    }
}

pub(super) struct Lines {
    last: Sample,
    since: Instant,
    cpu: Option<Cpu>,
    cap: Cap,
    /// Baseline for per-hitch CPU steal & page-fault deltas (updated every 1 s
    /// and on each logged >50 ms frame; zero syscalls on normal frames).
    hitch_cpu: Option<ProcSysCpu>,
    hitch_cpu_at: Instant,
    last_cores: (f64, f64, f64),
    hitch_pf: u32,
}

impl Lines {
    pub(super) fn new() -> Self {
        let now = Instant::now();
        let cpu = Cpu::read();
        let hitch_cpu = cpu.map(|c| ProcSysCpu {
            process: c.process,
            idle: c.idle,
            system: c.system,
        });
        let mem = MemSnapshot::read();
        let threads = std::thread::available_parallelism().map_or(0.0, |n| n.get() as f64);
        Self {
            last: Sample::read(),
            since: now,
            cpu,
            cap: Cap::default(),
            hitch_cpu,
            hitch_cpu_at: now,
            last_cores: (threads, threads, 0.0),
            hitch_pf: mem.page_faults,
        }
    }

    pub(super) fn frame(&mut self, now: Instant, length: Duration, hwnd: usize) {
        let b = Sample::read();
        let a = std::mem::replace(&mut self.last, b);
        if now.duration_since(self.since) >= Duration::from_secs(1) {
            let wall = now.duration_since(self.since).as_secs_f64();
            let current = Cpu::read();
            let capped = self.cap.suppressed;
            if let (Some(from), Some(to)) = (self.cpu, current) {
                let seconds = |end: u64, start: u64| end.saturating_sub(start) as f64 / 1e7;
                let idle = seconds(to.idle, from.idle);
                let system = seconds(to.system, from.system);
                let proc = seconds(to.process, from.process);
                if let Some(cores) = cpu_steal_cores(
                    ProcSysCpu {
                        process: from.process,
                        idle: from.idle,
                        system: from.system,
                    },
                    ProcSysCpu {
                        process: to.process,
                        idle: to.idle,
                        system: to.system,
                    },
                    wall,
                ) {
                    self.last_cores = cores;
                }
                tracing::info!(
                    "CPU over {wall:.3} s wall: process {proc:.3} CPU-s, system idle {idle:.3}/{system:.3} CPU-s, {} list workers {:.3} CPU-s; {capped} long frames capped",
                    to.n,
                    seconds(to.workers, from.workers)
                );
            } else {
                tracing::info!(
                    "CPU times unavailable over {wall:.3} s wall; {capped} long frames capped"
                );
            }
            if let Some(c) = current {
                self.hitch_cpu = Some(ProcSysCpu {
                    process: c.process,
                    idle: c.idle,
                    system: c.system,
                });
                self.hitch_cpu_at = now;
            }
            self.hitch_pf = MemSnapshot::read().page_faults;
            self.cpu = current;
            self.since = now;
            self.cap = Cap::default();
        }
        if length <= Duration::from_millis(50)
            || (!crate::frame_trace::enabled() && !self.cap.admit())
        {
            return;
        }
        let ms = |end: u64, start: u64| end.wrapping_sub(start) as f64 / 1000.0;
        let wall = length.as_secs_f64() * 1000.0;
        let front = crate::front::foreground();
        let focused = crate::front::counts_as_ours(front, crate::front::root_owner(front), hwnd);

        // Only queried on logged >50 ms hitches (capped at 4/s); never on normal frames.
        let mem = MemSnapshot::read();
        let pf_delta = mem.page_faults.wrapping_sub(self.hitch_pf);
        self.hitch_pf = mem.page_faults;
        let (idle_cores, total_cores, bg_steal) =
            if let (Some(prev), Some(curr)) = (self.hitch_cpu, ProcSysCpu::read()) {
                let dt = now.duration_since(self.hitch_cpu_at).as_secs_f64();
                self.hitch_cpu = Some(curr);
                self.hitch_cpu_at = now;
                if let Some(cores) = cpu_steal_cores(prev, curr, dt) {
                    self.last_cores = cores;
                    cores
                } else {
                    self.last_cores
                }
            } else {
                self.last_cores
            };

        let idle_ms = ms(b.idle, a.idle);
        let behind_ms = ms(b.card_behind, a.card_behind);
        let empty_title_ms = ms(b.empty_title, a.empty_title);
        let title_wait_ms = resolve_title_wait_ms(empty_title_ms, idle_ms, behind_ms);

        tracing::info!(
            "long frame {wall:.1} ms: {} draws; preparing {:.1} ms (copies {:.1}, textures {:.1}, refresh {:.1}, lists_steps {:.1}, descriptor records/sweep {:.1}, submit_lock {:.1}); title_wait {title_wait_ms:.1}, waiting_for_lists {:.1}, queue_wait {:.1}; remap settles {:.1}, card waits {:.1}, relay landing {:.1}, estimated card queued {:.1}, present {:.1} (dxgi {:.1}, streamline {:.1}); {} pipeline waits {:.1} ms, MakeResident {:.1} ms, page_faults +{pf_delta}, avail_ram {} MB, proc_ram {} MB, sys_idle {idle_cores:.1}/{total_cores:.1} cores (bg_steal {bg_steal:.1}), foreground {focused}",
            b.draws.wrapping_sub(a.draws),
            ms(b.prep, a.prep),
            ms(b.copies, a.copies),
            ms(b.textures, a.textures),
            ms(b.refresh, a.refresh) / 1000.0,
            ms(b.lists_steps, a.lists_steps) / 1000.0,
            ms(b.descriptors, a.descriptors) / 1000.0,
            ms(b.submit_lock, a.submit_lock) / 1000.0,
            ms(b.wait_lists, a.wait_lists),
            ms(b.queue_pred, a.queue_pred),
            ms(b.remap, a.remap),
            ms(b.card_wait, a.card_wait),
            ms(b.landing, a.landing),
            (wall - idle_ms).max(0.0),
            ms(b.present, a.present),
            ms(b.dxgi, a.dxgi),
            ms(b.streamline, a.streamline),
            b.pipelines.wrapping_sub(a.pipelines),
            ms(b.pipeline_us, a.pipeline_us),
            ms(b.resident, a.resident),
            mem.avail_phys_mb,
            mem.ws_mb,
        );
    }
}

/// Compact 10-second health summary covering micro-hitches (33–50 ms),
/// hitches (>50 ms / >100 ms), p95/p99, RAM/paging, VRAM, unsized windows,
/// MakeResident totals, shader/pipeline cache stats, FG drops, and CPU steal.
/// Updated ONLY once per second from `Meter::frame()` (zero per-frame cost).
const HEALTH_CAP: usize = 2048;

pub(super) struct HealthSummary {
    since: Instant,
    seconds: u32,
    frames: u64,
    over_33: u64,
    micro_33_50: u64,
    over_50: u64,
    over_100: u64,
    max_ms: f32,
    intervals: Vec<f32>,
    peak_ws_mb: u64,
    min_avail_mb: u64,
    last_pf: u32,
    pf_window: u64,
    pf_total: u64,
    last_cpu: Option<ProcSysCpu>,
    last_cpu_at: Instant,
    min_idle_cores: f64,
    max_bg_steal: f64,
    total_cores: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct FrameBuckets {
    frames: u64,
    over_33: u64,
    micro_33_50: u64,
    over_50: u64,
    over_100: u64,
    median: f32,
    p95: f32,
    p99: f32,
    max_ms: f32,
}

fn summarize_intervals(samples: &mut [f32], frames: u64, over_33: u64, micro_33_50: u64, over_50: u64, over_100: u64, max_ms: f32) -> FrameBuckets {
    if samples.is_empty() {
        return FrameBuckets {
            frames,
            over_33,
            micro_33_50,
            over_50,
            over_100,
            median: 0.0,
            p95: 0.0,
            p99: 0.0,
            max_ms,
        };
    }
    samples.sort_unstable_by(f32::total_cmp);
    let at = |q: f32| samples[((samples.len() - 1) as f32 * q).round() as usize];
    FrameBuckets {
        frames,
        over_33,
        micro_33_50,
        over_50,
        over_100,
        median: at(0.5),
        p95: at(0.95),
        p99: at(0.99),
        max_ms: max_ms.max(samples[samples.len() - 1]),
    }
}

impl HealthSummary {
    pub(super) fn new() -> Self {
        let now = Instant::now();
        let mem = MemSnapshot::read();
        let threads = std::thread::available_parallelism().map_or(0.0, |n| n.get() as f64);
        Self {
            since: now,
            seconds: 0,
            frames: 0,
            over_33: 0,
            micro_33_50: 0,
            over_50: 0,
            over_100: 0,
            max_ms: 0.0,
            intervals: Vec::with_capacity(HEALTH_CAP),
            peak_ws_mb: mem.ws_mb,
            min_avail_mb: if mem.avail_phys_mb > 0 { mem.avail_phys_mb } else { u64::MAX },
            last_pf: mem.page_faults,
            pf_window: 0,
            pf_total: u64::from(mem.page_faults),
            last_cpu: ProcSysCpu::read(),
            last_cpu_at: now,
            min_idle_cores: threads,
            max_bg_steal: 0.0,
            total_cores: threads,
        }
    }

    /// Feeds one completed second's frame intervals (in ms). Emits one compact
    /// `victory_gpu::health` line every 10 seconds.
    pub(super) fn second(&mut self, intervals_ms: &[f32]) {
        if intervals_ms.is_empty() {
            return;
        }
        self.seconds += 1;
        for &t in intervals_ms {
            self.frames += 1;
            if t > self.max_ms {
                self.max_ms = t;
            }
            if t > 33.0 {
                self.over_33 += 1;
                if t <= 50.0 {
                    self.micro_33_50 += 1;
                } else {
                    self.over_50 += 1;
                    if t > 100.0 {
                        self.over_100 += 1;
                    }
                }
            }
        }
        let room = HEALTH_CAP.saturating_sub(self.intervals.len());
        if room > 0 {
            let take = room.min(intervals_ms.len());
            self.intervals.extend_from_slice(&intervals_ms[..take]);
        }

        let now = Instant::now();
        let mem = MemSnapshot::read();
        self.peak_ws_mb = self.peak_ws_mb.max(mem.ws_mb);
        if mem.avail_phys_mb > 0 {
            self.min_avail_mb = self.min_avail_mb.min(mem.avail_phys_mb);
        }
        let pf_delta = u64::from(mem.page_faults.wrapping_sub(self.last_pf));
        self.last_pf = mem.page_faults;
        self.pf_window = self.pf_window.saturating_add(pf_delta);
        self.pf_total = self.pf_total.saturating_add(pf_delta);

        if let (Some(prev), Some(curr)) = (self.last_cpu, ProcSysCpu::read()) {
            let dt = now.duration_since(self.last_cpu_at).as_secs_f64();
            if let Some((idle_c, tot_c, steal_c)) = cpu_steal_cores(prev, curr, dt) {
                self.total_cores = tot_c;
                self.min_idle_cores = self.min_idle_cores.min(idle_c);
                self.max_bg_steal = self.max_bg_steal.max(steal_c);
            }
            self.last_cpu = Some(curr);
            self.last_cpu_at = now;
        }

        if self.seconds < 10 && now.duration_since(self.since) < Duration::from_secs(10) {
            return;
        }

        let b = summarize_intervals(
            &mut self.intervals,
            self.frames,
            self.over_33,
            self.micro_33_50,
            self.over_50,
            self.over_100,
            self.max_ms,
        );
        let min_avail = if self.min_avail_mb == u64::MAX {
            mem.avail_phys_mb
        } else {
            self.min_avail_mb
        };
        let res_count = RESIDENT[0].load(Relaxed);
        let res_total_ms = RESIDENT[1].load(Relaxed) as f64 / 1000.0;
        let res_max_ms = RESIDENT[2].load(Relaxed) as f64 / 1000.0;
        let (sh_warm, sh_cold) = crate::shader_cache::counts();
        let (lib_status, _lib_bytes, pipe_loaded, pipe_made) = crate::pipeline::library_stats();
        let (fg_drops, fg_untagged) = crate::streamline::untagged::totals();
        let vram_used = CACHED_VRAM_USED_MB.load(Relaxed);
        let vram_budget = CACHED_VRAM_BUDGET_MB.load(Relaxed);
        let unsized_n = CACHED_UNSIZED_WIN_COUNT.load(Relaxed);
        let unsized_mb = CACHED_UNSIZED_WIN_MB.load(Relaxed);

        tracing::info!(
            target: "victory_gpu::health",
            "health 10s: frames={} median={:.1} ms p95={:.1} p99={:.1} max={:.1} (>33ms: {} [33-50ms: {}], >50ms: {}, >100ms: {}); ram_ws={} MB (peak {}) ram_priv={} MB avail_ram={} MB (min {}) page_faults=+{} (total {}); vram={}/{} MB; unsized_win={} ({} MB); MakeResident={} ({:.1} ms, max {:.1} ms); shaders={} warm / {} cold; pipelines={} lib / {} made ({}); fg_drops={} (untagged={}); cpu_idle_min={:.1}/{:.1} cores (bg_steal_max={:.1})",
            b.frames,
            b.median,
            b.p95,
            b.p99,
            b.max_ms,
            b.over_33,
            b.micro_33_50,
            b.over_50,
            b.over_100,
            mem.ws_mb,
            self.peak_ws_mb,
            mem.private_mb,
            mem.avail_phys_mb,
            min_avail,
            self.pf_window,
            self.pf_total,
            vram_used,
            vram_budget,
            unsized_n,
            unsized_mb,
            res_count,
            res_total_ms,
            res_max_ms,
            sh_warm,
            sh_cold,
            pipe_loaded,
            pipe_made,
            lib_status,
            fg_drops,
            fg_untagged,
            self.min_idle_cores,
            self.total_cores,
            self.max_bg_steal,
        );

        self.since = now;
        self.seconds = 0;
        self.frames = 0;
        self.over_33 = 0;
        self.micro_33_50 = 0;
        self.over_50 = 0;
        self.over_100 = 0;
        self.max_ms = 0.0;
        self.intervals.clear();
        self.pf_window = 0;
        self.min_idle_cores = self.total_cores;
        self.max_bg_steal = 0.0;
    }
}

/// Formats a packed DXGI `CheckInterfaceSupport` driver version (`i64`) as
/// `major.minor.build.revision`, or `"unknown"` when 0.
pub(super) fn format_driver_version(raw: i64) -> String {
    if raw == 0 {
        return "unknown".to_owned();
    }
    let v = raw as u64;
    format!(
        "{}.{}.{}.{}",
        (v >> 48) & 0xffff,
        (v >> 32) & 0xffff,
        (v >> 16) & 0xffff,
        v & 0xffff
    )
}

/// Maps common D3D12 / DXGI device-removed HRESULTs to symbolic names.
pub(super) fn device_removed_reason_name(code: u32) -> &'static str {
    match code {
        0x887A_0005 => "DXGI_ERROR_DEVICE_REMOVED",
        0x887A_0006 => "DXGI_ERROR_DEVICE_HUNG",
        0x887A_0007 => "DXGI_ERROR_DEVICE_RESET",
        0x887A_0020 => "DXGI_ERROR_DRIVER_INTERNAL_ERROR",
        0x887A_0001 => "DXGI_ERROR_INVALID_CALL",
        0x8007_000E => "E_OUTOFMEMORY",
        _ => "UNKNOWN_HRESULT",
    }
}

/// Returns whether a `VICTORY_*` env variable name can carry a filesystem path,
/// command line, or user-identifying value and must NEVER have its value logged.
fn is_sensitive_env_key(key: &str) -> bool {
    const EXACT: &[&str] = &[
        "VICTORY_HOME",
        "VICTORY_CONFIG",
        "VICTORY_MENU_ARGS",
        "VICTORY_MENU_FILE",
        "VICTORY_VFG_RUNTIME",
        "VICTORY_RECORD",
        "VICTORY_REPLAY",
    ];
    if EXACT.contains(&key) {
        return true;
    }
    const SUFFIXES: &[&str] = &[
        "_DIR", "_PATH", "_FILE", "_HOME", "_ROOT", "_ARGS", "_LOG", "_DUMP", "_OUT", "_FOLDER",
    ];
    SUFFIXES.iter().any(|s| key.ends_with(s))
}

/// Privacy-safe allowlist filter for a `VICTORY_*` env value.
/// Only short ASCII flag/number/list tokens (`[A-Za-z0-9_.,+-]`, len <= 64)
/// pass through; any path, username, email, whitespace, or arbitrary text is
/// replaced with `<path>` or `<redacted>`.
fn sanitize_env_value(key: &str, value: &str) -> String {
    if is_sensitive_env_key(key) {
        return if value.is_empty() {
            "<empty>".to_owned()
        } else {
            "<path>".to_owned()
        };
    }
    if value.is_empty() {
        return "<empty>".to_owned();
    }
    let safe = value.len() <= 64
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b',' | b'+' | b'-'));
    if safe {
        value.to_owned()
    } else {
        "<redacted>".to_owned()
    }
}

/// Formats sorted, privacy-safe `VICTORY_*` environment entries from `vars`.
fn format_sanitized_env<'a>(vars: impl IntoIterator<Item = (&'a str, &'a str)>) -> String {
    let mut map: BTreeMap<&'a str, String> = BTreeMap::new();
    for (k, v) in vars {
        if k.starts_with("VICTORY_") {
            map.insert(k, sanitize_env_value(k, v));
        }
    }
    if map.is_empty() {
        return "(none)".to_owned();
    }
    map.into_iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Short 16-hex prefix of a 32-byte shader translation key.
fn short_hex_16(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(16);
    for &b in &bytes[..8] {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Logs the one-time privacy-safe startup hardware, memory, cache-key, and
/// effective switch dump. MUST be called after `HOST.get_or_init` completes
/// (never from inside `Host::create`, because `shader_cache::translation()`
/// probes the device).
pub(super) fn log_startup_header(host: &super::Host) {
    // Use an atomic claim (not Once::call_once) because shader_cache::translation()
    // calls probe_view_limit() -> host() -> log_startup_header() re-entrantly on
    // this same thread.
    static STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if STARTED.swap(true, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    let (adapter_name, vendor_id, device_id, vram_mb) = host
        .adapter
        .as_ref()
        .and_then(|a| unsafe { a.GetDesc1() }.ok())
        .map_or_else(
            || ("unknown".to_owned(), 0u32, 0u32, 0u64),
            |d| {
                let end = d.Description.iter().position(|&c| c == 0).unwrap_or(d.Description.len());
                let name = String::from_utf16_lossy(&d.Description[..end]);
                (name, d.VendorId, d.DeviceId, (d.DedicatedVideoMemory as u64) >> 20)
            },
        );
    let driver = format_driver_version(host.driver());
    let (budget_mb, used_mb) = host
        .video_memory()
        .map_or((0, 0), |[budget, used, _, _]| (budget >> 20, used >> 20));
    if budget_mb > 0 {
        note_vram_mb(used_mb, budget_mb);
    }
    let mem = MemSnapshot::read();
    let threads = std::thread::available_parallelism().map_or(0, |n| n.get());
    let key16 = short_hex_16(&crate::shader_cache::translation());
    let (lib_status, lib_bytes, _, _) = crate::pipeline::library_stats();

    tracing::info!(
        target: "victory_gpu::startup",
        "startup hardware: adapter=\"{adapter_name}\" vendor={vendor_id:#06x} device={device_id:#06x} driver={driver} vram_mb={vram_mb} dxgi_budget_mb={budget_mb} dxgi_used_mb={used_mb} ram_total_mb={} ram_avail_mb={} commit_limit_mb={} threads={threads} shader_cache_key={key16} pipeline_lib={lib_status} ({} MB)",
        mem.total_phys_mb,
        mem.avail_phys_mb,
        mem.commit_limit_mb,
        lib_bytes >> 20,
    );

    let owned: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| k.starts_with("VICTORY_"))
        .collect();
    let switches = format_sanitized_env(owned.iter().map(|(k, v)| (k.as_str(), v.as_str())));
    let env_flag = |k: &str, def: &str| {
        std::env::var(k)
            .ok()
            .map(|v| sanitize_env_value(k, v.trim()))
            .unwrap_or_else(|| format!("{def}(default)"))
    };
    tracing::info!(
        target: "victory_gpu::startup",
        "startup switches (paths redacted): {switches} | effective: hw_rt={} bvh_miss={} bvh_miss_shade={} nan_scrub={} early_depth={} write_marks={} thin={} relay={} submit_split={} flight_pace={} texpar={} stream_bound={} long_frame_lines={} dred={}",
        env_flag("VICTORY_HW_RT", "0"),
        env_flag("VICTORY_BVH_MISS", "0"),
        env_flag("VICTORY_BVH_MISS_SHADE", "0"),
        env_flag("VICTORY_NAN_SCRUB", "0"),
        env_flag("VICTORY_EARLY_DEPTH", "0"),
        env_flag("VICTORY_WRITE_MARKS", "0"),
        env_flag("VICTORY_THIN", "0"),
        env_flag("VICTORY_RELAY", "0"),
        env_flag("VICTORY_SUBMIT_SPLIT", "0"),
        env_flag("VICTORY_FLIGHT_PACE", "0"),
        env_flag("VICTORY_TEXPAR", "0"),
        env_flag("VICTORY_STREAM_BOUND", "0"),
        u8::from(enabled()),
        env_flag("VICTORY_D3D12_DRED", "off"),
    );
}

/// Completed reporting periods. The frame meter is the sole reader of
/// total() and runs the per-second drain on the same thread. Producers and
/// the on-screen panel continue to see exactly the original reset counters.
pub(super) struct Period<const N: usize>([AtomicU64; N]);
impl<const N: usize> Period<N> {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; N])
    }
    fn total(&self, pending: &[AtomicU64; N], i: usize) -> u64 {
        self.0[i]
            .load(Relaxed)
            .wrapping_add(pending[i].load(Relaxed))
    }
    pub(super) fn drain(&self, pending: &[AtomicU64; N], track: bool) -> [u64; N] {
        std::array::from_fn(|i| {
            let value = pending[i].swap(0, Relaxed);
            if track {
                self.0[i].fetch_add(value, Relaxed);
            }
            value
        })
    }
}

pub(super) static SUBMISSIONS: Period<2> = Period::new();
pub(super) static PREP: Period<4> = Period::new();
pub(super) static PARTS: Period<16> = Period::new();
pub(super) static SETTLES: Period<12> = Period::new();
pub(super) static RELAY: Period<5> = Period::new();
pub(super) static CLOCK: Period<3> = Period::new();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_reports_excess_and_renews() {
        let mut cap = Cap::default();
        assert_eq!((0..11).filter(|_| cap.admit()).count(), 4);
        assert_eq!(std::mem::take(&mut cap).suppressed, 7);
        assert!(cap.admit());
    }

    #[test]
    fn second_report_preserves_frame_deltas_even_at_wrap() {
        let pending = [AtomicU64::new(u64::MAX - 2)];
        let counter = Period::new();
        let report = || counter.drain(&pending, true)[0];
        let before = counter.total(&pending, 0);
        assert_eq!(report(), before);
        pending[0].fetch_add(4, Relaxed);
        assert_eq!(report(), 4);
        pending[0].fetch_add(3, Relaxed);
        assert_eq!(counter.total(&pending, 0).wrapping_sub(before), 7);
        assert_eq!(report(), 3);
    }

    #[test]
    fn startup_env_sanitizer_never_leaks_paths_usernames_or_emails() {
        let env = [
            ("VICTORY_DLSS", "1"),
            ("VICTORY_DLSS_MODE", "quality"),
            ("VICTORY_AMBIENT", "0.8"),
            ("VICTORY_NAN_SCRUB_ONE", "7684dd778f02c82f,768b3b09838ccf17"),
            ("VICTORY_HOME", r"C:\Users\Alice\AppData\Local\victory"),
            ("VICTORY_GAME_DIR", r"E:\Secret Games\My Copy"),
            ("VICTORY_STREAMLINE_DIR", r"C:\Users\Alice\Desktop\VIctory\nvidia-sdk"),
            ("VICTORY_MENU_ARGS", r"-Exe 'E:\Games\game.exe' -Build release"),
            ("VICTORY_MENU_FILE", r"C:\Users\Alice\victory-settings.txt"),
            ("VICTORY_LOG_FILE", r"C:\Users\Alice\AppData\Local\victory\logs\run.log"),
            ("VICTORY_CUSTOM_UNC", r"\\WORKSTATION\share\secret.bin"),
            ("VICTORY_CUSTOM_POSIX", "/home/alice/secret"),
            ("VICTORY_CUSTOM_EMAIL", "alice@example.com"),
            ("VICTORY_CUSTOM_SPACES", "Alice Smith PC"),
            ("OTHER_VAR", "ignored"),
        ];
        let formatted = format_sanitized_env(env);
        for forbidden in [
            "Alice",
            "Secret",
            "WORKSTATION",
            "example.com",
            "victory-settings",
            "game.exe",
            "OTHER_VAR",
            r"C:\",
            "/home/",
        ] {
            assert!(
                !formatted.contains(forbidden),
                "leaked {forbidden:?} in: {formatted}"
            );
        }
        assert!(formatted.contains("VICTORY_DLSS=1"));
        assert!(formatted.contains("VICTORY_DLSS_MODE=quality"));
        assert!(formatted.contains("VICTORY_AMBIENT=0.8"));
        assert!(formatted.contains("VICTORY_HOME=<path>"));
        assert!(formatted.contains("VICTORY_GAME_DIR=<path>"));
        assert!(formatted.contains("VICTORY_MENU_ARGS=<path>"));
        assert!(formatted.contains("VICTORY_CUSTOM_EMAIL=<redacted>"));
        assert!(formatted.contains("VICTORY_CUSTOM_SPACES=<redacted>"));
    }

    #[test]
    fn health_summary_buckets_micro_hitches_and_percentiles() {
        let mut samples = vec![
            16.0, 16.5, 20.0, 24.0, 32.9, // <= 33
            33.1, 41.0, 49.9,             // 33-50 micro-hitches (3)
            50.1, 88.0,                   // 50-100 (2)
            100.5, 250.0,                 // >100 (2)
        ];
        let mut over_33 = 0;
        let mut micro = 0;
        let mut over_50 = 0;
        let mut over_100 = 0;
        let mut max_ms = 0.0f32;
        for &t in &samples {
            max_ms = max_ms.max(t);
            if t > 33.0 {
                over_33 += 1;
                if t <= 50.0 {
                    micro += 1;
                } else {
                    over_50 += 1;
                    if t > 100.0 {
                        over_100 += 1;
                    }
                }
            }
        }
        let b = summarize_intervals(&mut samples, 12, over_33, micro, over_50, over_100, max_ms);
        assert_eq!(b.frames, 12);
        assert_eq!(b.over_33, 7);
        assert_eq!(b.micro_33_50, 3);
        assert_eq!(b.over_50, 4);
        assert_eq!(b.over_100, 2);
        assert!((b.max_ms - 250.0).abs() < 0.01);
        assert!(b.p99 >= 250.0 - 0.01);
    }

    #[test]
    fn cpu_steal_and_title_wait_math_attributes_background_load_and_empty_lane() {
        // 1.0 s wall on 16-thread CPU: process 5.453 CPU-s, idle 0.078 CPU-s, system 16.250 CPU-s
        let from = ProcSysCpu { process: 10_000_000, idle: 20_000_000, system: 100_000_000 };
        let to = ProcSysCpu {
            process: from.process + 54_530_000,
            idle: from.idle + 780_000,
            system: from.system + 162_500_000,
        };
        let (idle_c, tot_c, steal_c) = cpu_steal_cores(from, to, 1.002).expect("valid window");
        assert!((idle_c - 0.078).abs() < 0.01);
        assert!((tot_c - 16.217).abs() < 0.02);
        assert!((steal_c - 10.697).abs() < 0.05);
        // Short window returns None to avoid division noise.
        assert!(cpu_steal_cores(from, to, 0.001).is_none());

        // Title wait prefers exact empty_title_ms, falls back to card (idle - behind).
        assert!((resolve_title_wait_ms(1821.3, 1833.4, 1.8) - 1821.3).abs() < 0.01);
        assert!((resolve_title_wait_ms(0.0, 1833.4, 1.8) - 1831.6).abs() < 0.01);
        assert_eq!(resolve_title_wait_ms(0.0, 5.0, 12.0), 0.0);
    }

    #[test]
    fn driver_version_and_device_removed_reason_names() {
        let raw: i64 = (32i64 << 48) | (0i64 << 32) | (16i64 << 16) | 1088i64;
        assert_eq!(format_driver_version(raw), "32.0.16.1088");
        assert_eq!(format_driver_version(0), "unknown");
        assert_eq!(device_removed_reason_name(0x887A_0005), "DXGI_ERROR_DEVICE_REMOVED");
        assert_eq!(device_removed_reason_name(0x887A_0006), "DXGI_ERROR_DEVICE_HUNG");
        assert_eq!(device_removed_reason_name(0x887A_0007), "DXGI_ERROR_DEVICE_RESET");
        assert_eq!(device_removed_reason_name(0x887A_0020), "DXGI_ERROR_DRIVER_INTERNAL_ERROR");
        assert_eq!(device_removed_reason_name(0x8007_000E), "E_OUTOFMEMORY");
    }
}
