//! Measurements between consecutive present completions. Counters from other threads
//! are attributed when operations finish; their times can overlap each other.
use super::{
    CARD_CLOCK_US, LATE_WAITED, PREPARING, RELAY_STATS, RESIDENT, SPLIT, SUBMISSION_US, WHY_REMAP,
};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::FILETIME;
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThreadId, GetProcessTimes, GetSystemTimes, GetThreadTimes,
    OpenThread, THREAD_QUERY_LIMITED_INFORMATION,
};

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::frame_trace::enabled() || std::env::var_os("VICTORY_LONG_FRAME_LINES").is_some_and(|v| v == "1"))
}

static PRESENT_US: AtomicU64 = AtomicU64::new(0);
static PIPELINES: AtomicU64 = AtomicU64::new(0);
static PIPELINE_US: AtomicU64 = AtomicU64::new(0);

pub(super) fn present(start: Option<Instant>) {
    if let Some(start) = start {
        PRESENT_US.fetch_add(start.elapsed().as_micros() as u64, Relaxed);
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

impl Cpu {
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
                process,
                idle: ticks(idle),
                system,
                workers,
                n: handles.len(),
            })
        }
    }
}

#[derive(Clone, Copy)]
struct Sample {
    draws: u64,
    prep: u64,
    copies: u64,
    textures: u64,
    refresh: u64,
    descriptors: u64,
    remap: u64,
    card_wait: u64,
    landing: u64,
    idle: u64,
    present: u64,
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
            refresh: PARTS.total(&SPLIT, 6),
            descriptors: PARTS
                .total(&SPLIT, 14)
                .wrapping_add(PARTS.total(&SPLIT, 15)),
            remap: SETTLES.total(&LATE_WAITED, WHY_REMAP),
            card_wait: SUBMISSIONS.total(&SUBMISSION_US, 1),
            landing: RELAY.total(&RELAY_STATS, 4),
            idle: CLOCK.total(&CARD_CLOCK_US, 0),
            present: PRESENT_US.load(Relaxed),
            pipelines: PIPELINES.load(Relaxed),
            pipeline_us: PIPELINE_US.load(Relaxed),
            resident: RESIDENT[1].load(Relaxed),
        }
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
}
impl Lines {
    pub(super) fn new() -> Self {
        Self {
            last: Sample::read(),
            since: Instant::now(),
            cpu: Cpu::read(),
            cap: Cap::default(),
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
                tracing::info!(
                    "CPU over {wall:.3} s wall: process {:.3} CPU-s, system idle {idle:.3}/{system:.3} CPU-s, {} list workers {:.3} CPU-s; {capped} long frames capped",
                    seconds(to.process, from.process),
                    to.n,
                    seconds(to.workers, from.workers)
                );
            } else {
                tracing::info!(
                    "CPU times unavailable over {wall:.3} s wall; {capped} long frames capped"
                );
            }
            self.cpu = current;
            self.since = now;
            self.cap = Cap::default();
        }
        if length <= Duration::from_millis(50) || (!crate::frame_trace::enabled() && !self.cap.admit()) {
            return;
        }
        let ms = |end: u64, start: u64| end.wrapping_sub(start) as f64 / 1000.0;
        let wall = length.as_secs_f64() * 1000.0;
        let front = crate::front::foreground();
        let focused = crate::front::counts_as_ours(front, crate::front::root_owner(front), hwnd);
        tracing::info!(
            "long frame {wall:.1} ms: {} draws; preparing {:.1} ms (copies {:.1}, textures {:.1}, refresh {:.1}, descriptor records/sweep {:.1}); remap settles {:.1}, card waits {:.1}, relay landing {:.1}, estimated card queued {:.1}, present {:.1}; {} pipeline waits {:.1} ms, MakeResident {:.1} ms, foreground {focused}",
            b.draws.wrapping_sub(a.draws),
            ms(b.prep, a.prep),
            ms(b.copies, a.copies),
            ms(b.textures, a.textures),
            ms(b.refresh, a.refresh) / 1000.0,
            ms(b.descriptors, a.descriptors) / 1000.0,
            ms(b.remap, a.remap),
            ms(b.card_wait, a.card_wait),
            ms(b.landing, a.landing),
            (wall - ms(b.idle, a.idle)).max(0.0),
            ms(b.present, a.present),
            b.pipelines.wrapping_sub(a.pipelines),
            ms(b.pipeline_us, a.pipeline_us),
            ms(b.resident, a.resident)
        );
    }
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
}
