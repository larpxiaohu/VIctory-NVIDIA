//! Opt-in fast paths for `victory-hle` (`VICTORY_HLE_FAST=1`; strictly off when unset).
//!
//! Provides:
//! - Single cached switch [`enabled`] (off when unset -> bit-identical to `rel/v2.2-tester`).
//! - Fast non-cryptographic [`FxBuildHasher`] for internal pointer/page maps.
//! - Cache-line-padded 16-stripe [`StripedRwLock`] eliminating SRWLOCK reader cache-line bouncing.
//! - Shared thread-priority epoch [`priority_epoch`] / [`bump_priority_epoch`].
//! - Adaptive spin-yield backoff ([`spin`]) for title `Sleep(0)` / `SleepEx(0, 0)` /
//!   `SwitchToThread` loops (targeting the title's busy-spinning render fence wait and job
//!   worker spin loops without delaying short spins or `THREAD_PRIORITY_TIME_CRITICAL` audio).

use std::cell::UnsafeCell;
use std::hash::{BuildHasher, Hasher};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Whether `VICTORY_HLE_FAST=1` is enabled (read once; strictly false when unset).
#[inline]
pub fn enabled() -> bool {
    #[cfg(test)]
    {
        match TEST_OVERRIDE.load(Ordering::Relaxed) {
            1 => return false,
            2 => return true,
            _ => {}
        }
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_flag(std::env::var_os("VICTORY_HLE_FAST").as_deref());
        if on {
            tracing::info!("victory-hle fast paths enabled (VICTORY_HLE_FAST=1)");
        }
        on
    })
}

pub(crate) fn parse_flag(val: Option<&std::ffi::OsStr>) -> bool {
    val.and_then(|v| v.to_str()).is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
static TEST_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
static TEST_MODE_MUTEX: Mutex<()> = Mutex::new(());

#[cfg(test)]
pub(crate) fn test_mode_lock() -> MutexGuard<'static, ()> {
    TEST_MODE_MUTEX.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
pub(crate) struct FastOverrideGuard(u8);

#[cfg(test)]
impl FastOverrideGuard {
    pub(crate) fn set(on: bool) -> Self {
        let prev = TEST_OVERRIDE.swap(if on { 2 } else { 1 }, Ordering::SeqCst);
        Self(prev)
    }
}

#[cfg(test)]
impl Drop for FastOverrideGuard {
    fn drop(&mut self) {
        TEST_OVERRIDE.store(self.0, Ordering::SeqCst);
    }
}

/// Bumped whenever [`crate::modules::kernel::SetThreadPriority`] runs, so per-thread
/// priority caches (`xmem::lift_thread`, `fast::spin`) stay exact.
static PRIORITY_EPOCH: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(crate) fn priority_epoch() -> u64 {
    PRIORITY_EPOCH.load(Ordering::Acquire)
}

#[inline]
pub(crate) fn bump_priority_epoch() {
    PRIORITY_EPOCH.fetch_add(1, Ordering::Release);
}

// ---------------------------------------------------------------------------
// Fast non-cryptographic hasher (zero external dependencies)
// ---------------------------------------------------------------------------

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Default, Clone, Copy)]
pub(crate) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    #[inline]
    fn add_word(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(FX_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.add_word(w);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
            self.add_word(u64::from(w));
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let w = u16::from_ne_bytes(bytes[..2].try_into().unwrap());
            self.add_word(u64::from(w));
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add_word(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_word(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_word(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

#[derive(Default, Clone, Copy)]
pub(crate) struct FxBuildHasher;

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    #[inline]
    fn build_hasher(&self) -> FxHasher {
        FxHasher::default()
    }
}

pub(crate) type FxHashMap<K, V> = std::collections::HashMap<K, V, FxBuildHasher>;

// ---------------------------------------------------------------------------
// Cache-line-padded 16-stripe RwLock for read-mostly tables
// ---------------------------------------------------------------------------

pub(crate) const STRIPES: usize = 16;

#[repr(align(64))]
pub(crate) struct CachePadded<T>(pub(crate) T);

impl<T> CachePadded<T> {
    pub(crate) const fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T> Deref for CachePadded<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> DerefMut for CachePadded<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

#[inline]
pub(crate) fn thread_stripe() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static STRIPE: usize = NEXT.fetch_add(1, Ordering::Relaxed) & (STRIPES - 1);
    }
    STRIPE.try_with(|&s| s).unwrap_or(0)
}

/// Read-mostly `RwLock` with 16 cache-line-padded reader stripes.
///
/// Readers lock only their thread's stripe (`stripes[thread_stripe()].read()`), eliminating
/// cross-core SRWLOCK reader-count cache-line bouncing across worker pools. Writers serialize on
/// `write_gate` and acquire all 16 stripes in strict ascending order `0..STRIPES` (deadlock-free
/// as long as no thread acquires a read lock recursively).
pub(crate) struct StripedRwLock<T> {
    write_gate: CachePadded<Mutex<()>>,
    stripes: [CachePadded<RwLock<()>>; STRIPES],
    inner: UnsafeCell<T>,
}

// SAFETY: `StripedRwLock<T>` enforces the exact same mutual exclusion invariants as
// `std::sync::RwLock<T>`: multiple shared `&T` readers OR one exclusive `&mut T` writer.
unsafe impl<T: Send> Send for StripedRwLock<T> {}
unsafe impl<T: Send + Sync> Sync for StripedRwLock<T> {}

impl<T> StripedRwLock<T> {
    pub(crate) const fn new(value: T) -> Self {
        Self {
            write_gate: CachePadded::new(Mutex::new(())),
            stripes: [const { CachePadded::new(RwLock::new(())) }; STRIPES],
            inner: UnsafeCell::new(value),
        }
    }

    #[inline]
    pub(crate) fn read(&self) -> StripedReadGuard<'_, T> {
        let guard = self.stripes[thread_stripe()]
            .0
            .read()
            .unwrap_or_else(|e| e.into_inner());
        StripedReadGuard {
            _guard: guard,
            data: self.inner.get(),
        }
    }

    #[inline]
    pub(crate) fn write(&self) -> StripedWriteGuard<'_, T> {
        let gate = self.write_gate.0.lock().unwrap_or_else(|e| e.into_inner());
        let guards = std::array::from_fn(|i| {
            self.stripes[i]
                .0
                .write()
                .unwrap_or_else(|e| e.into_inner())
        });
        StripedWriteGuard {
            _guards: guards,
            _gate: gate,
            data: self.inner.get(),
        }
    }
}

pub(crate) struct StripedReadGuard<'a, T> {
    _guard: RwLockReadGuard<'a, ()>,
    data: *const T,
}

impl<T> Deref for StripedReadGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: holding our stripe's read lock prevents any writer from acquiring all stripes.
        unsafe { &*self.data }
    }
}

pub(crate) struct StripedWriteGuard<'a, T> {
    // Field drop order is declaration order: release stripe write locks before `write_gate`.
    _guards: [RwLockWriteGuard<'a, ()>; STRIPES],
    _gate: MutexGuard<'a, ()>,
    data: *mut T,
}

impl<T> Deref for StripedWriteGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: holding all 16 stripe write locks guarantees exclusive access.
        unsafe { &*self.data }
    }
}

impl<T> DerefMut for StripedWriteGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: holding all 16 stripe write locks guarantees exclusive access.
        unsafe { &mut *self.data }
    }
}

/// Opt-in `RwLock` that uses a single legacy `RwLock` when `striped == false` (zero overhead when
/// `VICTORY_HLE_FAST` is unset) and a 16-stripe cache-line-padded `StripedRwLock` when `true`.
pub(crate) struct FastRwLock<T> {
    striped: bool,
    legacy: RwLock<()>,
    write_gate: CachePadded<Mutex<()>>,
    stripes: [CachePadded<RwLock<()>>; STRIPES],
    inner: UnsafeCell<T>,
}

// SAFETY: enforces the exact same `&T` / `&mut T` mutual exclusion as `std::sync::RwLock<T>`,
// since `striped` is immutable for the lifetime of `FastRwLock<T>`.
unsafe impl<T: Send> Send for FastRwLock<T> {}
unsafe impl<T: Send + Sync> Sync for FastRwLock<T> {}

impl<T> FastRwLock<T> {
    pub(crate) fn new(value: T, striped: bool) -> Self {
        Self {
            striped,
            legacy: RwLock::new(()),
            write_gate: CachePadded::new(Mutex::new(())),
            stripes: [const { CachePadded::new(RwLock::new(())) }; STRIPES],
            inner: UnsafeCell::new(value),
        }
    }

    #[inline]
    pub(crate) fn read(&self) -> FastReadGuard<'_, T> {
        let guard = if self.striped {
            self.stripes[thread_stripe()]
                .0
                .read()
                .unwrap_or_else(|e| e.into_inner())
        } else {
            self.legacy.read().unwrap_or_else(|e| e.into_inner())
        };
        FastReadGuard {
            _guard: guard,
            data: self.inner.get(),
        }
    }

    #[inline]
    pub(crate) fn write(&self) -> FastWriteGuard<'_, T> {
        if self.striped {
            let gate = self.write_gate.0.lock().unwrap_or_else(|e| e.into_inner());
            let guards = std::array::from_fn(|i| {
                self.stripes[i]
                    .0
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
            });
            FastWriteGuard {
                _kind: FastWriteKind::Striped {
                    _guards: guards,
                    _gate: gate,
                },
                data: self.inner.get(),
            }
        } else {
            let guard = self.legacy.write().unwrap_or_else(|e| e.into_inner());
            FastWriteGuard {
                _kind: FastWriteKind::Legacy(guard),
                data: self.inner.get(),
            }
        }
    }
}

pub(crate) struct FastReadGuard<'a, T> {
    _guard: RwLockReadGuard<'a, ()>,
    data: *const T,
}

impl<T> Deref for FastReadGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: read lock held (either legacy or our thread's stripe).
        unsafe { &*self.data }
    }
}

enum FastWriteKind<'a> {
    Legacy(#[allow(dead_code)] RwLockWriteGuard<'a, ()>),
    Striped {
        _guards: [RwLockWriteGuard<'a, ()>; STRIPES],
        _gate: MutexGuard<'a, ()>,
    },
}

pub(crate) struct FastWriteGuard<'a, T> {
    _kind: FastWriteKind<'a>,
    data: *mut T,
}

impl<T> Deref for FastWriteGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: exclusive write lock held.
        unsafe { &*self.data }
    }
}

impl<T> DerefMut for FastWriteGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: exclusive write lock held.
        unsafe { &mut *self.data }
    }
}

// ---------------------------------------------------------------------------
// Adaptive Spin-Yield Backoff for Title Sleep(0) / SleepEx(0, 0) / SwitchToThread
// ---------------------------------------------------------------------------

#[cfg(windows)]
pub(crate) mod spin {
    use std::cell::RefCell;
    #[cfg(test)]
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, HANDLE, SetLastError};
    use windows_sys::Win32::System::Threading::{
        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, GetCurrentThread,
        GetThreadPriority, INFINITE, SetWaitableTimerEx, TIMER_ALL_ACCESS, WaitForSingleObject,
    };

    const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;

    /// Duration from process start during which adaptive timer backoff stays in
    /// pure `Action::Yield` pass-through so RAGE's Frame-0 init DAG workers
    /// (`0x36cc186c` vs `0x3e459916` `InitRingBuffers`) never take 150-400 us
    /// timer skew that widens the `+0x31f50` `0x80000003` startup race.
    pub(crate) const STARTUP_BYPASS: Duration = Duration::from_secs(20);
    /// Gap between consecutive `Sleep(0)` / `SwitchToThread` calls above which the thread is
    /// considered to have done real work (or been preempted) and resets its spin streak cleanly.
    /// Tight spin yields are ~0.3-10 us; anything > 64 us means real work occurred and the next
    /// wait must receive the full 8-yield / 150 us grace period rather than a sticky 400 us sleep.
    const RESET_GAP: Duration = Duration::from_micros(64);
    /// Minimum consecutive zero-yield count before engaging timer backoff.
    const MIN_STREAK: u32 = 8;
    /// Minimum continuous spin time before engaging timer backoff (preserves 0 us extra latency
    /// for short lock/handoff spins).
    const PHASE1_AT: Duration = Duration::from_micros(150);
    /// Continuous spin time before escalating to steady 400 us high-res timer ticks.
    const PHASE2_AT: Duration = Duration::from_micros(500);
    /// Phase 1 high-resolution timer duration (100-ns units, negative = relative).
    const PHASE1_WAIT_100NS: i64 = -1_500; // 150 us
    /// Phase 2 high-resolution timer duration (100-ns units, negative = relative).
    /// 400 us reliably lands on the ~0.5 ms high-res kernel tick without rounding up to 1.0 ms.
    const PHASE2_WAIT_100NS: i64 = -4_000; // 400 us

    static STARTUP_AT: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

    #[cfg(test)]
    pub(crate) static TEST_BYPASS_STARTUP_GATE: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    #[inline]
    pub(crate) fn in_startup_window(now: Instant, startup: Instant) -> bool {
        now.saturating_duration_since(startup) < STARTUP_BYPASS
    }

    #[inline]
    fn startup_bypass_active(now: Instant) -> bool {
        #[cfg(test)]
        if TEST_BYPASS_STARTUP_GATE.load(Ordering::Acquire) {
            return false;
        }
        in_startup_window(now, *STARTUP_AT.get_or_init(Instant::now))
    }

    type HostSleep = unsafe extern "system" fn(u32);
    type HostSleepEx = unsafe extern "system" fn(u32, i32) -> u32;
    type HostSwitchToThread = unsafe extern "system" fn() -> i32;

    static HOST_SLEEP: AtomicUsize = AtomicUsize::new(0);
    static HOST_SLEEP_EX: AtomicUsize = AtomicUsize::new(0);
    static HOST_SWITCH_TO_THREAD: AtomicUsize = AtomicUsize::new(0);

    /// Diagnostic counters (test-only so release spin yields have zero shared cache-line traffic).
    #[cfg(test)]
    pub(crate) static BACKOFF_WAITS: AtomicU64 = AtomicU64::new(0);
    #[cfg(test)]
    pub(crate) static PASSTHROUGH_YIELDS: AtomicU64 = AtomicU64::new(0);

    /// Pure adaptive backoff decision (unit-testable without OS timers).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Action {
        /// Pass straight to native `Sleep(0)` / `SwitchToThread()`.
        Yield,
        /// Sleep for the given relative duration in 100-ns units (negative).
        HighResWait(i64),
    }

    pub(crate) struct BackoffState {
        last_yield: Option<Instant>,
        streak_start: Instant,
        streak: u32,
        priority_epoch: u64,
        time_critical: bool,
    }

    impl BackoffState {
        pub(crate) fn new(now: Instant) -> Self {
            Self {
                last_yield: None,
                streak_start: now,
                streak: 0,
                priority_epoch: 0,
                time_critical: false,
            }
        }

        #[inline]
        pub(crate) fn decide(&mut self, now: Instant, is_time_critical: bool) -> Action {
            self.decide_with_startup(now, is_time_critical, false)
        }

        #[cfg(test)]
        #[inline]
        pub(crate) fn decide_at(
            &mut self,
            now: Instant,
            is_time_critical: bool,
            startup: Instant,
        ) -> Action {
            self.decide_with_startup(now, is_time_critical, in_startup_window(now, startup))
        }

        #[inline]
        fn decide_with_startup(
            &mut self,
            now: Instant,
            is_time_critical: bool,
            in_startup: bool,
        ) -> Action {
            if is_time_critical || in_startup {
                self.last_yield = None;
                self.streak = 0;
                self.streak_start = now;
                return Action::Yield;
            }
            match self.last_yield {
                Some(prev) if now.saturating_duration_since(prev) <= RESET_GAP => {
                    self.streak = self.streak.saturating_add(1);
                }
                _ => {
                    self.streak = 1;
                    self.streak_start = now;
                }
            }
            self.last_yield = Some(now);
            if self.streak < MIN_STREAK {
                return Action::Yield;
            }
            let elapsed = now.saturating_duration_since(self.streak_start);
            if elapsed < PHASE1_AT {
                Action::Yield
            } else if elapsed < PHASE2_AT {
                Action::HighResWait(PHASE1_WAIT_100NS)
            } else {
                Action::HighResWait(PHASE2_WAIT_100NS)
            }
        }

        #[inline]
        pub(crate) fn finish_wait(&mut self, after: Instant) {
            self.last_yield = Some(after);
        }
    }

    struct ThreadSpin {
        state: BackoffState,
        timer: HANDLE,
        timer_checked: bool,
    }

    impl ThreadSpin {
        fn new() -> Self {
            Self {
                state: BackoffState::new(Instant::now()),
                timer: std::ptr::null_mut(),
                timer_checked: false,
            }
        }

        #[inline]
        fn is_time_critical(&mut self) -> bool {
            let epoch = super::priority_epoch();
            if self.state.priority_epoch != epoch {
                // SAFETY: querying the calling thread's own priority.
                let prio = unsafe { GetThreadPriority(GetCurrentThread()) };
                self.state.time_critical = prio == THREAD_PRIORITY_TIME_CRITICAL;
                self.state.priority_epoch = epoch;
            }
            self.state.time_critical
        }

        fn wait_high_res(&mut self, due_100ns: i64) -> bool {
            // Preserve the thread's Win32 last-error code across timer APIs.
            // SAFETY: plain TEB read.
            let saved_err = unsafe { GetLastError() };
            if !self.timer_checked {
                self.timer_checked = true;
                // SAFETY: unnamed manual-reset high-resolution waitable timer owned by this thread.
                self.timer = unsafe {
                    CreateWaitableTimerExW(
                        std::ptr::null(),
                        std::ptr::null(),
                        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                        TIMER_ALL_ACCESS,
                    )
                };
            }
            let waited = if !self.timer.is_null() {
                // SAFETY: valid timer handle and stack `due_100ns`; no APC completion routine.
                let ok = unsafe {
                    SetWaitableTimerEx(
                        self.timer,
                        &due_100ns,
                        0,
                        None,
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                    )
                };
                if ok != 0 {
                    // SAFETY: waiting on our own thread-local timer.
                    unsafe { WaitForSingleObject(self.timer, INFINITE) };
                    true
                } else {
                    false
                }
            } else {
                false
            };
            // SAFETY: restore caller's last error.
            unsafe { SetLastError(saved_err) };
            waited
        }
    }

    impl Drop for ThreadSpin {
        fn drop(&mut self) {
            if !self.timer.is_null() {
                // SAFETY: handle created by `CreateWaitableTimerExW` for this thread alone.
                unsafe { CloseHandle(self.timer) };
                self.timer = std::ptr::null_mut();
            }
        }
    }

    thread_local! {
        static TLS_SPIN: RefCell<ThreadSpin> = RefCell::new(ThreadSpin::new());
    }

    /// Runs adaptive backoff on a `Sleep(0)` / `SwitchToThread` call. Returns `true` if a
    /// high-resolution timer wait was performed, `false` if caller should execute the native yield.
    pub(crate) fn maybe_backoff() -> bool {
        let now = Instant::now();
        if startup_bypass_active(now) {
            #[cfg(test)]
            PASSTHROUGH_YIELDS.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let waited = TLS_SPIN
            .try_with(|cell| {
                let Ok(mut tls) = cell.try_borrow_mut() else {
                    return false;
                };
                let tc = tls.is_time_critical();
                match tls.state.decide(now, tc) {
                    Action::Yield => false,
                    Action::HighResWait(due_100ns) => {
                        let ok = tls.wait_high_res(due_100ns);
                        if ok {
                            tls.state.finish_wait(Instant::now());
                        }
                        ok
                    }
                }
            })
            .unwrap_or(false);
        #[cfg(test)]
        if waited {
            BACKOFF_WAITS.fetch_add(1, Ordering::Relaxed);
        } else {
            PASSTHROUGH_YIELDS.fetch_add(1, Ordering::Relaxed);
        }
        waited
    }

    #[inline]
    fn call_host_sleep(ms: u32) {
        let addr = HOST_SLEEP.load(Ordering::Acquire);
        if addr != 0 {
            // SAFETY: original host `Sleep` captured in `import`.
            let f: HostSleep = unsafe { std::mem::transmute(addr) };
            unsafe { f(ms) };
        } else {
            // SAFETY: direct host fallback.
            unsafe { windows_sys::Win32::System::Threading::Sleep(ms) };
        }
    }

    #[inline]
    fn call_host_sleep_ex(ms: u32, alertable: i32) -> u32 {
        let addr = HOST_SLEEP_EX.load(Ordering::Acquire);
        if addr != 0 {
            // SAFETY: original host `SleepEx` captured in `import`.
            let f: HostSleepEx = unsafe { std::mem::transmute(addr) };
            unsafe { f(ms, alertable) }
        } else {
            // SAFETY: direct host fallback.
            unsafe { windows_sys::Win32::System::Threading::SleepEx(ms, alertable) }
        }
    }

    #[inline]
    fn call_host_switch_to_thread() -> i32 {
        let addr = HOST_SWITCH_TO_THREAD.load(Ordering::Acquire);
        if addr != 0 {
            // SAFETY: original host `SwitchToThread` captured in `import`.
            let f: HostSwitchToThread = unsafe { std::mem::transmute(addr) };
            unsafe { f() }
        } else {
            // SAFETY: direct host fallback.
            unsafe { windows_sys::Win32::System::Threading::SwitchToThread() }
        }
    }

    pub(crate) extern "system" fn sleep_fast(ms: u32) {
        if ms == 0 && maybe_backoff() {
            return;
        }
        call_host_sleep(ms);
    }

    pub(crate) extern "system" fn sleep_ex_fast(ms: u32, alertable: i32) -> u32 {
        if ms == 0 && alertable == 0 && maybe_backoff() {
            return 0;
        }
        call_host_sleep_ex(ms, alertable)
    }

    pub(crate) extern "system" fn switch_to_thread_fast() -> i32 {
        let _ = maybe_backoff();
        call_host_switch_to_thread()
    }

    /// Interposes `Sleep`, `SleepEx`, and `SwitchToThread` when `VICTORY_HLE_FAST=1`.
    /// Returns `address` unchanged for any other symbol or when `VICTORY_HLE_FAST` is unset.
    pub(crate) fn import(name: &str, address: usize) -> usize {
        if !super::enabled() || address == 0 {
            return address;
        }
        let _ = STARTUP_AT.get_or_init(Instant::now);
        match name {
            "Sleep" => {
                let _ = HOST_SLEEP.compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire);
                sleep_fast as *const () as usize
            }
            "SleepEx" => {
                let _ = HOST_SLEEP_EX.compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire);
                sleep_ex_fast as *const () as usize
            }
            "SwitchToThread" => {
                let _ = HOST_SWITCH_TO_THREAD.compare_exchange(
                    0,
                    address,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                switch_to_thread_fast as *const () as usize
            }
            _ => address,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::ffi::OsStr;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    #[test]
    fn flag_is_strictly_off_when_unset() {
        assert!(!parse_flag(None));
        assert!(!parse_flag(Some(OsStr::new(""))));
        assert!(!parse_flag(Some(OsStr::new("0"))));
        assert!(!parse_flag(Some(OsStr::new("false"))));
        assert!(!parse_flag(Some(OsStr::new("2"))));
        assert!(parse_flag(Some(OsStr::new("1"))));
        assert!(parse_flag(Some(OsStr::new(" 1 "))));
        let _mode = test_mode_lock();
        if std::env::var_os("VICTORY_HLE_FAST").is_none() {
            assert!(!enabled(), "VICTORY_HLE_FAST must default to OFF when unset");
        }
    }

    #[test]
    fn striped_rwlock_mt_stress_8r_2w_is_linearizable() {
        let lock = Arc::new(StripedRwLock::new(vec![0u64; 16]));
        let stop = Arc::new(AtomicBool::new(false));
        let readers: Vec<_> = (0..8)
            .map(|_| {
                let l = lock.clone();
                let st = stop.clone();
                std::thread::spawn(move || {
                    let mut reads = 0u64;
                    while !st.load(Ordering::Relaxed) {
                        let guard = l.read();
                        let v0 = guard[0];
                        for &v in guard.iter() {
                            assert_eq!(v, v0, "torn read under StripedRwLock");
                        }
                        reads += 1;
                    }
                    reads
                })
            })
            .collect();
        let writers: Vec<_> = (0..2)
            .map(|_| {
                let l = lock.clone();
                std::thread::spawn(move || {
                    for _ in 0..1000 {
                        let mut guard = l.write();
                        let next = guard[0] + 1;
                        for slot in guard.iter_mut() {
                            *slot = next;
                        }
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
        let final_guard = lock.read();
        assert!(final_guard.iter().all(|&v| v == 2000));
    }

    #[test]
    fn fast_rwlock_supports_both_legacy_and_striped_modes() {
        for striped in [false, true] {
            let lock = Arc::new(FastRwLock::new(0u64, striped));
            let mut handles = Vec::new();
            for _ in 0..4 {
                let l = lock.clone();
                handles.push(std::thread::spawn(move || {
                    for _ in 0..200 {
                        *l.write() += 1;
                        let _ = *l.read();
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
            assert_eq!(*lock.read(), 800);
        }
    }

    #[cfg(windows)]
    struct StartupGateBypassGuard(bool);

    #[cfg(windows)]
    impl StartupGateBypassGuard {
        fn set(bypass: bool) -> Self {
            let prev = spin::TEST_BYPASS_STARTUP_GATE.swap(bypass, Ordering::AcqRel);
            Self(prev)
        }
    }

    #[cfg(windows)]
    impl Drop for StartupGateBypassGuard {
        fn drop(&mut self) {
            spin::TEST_BYPASS_STARTUP_GATE.store(self.0, Ordering::Release);
        }
    }

    #[cfg(windows)]
    #[test]
    fn spin_backoff_state_machine_and_windows_semantics() {
        use spin::{Action, BackoffState};
        use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL,
        };

        let _mode = test_mode_lock();

        // 1. Pure state machine: short spins NEVER delay; sustained spins escalate cleanly.
        let t0 = Instant::now();
        let mut st = BackoffState::new(t0);
        // First 7 calls even past 180 us stay Yield (streak < 8).
        for i in 0..7u64 {
            assert_eq!(st.decide(t0 + Duration::from_micros(i * 30), false), Action::Yield);
        }
        // 8th call at 210 us (>= 150 us, < 500 us) enters Phase 1 (-1500 = 150 us).
        assert_eq!(
            st.decide(t0 + Duration::from_micros(210), false),
            Action::HighResWait(-1_500)
        );
        // After the Phase 1 timer wait completes at 530 us, an immediate follow-up
        // spin check at 550 us (<= 64 us gap) escalates to Phase 2 (-4000 = 400 us).
        st.finish_wait(t0 + Duration::from_micros(530));
        assert_eq!(
            st.decide(t0 + Duration::from_micros(550), false),
            Action::HighResWait(-4_000)
        );
        // Gap > 64 us resets streak immediately to Yield!
        assert_eq!(
            st.decide(t0 + Duration::from_micros(700), false),
            Action::Yield
        );
        // TIME_CRITICAL thread ALWAYS yields.
        assert_eq!(
            st.decide(t0 + Duration::from_micros(710), true),
            Action::Yield
        );

        // 2. Real Windows call preserves LastError and engages backoff once past startup window.
        let _bypass = StartupGateBypassGuard::set(true);
        let before = spin::BACKOFF_WAITS.load(Ordering::Relaxed);
        let worker = std::thread::spawn(|| {
            // SAFETY: setting test last error on our own thread.
            unsafe { SetLastError(0x1337) };
            let until = Instant::now() + Duration::from_millis(8);
            while Instant::now() < until {
                spin::sleep_fast(0);
            }
            // SAFETY: checking LastError preserved across timer backoff.
            let err = unsafe { GetLastError() };
            assert_eq!(err, 0x1337, "spin backoff clobbered Win32 LastError");
            // Alertable SleepEx(0, 1) passes straight through without backoff.
            let _ = spin::sleep_ex_fast(0, 1);
            // Non-zero Sleep(1) passes straight through.
            spin::sleep_fast(1);
        });
        worker.join().unwrap();
        assert!(
            spin::BACKOFF_WAITS.load(Ordering::Relaxed) > before,
            "sustained Sleep(0) must engage high-res backoff"
        );

        // 3. THREAD_PRIORITY_TIME_CRITICAL bypasses backoff completely.
        let tc_worker = std::thread::spawn(|| {
            // SAFETY: raising this dedicated test thread's priority.
            let ok = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) };
            if ok != 0 {
                bump_priority_epoch();
                let before_tc = spin::BACKOFF_WAITS.load(Ordering::Relaxed);
                let until = Instant::now() + Duration::from_millis(3);
                while Instant::now() < until {
                    assert!(!spin::maybe_backoff(), "TIME_CRITICAL thread must never back off");
                }
                assert_eq!(spin::BACKOFF_WAITS.load(Ordering::Relaxed), before_tc);
            }
        });
        tc_worker.join().unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn spin_backoff_startup_20s_bypass_stays_yield_then_engages() {
        use spin::{Action, BackoffState, STARTUP_BYPASS};

        let _mode = test_mode_lock();

        // 1. Pure state machine: during the first 20 s from startup, sustained spins
        //    must stay pure Action::Yield so Frame-0 init DAG workers never take
        //    150-400 us timer skew (+0x31f50 int3 startup race).
        let startup = Instant::now();
        let mut st = BackoffState::new(startup);
        for &sec in &[0u64, 5, 19] {
            let base = startup + Duration::from_secs(sec);
            for i in 0..40u64 {
                let now = base + Duration::from_micros(i * 25);
                assert!(spin::in_startup_window(now, startup));
                assert_eq!(
                    st.decide_at(now, false, startup),
                    Action::Yield,
                    "startup bypass must keep Action::Yield at +{sec}s iter {i}"
                );
            }
        }
        // Even 1 ms before the 20 s boundary stays Yield.
        let just_before = startup + STARTUP_BYPASS - Duration::from_millis(1);
        for i in 0..20u64 {
            assert_eq!(
                st.decide_at(just_before + Duration::from_micros(i * 20), false, startup),
                Action::Yield
            );
        }

        // At and past the 20 s boundary, backoff begins with a fresh grace window
        // (never immediately jumping into a timer wait on the first yield).
        let after_startup = startup + STARTUP_BYPASS;
        for i in 0..7u64 {
            assert_eq!(
                st.decide_at(after_startup + Duration::from_micros(i * 30), false, startup),
                Action::Yield,
                "first 7 post-startup yields must stay in grace window"
            );
        }
        assert_eq!(
            st.decide_at(after_startup + Duration::from_micros(210), false, startup),
            Action::HighResWait(-1_500)
        );
        st.finish_wait(after_startup + Duration::from_micros(520));
        assert_eq!(
            st.decide_at(after_startup + Duration::from_micros(540), false, startup),
            Action::HighResWait(-4_000)
        );

        // 2. Live maybe_backoff() while startup gate is active must perform 0 timer waits.
        let _keep_gate = StartupGateBypassGuard::set(false);
        let before_waits = spin::BACKOFF_WAITS.load(Ordering::Relaxed);
        let before_yields = spin::PASSTHROUGH_YIELDS.load(Ordering::Relaxed);
        let worker = std::thread::spawn(|| {
            let until = Instant::now() + Duration::from_millis(4);
            while Instant::now() < until {
                assert!(
                    !spin::maybe_backoff(),
                    "maybe_backoff() must stay pass-through during 20 s startup window"
                );
            }
        });
        worker.join().unwrap();
        assert_eq!(spin::BACKOFF_WAITS.load(Ordering::Relaxed), before_waits);
        assert!(spin::PASSTHROUGH_YIELDS.load(Ordering::Relaxed) > before_yields);
    }

    #[cfg(windows)]
    #[test]
    fn spin_backoff_post_work_yield_resets_cleanly_without_sticky_400us_sleep() {
        use spin::{Action, BackoffState};

        let t0 = Instant::now();
        let mut st = BackoffState::new(t0);

        // Escalate all the way into Phase 2 (-4000 = 400 us).
        for i in 0..7u64 {
            assert_eq!(st.decide(t0 + Duration::from_micros(i * 25), false), Action::Yield);
        }
        assert_eq!(
            st.decide(t0 + Duration::from_micros(175), false),
            Action::HighResWait(-1_500)
        );
        st.finish_wait(t0 + Duration::from_micros(520));
        assert_eq!(
            st.decide(t0 + Duration::from_micros(530), false),
            Action::HighResWait(-4_000)
        );
        st.finish_wait(t0 + Duration::from_micros(950));

        // Immediate spin continuation (15 us <= 64 us RESET_GAP) stays in Phase 2.
        assert_eq!(
            st.decide(t0 + Duration::from_micros(965), false),
            Action::HighResWait(-4_000)
        );
        st.finish_wait(t0 + Duration::from_micros(1_400));

        // Thread now completes the wait, does 120 us of real frame work (> 64 us RESET_GAP,
        // previously <= old 1000 us RESET_GAP which caused sticky 400 us kernel sleeps),
        // and hits a new short yield: must reset streak AND streak_start cleanly!
        let work_done = t0 + Duration::from_micros(1_520);
        for i in 0..7u64 {
            assert_eq!(
                st.decide(work_done + Duration::from_micros(i * 25), false),
                Action::Yield,
                "post-work yield iter {i} must get full grace period instead of sticky 400 us wait"
            );
        }
        // Only after full 8 yields + >=150 us continuous spin does it re-enter Phase 1 (not Phase 2!).
        assert_eq!(
            st.decide(work_done + Duration::from_micros(175), false),
            Action::HighResWait(-1_500),
            "stale streak_start must not skip Phase 1 into Phase 2"
        );

        // A mid-spin OS preemption gap (200 us > 64 us) also resets cleanly instead of escalating.
        let mut st2 = BackoffState::new(t0);
        for i in 0..5u64 {
            assert_eq!(st2.decide(t0 + Duration::from_micros(i * 20), false), Action::Yield);
        }
        let after_preempt = t0 + Duration::from_micros(300);
        for i in 0..7u64 {
            assert_eq!(
                st2.decide(after_preempt + Duration::from_micros(i * 25), false),
                Action::Yield
            );
        }
        assert_eq!(
            st2.decide(after_preempt + Duration::from_micros(175), false),
            Action::HighResWait(-1_500)
        );
    }

    #[cfg(windows)]
    fn current_thread_cpu_ms() -> f64 {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
        let mut c = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let mut e = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let mut k = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let mut u = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        // SAFETY: querying current thread's own CPU times.
        unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) };
        let kt = (u64::from(k.dwHighDateTime) << 32) | u64::from(k.dwLowDateTime);
        let ut = (u64::from(u.dwHighDateTime) << 32) | u64::from(u.dwLowDateTime);
        (kt + ut) as f64 / 10_000.0
    }

    /// Consolidated release microbenchmark suite for ALL `VICTORY_HLE_FAST=1` optimizations.
    pub(crate) fn run_bench_suite() {
        let _mode = test_mode_lock();

        // 1. Title render-fence Sleep(0) spin-wait CPU burn (40 ms fence wait, measured via GetThreadTimes).
        #[cfg(windows)]
        let (spin_leg_cpu_ms, spin_fast_cpu_ms) = {
            let _bypass = StartupGateBypassGuard::set(true);
            let measure = |fast: bool| -> f64 {
                std::thread::spawn(move || {
                    let cpu0 = current_thread_cpu_ms();
                    let until = Instant::now() + Duration::from_millis(40);
                    while Instant::now() < until {
                        if fast {
                            spin::sleep_fast(0);
                        } else {
                            // SAFETY: native Windows Sleep(0) as title calls without fast mode.
                            unsafe { windows_sys::Win32::System::Threading::Sleep(0) };
                        }
                    }
                    (current_thread_cpu_ms() - cpu0).max(0.01)
                })
                .join()
                .unwrap()
            };
            (measure(false), measure(true))
        };

        // 2. StripedRwLock vs std::sync::RwLock (8 concurrent readers, 100k reads/thread).
        let (rw_leg_ns, rw_fast_ns) = {
            const THREADS: usize = 8;
            const OPS: usize = 100_000;
            let std_rw = Arc::new(RwLock::new(42u64));
            let t0 = Instant::now();
            let hs: Vec<_> = (0..THREADS)
                .map(|_| {
                    let r = std_rw.clone();
                    std::thread::spawn(move || {
                        let mut acc = 0u64;
                        for _ in 0..OPS {
                            acc = acc.wrapping_add(*r.read().unwrap());
                        }
                        std::hint::black_box(acc);
                    })
                })
                .collect();
            for h in hs {
                h.join().unwrap();
            }
            let leg = t0.elapsed().as_secs_f64() * 1e9 / (THREADS * OPS) as f64;

            let striped = Arc::new(StripedRwLock::new(42u64));
            let t1 = Instant::now();
            let hs: Vec<_> = (0..THREADS)
                .map(|_| {
                    let r = striped.clone();
                    std::thread::spawn(move || {
                        let mut acc = 0u64;
                        for _ in 0..OPS {
                            acc = acc.wrapping_add(*r.read());
                        }
                        std::hint::black_box(acc);
                    })
                })
                .collect();
            for h in hs {
                h.join().unwrap();
            }
            let fast = t1.elapsed().as_secs_f64() * 1e9 / (THREADS * OPS) as f64;
            (leg, fast)
        };

        // 3..10. Per-module microbenchmarks.
        #[cfg(windows)]
        let (xmem_leg_ns, xmem_fast_ns) = crate::modules::xmem::bench_xmem_lookup_pair();
        let (dsp_leg_us, dsp_fast_us) = crate::modules::dsp::bench_convolve_pair();
        #[cfg(windows)]
        let (apu_pl, apu_pf, apu_dl, apu_df) = crate::modules::apu::bench_apu_pair();
        let (heap_leg_ns, heap_fast_ns, xma_leg_ns, xma_fast_ns) =
            crate::modules::audio::bench_audio_pair();
        #[cfg(windows)]
        let (files_leg_ns, files_fast_ns) = crate::modules::files::bench_files_pair();
        let (xasync_leg_ns, xasync_fast_ns) = crate::modules::xasync::bench_xasync_pair();
        let (bink_leg_ns, bink_fast_ns) = crate::modules::bink::bench_bink_pair();
        let (xgr_leg_ns, xgr_fast_ns) = crate::modules::xgameruntime::bench_xgameruntime_pair();
        let (gi_leg_ns, gi_fast_ns) = crate::modules::gameinput::bench_gameinput_pair();

        println!("=== BENCH_VICTORY_HLE_FAST_SUITE (rel/v2.2-tester legacy vs VICTORY_HLE_FAST=1) ===");
        #[cfg(windows)]
        println!(
            "BENCH_HLE_SPIN_40MS_CPU:     legacy={spin_leg_cpu_ms:6.2} msCPU  fast={spin_fast_cpu_ms:6.2} msCPU  reduction={:.1}x",
            spin_leg_cpu_ms / spin_fast_cpu_ms.max(0.01)
        );
        println!(
            "BENCH_HLE_RWLOCK_8T_READ:    legacy={rw_leg_ns:6.1} ns/op  fast={rw_fast_ns:6.1} ns/op  speedup={:.2}x",
            rw_leg_ns / rw_fast_ns.max(0.01)
        );
        #[cfg(windows)]
        println!(
            "BENCH_HLE_XMEM_8T_SHOWN:     legacy={xmem_leg_ns:6.1} ns/op  fast={xmem_fast_ns:6.1} ns/op  speedup={:.2}x",
            xmem_leg_ns / xmem_fast_ns.max(0.01)
        );
        println!(
            "BENCH_HLE_DSP_CONVOLVE_24K:  legacy={dsp_leg_us:6.1} us/blk fast={dsp_fast_us:6.1} us/blk speedup={:.2}x",
            dsp_leg_us / dsp_fast_us.max(0.01)
        );
        #[cfg(windows)]
        println!(
            "BENCH_HLE_APU_POLL_DEC:      poll={apu_pl:5.1}->{apu_pf:4.1}ns ({:.2}x)  dec={apu_dl:4.1}->{apu_df:4.1}us",
            apu_pl / apu_pf.max(0.01)
        );
        println!(
            "BENCH_HLE_AUDIO_8T_HEAPMAP:  legacy={heap_leg_ns:6.1} ns/op  fast={heap_fast_ns:6.1} ns/op  speedup={:.2}x",
            heap_leg_ns / heap_fast_ns.max(0.01)
        );
        println!(
            "BENCH_HLE_XMA_256V_PUMP:     legacy={xma_leg_ns:6.1} ns/pas fast={xma_fast_ns:6.1} ns/pas speedup={:.2}x",
            xma_leg_ns / xma_fast_ns.max(0.01)
        );
        #[cfg(windows)]
        println!(
            "BENCH_HLE_FILES_WIDE_MISS:   legacy={files_leg_ns:6.1} ns/op  fast={files_fast_ns:6.1} ns/op  speedup={:.2}x",
            files_leg_ns / files_fast_ns.max(0.01)
        );
        println!(
            "BENCH_HLE_XASYNC_DELIVER:    legacy={xasync_leg_ns:6.1} ns/op  fast={xasync_fast_ns:6.1} ns/op  speedup={:.2}x",
            xasync_leg_ns / xasync_fast_ns.max(0.01)
        );
        println!(
            "BENCH_HLE_BINK_SKIPPED:      legacy={bink_leg_ns:6.1} ns/op  fast={bink_fast_ns:6.1} ns/op  speedup={:.2}x",
            bink_leg_ns / bink_fast_ns.max(0.01)
        );
        println!(
            "BENCH_HLE_XGR_QUERY_API:     legacy={xgr_leg_ns:6.1} ns/op  fast={xgr_fast_ns:6.1} ns/op  speedup={:.2}x",
            xgr_leg_ns / xgr_fast_ns.max(0.01)
        );
        println!(
            "BENCH_HLE_GAMEINPUT_POLL:    legacy={gi_leg_ns:6.1} ns/op  fast={gi_fast_ns:6.1} ns/op  speedup={:.2}x",
            gi_leg_ns / gi_fast_ns.max(0.01)
        );
        println!("=== END BENCH_VICTORY_HLE_FAST_SUITE ===");
    }
}
