//! Fence values can be moved by signals and by command-list writes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::object::{self, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 5] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    // ID3D12Fence1.
    guid(
        0x433685fe,
        0xe22b,
        0x4ca0,
        [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Fence {
    object: Object,
    state: Arc<FenceState>,
    flags: u32,
    /// With [`waits::on`]: microseconds (since [`waits::EPOCH`], plus one)
    /// at the first time the title asked for the value's address since the
    /// value last moved; 0 if it has not.
    asked: AtomicU64,
}

pub(crate) struct FenceState {
    /// Titles can read or write the value at its GPU address.
    value: AtomicU64,
    /// Events to set once the value reaches theirs (handles as integers).
    waiters: Mutex<Vec<(u64, usize)>>,
}

// A writer keeps its own reference so it can release LIVE before locking waiters.
static LIVE: Mutex<BTreeMap<usize, Arc<FenceState>>> = Mutex::new(BTreeMap::new());

impl Drop for Fence {
    fn drop(&mut self) {
        LIVE.lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(self.state.value.as_ptr() as usize));
    }
}

/// `VICTORY_FENCE_WAITS=1`: what ends the title's waits for fence values,
/// a line every five seconds. Counts only; nothing else changes.
///
/// The title waits for a fence in a loop of its own: it asks the fence for
/// the value's address (slot 0x60), then reads the value there, between
/// reads the processor's monitor/wait instructions on that address, then a
/// `Sleep(0)`, until the value reaches its target (the title's render thread
/// spent 68 % of a mode 3 frame in it, 71 % of a mode 1 frame with
/// `VICTORY_SUBMIT_FRAMES=2`). The call for the address is the one sign of a
/// wait we are given (it is also made when the value is there already, so
/// the times are from the first asking after a move to the next move: an
/// upper bound of the wait). The line says which of our threads moved the
/// values the title had asked for, after how long, and, for the thread that
/// lands flights, how long after its landing began.
pub(crate) mod waits {
    use std::cell::Cell;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    pub(crate) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_FENCE_WAITS").is_some_and(|v| v == "1"))
    }

    pub(super) static EPOCH: OnceLock<Instant> = OnceLock::new();

    pub(super) fn now_us() -> u64 {
        EPOCH.get_or_init(Instant::now).elapsed().as_micros() as u64 + 1
    }

    /// By the thread that moved the value: the thread that lands flights,
    /// the submitting thread, another of ours, a thread of the title.
    const KINDS: [&str; 4] = ["victory-relay", "victory-submit", "victory-", ""];
    /// Per kind: moves of asked values, microseconds asked, moves not asked.
    static STATS: [[AtomicU64; 3]; 4] = [const { [const { AtomicU64::new(0) }; 3] }; 4];
    /// Askings; landing-to-move microseconds and moves (relay thread).
    static ASKS: AtomicU64 = AtomicU64::new(0);
    static LANDED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    static LAST: AtomicU64 = AtomicU64::new(0);

    thread_local! {
        static KIND: Cell<Option<usize>> = const { Cell::new(None) };
        static LANDING: Cell<Option<Instant>> = const { Cell::new(None) };
    }

    fn kind() -> usize {
        KIND.with(|k| {
            *k.get().get_or_insert_with(|| {
                let name = std::thread::current().name().unwrap_or("").to_owned();
                KINDS.iter().position(|p| name.starts_with(p)).unwrap_or(3)
            })
        })
    }

    pub(super) fn asked() {
        ASKS.fetch_add(1, Relaxed);
    }

    /// The thread that lands flights begins a landing.
    pub(crate) fn landing() {
        if on() {
            LANDING.with(|l| l.set(Some(Instant::now())));
        }
    }

    /// A value moved; `asked` is when the title first asked for it since
    /// the move before (0: not asked).
    pub(super) fn moved(asked: u64) {
        let now = now_us();
        let k = kind();
        if asked == 0 {
            STATS[k][2].fetch_add(1, Relaxed);
        } else {
            STATS[k][0].fetch_add(1, Relaxed);
            STATS[k][1].fetch_add(now.saturating_sub(asked), Relaxed);
            if k == 0
                && let Some(began) = LANDING.with(|l| l.get())
            {
                LANDED[0].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
                LANDED[1].fetch_add(1, Relaxed);
            }
        }
        let last = LAST.load(Relaxed);
        if now.saturating_sub(last) >= 5_000_000 && LAST.compare_exchange(last, now, Relaxed, Relaxed).is_ok() {
            if last == 0 {
                return;
            }
            let secs = (now - last) as f64 / 1e6;
            let take = |a: &AtomicU64| a.swap(0, Relaxed) as f64;
            let mut parts = Vec::new();
            for (k, name) in ["the thread that lands flights", "the submitting thread", "another of ours", "a thread of the title"]
                .iter()
                .enumerate()
            {
                let (n, us, not) = (take(&STATS[k][0]), take(&STATS[k][1]), take(&STATS[k][2]));
                parts.push(format!(
                    "{name} {:.1}/s asked for, {:.2} ms after the first asking, {:.1}/s not asked for",
                    n / secs,
                    if n > 0.0 { us / n / 1000.0 } else { 0.0 },
                    not / secs
                ));
            }
            let (lus, ln) = (take(&LANDED[0]), take(&LANDED[1]));
            tracing::info!(
                "fence values the title waits for (VICTORY_FENCE_WAITS=1): {:.1} askings for a value's address per second; moved by {}; \
                 the ones moved by landings {:.2} ms after the landing began",
                take(&ASKS) / secs,
                parts.join("; "),
                if ln > 0.0 { lus / ln / 1000.0 } else { 0.0 },
            );
        }
    }
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        state: Arc::new(FenceState {
            value: AtomicU64::new(initial),
            waiters: Mutex::new(Vec::new()),
        }),
        flags,
        asked: AtomicU64::new(0),
    });
    LIVE.lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(fence.state.value.as_ptr() as usize, Arc::clone(&fence.state));
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    #[cfg(windows)]
    // SAFETY: the title passed an event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void)
    };
    #[cfg(not(windows))]
    let _ = event;
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}
pub(crate) extern "system" fn completed(this: This) -> u64 {
    fence(this).state.value.load(Ordering::Acquire)
}
/// The title's `GetCompletedValue`.
extern "system" fn completed_called(this: This) -> u64 {
    let value = completed(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::polled(this as usize, value);
    value
}
extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let fence = fence(this);
    let mut waiters = fence.state.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if fence.state.value.load(Ordering::Acquire) >= value {
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("an event asked for", this as usize, value);
    if event.is_null() {
        drop(waiters);
        block_until(fence, value);
        return S_OK;
    }
    waiters.push((value, event as usize));
    S_OK
}

/// After this long a blocking wait says so in the log, once, and runs what
/// queues still hold as a present would: the thread blocked here cannot
/// present.
const BLOCKED_LONG: std::time::Duration = std::time::Duration::from_secs(2);

/// A null event: the call "will not return until the specified fence
/// value(s) have been reached" (`ID3D12Fence::SetEventOnCompletion`). It
/// waits in slices, and between them sends on and settles what may set the
/// value: submissions sent to the card and not waited for
/// (`crate::host::late`), and what queues hold behind a wait.
fn block_until(fence: &Fence, value: u64) {
    #[cfg(windows)]
    let _wall = crate::cpu_counts::wall::span("title fence");
    let start = std::time::Instant::now();
    let mut said = false;
    loop {
        #[cfg(windows)]
        if crate::host::late() {
            crate::queue::before_sync();
            crate::host::settle_for_fence();
        }
        let current = fence.state.value.load(Ordering::Acquire);
        if current >= value {
            return;
        }
        #[cfg(windows)]
        // SAFETY: waits on the fence's value until a write wakes it
        // (`WakeByAddressAll`) or 10 ms pass.
        unsafe {
            windows_sys::Win32::System::Threading::WaitOnAddress(
                (&raw const fence.state.value).cast(),
                (&raw const current).cast(),
                size_of::<u64>(),
                10,
            );
        }
        #[cfg(not(windows))]
        std::thread::sleep(std::time::Duration::from_millis(1));
        if fence.state.value.load(Ordering::Acquire) >= value {
            return;
        }
        #[cfg(windows)]
        crate::queue::release_held(false);
        if !said && start.elapsed() >= BLOCKED_LONG {
            said = true;
            tracing::warn!(
                value,
                now = fence.state.value.load(Ordering::Acquire),
                "a blocking fence wait has not been met for two seconds: what queues hold runs, and the wait goes on"
            );
            #[cfg(windows)]
            crate::queue::release_forced();
        }
    }
}
/// Moves the fence to `value` and sets the events that waited for it.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("a fence set", this as usize, value);
    let mut waiters = fence.state.waiters.lock().unwrap_or_else(|e| e.into_inner());
    fence.state.value.store(value, Ordering::Release);
    if waits::on() {
        waits::moved(fence.asked.swap(0, Ordering::Relaxed));
    }
    set_reached(&mut waiters, value);
    drop(waiters);
    #[cfg(windows)]
    // SAFETY: wake any guest thread polling/blocking via WaitOnAddress on the fence's GPU VA.
    unsafe {
        windows_sys::Win32::System::Threading::WakeByAddressAll((&raw const fence.state.value).cast());
    }
}

fn set_reached(waiters: &mut Vec<(u64, usize)>, value: u64) {
    waiters.retain(|&(wanted, event)| {
        let reached = wanted <= value;
        if reached {
            set_event(event);
        }
        !reached
    });
}

/// A recorded write must keep the value and its waiters alive through landing,
/// even if the title releases the last COM reference in the meantime.
pub(crate) fn pin_write(at: usize, bytes: usize) -> Option<Arc<FenceState>> {
    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let (&start, state) = live.range(..=at).next_back()?;
    (at - start <= size_of::<u64>() - bytes).then(|| Arc::clone(state))
}

impl FenceState {
    /// Always notify at landing because an event waiter can otherwise hang
    /// until a later signal. Serialize the partial update and events with Signal.
    pub(crate) fn write(&self, at: usize, bytes: usize, value: u64) {
        let offset = at - self.value.as_ptr() as usize;
        let mut waiters = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
        let mut result = self.value.load(Ordering::Acquire).to_le_bytes();
        result[offset..offset + bytes].copy_from_slice(&value.to_le_bytes()[..bytes]);
        let result = u64::from_le_bytes(result);
        self.value.store(result, Ordering::Release);
        set_reached(&mut waiters, result);
        #[cfg(windows)]
        if offset != 0 {
            // SAFETY: wake threads waiting on the whole value after a partial write.
            unsafe { windows_sys::Win32::System::Threading::WakeByAddressAll(self.value.as_ptr().cast()) };
        }
    }
}

pub(crate) extern "system" fn signal(this: This, value: u64) -> HRESULT {
    let _called = crate::timeline::span("a fence set");
    set(this, value);
    // A queue may have waited for it: what it held runs now.
    #[cfg(windows)]
    crate::queue::release_held(false);
    S_OK
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "system" fn gpu_address(this: This) -> u64 {
    let fence = fence(this);
    // The title asks for the address right before it waits on the value.
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told(
        "a fence's address asked for",
        this as usize,
        fence.state.value.load(Ordering::Acquire),
    );
    if waits::on() {
        waits::asked();
        let _ = fence.asked.compare_exchange(0, waits::now_us(), Ordering::Relaxed, Ordering::Relaxed);
    }
    (&raw const fence.state.value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed_called as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn signals_set_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 1);
        // SAFETY: plain auto-reset event.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let signal = slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50);
        assert_eq!(wait(f, 5, event), S_OK);
        // SAFETY: a valid event.
        assert_ne!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(signal(f, 5), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 5, event), S_OK, "already reached");
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        // The title reads the value at the fence's address.
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f);
        // SAFETY: the fence's value.
        assert_eq!(unsafe { *(at as *const u64) }, 5);
        // SAFETY: ours.
        unsafe { CloseHandle(event) };
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    /// A null event blocks until the value is reached, however long that
    /// takes, by a signal from another thread or by a write at the fence's
    /// address; it neither fails nor gives up.
    #[test]
    fn a_null_event_blocks_until_the_value_is_reached() {
        type Wait = extern "system" fn(This, u64, *mut c_void) -> HRESULT;
        type Signal = extern "system" fn(This, u64) -> HRESULT;
        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
        let wait = slot::<Wait>(f, 0x48);
        let address = f as usize;
        let late = std::time::Duration::from_millis(400);

        let signaller = std::thread::spawn(move || {
            std::thread::sleep(late);
            let f = address as This;
            slot::<Signal>(f, 0x50)(f, 3)
        });
        let start = std::time::Instant::now();
        assert_eq!(wait(f, 3, std::ptr::null_mut()), S_OK);
        assert!(start.elapsed() >= late, "returned before the signal");
        assert_eq!(completed(f), 3);
        assert_eq!(signaller.join().unwrap(), S_OK);

        // A list's bottom-of-pipe write at the fence's GPU address.
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f) as usize;
        let writer = std::thread::spawn(move || {
            std::thread::sleep(late);
            crate::queue::Written::Value(7).write(at as *mut u8, 8);
        });
        let start = std::time::Instant::now();
        assert_eq!(wait(f, 7, std::ptr::null_mut()), S_OK);
        assert!(start.elapsed() >= late, "returned before the write");
        assert_eq!(completed(f), 7);
        writer.join().unwrap();
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    #[test]
    fn fence1_interface_is_created_and_queried() {
        const FENCE1_IID: Iid = guid(
            0x433685fe,
            0xe22b,
            0x4ca0,
            [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
        );
        type Query = extern "system" fn(This, *const Iid, *mut This) -> HRESULT;
        type Flags = extern "system" fn(This) -> u32;
        type Release = extern "system" fn(This) -> u32;

        // Direct creation as ID3D12Fence1, and GetCreationFlags at slot 0x58.
        let mut f1 = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 3, 0x5, &FENCE1_IID, &mut f1), S_OK);
        assert!(!f1.is_null());
        assert_eq!(slot::<Flags>(f1, 0x58)(f1), 0x5);
        assert_eq!(slot::<Release>(f1, 0x10)(f1), 0);

        // QueryInterface from ID3D12Fence to ID3D12Fence1 returns the same object.
        let mut f = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), 0, 0x2, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        let mut queried = std::ptr::null();
        assert_eq!(slot::<Query>(f, 0x00)(f, &FENCE1_IID, &mut queried), S_OK);
        assert_eq!(queried, f);
        assert_eq!(slot::<Flags>(queried, 0x58)(queried), 0x2);
        assert_eq!(slot::<Release>(queried, 0x10)(queried), 1);
        assert_eq!(slot::<Release>(f, 0x10)(f), 0);
    }

    /// A list's bottom-of-pipe write at the fence's GPU address sets the
    /// events waiting for the value it writes, as a signal does.
    #[cfg(windows)]
    #[test]
    fn a_write_at_the_fence_address_sets_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f) as *mut u8;
        // SAFETY: plain auto-reset events.
        let events = [(); 2].map(|()| unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) });
        assert!(events.iter().all(|e| !e.is_null()));
        assert_eq!(wait(f, 5, events[0]), S_OK);
        assert_eq!(wait(f, 9, events[1]), S_OK);
        // SAFETY (below): valid events.
        let set = |e| unsafe { WaitForSingleObject(e, 0) } == WAIT_OBJECT_0;

        crate::queue::Written::Value(5).write(at, 8);
        assert_eq!(completed(f), 5);
        assert!(set(events[0]), "the event for 5 is set");
        assert!(!set(events[1]), "the event for 9 is not");
        // Four bytes, the low half of the value.
        crate::queue::Written::Value(9).write(at, 4);
        assert_eq!(completed(f), 9);
        assert!(set(events[1]), "the event for 9 is set");

        let next = (1 << 32) + 9;
        assert_eq!(wait(f, next, events[0]), S_OK);
        crate::queue::Written::Value(1).write(at.wrapping_add(4), 4);
        assert_eq!(completed(f), next);
        assert!(set(events[0]), "writing the high half preserves the low half");

        for e in events {
            // SAFETY: ours.
            unsafe { CloseHandle(e) };
        }
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    #[test]
    fn recorded_write_keeps_fence_value_alive_after_release() {
        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 2, 0, &FENCE_IIDS[0], &mut f), S_OK);
        let at = gpu_address(f) as usize;
        let state = Arc::downgrade(&fence(f).state);
        let recorded = crate::queue::Written::Value(1).record(at + 4, 4);
        let submitted = recorded.clone();
        drop(recorded);
        assert_eq!(release(f), 0);
        assert!(pin_write(at, 8).is_none(), "final release unregisters the fence");
        assert!(state.strong_count() > 0, "the submission pins the fence value");

        submitted.land();
        assert_eq!(state.upgrade().unwrap().value.load(Ordering::Acquire), (1 << 32) + 2);
        drop(submitted);
        assert!(state.upgrade().is_none(), "the last write releases the state");
    }
}
