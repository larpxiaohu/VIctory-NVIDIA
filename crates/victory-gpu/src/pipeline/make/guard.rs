//! A guarded worker owns one queue entry. Only the D3D pipeline load/create call
//! is armed. A parked worker cannot unwind, so it must never own the result cell.
use super::{Pending, finish_job, spawn_worker, wake_waiters};
use std::cell::Cell;
use std::collections::HashSet;
use std::io::Write;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use windows_sys::Win32::Foundation::{CloseHandle, EXCEPTION_ACCESS_VIOLATION, HANDLE};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_POINTERS, RaiseException, RemoveVectoredExceptionHandler,
};
use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
use windows_sys::Win32::System::Memory::{MEM_IMAGE, MEMORY_BASIC_INFORMATION, VirtualQuery};
use windows_sys::Win32::System::Threading::{CreateEventW, INFINITE, SetEvent, Sleep, WaitForSingleObject};

fn selected(value: Option<&std::ffi::OsStr>, amd: impl FnOnce() -> bool) -> bool {
    match value {
        Some(v) if v == "0" => false,
        Some(v) if v == "1" => true,
        _ => amd(),
    }
}

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        selected(std::env::var_os("VICTORY_COMPILER_GUARD").as_deref(), || {
            crate::host::host().is_some_and(|h| crate::indirect::amd(&h.device))
        }) && install()
    })
}

// 64 general + 2 screen workers. Replacements reuse their predecessor's slot
// only after its handler has disarmed itself and published the exception.
struct Slot {
    job: Mutex<Option<(Arc<Pending>, bool)>>,
    module: AtomicUsize,
    code: AtomicU32,
}
static SLOTS: [Slot; 64 + super::SCREEN_WORKERS] = [const {
    Slot {
        job: Mutex::new(None),
        module: AtomicUsize::new(0),
        code: AtomicU32::new(0),
    }
}; 64 + super::SCREEN_WORKERS];
static EVENT: AtomicUsize = AtomicUsize::new(0);
static OWN: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static WORKER: Cell<Option<usize>> = const { Cell::new(None) };
    static ARMED: Cell<bool> = const { Cell::new(false) };
}

fn install() -> bool {
    // No worker can arm itself until on() returns. On success these handles
    // and the watcher live for the process lifetime.
    unsafe {
        let own = GetModuleHandleW(std::ptr::null());
        let event = CreateEventW(std::ptr::null(), 0, 0, std::ptr::null());
        if event.is_null() {
            tracing::warn!("no event for pipeline compiler guard");
            return false;
        }
        EVENT.store(event as usize, Ordering::Release);
        OWN.store(own as usize, Ordering::Release);
        let handler = AddVectoredExceptionHandler(1, Some(exception));
        if !handler.is_null() {
            if !own.is_null()
                && std::thread::Builder::new()
                    .name("victory-pipeline-watch".into())
                    .spawn(watch)
                    .is_ok()
            {
                return true;
            }
            RemoveVectoredExceptionHandler(handler);
        }
        let _ = CloseHandle(event);
        tracing::warn!("could not start pipeline compiler guard");
        false
    }
}

pub(in crate::pipeline) fn on_worker() -> bool {
    WORKER.get().is_some()
}

pub(in crate::pipeline) fn driver_call<T>(call: impl FnOnce() -> T) -> T {
    if !on_worker() {
        return call();
    }
    struct Disarm;
    impl Drop for Disarm {
        fn drop(&mut self) {
            ARMED.set(false);
        }
    }
    ARMED.set(true);
    let _scope = Disarm;
    call()
}

fn external_image(kind: u32, base: usize, own: usize) -> bool {
    kind == MEM_IMAGE && own != 0 && base != 0 && base != own
}

unsafe extern "system" fn exception(info: *mut EXCEPTION_POINTERS) -> i32 {
    if !ARMED.try_with(Cell::get).unwrap_or(false) {
        return 0;
    }
    let Some(slot) = WORKER.try_with(Cell::get).ok().flatten() else {
        return 0;
    };
    // SAFETY: the system supplies a live exception record.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
        || record.NumberParameters < 2
        || !matches!(record.ExceptionInformation[0], 0 | 1)
        || record.ExceptionInformation[1] >= 0x10000
    {
        return 0;
    }
    let mut region = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: query the instruction address, never the bad data address. No loader lock or allocation.
    if unsafe {
        VirtualQuery(
            record.ExceptionAddress,
            &mut region,
            size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    } == 0
        || !external_image(region.Type, region.AllocationBase as usize, OWN.load(Ordering::Acquire))
    {
        return 0;
    }
    ARMED.set(false);
    SLOTS[slot].code.store(record.ExceptionCode as u32, Ordering::Relaxed);
    SLOTS[slot]
        .module
        .store(region.AllocationBase as usize, Ordering::Release);
    // SAFETY: process-lifetime event. Never unwind through driver frames.
    unsafe {
        SetEvent(EVENT.load(Ordering::Acquire) as HANDLE);
        loop {
            Sleep(INFINITE);
        }
    }
}

fn bad_keys() -> &'static Mutex<HashSet<String>> {
    static KEYS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    KEYS.get_or_init(|| {
        let text = super::super::library::folder()
            .and_then(|d| std::fs::read_to_string(d.join("warm-bad.txt")).ok())
            .unwrap_or_default();
        Mutex::new(
            text.lines()
                .filter_map(|l| l.split_whitespace().next())
                .map(str::to_owned)
                .collect(),
        )
    })
}

fn bad_line(key: &str, code: u32, module: &str) -> String {
    format!("{key} driver exception {code:#010x} in {module}\n")
}

fn module_name(base: usize) -> String {
    let mut buf = vec![0u16; 32768];
    // SAFETY: query a module name into an owned buffer on the watcher.
    let n = unsafe { GetModuleFileNameW(base as _, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if n == 0 || n >= buf.len() {
        return "unknown".into();
    }
    String::from_utf16_lossy(&buf[..n])
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or("unknown")
        .to_owned()
}

fn watch() {
    loop {
        // SAFETY: the event is never closed and is auto-reset.
        unsafe {
            WaitForSingleObject(EVENT.load(Ordering::Acquire) as HANDLE, INFINITE);
        }
        for (i, slot) in SLOTS.iter().enumerate() {
            let base = slot.module.swap(0, Ordering::Acquire);
            if base == 0 {
                continue;
            }
            let (p, screens_only) = slot
                .job
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .expect("guarded job");
            let module = module_name(base);
            let code = slot.code.load(Ordering::Relaxed);
            tracing::error!(%module, code = format_args!("{code:#010x}"), shaders = %super::hashes(&p),
                "card driver failed while building a pipeline");
            let fresh = bad_keys()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(p.key.clone());
            if fresh
                && let Some(dir) = super::super::library::folder()
                && let Err(e) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(dir.join("warm-bad.txt"))
                    .and_then(|mut f| f.write_all(bad_line(&p.key, code, &module).as_bytes()))
            {
                tracing::warn!(error = %e, "could not record failed pipeline");
            }
            let _ = p.made.set(None);
            if super::super::pso_lookup_fast() {
                super::super::bump_pso_cache_epoch();
            }
            wake_waiters();
            if !spawn_worker(i, screens_only) {
                std::process::abort();
            }
            tracing::info!(worker = i, screens_only, "replaced the failed pipeline worker");
            finish_job(&p);
        }
    }
}

/// Test-only ordinal of a pipeline that reached D3D load/create. A warm
/// game may finish its last compile before play. N@seconds counts ordinary
/// graphics builds only and holds the selected worker before the synthetic
/// fault. Compute and the synchronous VT writer must remain free to load.
pub(in crate::pipeline) fn test_build(name: &str) {
    static TEST: OnceLock<Option<(usize, u64)>> = OnceLock::new();
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let Some((target, delay)) = *TEST.get_or_init(|| {
        let value = std::env::var("VICTORY_COMPILER_GUARD_TEST").ok()?;
        let (ordinal, seconds) = value.split_once('@').unwrap_or((&value, "0"));
        Some((ordinal.parse().ok()?, seconds.parse().ok()?))
    }) else {
        return;
    };
    if delay != 0 {
        let slot = &SLOTS[WORKER.get().expect("guard test on worker")];
        let job = slot.job.lock().unwrap_or_else(|e| e.into_inner());
        let Some((p, _)) = job.as_ref() else { return };
        if p.graphics.is_none() || p.screen || super::wait_for_vt_write(true, &p.shaders) {
            return;
        }
    }
    let ordinal = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if target == 0 {
        tracing::info!(ordinal, name, "guard test build");
    } else if target == ordinal {
        tracing::info!(ordinal, delay, name, "guard test selected this pipeline build");
        std::thread::sleep(std::time::Duration::from_secs(delay));
        // Windows reports the instruction in its RaiseException runtime.
        // Use the real module check and handler, without an invalid memory access.
        driver_call(|| unsafe { RaiseException(EXCEPTION_ACCESS_VIOLATION as u32, 0, 2, [0usize, 8].as_ptr()) });
    }
}

pub(super) fn build(i: usize, screens_only: bool, p: &Arc<Pending>) {
    let refused = bad_keys().lock().unwrap_or_else(|e| e.into_inner()).contains(&p.key);
    let made = if refused {
        None
    } else {
        *SLOTS[i].job.lock().unwrap_or_else(|e| e.into_inner()) = Some((p.clone(), screens_only));
        WORKER.set(Some(i));
        let retry = super::oom_retry();
        let result = if retry {
            p.try_build();
            None
        } else {
            p.caught(|| p.build())
        };
        WORKER.set(None);
        SLOTS[i].job.lock().unwrap_or_else(|e| e.into_inner()).take();
        if retry { return; }
        result
    };
    p.store_result(made, true);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_follows_adapter_and_override() {
        for amd in [false, true] {
            assert_eq!(selected(None, || amd), amd);
            assert!(selected(Some("1".as_ref()), || amd));
            assert!(!selected(Some("0".as_ref()), || amd));
        }
    }

    #[test]
    fn only_identified_external_images_qualify() {
        assert!(external_image(MEM_IMAGE, 2, 1));
        assert!(!external_image(MEM_IMAGE, 1, 1));
        assert!(!external_image(MEM_IMAGE, 0, 1));
        assert!(!external_image(MEM_IMAGE, 2, 0));
        assert!(!external_image(0, 2, 1));
    }

    #[test]
    fn cache_reader_can_read_the_failure() {
        let line = bad_line("abc", 0xc0000005, "driver.dll");
        assert_eq!(line, "abc driver exception 0xc0000005 in driver.dll\n");
        assert_eq!(line.split(' ').next(), Some("abc"));
    }
}
