//! An external watchdog survives Windows process detach. It starts in the
//! background before title code runs. Shutdown only sets a kernel timer.
use std::io::{self, Write};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::process::Command;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use windows_sys::Win32::Foundation::{
    DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE, WAIT_ABANDONED_0, WAIT_OBJECT_0,
};
use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Threading::{
    CreateMutexW, CreateWaitableTimerW, GetCurrentProcess, GetCurrentProcessId, GetCurrentThread,
    INFINITE, OpenProcess, PROCESS_DUP_HANDLE, PROCESS_SYNCHRONIZE, PROCESS_TERMINATE,
    PROCESS_VM_READ, ReleaseMutex, SetWaitableTimer, THREAD_SYNCHRONIZE, TerminateProcess,
    WaitForMultipleObjects, WaitForSingleObject,
};

const HELPER: &str = "--watch-title-shutdown";
static CONTROL: OnceLock<Control> = OnceLock::new();

struct Deadline {
    timer: OwnedHandle,
    seconds: u32,
    armed: AtomicBool,
}

impl Deadline {
    fn new(seconds: u32) -> io::Result<Self> {
        // SAFETY: unnamed manual-reset timer, initially inactive.
        let timer = owned(unsafe { CreateWaitableTimerW(null(), 1, null()) })?;
        Ok(Self {
            timer,
            seconds,
            armed: AtomicBool::new(false),
        })
    }

    fn reset(&self) {
        let due = -i64::from(self.seconds) * 10_000_000;
        // SAFETY: relative interval in 100 ns units. No callback or context.
        if unsafe { SetWaitableTimer(self.timer.as_raw_handle(), &due, 0, None, null(), 0) } == 0 {
            tracing::error!(error = %io::Error::last_os_error(), "could not set shutdown timer");
        }
    }

    fn arm(&self) {
        if self.seconds != 0 && !self.armed.swap(true, Ordering::AcqRel) {
            self.reset();
        }
    }
}

struct Control {
    exit: Deadline,
    close: Deadline,
    saves: OwnedHandle,
    first_writer: AtomicUsize,
}

// Two native words shared with our helper. Both processes hold 'saves'
// while traversing. One aligned pointer update publishes or unlinks a node,
// so a writer dying mid-registration cannot leave a half-linked node.
#[repr(C)]
struct Writer {
    next: AtomicUsize,
    thread: usize,
}

impl Control {
    fn new(seconds: (u32, u32)) -> io::Result<Self> {
        // SAFETY: unnamed mutex with no initial owner.
        let saves = owned(unsafe { CreateMutexW(null(), 0, null()) })?;
        Ok(Self {
            exit: Deadline::new(seconds.0)?,
            close: Deadline::new(seconds.1)?,
            saves,
            first_writer: AtomicUsize::new(0),
        })
    }

    fn handles(&self) -> [&OwnedHandle; 3] {
        [&self.exit.timer, &self.close.timer, &self.saves]
    }

    fn spawn(&self) -> io::Result<()> {
        // SAFETY: open ourselves. The helper duplicates the control handles.
        let process = owned(unsafe {
            OpenProcess(
                PROCESS_SYNCHRONIZE | PROCESS_TERMINATE | PROCESS_DUP_HANDLE | PROCESS_VM_READ,
                0,
                GetCurrentProcessId(),
            )
        })?;
        Command::new(std::env::current_exe()?)
            .arg(HELPER)
            .args(
                self.handles()
                    .map(|h| (h.as_raw_handle() as usize).to_string()),
            )
            .arg((self.first_writer.as_ptr() as usize).to_string())
            .stdin(process)
            .spawn()?;
        Ok(())
    }

    fn game_save(&self) -> GameSave<'_> {
        // Turn the pseudo-handle into a real, waitable handle before publishing
        // it. An unavailable handle conservatively protects the write until drop.
        let thread =
            unsafe { copy_handle(GetCurrentProcess(), GetCurrentThread(), THREAD_SYNCHRONIZE) }
                .ok();
        let writer = Arc::new(Writer {
            next: AtomicUsize::new(0),
            thread: thread.as_ref().map_or(0, |h| h.as_raw_handle() as usize),
        });
        // Only guard the change from idle to busy against the helper's final
        // check. Never hold this mutex while waiting for the store or disk.
        let wait = unsafe { WaitForSingleObject(self.saves.as_raw_handle(), INFINITE) };
        assert!(matches!(wait, WAIT_OBJECT_0 | WAIT_ABANDONED_0));
        writer
            .next
            .store(self.first_writer.load(Ordering::Relaxed), Ordering::Relaxed);
        self.first_writer
            .store(Arc::as_ptr(&writer) as usize, Ordering::Release);
        unsafe { ReleaseMutex(self.saves.as_raw_handle()) };
        GameSave {
            control: self,
            writer,
            _thread: thread,
        }
    }
}

// Only called with fresh handles returned by Win32 creation/duplication APIs.
fn owned(handle: HANDLE) -> io::Result<OwnedHandle> {
    if handle.is_null() {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the caller transfers ownership of one new handle.
    Ok(unsafe { OwnedHandle::from_raw_handle(handle) })
}

/// Start the helper off the title thread, before any DLL or CRT exit handler.
/// A slow or failed process launch must not delay either shutdown path.
pub fn prepare() {
    let seconds = victory_gpu::pipeline::shutdown_deadlines();
    if seconds == (0, 0) {
        return;
    }
    let start = || -> io::Result<()> {
        if CONTROL.set(Control::new(seconds)?).is_ok() {
            std::thread::Builder::new()
                .name("shutdown watchdog startup".into())
                .spawn(|| {
                    if let Err(error) = CONTROL.get().unwrap().spawn() {
                        tracing::error!(%error, "could not launch shutdown watchdog");
                    }
                })?;
        }
        Ok(())
    };
    if let Err(error) = start() {
        tracing::error!(%error, "could not prepare shutdown watchdog");
    }
}

/// VICTORY_EXIT_DEADLINE_S defaults to 120 because a stuck CRT exit handler
/// precedes the loader's detach watchdog. quick_exit and _exit bypass this hook.
pub(crate) fn title_exit() {
    let Some(c) = CONTROL.get() else { return };
    c.exit.arm();
    tracing::info!(
        deadline_s = c.exit.seconds,
        "title exit starting (zero disables watchdog)"
    );
}

/// VICTORY_CLOSE_SAVE_S defaults to 120 because a final pipeline save can
/// wait forever on the driver. Zero allows an unbounded save.
pub(crate) fn close_save() {
    let Some(c) = CONTROL.get() else { return };
    c.close.arm();
    tracing::info!(
        deadline_s = c.close.seconds,
        "close pipeline save starting (zero disables watchdog)"
    );
}

pub(crate) struct GameSave<'a> {
    control: &'a Control,
    writer: Arc<Writer>,
    _thread: Option<OwnedHandle>,
}

pub(crate) fn game_save() -> Option<GameSave<'static>> {
    CONTROL.get().map(Control::game_save)
}

impl Drop for GameSave<'_> {
    fn drop(&mut self) {
        // Give queued updates a fresh interval after the write and sync, before
        // the helper can acquire the mutex and recheck its expired timer.
        let c = self.control;
        // SAFETY: the same live handles used at registration. No store lock
        // is acquired here or in the helper.
        let wait = unsafe { WaitForSingleObject(c.saves.as_raw_handle(), INFINITE) };
        assert!(matches!(wait, WAIT_OBJECT_0 | WAIT_ABANDONED_0));
        let mut link = &c.first_writer;
        let own = Arc::as_ptr(&self.writer) as usize;
        while link.load(Ordering::Relaxed) != own {
            // SAFETY: every linked node stays allocated until its guard
            // unlinks it under this mutex; this guard is still in the list.
            link = unsafe { &(*(link.load(Ordering::Relaxed) as *const Writer)).next };
        }
        link.store(self.writer.next.load(Ordering::Relaxed), Ordering::Release);
        // Refresh on completion even if a dead writer never unregistered.
        for stage in [&c.exit, &c.close] {
            if stage.armed.load(Ordering::Acquire) {
                stage.reset();
            }
        }
        unsafe { ReleaseMutex(c.saves.as_raw_handle()) };
    }
}

/// Called before normal CLI setup. An inherited process handle identifies the
/// parent even if it has already exited. A PID lookup here would be unsafe.
pub fn watchdog_child() -> bool {
    let mut args = std::env::args_os().skip(1);
    if args.next().as_deref() != Some(std::ffi::OsStr::new(HELPER)) {
        return false;
    }
    let process = io::stdin().as_raw_handle();
    let mut address = || -> io::Result<usize> {
        args.next()
            .and_then(|s| s.to_str()?.parse::<usize>().ok())
            .ok_or_else(|| io::Error::other("missing watchdog argument"))
    };
    let result = (|| -> io::Result<()> {
        let exit = copy_handle(process, address()? as HANDLE, 0)?;
        let close = copy_handle(process, address()? as HANDLE, 0)?;
        let saves = copy_handle(process, address()? as HANDLE, 0)?;
        let writers = WriterList {
            process,
            head: address()?,
        };
        if let Some(message) = watch(process, &exit, &close, &saves, writers) {
            if let Some(path) = std::env::var_os("VICTORY_LOG_FILE")
                && let Ok(mut file) = std::fs::OpenOptions::new().append(true).open(path)
            {
                let _ = writeln!(file, "{message}");
            }
            let _ = writeln!(io::stderr(), "{message}");
        }
        Ok(())
    })();
    if let Err(error) = result {
        // Normal if the parent exited before the helper finished starting.
        if unsafe { WaitForSingleObject(process, 0) } != WAIT_OBJECT_0 {
            let _ = writeln!(io::stderr(), "could not start shutdown watchdog: {error}");
        }
    }
    true
}

fn copy_handle(process: HANDLE, handle: HANDLE, access: u32) -> io::Result<OwnedHandle> {
    let mut local = null_mut();
    let flags = if access == 0 {
        DUPLICATE_SAME_ACCESS
    } else {
        0
    };
    // SAFETY: the destination is this process and local receives a fresh handle.
    if unsafe {
        DuplicateHandle(
            process,
            handle,
            GetCurrentProcess(),
            &mut local,
            access,
            0,
            flags,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    owned(local)
}

fn registered_writers_finished(mut waits: impl Iterator<Item = Option<u32>>) -> bool {
    waits.all(|result| result == Some(WAIT_OBJECT_0))
}

struct WriterList {
    process: HANDLE,
    head: usize,
}

impl WriterList {
    fn read<const N: usize>(&self, address: usize) -> Option<[usize; N]> {
        let mut words = [0usize; N];
        let size = size_of_val(&words);
        let mut read = 0;
        // SAFETY: copy only the head or one Writer from our parent under
        // its registration mutex. No parent pointer is dereferenced locally.
        let ok = unsafe {
            ReadProcessMemory(
                self.process,
                address as *const _,
                words.as_mut_ptr().cast(),
                size,
                &mut read,
            )
        };
        (ok != 0 && read == size).then_some(words)
    }

    fn finished(&self) -> bool {
        let Some([mut next]) = self.read(self.head) else {
            return false;
        };
        registered_writers_finished(std::iter::from_fn(|| {
            if next == 0 {
                return None;
            }
            let address = std::mem::take(&mut next);
            let status = self.read(address).and_then(|[following, handle]| {
                next = following;
                let thread =
                    copy_handle(self.process, handle as HANDLE, THREAD_SYNCHRONIZE).ok()?;
                // SAFETY: check this registration's thread object, even if
                // the OS has since reused the numeric thread ID.
                Some(unsafe { WaitForSingleObject(thread.as_raw_handle(), 0) })
            });
            Some(status)
        }))
    }
}

fn watch(
    process: HANDLE,
    exit: &OwnedHandle,
    close: &OwnedHandle,
    saves: &OwnedHandle,
    writers: WriterList,
) -> Option<&'static str> {
    let wait = |handles: &[HANDLE]| {
        // SAFETY: all handles remain live for this wait; the process comes first.
        unsafe { WaitForMultipleObjects(handles.len() as u32, handles.as_ptr(), 0, INFINITE) }
    };
    let timers = [process, exit.as_raw_handle(), close.as_raw_handle()];
    loop {
        let which = wait(&timers);
        let message = match which {
            1 => "title exit stalled; terminated the process",
            2 => "window close stalled; cut the pipeline cache save",
            _ => return None,
        };
        match wait(&[process, saves.as_raw_handle()]) {
            1 => {}
            n if n == WAIT_ABANDONED_0 + 1 => {}
            _ => return None,
        }
        // SAFETY: we own the mutex. Completing a save resets active timers.
        // TerminateProcess is asynchronous here; keep new writes out until death.
        unsafe {
            if WaitForSingleObject(timers[which as usize], 0) == WAIT_OBJECT_0 && writers.finished()
            {
                let killed = TerminateProcess(process, 1) != 0;
                if killed {
                    WaitForSingleObject(process, INFINITE);
                }
                ReleaseMutex(saves.as_raw_handle());
                return killed.then_some(message);
            }
            ReleaseMutex(saves.as_raw_handle());
        }
        // Only poll after expiry. An abandoned guard cannot notify us when
        // its writer dies, and a live disk write has no upper time bound.
        if unsafe { WaitForSingleObject(process, 250) } == WAIT_OBJECT_0 {
            return None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_ended_writer_registrations_allow_forced_exit() {
        use windows_sys::Win32::Foundation::{WAIT_FAILED, WAIT_TIMEOUT};
        let ended = Some(WAIT_OBJECT_0);
        for (states, expected) in [
            (vec![], true),
            (vec![ended, ended], true),
            (vec![ended, Some(WAIT_TIMEOUT)], false),
            (vec![None, ended], false),
            (vec![Some(WAIT_FAILED)], false),
        ] {
            assert_eq!(registered_writers_finished(states.into_iter()), expected);
        }
    }

    fn local_writers(c: &Control) -> WriterList {
        WriterList {
            process: unsafe { GetCurrentProcess() },
            head: c.first_writer.as_ptr() as usize,
        }
    }

    #[test]
    fn writer_thread_exit_finishes_an_undropped_registration() {
        let c = Control::new((120, 0)).unwrap();
        let abandoned = std::thread::scope(|s| s.spawn(|| c.game_save()).join().unwrap());
        let writers = local_writers(&c);
        assert!(writers.finished());
        let live = c.game_save();
        assert!(!writers.finished());
        drop(live);
        assert!(writers.finished());
        drop(abandoned);
    }

    #[test]
    fn shutdown_timer_waits_for_game_save_and_grants_a_fresh_interval() {
        let c = Control::new((120, 0)).unwrap();
        let save = c.game_save();
        c.exit.arm();
        c.close.arm();
        assert!(!c.close.armed.load(Ordering::Acquire));
        // SAFETY: expire the configured timer while the simulated write is active.
        unsafe {
            assert_ne!(
                SetWaitableTimer(c.exit.timer.as_raw_handle(), &-1, 0, None, null(), 0),
                0
            );
            assert_eq!(
                WaitForSingleObject(c.exit.timer.as_raw_handle(), 5000),
                WAIT_OBJECT_0
            );
        }
        let queued = c.game_save();
        drop(save);
        assert!(!local_writers(&c).finished());
        drop(queued);
        assert!(local_writers(&c).finished());
        // SAFETY: save completion must have cleared the old expiry under the mutex.
        assert_eq!(
            unsafe { WaitForSingleObject(c.exit.timer.as_raw_handle(), 0) },
            windows_sys::Win32::Foundation::WAIT_TIMEOUT
        );
    }

    #[test]
    fn shutdown_watchdog_inherits_the_target_handle() {
        use std::os::windows::io::AsHandle;
        use std::process::Stdio;

        const EXPECT_KILL: &str = "VICTORY_TEST_SHUTDOWN_EXPECT_KILL";
        if let Ok(expected) = std::env::var(EXPECT_KILL) {
            let c = Control::new((1, 0)).unwrap();
            c.exit.arm();
            assert_eq!(
                watch(
                    io::stdin().as_raw_handle(),
                    &c.exit.timer,
                    &c.close.timer,
                    &c.saves,
                    local_writers(&c)
                )
                .is_some(),
                expected == "yes"
            );
            return;
        }

        for stalled in [false, true] {
            let mut target = Command::new("cmd.exe")
                .args(["/d", "/q", "/k"])
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .spawn()
                .unwrap();
            if !stalled {
                writeln!(target.stdin.take().unwrap(), "exit 37").unwrap();
                assert_eq!(target.wait().unwrap().code(), Some(37));
            }
            let result = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "shutdown::tests::shutdown_watchdog_inherits_the_target_handle",
                ])
                .env(EXPECT_KILL, if stalled { "yes" } else { "no" })
                .stdin(target.as_handle().try_clone_to_owned().unwrap())
                .status()
                .unwrap();
            assert!(result.success());
            assert_eq!(
                target.wait().unwrap().code(),
                Some(if stalled { 1 } else { 37 })
            );
        }
    }
}
