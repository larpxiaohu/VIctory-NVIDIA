//! `VICTORY_WS_WATCH=1` (default off, measurement only): which memory the
//! process's page faults bring in, once a second in the log.
//!
//! Why: in the camera turn the frames over 100 ms fall in seconds with about
//! 109 hard faults a second against about 22 otherwise (agent `hitch`, 29 Nov
//! 2026, control settings `VICTORY_SLOT_EVICT=0`, `VICTORY_HOST_TEXTURE_SWEEP=0`).
//! Windows' process counters say how many, not where. The working-set watch
//! (`InitializeProcessForWsWatch` / `GetWsChangesEx`, no rights needed) lists
//! every page added to the working set, soft or hard, with the faulting thread
//! and address. This thread reads it every 100 ms and logs, each second, the
//! count by faulting thread and by what the address is: a mapped file (its
//! folder and kind, e.g. a driver's shader cache), an image (a DLL), or private
//! memory (by 4 GiB slice of its allocation base, so the title's arenas and
//! our heaps fall apart). It cannot tell soft from hard faults: join with the
//! hard-fault rate of the same second (`hitch-sample.py`'s `mem-<tag>.csv`).
//!
//! Off: nothing is started (the variable is read once, at the first present).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{CloseHandle, ERROR_INSUFFICIENT_BUFFER, GetLastError, LocalFree};
use windows_sys::Win32::System::Memory::{MEM_IMAGE, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetMappedFileNameW, K32GetWsChangesEx, K32InitializeProcessForWsWatch, PSAPI_WS_WATCH_INFORMATION_EX,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION};

/// Starts the watch once, if asked for.
pub(crate) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if !crate::switch::on("VICTORY_WS_WATCH") {
            return;
        }
        if std::thread::Builder::new().name("victory-ws-watch".into()).spawn(run).is_err() {
            tracing::warn!("VICTORY_WS_WATCH: no thread for the working-set watch");
        }
    });
}

fn thread_name(id: u32) -> Arc<str> {
    // SAFETY: a handle of our own process's thread, closed here; the name is freed as asked.
    unsafe {
        let thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, id);
        if thread.is_null() {
            return "gone".into();
        }
        let mut name = std::ptr::null_mut();
        let mut text = String::new();
        if GetThreadDescription(thread, &mut name) >= 0 && !name.is_null() {
            let len = (0..).take_while(|&i| *name.add(i) != 0).count();
            text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
            LocalFree(name.cast());
        }
        CloseHandle(thread);
        if text.is_empty() { "unnamed".into() } else { text.into() }
    }
}

/// What the address is, in a few words.
fn region(va: usize) -> Arc<str> {
    // SAFETY: queries of our own address space into sized buffers.
    unsafe {
        let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(va as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) == 0 {
            return "unknown".into();
        }
        if info.Type == MEM_IMAGE || info.Type == MEM_MAPPED {
            let mut name = [0u16; 520];
            let n = K32GetMappedFileNameW(GetCurrentProcess(), va as *const _, name.as_mut_ptr(), name.len() as u32);
            let kind = if info.Type == MEM_IMAGE { "image" } else { "mapped" };
            if n == 0 {
                return format!("{kind} (no file: section)").into();
            }
            let path = String::from_utf16_lossy(&name[..n as usize]);
            let mut parts = path.rsplit('\\');
            let file = parts.next().unwrap_or("");
            let folder = parts.next().unwrap_or("");
            // Many files of one kind in one folder (a shader cache): one line.
            let shown = match (info.Type == MEM_IMAGE, file.rsplit_once('.')) {
                (true, _) => file.to_string(),
                (false, Some((_, ext))) => format!("{folder}\\*.{ext}"),
                (false, None) => format!("{folder}\\{file}"),
            };
            return format!("{kind} {shown}").into();
        }
        format!("private {:#x}", (info.AllocationBase as usize >> 32) << 32).into()
    }
}

fn run() {
    // SAFETY: the pseudo handle of our own process.
    let process = unsafe { GetCurrentProcess() };
    // SAFETY: as above.
    if unsafe { K32InitializeProcessForWsWatch(process) } == 0 {
        tracing::warn!(error = unsafe { GetLastError() }, "VICTORY_WS_WATCH: the working-set watch could not begin");
        return;
    }
    tracing::info!("the working-set watch is on (VICTORY_WS_WATCH): pages into the working set, once a second");
    let mut buf: Vec<PSAPI_WS_WATCH_INFORMATION_EX> = vec![PSAPI_WS_WATCH_INFORMATION_EX::default(); 1 << 16];
    let mut threads: HashMap<usize, Arc<str>> = HashMap::new();
    let mut regions: HashMap<usize, Arc<str>> = HashMap::new();
    let mut counts: HashMap<(Arc<str>, Arc<str>), u32> = HashMap::new();
    let (mut total, mut lost) = (0u64, 0u64);
    let mut since = Instant::now();
    let mut flushed = Instant::now();
    loop {
        std::thread::sleep(Duration::from_millis(100));
        loop {
            let mut cb = (buf.len() * size_of::<PSAPI_WS_WATCH_INFORMATION_EX>()) as u32;
            // SAFETY: a buffer of `cb` bytes.
            let ok = unsafe { K32GetWsChangesEx(process, buf.as_mut_ptr(), &mut cb) } != 0;
            if !ok {
                // SAFETY: plain query.
                if unsafe { GetLastError() } == ERROR_INSUFFICIENT_BUFFER && buf.len() < 1 << 20 {
                    let len = buf.len() * 2;
                    buf.resize(len, PSAPI_WS_WATCH_INFORMATION_EX::default());
                    continue;
                }
                break;
            }
            let mut n = 0usize;
            for entry in &buf {
                let va = entry.BasicInfo.FaultingVa as usize;
                if entry.BasicInfo.FaultingPc.is_null() {
                    // GetWsChangesEx puts the lost-record count in the terminator's FaultingVa.
                    lost += va as u64;
                    break;
                }
                n += 1;
                total += 1;
                let thread = threads.entry(entry.FaultingThreadId).or_insert_with(|| thread_name(entry.FaultingThreadId as u32)).clone();
                let place = regions.entry(va >> 16).or_insert_with(|| region(va)).clone();
                *counts.entry((thread, place)).or_default() += 1;
            }
            if n < buf.len() - 1 {
                break;
            }
        }
        if since.elapsed() >= Duration::from_secs(1) {
            if total > 0 || lost > 0 {
                let mut top: Vec<_> = counts.iter().collect();
                top.sort_unstable_by(|a, b| b.1.cmp(a.1));
                let text = top
                    .iter()
                    .take(10)
                    .map(|((thread, place), n)| format!("{n} {thread} | {place}"))
                    .collect::<Vec<_>>()
                    .join("; ");
                tracing::info!(pages = total, lost, top = %text, "ws watch: pages into the working set this second");
            }
            counts.clear();
            (total, lost) = (0, 0);
            since = Instant::now();
        }
        // Mappings and threads change: forget what was learnt now and then.
        if flushed.elapsed() >= Duration::from_secs(10) {
            regions.clear();
            threads.clear();
            flushed = Instant::now();
        }
    }
}
