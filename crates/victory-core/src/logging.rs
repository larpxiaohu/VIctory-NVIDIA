//! One tracing setup for every binary.
//!
//! Filter with `VICTORY_LOG` (falls back to `RUST_LOG`), e.g.
//! `VICTORY_LOG=victory_loader=trace,info`. Debug and trace output exist
//! only in builds with the `diagnostics` feature; a plain release build
//! logs info and above whatever the filter asks for.
//!
//! `VICTORY_LOG_FILE=<path>`: every line is added to that file too, without
//! colours (`victory play` names one for each start).
//!
//! `VICTORY_LOG_THREAD=1` (off by default; upstream `660603b1` made it its
//! default): lines are written by a thread of their own, the thread that logs only
//! hands its formatted line over. Written where they were logged, every line
//! was a write to the console's pipe on that thread, which a launcher that
//! reads the pipe line by line (`play-foxhound.ps1`) held up when it fell
//! behind: the submitting thread and the title's threads stood in a log
//! call, and the frames' statistics, some eighty lines every five seconds,
//! were a hitch of 30-40 ms in every five-second window (RTX 5060 Laptop,
//! Ryzen 7 H 260). A line that finds the queue full is dropped and counted,
//! never waited for. Unset: written where they are logged, as before.
//! Before a crash report and the exits that report a failure, [`flush`] waits
//! (250 ms at most) for the lines handed over to be written.

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// Lines waiting for the writing thread at most.
const QUEUE: usize = 16_384;

/// Lines dropped because the queue was full, since the last time that was said.
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Lines handed over to the writing thread, and those it has written ([`flush`]).
static SENT: AtomicU64 = AtomicU64::new(0);
static WRITTEN: AtomicU64 = AtomicU64::new(0);

/// Waits until the lines handed over so far are written, 250 ms at most;
/// returns at once when lines are written where they are logged (the
/// default). For crash reports and the exits that report a failure, so the
/// last lines before them are not lost with the writing thread.
pub fn flush() {
    let target = SENT.load(Ordering::Acquire);
    if target == 0 {
        return;
    }
    let began = std::time::Instant::now();
    while WRITTEN.load(Ordering::Acquire) < target && began.elapsed() < std::time::Duration::from_millis(250) {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Where a line goes.
#[derive(Clone, Copy)]
enum To {
    Console,
    File,
}

/// A formatted line on its way to the writing thread: sent when the layer is
/// done writing it (dropped).
struct Line {
    to: To,
    bytes: Vec<u8>,
    queue: SyncSender<(To, Vec<u8>)>,
}

impl Write for Line {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for Line {
    fn drop(&mut self) {
        if self.bytes.is_empty() {
            return;
        }
        let bytes = std::mem::take(&mut self.bytes);
        match self.queue.try_send((self.to, bytes)) {
            Ok(()) => {
                SENT.fetch_add(1, Ordering::AcqRel);
            }
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                DROPPED.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// Makes a [`Line`] for each event, for one destination.
struct Queued {
    to: To,
    queue: SyncSender<(To, Vec<u8>)>,
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Queued {
    type Writer = Line;
    fn make_writer(&'a self) -> Line {
        Line { to: self.to, bytes: Vec::with_capacity(256), queue: self.queue.clone() }
    }
}

/// The writing thread: lines in the order they were handed over, to the
/// console and the file; a note of lines dropped, when there were some.
fn write_lines(lines: Receiver<(To, Vec<u8>)>, mut file: Option<std::fs::File>) {
    let mut console = std::io::stderr();
    while let Ok((to, bytes)) = lines.recv() {
        match to {
            To::Console => {
                let _ = console.write_all(&bytes);
            }
            To::File => {
                if let Some(file) = file.as_mut() {
                    let _ = file.write_all(&bytes);
                }
            }
        }
        WRITTEN.fetch_add(1, Ordering::AcqRel);
        let dropped = DROPPED.swap(0, Ordering::Relaxed);
        if dropped > 0 {
            let note = format!("[log] {dropped} lines dropped: the writing thread fell behind\n");
            let _ = console.write_all(note.as_bytes());
            if let Some(file) = file.as_mut() {
                let _ = file.write_all(note.as_bytes());
            }
        }
    }
}

/// Resolves `(use_thread, batched)` from `VICTORY_LOG_THREAD` and `VICTORY_HLE_FAST`.
/// - Both unset: `(false, false)` (bit-identical synchronous logging).
/// - `VICTORY_LOG_THREAD=0`: always synchronous even when `VICTORY_HLE_FAST=1`.
/// - `VICTORY_LOG_THREAD=1`: async thread (batched if `VICTORY_HLE_FAST=1`).
/// - `VICTORY_LOG_THREAD` unset + `VICTORY_HLE_FAST=1`: async thread with `BufWriter` batching.
fn log_thread_mode(
    log_thread: Option<&std::ffi::OsStr>,
    hle_fast: Option<&std::ffi::OsStr>,
) -> (bool, bool) {
    let fast = hle_fast.and_then(|v| v.to_str()).is_some_and(|v| v.trim() == "1");
    let explicit_off = log_thread.and_then(|v| v.to_str()).is_some_and(|v| v.trim() == "0");
    let explicit_on = log_thread.and_then(|v| v.to_str()).is_some_and(|v| v.trim() == "1");
    if explicit_off {
        (false, false)
    } else if explicit_on {
        (true, fast)
    } else if fast {
        (true, true)
    } else {
        (false, false)
    }
}

/// Batched writing thread (`VICTORY_HLE_FAST=1`): drains queued bursts (up to 256 lines)
/// into buffered console/file writers and issues a single flush per burst, advancing
/// [`WRITTEN`] strictly after flushing so [`flush`] remains crash-safe.
fn write_lines_batched(lines: Receiver<(To, Vec<u8>)>, file: Option<std::fs::File>) {
    let mut console = std::io::BufWriter::with_capacity(16 * 1024, std::io::stderr());
    let mut file = file.map(|f| std::io::BufWriter::with_capacity(16 * 1024, f));
    while let Ok(first) = lines.recv() {
        let mut count = 0u64;
        let mut dirty_console = false;
        let mut dirty_file = false;
        let mut current = first;
        loop {
            match current.0 {
                To::Console => {
                    let _ = console.write_all(&current.1);
                    dirty_console = true;
                }
                To::File => {
                    if let Some(f) = file.as_mut() {
                        let _ = f.write_all(&current.1);
                        dirty_file = true;
                    }
                }
            }
            count += 1;
            if count >= 256 {
                break;
            }
            match lines.try_recv() {
                Ok(next) => current = next,
                Err(_) => break,
            }
        }
        let dropped = DROPPED.swap(0, Ordering::Relaxed);
        if dropped > 0 {
            let note = format!("[log] {dropped} lines dropped: the writing thread fell behind\n");
            let _ = console.write_all(note.as_bytes());
            dirty_console = true;
            if let Some(f) = file.as_mut() {
                let _ = f.write_all(note.as_bytes());
                dirty_file = true;
            }
        }
        if dirty_console {
            let _ = console.flush();
        }
        if dirty_file && let Some(f) = file.as_mut() {
            let _ = f.flush();
        }
        WRITTEN.fetch_add(count, Ordering::AcqRel);
    }
}

pub fn init(default_level: &str) {
    let filter = std::env::var("VICTORY_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|v| EnvFilter::try_new(v).ok())
        .unwrap_or_else(|| EnvFilter::new(default_level));
    // (Opened again right after it was made: a virus scanner may hold a new
    // file for a moment, so a refusal is tried again a few times.)
    let open = |path: &std::ffi::OsString| {
        let mut tries = 0;
        loop {
            match std::fs::OpenOptions::new().create(true).append(true).open(path) {
                Ok(file) => return Some(file),
                Err(_) if tries < 20 => {
                    tries += 1;
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                Err(e) => {
                    eprintln!("VICTORY_LOG_FILE: no log file ({e}); this run logs to this window only");
                    return None;
                }
            }
        }
    };
    let file = std::env::var_os("VICTORY_LOG_FILE").filter(|path| !path.is_empty()).and_then(|path| open(&path));
    let (use_thread, batched) = log_thread_mode(
        std::env::var_os("VICTORY_LOG_THREAD").as_deref(),
        std::env::var_os("VICTORY_HLE_FAST").as_deref(),
    );
    if use_thread {
        let (queue, lines) = std::sync::mpsc::sync_channel::<(To, Vec<u8>)>(QUEUE);
        let has_file = file.is_some();
        let writer_file = file;
        let started = std::thread::Builder::new()
            .name("victory-log".to_owned())
            .spawn(move || {
                if batched {
                    write_lines_batched(lines, writer_file);
                } else {
                    write_lines(lines, writer_file);
                }
            })
            .is_ok();
        if started {
            let file_layer = has_file.then(|| {
                tracing_subscriber::fmt::layer()
                    .with_target(true)
                    .with_ansi(false)
                    .with_writer(Queued { to: To::File, queue: queue.clone() })
            });
            let _ = tracing_subscriber::registry()
                .with(CAP)
                .with(filter)
                .with(tracing_subscriber::fmt::layer().with_target(true).with_writer(Queued { to: To::Console, queue }))
                .with(file_layer)
                .try_init();
            return;
        }
        // No thread for the lines: written where they are logged after all
        // (the file was handed to the thread that did not start).
        let file = std::env::var_os("VICTORY_LOG_FILE").filter(|path| !path.is_empty()).and_then(|path| open(&path));
        init_sync(filter, file);
        return;
    }
    init_sync(filter, file);
}

/// Lines written where they are logged (`VICTORY_LOG_THREAD` unset), as before.
fn init_sync(filter: EnvFilter, file: Option<std::fs::File>) {
    let file = file.map(|file| {
        tracing_subscriber::fmt::layer()
            .with_target(true)
            .with_ansi(false)
            .with_writer(std::sync::Mutex::new(file))
    });
    let _ = tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(tracing_subscriber::fmt::layer().with_target(true).with_writer(std::io::stderr))
        .with(file)
        .try_init();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn log_thread_mode_respects_flags_and_off_by_default() {
        // Strictly OFF when both unset -> bit-identical to rel/v2.2-tester.
        assert_eq!(log_thread_mode(None, None), (false, false));
        assert_eq!(log_thread_mode(None, Some(OsStr::new("0"))), (false, false));
        // Explicit VICTORY_LOG_THREAD=0 overrides VICTORY_HLE_FAST=1.
        assert_eq!(
            log_thread_mode(Some(OsStr::new("0")), Some(OsStr::new("1"))),
            (false, false)
        );
        // VICTORY_LOG_THREAD=1 alone uses legacy unbatched thread.
        assert_eq!(log_thread_mode(Some(OsStr::new("1")), None), (true, false));
        // VICTORY_HLE_FAST=1 enables batched async log thread.
        assert_eq!(log_thread_mode(None, Some(OsStr::new("1"))), (true, true));
        assert_eq!(
            log_thread_mode(Some(OsStr::new("1")), Some(OsStr::new("1"))),
            (true, true)
        );
    }

    #[test]
    fn batched_writer_flushes_all_lines_before_advancing_written() {
        let dir = std::env::temp_dir().join(format!(
            "victory-core-log-test-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("batched.log");
        let _ = std::fs::remove_file(&path);
        let file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        let before = WRITTEN.load(Ordering::Acquire);
        let (tx, rx) = std::sync::mpsc::sync_channel::<(To, Vec<u8>)>(512);
        let worker = std::thread::spawn(move || write_lines_batched(rx, Some(file)));
        const LINES: u64 = 300;
        let mut expected = String::new();
        for i in 0..LINES {
            let line = format!("line-{i:04}\n");
            expected.push_str(&line);
            tx.send((To::File, line.into_bytes())).unwrap();
        }
        drop(tx);
        worker.join().unwrap();
        assert_eq!(WRITTEN.load(Ordering::Acquire) - before, LINES);
        let got = std::fs::read_to_string(&path).unwrap();
        assert_eq!(got, expected);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }
}
