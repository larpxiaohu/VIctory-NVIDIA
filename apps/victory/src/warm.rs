//! `victory warm`: host pipelines made ahead of a run (`known_pipelines`), in
//! processes of their own: a compiler that crashes or hangs costs one pipeline.

use std::collections::HashSet;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

mod schedule;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use victory_hle::known_pipelines as known;

/// Pipelines a process makes before another takes its place: the compiler's
/// and the translations' memory goes with it.
const AT_ONCE: usize = 40;
/// A pipeline that takes longer is taken for one the compiler hangs on.
const LONGEST: Duration = Duration::from_secs(180);

/// As the runs count one that takes long.
const SLOW_MS: f64 = 1000.0;

pub(crate) fn folder() -> Result<PathBuf> {
    let cfg = victory_core::Config::load()?;
    Ok(cfg.cache_subdir("shaders")?.with_file_name("pipelines"))
}

/// Which known pipelines (`keys`) `run` makes, in order: not made before
/// under this fingerprint (`done`, unless `again`), not `bad`, and with `used`
/// (`victory preload --used`, `VICTORY_PRELOAD_USED=1`) only those a draw of
/// an earlier run asked for (`early`); those come first, the others by key.
fn pick(keys: &[String], done: &HashSet<&str>, bad: &HashSet<&str>, early: &HashSet<&str>, again: bool, used: bool) -> Vec<usize> {
    let mut all: Vec<usize> = (0..keys.len())
        .filter(|&n| {
            let key = keys[n].as_str();
            (again || !done.contains(key)) && !bad.contains(key) && (!used || early.contains(key))
        })
        .collect();
    all.sort_by_key(|&n| (!early.contains(keys[n].as_str()), &keys[n]));
    all
}

/// Makes the known pipelines (see [`pick`]) in processes of their own; how
/// many came back made.
pub fn run(jobs: Option<usize>, limit: Option<usize>, again: bool, used: bool, these: Option<String>) -> Result<usize> {
    let dir = folder()?;
    if let Some(these) = these {
        return make(&dir, &these).map(|()| 0);
    }
    let began = Instant::now();
    // (A first preload on a PC no run has written pipelines down on yet: none known.)
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    victory_hle::known_pipelines::use_translations(dir.with_file_name("shaders"));
    // The driver keeps what is made here by program path and card: made by
    // another copy of this program, or on the other card of a PC with two, a
    // pipeline is not made for this one (v2026.11.27.8 made them all on an RTX
    // 5060 Ti while the runs played on the RTX 5070 beside it: black parts in
    // the picture where the 5070 had not made a pipeline yet).
    let fingerprint = {
        let program = std::env::current_exe().map(|p| p.to_string_lossy().to_lowercase()).unwrap_or_default();
        let card = victory_hle::adapter::hardware_adapter().map(|(_, name, _)| name).unwrap_or_default();
        let mut h = blake3::Hasher::new();
        h.update(known::fingerprint().as_bytes());
        h.update(program.as_bytes());
        h.update(card.as_bytes());
        (h.finalize().to_hex()[..16].to_owned(), card)
    };
    let (fingerprint, card) = fingerprint;
    let done_file = dir.join("warm-done.txt");
    let bad_file = dir.join("warm-bad.txt");
    let keys = known::keys(&dir);
    let listed = std::fs::read_to_string(&done_file).unwrap_or_default();
    let mut done: HashSet<&str> = HashSet::new();
    for line in listed.lines() {
        if let Some((of, key)) = line.split_once(' ')
            && of == fingerprint
        {
            done.insert(key);
        }
    }
    let bad = std::fs::read_to_string(&bad_file).unwrap_or_default();
    let bad: HashSet<&str> = bad.lines().filter_map(|l| l.split(' ').next()).collect();
    let early = std::fs::read_to_string(dir.join("early-pipelines.txt")).unwrap_or_default();
    let early: HashSet<&str> = early.lines().collect();
    // Those earlier runs drew with first, the others in no order (by key).
    let mut all = pick(&keys, &done, &bad, &early, again, used);
    if schedule::on() {
        // `VICTORY_PRELOAD_SCHEDULE=1`: within the early ones and within the rest, the pipelines
        // an earlier pass found slow go first, the longest first.
        // Port of Darner PR #266 (`a1dde3c` / `83fb39f`, Jesper-A, GPL-3.0-or-later).
        let text = std::fs::read_to_string(dir.join("slow-pipelines.txt")).unwrap_or_default();
        let ms = schedule::recorded_ms(&text);
        let split = all.partition_point(|&n| early.contains(keys[n].as_str()));
        let (head, tail) = all.split_at_mut(split);
        let (a, b) = (
            schedule::slow_first(head, |&n| ms.get(keys[n].as_str()).copied()),
            schedule::slow_first(tail, |&n| ms.get(keys[n].as_str()).copied()),
        );
        println!("VICTORY_PRELOAD_SCHEDULE: {a} early and {b} other pipelines of known time go first, longest first");
    }
    all.truncate(limit.unwrap_or(usize::MAX));
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let jobs = jobs.unwrap_or(cores * 2 / 3).max(1);
    println!(
        "{} pipelines known, {} made before ({fingerprint}, on {card}), {} bad; {} to make, {jobs} processes",
        keys.len(),
        done.len(),
        bad.len(),
        all.len()
    );
    let chunks: Vec<&[usize]> = all.chunks(AT_ONCE).collect();
    let next = AtomicUsize::new(0);
    let state = Mutex::new((Vec::<f64>::new(), 0usize, 0usize));
    let done_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&done_file)?);
    // (Read back by the runs: these are made beside the others, not before.)
    let slow_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(dir.join("slow-pipelines.txt"))?);
    let bad_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&bad_file)?);
    std::thread::scope(|s| {
        for _ in 0..jobs.min(chunks.len()) {
            s.spawn(|| {
                while let Some(&chunk) = chunks.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let mut rest = chunk;
                    while !rest.is_empty() {
                        let (made, ended) = child(rest, |n, ms, there| {
                            if ms >= SLOW_MS {
                                let _ = writeln!(lock(&slow_out), "\n{} {ms:.0}", keys[n]);
                            }
                            let mut state = lock(&state);
                            state.0.push(ms);
                            state.1 += usize::from(!there);
                            let count = state.0.len();
                            if count.is_multiple_of(1000) {
                                println!("{count} of {}, {:.0} s", all.len(), began.elapsed().as_secs_f64());
                            }
                            drop(state);
                            // One with no host pipeline was left out (a
                            // pipeline the run's switches leave out, such as
                            // `CS_RaytracingResolve` without the structure
                            // builder) or refused: not done, so that a warm
                            // with other switches still makes it.
                            if there {
                                let _ = writeln!(lock(&done_out), "{fingerprint} {}", keys[n]);
                            }
                        });
                        rest = &rest[made.min(rest.len())..];
                        match (ended, rest.split_first()) {
                            (Some(why), Some((&n, after))) => {
                                // The one it was at.
                                println!("pipeline {n} {}: {why}", keys[n]);
                                let _ = writeln!(lock(&bad_out), "{} {why}", keys[n]);
                                lock(&state).2 += 1;
                                rest = after;
                            }
                            _ => break,
                        }
                    }
                }
            });
        }
    });
    let (mut times, refused, crashed) = state.into_inner().unwrap_or_else(|e| e.into_inner());
    times.sort_by(f64::total_cmp);
    let at = |q: f64| times.get((times.len() as f64 * q) as usize).copied().unwrap_or(0.0);
    println!(
        "{} made in {:.0} s ({refused} have no host pipeline, {crashed} ended their process); ms each: median {:.1}, p90 {:.1}, p99 {:.1}, most {:.0}, sum {:.0} s",
        times.len(),
        began.elapsed().as_secs_f64(),
        at(0.5),
        at(0.9),
        at(0.99),
        times.last().copied().unwrap_or(0.0),
        times.iter().sum::<f64>() / 1e3
    );
    Ok(times.len())
}

/// `victory preload`'s last step: the pipelines a run makes while it loads
/// (the early list) and those that take a second or more, made again in this
/// process and stored in the host pipeline library the runs load at their
/// start. `run` made them in processes of their own first, so the driver has
/// them and they come quickly; those that ended a process are left out. Not
/// all the known ones: one process holding the compiler's memory for 88,000
/// pipelines is what `AT_ONCE` keeps `run` from.
pub fn into_library(jobs: Option<usize>) -> Result<()> {
    let dir = folder()?;
    let cfg = victory_core::Config::load()?;
    known::use_library(cfg.cache_subdir("shaders")?);
    let keys = known::keys(&dir);
    let read = |file: &str| std::fs::read_to_string(dir.join(file)).unwrap_or_default();
    let (bad, early, slow) = (read("warm-bad.txt"), read("early-pipelines.txt"), read("slow-pipelines.txt"));
    let bad: HashSet<&str> = bad.lines().filter_map(|l| l.split(' ').next()).collect();
    let early: HashSet<&str> = early.lines().collect();
    let slow_text = slow.as_str();
    let slow: HashSet<&str> = slow.lines().filter_map(|l| l.split(' ').next()).filter(|k| !k.is_empty()).collect();
    let mut all: Vec<usize> = (0..keys.len())
        .filter(|&n| {
            let key = keys[n].as_str();
            !bad.contains(key) && (early.contains(key) || slow.contains(key))
        })
        .collect();
    all.sort_by_key(|&n| (!early.contains(keys[n].as_str()), &keys[n]));
    // `VICTORY_PRELOAD_SCHEDULE=1`: the longest recorded first, and chunks handed out as threads
    // free up, in place of the stripes below.
    // Port of Darner PR #266 (`a1dde3c` / `83fb39f`, Jesper-A, GPL-3.0-or-later).
    let queue = schedule::on().then(|| {
        let ms = schedule::recorded_ms(slow_text);
        let known = schedule::slow_first(&mut all, |&n| ms.get(keys[n].as_str()).copied());
        println!(
            "VICTORY_PRELOAD_SCHEDULE: {known} pipelines of known time first, longest first; chunks handed out as threads free up"
        );
        schedule::Queue::new(schedule::chunks(all.len(), known, schedule::SLOW_CHUNK, schedule::REST_CHUNK))
    });
    let threads = jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()) * 2 / 3).max(1);
    println!("into the pipeline library: {} pipelines (loading and slow ones), {threads} threads", all.len());
    let began = Instant::now();
    let (count, made) = (AtomicUsize::new(0), AtomicUsize::new(0));
    std::thread::scope(|s| {
        for t in 0..threads {
            let these: Vec<usize> = if queue.is_some() { Vec::new() } else { all.iter().copied().skip(t).step_by(threads).collect() };
            let (count, made, total, dir, queue, all) = (&count, &made, all.len(), &dir, &queue, &all);
            s.spawn(move || {
                let each = |_: usize, came: Option<(f64, bool)>| {
                    let Some((_, there)) = came else { return };
                    made.fetch_add(usize::from(there), Ordering::Relaxed);
                    let n = count.fetch_add(1, Ordering::Relaxed) + 1;
                    if n.is_multiple_of(500) {
                        println!("{n} of {total} in the library, {:.0} s", began.elapsed().as_secs_f64());
                    }
                };
                match queue {
                    Some(queue) => {
                        while let Some(range) = queue.take() {
                            known::make(dir, &all[range], &each);
                        }
                    }
                    None => known::make(dir, &these, each),
                }
            });
        }
    });
    known::keep_library();
    println!(
        "{} of {} in the pipeline library in {:.0} s",
        made.load(Ordering::Relaxed),
        all.len(),
        began.elapsed().as_secs_f64()
    );
    record_preloaded_key(&dir);
    Ok(())
}

/// Atomically records the current shader translation key in
/// `<pipelines>/preloaded-keys.txt` after a clean preload.
pub(crate) fn record_preloaded_key(dir: &Path) {
    let key = victory_hle::shader_key::current_hex();
    let file = dir.join(victory_hle::shader_key::PRELOADED_KEYS_FILE);
    match victory_hle::shader_key::record_preloaded_key(&file, &key) {
        Ok(()) => println!("Preload: recorded shader key {} in {}.", &key[..8], file.display()),
        Err(e) => println!("Preload: could not record shader key in {} ({e}).", file.display()),
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Has a process make `these`; how many it made, and how it ended if not well.
fn child(these: &[usize], mut each: impl FnMut(usize, f64, bool)) -> (usize, Option<String>) {
    let list: Vec<String> = these.iter().map(usize::to_string).collect();
    let spawned = std::env::current_exe().and_then(|exe| {
        use std::os::windows::process::CommandExt;
        const IDLE_PRIORITY_CLASS: u32 = 0x40;
        Command::new(exe)
            .args(["warm", "--these", &list.join(",")])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .creation_flags(IDLE_PRIORITY_CLASS)
            .spawn()
    });
    let Ok(mut process) = spawned else { return (these.len(), None) };
    let Some(out) = process.stdout.take() else { return (these.len(), None) };
    let process = Mutex::new(process);
    let (heard, over) = (Mutex::new(Instant::now()), AtomicBool::new(false));
    let hung = AtomicBool::new(false);
    let mut made = 0;
    std::thread::scope(|s| {
        s.spawn(|| {
            while !over.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(500));
                if lock(&heard).elapsed() > LONGEST {
                    hung.store(true, Ordering::Relaxed);
                    let _ = lock(&process).kill();
                    return;
                }
            }
        });
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            *lock(&heard) = Instant::now();
            let mut words = line.split(' ');
            if words.next() == Some("made")
                && let (Some(n), Some(ms), Some(there)) = (words.next(), words.next(), words.next())
                && let (Ok(n), Ok(ms)) = (n.parse(), ms.parse())
            {
                made += 1;
                each(n, ms, there == "1");
            }
        }
        over.store(true, Ordering::Relaxed);
    });
    let status = lock(&process).wait();
    let well = status.as_ref().is_ok_and(|s| s.success());
    if well {
        return (these.len(), None);
    }
    let why = if hung.load(Ordering::Relaxed) {
        format!("hung for {} s", LONGEST.as_secs())
    } else {
        status.map_or_else(|e| e.to_string(), |s| format!("{s}"))
    };
    (made, Some(why))
}

/// What such a process does.
fn make(dir: &Path, these: &str) -> Result<()> {
    let these: Vec<usize> = these.split(',').map(|n| n.parse().context("--these")).collect::<Result<_>>()?;
    let cfg = victory_core::Config::load()?;
    victory_hle::known_pipelines::use_translations(cfg.cache_subdir("shaders")?);
    let mut out = std::io::stdout();
    known::make(dir, &these, |n, came| {
        let told = match came {
            None => writeln!(out, "at {n}"),
            Some((ms, there)) => writeln!(out, "made {n} {ms:.2} {}", u8::from(there)),
        };
        if told.and_then(|()| out.flush()).is_err() {
            // Whoever asked is gone.
            std::process::exit(1);
        }
    });
    // Without what a run's end does (nothing to save, the host's threads).
    let _ = out.flush();
    std::process::exit(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `--used` keeps only the drawn-with ones; bad ones never; done ones
    /// only with `again`; drawn-with ones first, the rest by key.
    #[test]
    fn used_picks_only_what_a_draw_asked_for() {
        let keys: Vec<String> = ["d", "c", "b", "a", "e"].map(String::from).to_vec();
        let none = HashSet::new();
        let early: HashSet<&str> = ["c", "a", "x"].into();
        let bad: HashSet<&str> = ["b"].into();
        let done: HashSet<&str> = ["a"].into();
        let names = |picked: Vec<usize>| picked.into_iter().map(|n| keys[n].clone()).collect::<Vec<_>>();
        assert_eq!(names(pick(&keys, &none, &none, &early, false, false)), ["a", "c", "b", "d", "e"]);
        assert_eq!(names(pick(&keys, &none, &none, &early, false, true)), ["a", "c"]);
        assert_eq!(names(pick(&keys, &done, &bad, &early, false, true)), ["c"]);
        assert_eq!(names(pick(&keys, &done, &bad, &early, true, true)), ["a", "c"]);
        assert_eq!(names(pick(&keys, &done, &bad, &early, false, false)), ["c", "d", "e"]);
        // No early list (a PC no run has written one on): nothing to make with `--used`.
        assert!(pick(&keys, &none, &none, &none, false, true).is_empty());
    }

    #[test]
    fn shader_key_warm_records_preloaded_key_stamp() {
        let dir = std::env::temp_dir().join(format!(
            "victory-warm-preloaded-key-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join(victory_hle::shader_key::PRELOADED_KEYS_FILE);
        let older = "c".repeat(64);
        victory_hle::shader_key::record_preloaded_key(&file, &older).unwrap();
        record_preloaded_key(&dir);
        record_preloaded_key(&dir);
        let keys = victory_hle::shader_key::read_preloaded_keys(&file);
        let current = victory_hle::shader_key::current_hex();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(keys.len(), 2, "must retain prior key and deduplicate current key: {keys:?}");
        assert_eq!(keys[0], older);
        assert_eq!(keys[1], current);
    }
}
