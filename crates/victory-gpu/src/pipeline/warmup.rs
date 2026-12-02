//! VICTORY_PIPELINE_WARMUP=1 (default off). In eight cell runs the same
//! 50–63 pipelines appeared during the first camera turn. First bind to
//! completion took 5–205 ms. The early queue can only start at creation.
//! After the first draw/dispatch one low-priority thread tries the earlier
//! runs' outstanding descriptors with this process's translation settings.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, Once, OnceLock, Weak};
use std::thread;
use std::time::{Duration, Instant};

use super::{Shader, known, library, make, make::Pending};

// Additional unclaimed PSOs, beyond the ordinary early queue. On a live
// handoff the title owns the only remaining reference from this mechanism.
const LIMIT: usize = 64;
// Weak references still keep allocation control blocks alive while the worker is paused.
const LIVE_OFFER_LIMIT: usize = 64;

struct Store {
    outstanding: HashMap<String, Option<Arc<Pending>>>,
    live: VecDeque<Weak<Pending>>,
    held: usize,
    hits: usize,
}

struct History {
    extra: HashSet<String>,
    work: Mutex<Store>,
    available: Condvar,
}

static STORE: OnceLock<History> = OnceLock::new();

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WARMUP").is_some_and(|v| v == "1"))
}

pub(super) fn init() {
    if enabled() {
        STORE.get_or_init(|| {
            let (mut keys, mut extra) = library::warmup_keys();
            if let Some(dir) = library::folder()
                && let Ok(bad) = std::fs::read_to_string(dir.join("warm-bad.txt"))
            {
                for key in bad.lines().filter_map(|l| l.split_whitespace().next()) {
                    keys.remove(key);
                    extra.remove(key);
                }
            }
            keys.extend(extra.iter().cloned());
            let outstanding = keys.into_iter().map(|key| (key, None)).collect();
            History {
                extra,
                work: Mutex::new(Store {
                    outstanding,
                    live: VecDeque::new(),
                    held: 0,
                    hits: 0,
                }),
                available: Condvar::new(),
            }
        });
    }
}

pub(super) fn take(live: Arc<Pending>) -> Arc<Pending> {
    let Some(store) = STORE.get() else {
        return live;
    };
    let warmed = {
        let mut store = store.work.lock().unwrap_or_else(|e| e.into_inner());
        let Some(Some(p)) = store.outstanding.remove(live.key()) else {
            return live;
        };
        store.held -= 1;
        p
    };
    if warmed.matches_live(&live) {
        let hits = {
            let mut store = store.work.lock().unwrap_or_else(|e| e.into_inner());
            store.hits += 1;
            store.hits
        };
        if hits == 1 || hits % 16 == 0 {
            tracing::info!(
                hits,
                "pipeline warmup handed a completed pipeline to the title"
            );
        }
        warmed
    } else {
        live
    }
}

/// The ordinary early queue did not select this live descriptor. Only a
/// weak reference waits here, and the normal demand path remains available.
pub(super) fn offer(p: &Arc<Pending>) {
    if let Some(history) = STORE.get()
        && history.extra.contains(p.key())
    {
        let mut store = history.work.lock().unwrap_or_else(|e| e.into_inner());
        if store.live.len() < LIVE_OFFER_LIMIT {
            store.live.push_back(Arc::downgrade(p));
            history.available.notify_one();
        }
    }
}

pub(super) fn start() {
    let Some(store) = STORE.get() else { return };
    static START: Once = Once::new();
    START.call_once(|| {
        if let Err(error) = thread::Builder::new()
            .name("victory-pipeline-warmup".into())
            .spawn(|| run(store))
        {
            tracing::warn!(%error, "pipeline warmup worker could not start");
        }
    });
}

/// Read only the matching records. The book can contain 85,000 descriptors.
fn recipes(dir: &Path, wanted: &HashSet<String>) -> Vec<(String, Vec<u8>)> {
    let Ok(file) = std::fs::File::open(dir.join(known::PIPELINES)) else {
        return Vec::new();
    };
    let mut file = BufReader::new(file);
    let mut result = Vec::new();
    let mut head = [0; 20];
    while file.read_exact(&mut head).is_ok() {
        let len = u32::from_le_bytes(head[..4].try_into().unwrap());
        let Some(rest) = len.checked_sub(16) else {
            break;
        };
        let key = format!(
            "{:032x}",
            u128::from_be_bytes(head[4..].try_into().unwrap())
        );
        // Both the stage and input-element counts and name sizes are u8.
        if wanted.contains(&key) && len <= 96 * 1024 {
            let mut entry = head[4..].to_vec();
            entry.resize(len as usize, 0);
            if file.read_exact(&mut entry[16..]).is_err() {
                break;
            }
            result.push((key, entry));
        } else if file.seek_relative(i64::from(rest)).is_err() {
            break;
        }
    }
    result
}

struct ArchivedShaders {
    file: File,
    places: HashMap<[u8; 32], (u8, u64, u32, Weak<Shader>)>,
}

impl ArchivedShaders {
    fn open(dir: &Path) -> Option<Self> {
        let file = File::open(dir.join(known::SHADERS)).ok()?;
        let mut places = HashMap::new();
        known::walk_shaders(dir, |stage, hash, at, len| {
            places.insert(hash, (stage, at, len, Weak::new()));
        });
        Some(Self { file, places })
    }

    fn read(&mut self, stage: &'static str, hash: &[u8; 32]) -> Option<Arc<Shader>> {
        let (number, at, len, shared) = self.places.get_mut(hash)?;
        if known::STAGES.get(*number as usize) != Some(&stage) || *len > 16 << 20 {
            return None;
        }
        if let Some(shader) = shared.upgrade() {
            return Some(shader);
        }
        self.file.seek(SeekFrom::Start(*at)).ok()?;
        let mut bytes = vec![0; *len as usize];
        self.file.read_exact(&mut bytes).ok()?;
        let full = blake3::hash(&bytes);
        if full.as_bytes() != hash {
            return None;
        }
        // Keep speculative data out of the live title's shader intern table.
        let shader = super::owned_shader(stage, full, bytes);
        *shared = Arc::downgrade(&shader);
        Some(shader)
    }
}

fn should_defer_build() -> bool {
    crate::residency::pressured() || make::waiting() > 0
}

fn run(history: &History) {
    crate::cores::keep_off_the_frames_cores("victory-pipeline-warmup");
    // SAFETY: change the priority of this worker only.
    unsafe {
        use windows::Win32::System::Threading::*;
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
    }
    let Some(dir) = library::folder() else { return };
    let lock = || history.work.lock().unwrap_or_else(|e| e.into_inner());
    let wanted = lock().outstanding.keys().cloned().collect();
    let mut pending = recipes(&dir, &wanted);
    tracing::info!(
        recipes = pending.len(),
        requested = wanted.len(),
        "pipeline warmup book scanned"
    );
    drop(wanted);
    let mut made = 0;
    let mut live_made = 0;
    let mut driver_only = 0;
    let mut reported = Instant::now();
    // Give the extra list (the first camera turn in killed benchmark runs)
    // first choice of the limited in-process slots. Preserve book order in
    // each group, so the choice is repeatable across launches.
    pending.sort_by_key(|(key, _)| !history.extra.contains(key));
    pending.reverse();
    let mut archive = None;
    let pause = Duration::from_millis(250);
    loop {
        if pending.is_empty() {
            // Future offers carry live descriptors. Release the file, shader
            // offsets and weak references while waiting for those offers.
            archive = None;
        }
        let (hits, held, live_left) = {
            let store = lock();
            (store.hits, store.held, store.live.len())
        };
        let idle = pending.is_empty() && held == 0 && live_left == 0;
        if idle || reported.elapsed() >= Duration::from_secs(5) {
            tracing::info!(
                made,
                live_made,
                driver_only,
                hits,
                held,
                pressured = crate::residency::pressured(),
                normal_queue = make::waiting(),
                recipes_left = pending.len(),
                live_left,
                "pipeline warmup progress"
            );
            reported = Instant::now();
        }
        if idle {
            drop(
                history
                    .available
                    .wait_while(lock(), |s| s.live.is_empty())
                    .unwrap_or_else(|e| e.into_inner()),
            );
            continue;
        }
        if crate::residency::pressured() {
            // Drop COM objects outside the handoff lock.
            let release: Vec<_> = {
                let mut store = lock();
                if store.held == 0 {
                    Vec::new()
                } else {
                    store.held = 0;
                    store
                        .outstanding
                        .values_mut()
                        .filter_map(Option::take)
                        .collect()
                }
            };
            drop(release);
            thread::sleep(pause);
            continue;
        }
        if make::waiting() > 0 {
            thread::sleep(pause);
            continue;
        }
        // Only this worker removes offers. Leave the head in place when
        // foreground demand appears, including while upgrading the reference.
        let live = lock().live.front().cloned();
        if let Some(weak) = live {
            if let Some(p) = weak.upgrade() {
                if should_defer_build() {
                    continue;
                }
                if p.warm_live() {
                    live_made += 1;
                }
            }
            lock().live.pop_front();
            continue;
        }
        if pending.is_empty() {
            thread::sleep(pause);
            continue;
        }
        let (key, entry) = pending.pop().unwrap();
        if !lock().outstanding.contains_key(&key) {
            continue;
        }
        let descriptor = known::descriptor(&entry, |stage, hash| {
            let live = {
                let table = super::SHADERS.lock().unwrap_or_else(|e| e.into_inner());
                table.as_ref().and_then(|s| s.get(hash)).cloned()
            };
            if let Some(shader) = live {
                return (shader.stage == stage).then_some(shader);
            }
            archive
                .get_or_insert_with(|| ArchivedShaders::open(&dir))
                .as_mut()?
                .read(stage, hash)
        });
        let Some((shaders, graphics)) = descriptor else {
            continue;
        };
        let p = Arc::new(Pending::new(shaders, graphics));
        let outstanding = matches!(lock().outstanding.get(&key), Some(None));
        if !outstanding || p.key() != key {
            continue;
        }
        // Reading and hashing archived shaders can span a change in demand.
        if should_defer_build() {
            pending.push((key, entry));
            continue;
        }
        if make::now(&p) {
            let mut store = lock();
            // The title may have claimed this key while the driver worked.
            // At capacity the driver/library still gets a warm descriptor;
            // keeping the next object must not grow the speculative cache.
            if store.held >= LIMIT {
                driver_only += 1;
            } else if let Some(slot @ None) = store.outstanding.get_mut(&key) {
                *slot = Some(p);
                store.held += 1;
                made += 1;
            }
        }
    }
}
