//! Which processors our own threads run on, where a processor has two kinds
//! of cores, and the whole process where it has two sizes of last-level cache
//! (`VICTORY_CACHE_CORES`). `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// The system's processor sets of group 0: each one's id, its efficiency
/// class (higher is faster), its logical processor and its physical core index.
fn cpu_sets() -> Vec<(u32, u8, u8, u8)> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push((set.Id, set.EfficiencyClass, set.LogicalProcessorIndex, set.CoreIndex));
        }
        at += info.Size as usize;
    }
    sets
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_of(sets: &[(u32, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// The sets below the fastest class (e.g. Intel E-cores), if the CPU has
/// multiple efficiency classes; empty on uniform CPUs.
fn slow_of(sets: &[(u32, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let slow: Vec<u32> = sets.iter().filter(|c| c.1 < best).map(|c| c.0).collect();
    if slow.len() == sets.len() { Vec::new() } else { slow }
}

/// Minimum logical processors on the larger-L3 CCD to split dual-CCD X3D
/// (`VICTORY_CACHE_CORES_MIN_LP=<n>`, unset = 16 as in v2.1; 12 unlocks
/// 7900X3D / 9900X3D). Read once.
fn parse_min_lp(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok()).map_or(16, |n| n.max(4))
}

fn cache_cores_min_lp() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| parse_min_lp(std::env::var("VICTORY_CACHE_CORES_MIN_LP").ok().as_deref()))
}

/// `VICTORY_CCD1_OFFLOAD=1` (unset = off): on dual-CCD X3D when placed,
/// steer `victory-relay`, `victory-land-*`, and `uploads ahead` onto CCD1.
pub(crate) fn ccd1_offload() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_CCD1_OFFLOAD"))
}

/// `VICTORY_SLOW_CORES_BG=1` (unset = off): on Intel hybrid CPUs, steer
/// background pools (`dstorage`, `victory-sweep`, `victory-pipelines`,
/// `victory-pipeline-warmup`, `victory-last-file`, `victory-log`,
/// `D3D Background Thread`) onto E-cores via soft `SetThreadSelectedCpuSets`.
pub(crate) fn slow_cores_bg() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SLOW_CORES_BG"))
}

/// `VICTORY_FAST_CORES_CRIT=1` (unset = off): on Intel hybrid CPUs, promote
/// submit-blocking & frame-critical threads (`victory-under`, `victory-records`,
/// `victory-present`, `xmem` `mapping-*`, and up to `p_threads / 2` list workers)
/// to P-cores via soft `SetThreadSelectedCpuSets`.
pub(crate) fn fast_cores_crit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_FAST_CORES_CRIT"))
}

/// How many `victory-list-*` workers are softly steered onto P-cores under
/// `VICTORY_FAST_CORES_CRIT=1` so list translation & inline `heap_textures`
/// prefer P-cores without oversubscribing small P-core counts (e.g. 6P).
fn fast_list_worker_cap(fast_lp_count: usize) -> usize {
    if fast_lp_count == 0 { 0 } else { (fast_lp_count / 2).max(1) }
}

/// Group 0's last-level caches: the logical processors under each (a mask)
/// and its bytes.
fn last_level_caches() -> Vec<(usize, u32)> {
    use windows_sys::Win32::System::SystemInformation::{
        CACHE_RELATIONSHIP, GetLogicalProcessorInformationEx, RelationCache, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut bytes) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetLogicalProcessorInformationEx(RelationCache, buffer.as_mut_ptr().cast(), &mut bytes) };
    let (start, bytes) = (buffer.as_ptr().cast::<u8>(), bytes as usize);
    // A record is shorter than its type (a union of the kinds): its fields are read one by one.
    let body = std::mem::offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous);
    let mut caches: Vec<(u8, usize, u32)> = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + body <= bytes {
        // SAFETY: a record's relationship and size, inside the buffer.
        let (relationship, size) = unsafe { (start.add(at).cast::<i32>().read_unaligned(), start.add(at + 4).cast::<u32>().read_unaligned() as usize) };
        if size == 0 || at + size > bytes {
            break;
        }
        if relationship == RelationCache && size >= body + size_of::<CACHE_RELATIONSHIP>() {
            // SAFETY: a cache's record, whole inside the buffer; its first mask.
            let (cache, mask) = unsafe {
                let cache = start.add(at + body).cast::<CACHE_RELATIONSHIP>().read_unaligned();
                (cache, cache.Anonymous.GroupMask)
            };
            if mask.Group == 0 {
                caches.push((cache.Level, mask.Mask, cache.CacheSize));
            }
        }
        at += size;
    }
    let last = caches.iter().map(|c| c.0).max().unwrap_or(0);
    caches.into_iter().filter(|c| c.0 == last).map(|c| (c.1, c.2)).collect()
}

/// The sets (id, logical processor) under the largest last-level cache, if
/// others have a smaller one: the half with 3D V-Cache of a processor that has it on one only.
fn big_cache_of(sets: &[(u32, u8)], caches: &[(usize, u32)]) -> Vec<u32> {
    let most = caches.iter().map(|c| c.1).max().unwrap_or(0);
    let under = caches.iter().filter(|c| c.1 == most).fold(0usize, |all, c| all | c.0);
    let big: Vec<u32> = sets.iter().filter(|s| u32::from(s.1) < usize::BITS && under >> s.1 & 1 != 0).map(|s| s.0).collect();
    if big.len() == sets.len() { Vec::new() } else { big }
}

/// The ids of `sets` (id, class, logical processor, core index) under the largest of `caches` (mask, bytes) and the others,
/// where all cores are of one class and that part has `min_lp` or more and no fewer than the rest (3D V-Cache).
fn split_with_min(sets: &[(u32, u8, u8, u8)], caches: &[(usize, u32)], min_lp: usize) -> Option<(Vec<u32>, Vec<u32>)> {
    let classes: Vec<(u32, u8)> = sets.iter().map(|s| (s.0, s.1)).collect();
    if !fast_of(&classes).is_empty() {
        return None;
    }
    let places: Vec<(u32, u8)> = sets.iter().map(|s| (s.0, s.2)).collect();
    let big = big_cache_of(&places, caches);
    let rest: Vec<u32> = places.iter().map(|p| p.0).filter(|id| !big.contains(id)).collect();
    (big.len() >= min_lp && big.len() >= rest.len()).then_some((big, rest))
}

/// Default `split` with v2.1's floor of 16 logical processors.
#[cfg(test)]
fn split(sets: &[(u32, u8, u8, u8)], caches: &[(usize, u32)]) -> Option<(Vec<u32>, Vec<u32>)> {
    split_with_min(sets, caches, 16)
}

/// Effective background CPU sets for a topology given `min_lp` and `slow_cores_bg`:
/// CCD1 on asymmetric dual-CCD X3D, else Intel E-cores when `slow_cores_bg` is on, else empty.
#[cfg(test)]
fn background_sets_for(
    sets: &[(u32, u8, u8, u8)],
    caches: &[(usize, u32)],
    min_lp: usize,
    use_slow_bg: bool,
) -> Vec<u32> {
    if let Some((_, rest)) = split_with_min(sets, caches, min_lp) {
        return rest;
    }
    if use_slow_bg {
        let classes: Vec<(u32, u8)> = sets.iter().map(|s| (s.0, s.1)).collect();
        return slow_of(&classes);
    }
    Vec::new()
}

/// How the submitting thread is placed on a dual-CCD V-Cache processor
/// (`VICTORY_SUBMIT_CORE`: `1` (default when `big_len >= 16`) = own dedicated physical core
/// on the V-Cache half, `0` = share all V-Cache cores (default when `big_len < 16`, e.g.
/// 7900X3D/9900X3D so CCD0 keeps all 12 LPs), `ccd1` = dedicated physical core on CCD1).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SubmitCore {
    Off,
    VcacheCore,
    OtherCore,
}

fn effective_submit_core_mode(raw: Option<&str>, big_len: usize) -> SubmitCore {
    match raw.map(str::trim) {
        Some("0") => SubmitCore::Off,
        Some("ccd1") | Some("other") => SubmitCore::OtherCore,
        Some(_) => SubmitCore::VcacheCore,
        None if big_len < 16 => SubmitCore::Off,
        None => SubmitCore::VcacheCore,
    }
}

fn submit_core_mode_for(big_len: usize) -> SubmitCore {
    effective_submit_core_mode(std::env::var("VICTORY_SUBMIT_CORE").ok().as_deref(), big_len)
}

/// Splits one dedicated physical core (its primary logical processor's CPU set id)
/// out of `group` (removing both SMT siblings of that physical core from the remainder).
fn carve_core(sets: &[(u32, u8, u8, u8)], group: &[u32]) -> Option<(u32, Vec<u32>)> {
    let &(primary_id, _, _, core_idx) = sets.iter().find(|s| group.contains(&s.0))?;
    let others: Vec<u32> = sets
        .iter()
        .filter(|s| group.contains(&s.0) && s.3 != core_idx)
        .map(|s| s.0)
        .collect();
    (!others.is_empty()).then_some((primary_id, others))
}

/// This PC's [`split_with_min`] using [`cache_cores_min_lp`].
fn halves() -> Option<&'static (Vec<u32>, Vec<u32>)> {
    static HALVES: std::sync::OnceLock<Option<(Vec<u32>, Vec<u32>)>> = std::sync::OnceLock::new();
    HALVES.get_or_init(|| split_with_min(&cpu_sets(), &last_level_caches(), cache_cores_min_lp())).as_ref()
}

/// This PC's fast (P-core) and slow (E-core) CPU sets on hybrid CPUs (both empty on uniform CPUs).
fn hybrid_sets() -> &'static (Vec<u32>, Vec<u32>, usize) {
    static HYBRID: std::sync::OnceLock<(Vec<u32>, Vec<u32>, usize)> = std::sync::OnceLock::new();
    HYBRID.get_or_init(|| {
        let sets = cpu_sets();
        let classes: Vec<(u32, u8)> = sets.iter().map(|s| (s.0, s.1)).collect();
        (fast_of(&classes), slow_of(&classes), sets.len())
    })
}

/// Whether [`place_process`] put the process on one half.
static PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Reserved CPU set id for `victory-submit` when [`submit_core_mode`] carves a dedicated core.
static SUBMIT_SET: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Default CPU sets actually given to the process (for tests).
static PROCESS_SETS: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();

/// The whole process, the title's threads too, on the part with the larger cache ([`halves`]),
/// unless `VICTORY_CACHE_CORES=0` or the process was started with an affinity mask.
pub(crate) fn place_process() {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask, SetProcessDefaultCpuSets};
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if crate::host::ccd::try_place_process() {
            let watch = std::thread::Builder::new().name("victory-cores".to_owned()).spawn(|| {
                keep_off_the_frames_cores("victory-cores");
                loop {
                    if crate::frame_trace::detailed() {
                        crate::frame_trace::mark("timer.cores", 0, 0);
                    }
                    keep_runtime_compiles_off_the_frames_cores();
                    if crate::frame_trace::detailed() {
                        crate::frame_trace::mark("timer.cores_end", 0, 0);
                    }
                    std::thread::sleep(std::time::Duration::from_secs(2));
                }
            });
            if let Err(error) = watch {
                tracing::warn!(%error, "VICTORY_X3D_CCD_PIN: background compile watcher did not start");
            }
            return;
        }
        let Some((big, rest)) = halves() else {
            let hybrid_bg = crate::host::affinity::background_e_core_sets();
            let (_, slow, _) = hybrid_sets();
            if let Some(e_sets) = hybrid_bg {
                tracing::info!(
                    e_cores = e_sets.len(),
                    "VICTORY_HYBRID_PCORE=1: steering background pools and D3D background compiles onto compute-tile E-cores"
                );
                let watch = std::thread::Builder::new().name("victory-cores".to_owned()).spawn(|| {
                    keep_off_the_frames_cores("victory-cores");
                    loop {
                        if crate::frame_trace::detailed() {
                            crate::frame_trace::mark("timer.cores", 0, 0);
                        }
                        keep_runtime_compiles_off_the_frames_cores();
                        if crate::frame_trace::detailed() {
                            crate::frame_trace::mark("timer.cores_end", 0, 0);
                        }
                        std::thread::sleep(std::time::Duration::from_secs(2));
                    }
                });
                if let Err(error) = watch {
                    tracing::warn!(%error, "VICTORY_HYBRID_PCORE: background compile watcher did not start");
                }
            } else if slow_cores_bg() && !slow.is_empty() {
                tracing::info!(
                    slow = slow.len(),
                    "VICTORY_SLOW_CORES_BG=1: steering background pools and D3D background compiles onto efficiency cores"
                );
                let watch = std::thread::Builder::new().name("victory-cores".to_owned()).spawn(|| {
                    keep_off_the_frames_cores("victory-cores");
                    loop {
                        if crate::frame_trace::detailed() {
                            crate::frame_trace::mark("timer.cores", 0, 0);
                        }
                        keep_runtime_compiles_off_the_frames_cores();
                        if crate::frame_trace::detailed() {
                            crate::frame_trace::mark("timer.cores_end", 0, 0);
                        }
                        std::thread::sleep(std::time::Duration::from_secs(2));
                    }
                });
                if let Err(error) = watch {
                    tracing::warn!(%error, "VICTORY_SLOW_CORES_BG: background compile watcher did not start");
                }
            } else {
                tracing::info!("no larger cache on a part of {} logical processors or more: the process is not placed", cache_cores_min_lp());
            }
            return;
        };
        let sets = cpu_sets();
        let mode = submit_core_mode_for(big.len());
        let (proc_sets, carved) = match mode {
            SubmitCore::VcacheCore => match carve_core(&sets, big) {
                Some((id, others)) => (others, Some(id)),
                None => (big.clone(), None),
            },
            SubmitCore::OtherCore => (big.clone(), carve_core(&sets, rest).map(|(id, _)| id)),
            SubmitCore::Off => (big.clone(), None),
        };
        let lps = sets.iter().filter(|s| proc_sets.contains(&s.0)).fold(0usize, |m, s| m | 1 << s.2);
        let every = sets.iter().fold(0usize, |m, s| m | 1 << s.2);
        let on = format!("{lps:#x}");
        if std::env::var_os("VICTORY_CACHE_CORES").is_some_and(|v| v == "0") {
            tracing::info!(on, "VICTORY_CACHE_CORES=0: the process is not put on the logical processors under the larger cache");
            return;
        }
        let (mut ours, mut all) = (0usize, 0usize);
        // SAFETY: this process's own masks.
        if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut ours, &mut all) } != 0 && ours & every != every {
            tracing::warn!(on, mask = %format!("{ours:#x}"), "the process was started with an affinity mask: it is not placed");
            return;
        }
        // SAFETY: our own process and a list of the system's own set ids.
        if unsafe { SetProcessDefaultCpuSets(GetCurrentProcess(), proc_sets.as_ptr(), proc_sets.len() as u32) } == 0 {
            tracing::warn!(error = %std::io::Error::last_os_error(), "the process could not be put on the larger cache's processors");
            return;
        }
        let _ = PROCESS_SETS.set(proc_sets);
        if let Some(id) = carved {
            SUBMIT_SET.store(id, std::sync::atomic::Ordering::Release);
        }
        PLACED.store(true, std::sync::atomic::Ordering::Release);
        tracing::info!(
            on,
            others = rest.len(),
            submit_core = ?mode,
            submit_set = carved.unwrap_or(0),
            "the process runs on the logical processors under the larger cache, pipeline makers, DirectStorage and the runtime's background compiles on the others (VICTORY_CACHE_CORES=0: not)"
        );
        let watch = std::thread::Builder::new().name("victory-cores".to_owned()).spawn(|| {
            keep_off_the_frames_cores("victory-cores");
            loop {
                if crate::frame_trace::detailed() {
                    crate::frame_trace::mark("timer.cores", 0, 0);
                }
                keep_runtime_compiles_off_the_frames_cores();
                if crate::frame_trace::detailed() {
                    crate::frame_trace::mark("timer.cores_end", 0, 0);
                }
                std::thread::sleep(std::time::Duration::from_secs(2));
            }
        });
        if let Err(error) = watch {
            tracing::warn!(%error, "the runtime's background compiles stay on the frames' cores");
        }
    });
}

/// The runtime's "D3D Background Thread"s (shaders compiled again, for minutes after pipelines are
/// made or loaded) on the other half too: as threads of the process they take its default sets.
fn keep_runtime_compiles_off_the_frames_cores() {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE, LocalFree};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcessId, GetThreadDescription, OpenThread, SetThreadSelectedCpuSets, THREAD_QUERY_LIMITED_INFORMATION,
        THREAD_SET_LIMITED_INFORMATION,
    };
    static MOVED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let Some(rest) = background_sets() else { return };
    let move_log = crate::host::affinity::hybrid_pcore_enabled() || slow_cores_bg() || ccd1_offload();
    let mut moved = 0;
    // SAFETY: a snapshot of our own, walked with a sized entry; handles opened here are closed, names freed as asked.
    unsafe {
        let own = GetCurrentProcessId();
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snapshot == INVALID_HANDLE_VALUE {
            return;
        }
        let mut entry = THREADENTRY32 { dwSize: size_of::<THREADENTRY32>() as u32, ..Default::default() };
        let mut more = Thread32First(snapshot, &mut entry) != 0;
        while more {
            let thread = if entry.th32OwnerProcessID == own {
                OpenThread(THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_LIMITED_INFORMATION, 0, entry.th32ThreadID)
            } else {
                std::ptr::null_mut()
            };
            if !thread.is_null() {
                let mut name = std::ptr::null_mut();
                if GetThreadDescription(thread, &mut name) >= 0 && !name.is_null() {
                    let len = (0..).take_while(|&i| *name.add(i) != 0).count();
                    let text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
                    LocalFree(name.cast());
                    let is_d3d_bg = text.starts_with("D3D") && text.to_lowercase().contains("background");
                    let is_log = (move_log || crate::host::ccd::background_ccd1_sets().is_some()) && text == "victory-log";
                    if is_d3d_bg || is_log {
                        let ok = SetThreadSelectedCpuSets(thread, rest.as_ptr(), rest.len() as u32) != 0;
                        if is_d3d_bg {
                            moved += usize::from(ok);
                        }
                    }
                }
                CloseHandle(thread);
            }
            more = Thread32Next(snapshot, &mut entry) != 0;
        }
        CloseHandle(snapshot);
    }
    if moved > MOVED.swap(moved, std::sync::atomic::Ordering::Relaxed) {
        tracing::info!(threads = moved, "the runtime's background compiles run on the half the frames' are not on");
    }
}

/// The half the process was put on and the other one; `None` where it was not put on one.
fn placed() -> Option<&'static (Vec<u32>, Vec<u32>)> {
    halves().filter(|_| PLACED.load(std::sync::atomic::Ordering::Relaxed))
}

/// Effective background CPU sets on this host: CCD1 when dual-CCD placed,
/// else Intel E-cores when `VICTORY_SLOW_CORES_BG=1`, else `None`.
fn background_sets() -> Option<&'static [u32]> {
    if let Some(ccd1) = crate::host::ccd::background_ccd1_sets() {
        return Some(ccd1);
    }
    if let Some((_, rest)) = placed() {
        return Some(rest.as_slice());
    }
    if let Some(e_sets) = crate::host::affinity::background_e_core_sets() {
        return Some(e_sets);
    }
    if slow_cores_bg() {
        let (_, slow, _) = hybrid_sets();
        if !slow.is_empty() {
            return Some(slow.as_slice());
        }
    }
    None
}

/// Whether `VICTORY_CCD1_OFFLOAD=1` (or `VICTORY_X3D_CCD_PIN=1` on dual-CCD) should route
/// cache-cold threads onto CCD1.
pub(crate) fn offload_to_ccd1() -> bool {
    (ccd1_offload() && placed().is_some()) || crate::host::ccd::background_ccd1_sets().is_some()
}

/// Asks the system to run the calling thread, one below the frame's in priority (a pipeline maker, DirectStorage's), on
/// the half the process was not put on ([`place_process`]) or on Intel E-cores (`VICTORY_SLOW_CORES_BG=1`);
/// nothing where neither applies. Uses soft `SetThreadSelectedCpuSets`. Parking goes before it.
pub(crate) fn keep_off_the_frames_cores(what: &str) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    let Some(rest) = background_sets() else { return };
    // SAFETY: our own thread and a list of the system's own set ids.
    if unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), rest.as_ptr(), rest.len() as u32) } == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept off the frames' cores");
    }
}

/// The logical processors [`keep_off_the_frames_cores`] puts a thread on: the other half where
/// the process was placed (or Intel E-cores with `VICTORY_SLOW_CORES_BG=1`), else all of them.
pub(crate) fn off_the_frames_cores() -> usize {
    background_sets().map_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()), |rest| rest.len())
}

/// Logical processors available to frame-side worker pools: the V-Cache half
/// when [`place_process`] placed the process there, else all hardware threads.
pub(crate) fn frame_logical_processors() -> usize {
    if let Some(n) = crate::host::ccd::ccd0_count() {
        return n;
    }
    PROCESS_SETS
        .get()
        .map(Vec::len)
        .filter(|&n| n > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(8, usize::from))
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one; 2 (the default): the threads they share their work with too;
/// 3: those that work beside the rest as well (lists translated, descriptors
/// made): more threads by then than the fast cores run at a time, while the
/// slow ones stood idle.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("VICTORY_FAST_CORES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Pure priority resolution for `victory-submit` (`VICTORY_SUBMIT_PRIORITY`).
fn submit_priority(raw: Option<&str>, is_placed: bool) -> i32 {
    use windows_sys::Win32::System::Threading::{THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_HIGHEST};
    match raw.and_then(|v| v.trim().parse::<i32>().ok()) {
        Some(p) => p.clamp(-2, 2),
        None => if is_placed { THREAD_PRIORITY_HIGHEST } else { THREAD_PRIORITY_ABOVE_NORMAL },
    }
}

/// Pure priority resolution for `victory-relay` (`VICTORY_RELAY_PRIORITY`, unset = `None` / NORMAL as in v2.1).
fn relay_priority(raw: Option<&str>) -> Option<i32> {
    raw.and_then(|v| v.trim().parse::<i32>().ok()).map(|p| p.clamp(-2, 2))
}

fn cached_relay_priority() -> Option<i32> {
    static PRIO: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *PRIO.get_or_init(|| relay_priority(std::env::var("VICTORY_RELAY_PRIORITY").ok().as_deref()))
}

/// Places the single submitting thread (`victory-submit`): on a dual-CCD V-Cache processor
/// with [`SubmitCore::VcacheCore`] / [`SubmitCore::OtherCore`], gives it its own dedicated
/// physical core (no SMT sibling contention) and `THREAD_PRIORITY_HIGHEST` (unless
/// `VICTORY_SUBMIT_PRIORITY` overrides it).
pub(crate) fn keep_submit_core(what: &str) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, SetThreadSelectedCpuSets};
    if !crate::host::affinity::prefer_submit_p_cores(what) {
        keep_on_fast_cores(what);
    }
    let prio = submit_priority(
        std::env::var("VICTORY_SUBMIT_PRIORITY").ok().as_deref(),
        PLACED.load(std::sync::atomic::Ordering::Acquire),
    );
    // SAFETY: our own thread.
    unsafe { SetThreadPriority(GetCurrentThread(), prio) };
    if crate::host::ccd::prefer_submit_ccd0(what) {
        return;
    }
    let id = SUBMIT_SET.load(std::sync::atomic::Ordering::Acquire);
    if id != 0 {
        let ids = [id];
        // SAFETY: our own thread and a valid system CPU set id.
        if unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), ids.as_ptr(), 1) } != 0 {
            tracing::info!(what, set = id, priority = prio, "submitting thread placed on dedicated core (VICTORY_SUBMIT_CORE)");
        } else {
            tracing::warn!(what, error = %std::io::Error::last_os_error(), "could not pin submitting thread to dedicated core");
        }
    }
}

/// Places `victory-relay`: CCD1 under `VICTORY_CCD1_OFFLOAD=1` on dual-CCD X3D, else
/// fast cores (`keep_on_fast_cores`); plus `VICTORY_RELAY_PRIORITY` if set (unset = NORMAL).
pub(crate) fn place_relay(what: &str) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    if offload_to_ccd1() {
        keep_off_the_frames_cores(what);
    } else if !crate::host::affinity::prefer_p_cores(what) {
        keep_on_fast_cores(what);
    }
    if let Some(prio) = cached_relay_priority() {
        // SAFETY: our own thread.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), prio) } != 0;
        tracing::info!(what, priority = prio, set, "relay thread priority (VICTORY_RELAY_PRIORITY)");
    }
}

/// Places `victory-present` when `VICTORY_FAST_CORES_CRIT=1` (no-op when unset):
/// soft P-core selection + `THREAD_PRIORITY_ABOVE_NORMAL` (unless `VICTORY_HELPER_PRIORITY` overrides).
pub(crate) fn place_present(what: &str) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
    if crate::host::affinity::prefer_p_cores(what) {
        if helper_priority().is_none() {
            // SAFETY: our own thread.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
        }
        return;
    }
    if !fast_cores_crit() {
        let _ = crate::host::ccd::prefer_ccd0(what);
        return;
    }
    keep_on_fast_cores(what);
    if helper_priority().is_none() {
        // SAFETY: our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
    }
}

/// Promotes a critical/submit-blocking thread (e.g. `xmem` `mapping-*`, dedicated texture
/// pass thread) onto Intel P-cores when `VICTORY_FAST_CORES_CRIT=1` or CCD0 when
/// `VICTORY_X3D_CCD_PIN=1`; no-op when unset.
pub(crate) fn keep_critical_on_fast_cores(what: &str) {
    if crate::host::ccd::prefer_ccd0(what) {
        return;
    }
    if !fast_cores_crit() {
        return;
    }
    ask(what, 1);
}

/// Places a `victory-list-{i}` worker: under `VICTORY_FAST_CORES_CRIT=1`, promotes the
/// first `fast_list_worker_cap(p_threads)` workers to stage 2 (P-cores on Intel hybrid)
/// so list translation and inline `heap_textures` prefer P-cores without oversubscribing
/// small P-core counts; unset = v2.1 `keep_many_on_fast_cores`.
pub(crate) fn keep_list_worker_on_fast_cores(what: &str, worker_index: usize) {
    if crate::host::ccd::place_worker_ccd1(what) {
        return;
    }
    if fast_cores_crit() {
        let (fast, _, _) = hybrid_sets();
        if worker_index < fast_list_worker_cap(fast.len()) {
            ask(what, 2);
            return;
        }
    }
    keep_many_on_fast_cores(what);
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds. That fork's submit
/// thread was found on a slow one in 1,529 looks of 24,021. (A selection holds
/// unless its processors are parked.) The title's threads are not asked for.
pub(crate) fn keep_on_fast_cores(what: &str) {
    if crate::host::ccd::prefer_ccd0(what) {
        return;
    }
    ask(what, 1);
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    if crate::host::ccd::place_worker_ccd1(what) {
        return;
    }
    ask(what, 2);
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    if crate::host::ccd::place_worker_ccd1(what) {
        return;
    }
    ask(what, 3);
}

/// Unified parser for `VICTORY_HELPER_PRIORITY` (fixes the old numeric vs boolean conflict):
/// - `None` (unset) -> `None` (`ask` leaves priority unchanged; `Priority::keep` uses `+1` `ABOVE_NORMAL`).
/// - Numeric `"-2".."2"` -> `Some(n.clamp(-2, 2))` (`"0"` = `NORMAL`, `"1"` = `+1`, `"2"` = `+2`, `"-1"` = `-1`, `"-2"` = `-2`).
/// - Non-numeric non-empty string -> `Some(+1)` (`ABOVE_NORMAL`, matching `toggled!`).
fn parse_helper_priority(raw: Option<&str>) -> Option<i32> {
    use windows_sys::Win32::System::Threading::THREAD_PRIORITY_ABOVE_NORMAL;
    let s = raw?.trim();
    if let Ok(n) = s.parse::<i32>() {
        Some(n.clamp(-2, 2))
    } else if s.is_empty() {
        None
    } else {
        Some(THREAD_PRIORITY_ABOVE_NORMAL)
    }
}

/// The priority our own threads that a frame waits for, and those they share
/// their work with, run at (`VICTORY_HELPER_PRIORITY=<n>`, a thread priority
/// from -2 to 2; not given: as made, normal, the submitting thread above
/// normal).
fn helper_priority() -> Option<i32> {
    static PRIORITY: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *PRIORITY.get_or_init(|| parse_helper_priority(std::env::var("VICTORY_HELPER_PRIORITY").ok().as_deref()))
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, SetThreadSelectedCpuSets};
    if let Some(priority) = helper_priority() {
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::debug!(what, priority, set, "the thread's priority (VICTORY_HELPER_PRIORITY)");
    }
    if stage() < from {
        return;
    }
    let (fast, _, of) = hybrid_sets();
    // All alike (or nothing known): nothing to ask for.
    if fast.is_empty() {
        return;
    }
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), fast.as_ptr(), fast.len() as u32) };
    if ok == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
    } else {
        tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
    }
}

/// Effective priority for [`Priority::keep`]: honors `VICTORY_AB` toggling when active,
/// otherwise uses [`parse_helper_priority`] (default `+1` `ABOVE_NORMAL` when unset,
/// and exact integer `-2..=2` when set, fixing the old conflict where `-1`/`2` were
/// overwritten back to `+1`).
fn effective_helper_priority() -> i32 {
    use windows_sys::Win32::System::Threading::THREAD_PRIORITY_ABOVE_NORMAL;
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    {
        use windows_sys::Win32::System::Threading::THREAD_PRIORITY_NORMAL;
        static AB_BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        if let Some(bit) = *AB_BIT.get_or_init(|| crate::ab::bit("VICTORY_HELPER_PRIORITY")) {
            return if crate::ab::on(bit) { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL };
        }
    }
    helper_priority().unwrap_or(THREAD_PRIORITY_ABOVE_NORMAL)
}

/// A helper's priority ([`effective_helper_priority`]). [`Self::keep`] is called before
/// each piece of work; it asks the system only when the priority has changed.
pub(crate) struct Priority {
    applied: Option<i32>,
}

impl Priority {
    pub(crate) fn new() -> Self {
        let mut priority = Self { applied: None };
        priority.keep();
        priority
    }

    pub(crate) fn keep(&mut self) {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
        let priority = effective_helper_priority();
        if self.applied == Some(priority) {
            return;
        }
        // SAFETY: our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        self.applied = Some(priority);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_of(&[(256, 1), (257, 1), (258, 0)]), [256, 257]);
        assert!(fast_of(&[(256, 0), (257, 0)]).is_empty());
        assert!(fast_of(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }

    #[test]
    fn the_cores_under_the_larger_cache_are_told_apart() {
        let sets = [(256, 0), (257, 1), (258, 2), (259, 3)];
        assert_eq!(big_cache_of(&sets, &[(0b0011, 96 << 20), (0b1100, 32 << 20)]), [256, 257]);
        assert!(big_cache_of(&sets[..2], &[(0b01, 32 << 20), (0b10, 32 << 20)]).is_empty());
        assert!(big_cache_of(&sets[..2], &[(0b11, 96 << 20)]).is_empty());
        assert!(big_cache_of(&sets, &[]).is_empty());
        assert!(big_cache_of(&[], &[(0b11, 96 << 20)]).is_empty());
        // 16 of 32 like logical processors under the larger cache: two halves; 12 of 24, or 8 of 32: none.
        let like = |n: u8| (0..n).map(|i| (256 + u32::from(i), 0u8, i, i / 2)).collect::<Vec<_>>();
        let low = |n: u8| (1usize << n) - 1;
        let two = |big: u8, all: u8| [(low(big), 96 << 20), (low(all) & !low(big), 32 << 20)];
        assert_eq!(split(&like(32), &two(16, 32)).map(|h| (h.0.len(), h.1.len())), Some((16, 16)));
        assert_eq!(split(&like(24), &two(12, 24)), None);
        assert_eq!(split(&like(32), &two(8, 32)), None);
        assert_eq!(split(&like(32), &[(low(32), 32 << 20)]), None);
        let mut hybrid = like(32);
        hybrid[31].1 = 1;
        assert_eq!(split(&hybrid, &two(16, 32)), None);
        let all32 = like(32);
        let (big32, _) = split(&all32, &two(16, 32)).unwrap();
        let (primary, others) = carve_core(&all32, &big32).unwrap();
        assert_eq!(primary, 256);
        assert_eq!(others.len(), 14);
        assert!(!others.contains(&256) && !others.contains(&257));
        // This PC's own, whatever it has: the part found is some of its sets, not all.
        let sets: Vec<(u32, u8)> = cpu_sets().iter().map(|s| (s.0, s.2)).collect();
        let big = big_cache_of(&sets, &last_level_caches());
        assert!(big.len() < sets.len().max(1) && big.iter().all(|id| sets.iter().any(|s| s.0 == *id)));
        println!("{} logical processors, {} under the larger cache, halves: {}", sets.len(), big.len(), halves().is_some());
    }

    #[test]
    fn synthetic_topologies_placement_and_switches() {
        let mask_range = |start: u8, count: u8| -> usize {
            ((1usize << count) - 1) << start
        };
        let uniform_sets = |cores: u8, smt: bool| -> Vec<(u32, u8, u8, u8)> {
            let lps = if smt { cores * 2 } else { cores };
            (0..lps)
                .map(|lp| (256 + u32::from(lp), 0u8, lp, if smt { lp / 2 } else { lp }))
                .collect()
        };

        // 1. AMD Ryzen 7 9800X3D: 8C/16T, single 96 MiB L3, uniform efficiency class.
        let s_9800x3d = uniform_sets(8, true);
        let c_9800x3d = [(mask_range(0, 16), 96 << 20)];
        let cl_9800x3d: Vec<(u32, u8)> = s_9800x3d.iter().map(|s| (s.0, s.1)).collect();
        assert!(fast_of(&cl_9800x3d).is_empty());
        assert!(slow_of(&cl_9800x3d).is_empty());
        assert_eq!(split_with_min(&s_9800x3d, &c_9800x3d, 16), None);
        assert_eq!(split_with_min(&s_9800x3d, &c_9800x3d, 12), None);
        assert!(background_sets_for(&s_9800x3d, &c_9800x3d, 12, true).is_empty());

        // 2. AMD Ryzen 9 7950X3D: 16C/32T, CCD0 8C/16T (96 MiB L3) + CCD1 8C/16T (32 MiB L3).
        let s_7950x3d = uniform_sets(16, true);
        let c_7950x3d = [(mask_range(0, 16), 96 << 20), (mask_range(16, 16), 32 << 20)];
        let (big_7950, rest_7950) = split_with_min(&s_7950x3d, &c_7950x3d, 16).expect("7950X3D placed at min_lp=16");
        assert_eq!(big_7950.len(), 16);
        assert_eq!(rest_7950.len(), 16);
        assert_eq!(big_7950[0], 256);
        assert_eq!(rest_7950[0], 272);
        assert_eq!(effective_submit_core_mode(None, big_7950.len()), SubmitCore::VcacheCore);
        assert_eq!(background_sets_for(&s_7950x3d, &c_7950x3d, 16, false), rest_7950);

        // 3. AMD Ryzen 9 7900X3D: 12C/24T, CCD0 6C/12T (96 MiB L3) + CCD1 6C/12T (32 MiB L3).
        let s_7900x3d = uniform_sets(12, true);
        let c_7900x3d = [(mask_range(0, 12), 96 << 20), (mask_range(12, 12), 32 << 20)];
        // Unset (min_lp=16) keeps v2.1 behaviour (unplaced); VICTORY_CACHE_CORES_MIN_LP=12 unlocks placement!
        assert_eq!(split_with_min(&s_7900x3d, &c_7900x3d, 16), None);
        let (big_7900, rest_7900) = split_with_min(&s_7900x3d, &c_7900x3d, 12).expect("7900X3D placed at min_lp=12");
        assert_eq!(big_7900.len(), 12);
        assert_eq!(rest_7900.len(), 12);
        // Auto-disable core carving when CCD0 < 16 LPs unless VICTORY_SUBMIT_CORE explicitly requested.
        assert_eq!(effective_submit_core_mode(None, big_7900.len()), SubmitCore::Off);
        assert_eq!(effective_submit_core_mode(Some("1"), big_7900.len()), SubmitCore::VcacheCore);
        assert_eq!(effective_submit_core_mode(Some("ccd1"), big_7900.len()), SubmitCore::OtherCore);
        assert_eq!(background_sets_for(&s_7900x3d, &c_7900x3d, 12, false), rest_7900);

        // 4. Intel Core i7-14700K (8P+12E = 16 P-LPs class 1 + 12 E-LPs class 0, shared 33 MiB L3).
        let mut s_14700k = Vec::new();
        for lp in 0..16u8 {
            s_14700k.push((256 + u32::from(lp), 1u8, lp, lp / 2));
        }
        for e in 0..12u8 {
            let lp = 16 + e;
            s_14700k.push((256 + u32::from(lp), 0u8, lp, 8 + e));
        }
        let c_14700k = [(mask_range(0, 28), 33 << 20)];
        let cl_14700k: Vec<(u32, u8)> = s_14700k.iter().map(|s| (s.0, s.1)).collect();
        let fast_14700k = fast_of(&cl_14700k);
        let slow_14700k = slow_of(&cl_14700k);
        assert_eq!(fast_14700k.len(), 16);
        assert_eq!(slow_14700k.len(), 12);
        assert_eq!(fast_list_worker_cap(fast_14700k.len()), 8);
        assert_eq!(split_with_min(&s_14700k, &c_14700k, 12), None);
        // Unset slow_cores_bg -> empty (v2.1 exact); enabled -> 12 E-cores.
        assert!(background_sets_for(&s_14700k, &c_14700k, 12, false).is_empty());
        assert_eq!(background_sets_for(&s_14700k, &c_14700k, 12, true), slow_14700k);

        // 5. Intel Core i5-12400 (6P = 12 LPs, uniform class 0, single 18 MiB L3).
        let s_12400 = uniform_sets(6, true);
        let c_12400 = [(mask_range(0, 12), 18 << 20)];
        let cl_12400: Vec<(u32, u8)> = s_12400.iter().map(|s| (s.0, s.1)).collect();
        assert!(fast_of(&cl_12400).is_empty());
        assert!(slow_of(&cl_12400).is_empty());
        assert_eq!(split_with_min(&s_12400, &c_12400, 12), None);
        assert!(background_sets_for(&s_12400, &c_12400, 12, true).is_empty());

        // 6. 6-core AMD (Ryzen 5 7600: 6C/12T, uniform class 0, single 32 MiB L3).
        let s_amd6 = uniform_sets(6, true);
        let c_amd6 = [(mask_range(0, 12), 32 << 20)];
        let cl_amd6: Vec<(u32, u8)> = s_amd6.iter().map(|s| (s.0, s.1)).collect();
        assert!(fast_of(&cl_amd6).is_empty());
        assert!(slow_of(&cl_amd6).is_empty());
        assert_eq!(split_with_min(&s_amd6, &c_amd6, 12), None);
        assert!(background_sets_for(&s_amd6, &c_amd6, 12, true).is_empty());
    }

    #[test]
    fn priority_parsers_and_unset_defaults() {
        use windows_sys::Win32::System::Threading::{
            THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_HIGHEST,
            THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_NORMAL,
        };
        // Unset switches match v2.1 exact defaults.
        assert_eq!(parse_min_lp(None), 16);
        assert_eq!(parse_min_lp(Some("12")), 12);
        assert_eq!(parse_min_lp(Some("1")), 4);
        if std::env::var_os("VICTORY_CCD1_OFFLOAD").is_none() {
            assert!(!ccd1_offload());
        }
        if std::env::var_os("VICTORY_SLOW_CORES_BG").is_none() {
            assert!(!slow_cores_bg());
        }
        if std::env::var_os("VICTORY_FAST_CORES_CRIT").is_none() {
            assert!(!fast_cores_crit());
        }

        // VICTORY_SUBMIT_PRIORITY: unset = +1 unplaced / +2 placed; explicit overrides on any CPU.
        assert_eq!(submit_priority(None, false), THREAD_PRIORITY_ABOVE_NORMAL);
        assert_eq!(submit_priority(None, true), THREAD_PRIORITY_HIGHEST);
        assert_eq!(submit_priority(Some("2"), false), THREAD_PRIORITY_HIGHEST);
        assert_eq!(submit_priority(Some("99"), false), THREAD_PRIORITY_HIGHEST);
        assert_eq!(submit_priority(Some("-99"), false), THREAD_PRIORITY_LOWEST);

        // VICTORY_RELAY_PRIORITY: unset = None (stays NORMAL); explicit overrides.
        assert_eq!(relay_priority(None), None);
        assert_eq!(relay_priority(Some("1")), Some(THREAD_PRIORITY_ABOVE_NORMAL));
        assert_eq!(relay_priority(Some("0")), Some(THREAD_PRIORITY_NORMAL));
        assert_eq!(relay_priority(Some("-1")), Some(THREAD_PRIORITY_BELOW_NORMAL));

        // Unified VICTORY_HELPER_PRIORITY parser (fixes old numeric vs boolean conflict).
        assert_eq!(parse_helper_priority(None), None);
        assert_eq!(parse_helper_priority(Some("")), None);
        assert_eq!(parse_helper_priority(Some("0")), Some(THREAD_PRIORITY_NORMAL));
        assert_eq!(parse_helper_priority(Some("1")), Some(THREAD_PRIORITY_ABOVE_NORMAL));
        assert_eq!(parse_helper_priority(Some("2")), Some(THREAD_PRIORITY_HIGHEST));
        assert_eq!(parse_helper_priority(Some("-1")), Some(THREAD_PRIORITY_BELOW_NORMAL));
        assert_eq!(parse_helper_priority(Some("-2")), Some(THREAD_PRIORITY_LOWEST));
        assert_eq!(parse_helper_priority(Some("yes")), Some(THREAD_PRIORITY_ABOVE_NORMAL));
    }

    #[test]
    fn thread_placement_helpers_keep_process_affinity_intact() {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
        let (mut before, mut sys) = (0usize, 0usize);
        // SAFETY: plain query.
        assert_ne!(unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut before, &mut sys) }, 0);
        std::thread::spawn(|| {
            place_relay("test-relay");
            place_present("test-present");
            keep_critical_on_fast_cores("test-crit");
            keep_list_worker_on_fast_cores("test-list", 0);
            keep_off_the_frames_cores("test-bg");
            let mut p = Priority::new();
            p.keep();
        })
        .join()
        .unwrap();
        let (mut after, mut sys2) = (0usize, 0usize);
        // SAFETY: plain query.
        assert_ne!(unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut after, &mut sys2) }, 0);
        assert_eq!(before, after, "soft CPU sets must never alter hard process affinity");
    }

    /// With `VICTORY_TEST_PLACE=1`, for the cost tests after it in one process (`--include-ignored
    /// --test-threads=1 --exact`, by name): the process placed as in a run of the title.
    #[test]
    #[ignore]
    fn the_process_is_placed_for_later_tests() {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessDefaultCpuSets};
        if std::env::var_os("VICTORY_TEST_PLACE").is_none_or(|v| v != "1") {
            return;
        }
        place_process();
        let (mut ids, mut count) = ([0u32; 256], 0u32);
        // SAFETY: a query into a buffer of that many ids.
        assert!(unsafe { GetProcessDefaultCpuSets(GetCurrentProcess(), ids.as_mut_ptr(), ids.len() as u32, &mut count) } != 0);
        assert_eq!(ids[..count as usize], *PROCESS_SETS.get().map_or(&[][..], Vec::as_slice));
        println!("placed on {count} of {} logical processors", cpu_sets().len());
    }

    /// Stand-ins for the title's threads beside the cost tests after this one: `VICTORY_TEST_LOAD=<n>` (none
    /// without), each through 4 MB of its own; prints their passes a second and one more thread's time for 256.
    #[test]
    #[ignore]
    fn the_tests_after_this_have_busy_threads_beside_them() {
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
        use std::time::{Duration, Instant};
        use windows_sys::Win32::System::Threading::GetCurrentProcessorNumber;
        static RAN_ON: AtomicUsize = AtomicUsize::new(0);
        static PASSES: AtomicU64 = AtomicU64::new(0);
        fn pass(words: &mut [u64], sum: &mut u64) {
            for word in words {
                *word = word.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(*sum);
                *sum ^= *word >> 7;
            }
            std::hint::black_box(*sum);
        }
        let Some(threads) = std::env::var("VICTORY_TEST_LOAD").ok().and_then(|v| v.trim().parse::<usize>().ok()) else { return };
        for t in 0..threads {
            std::thread::spawn(move || {
                let (mut words, mut sum) = (vec![t as u64; 4 << 17], 0u64);
                loop {
                    pass(&mut words, &mut sum);
                    PASSES.fetch_add(1, Ordering::Relaxed);
                    // SAFETY: a plain query.
                    RAN_ON.fetch_or(1 << unsafe { GetCurrentProcessorNumber() }, Ordering::Relaxed);
                }
            });
        }
        std::thread::sleep(Duration::from_millis(250));
        let (began, before) = (Instant::now(), PASSES.load(Ordering::Relaxed));
        std::thread::sleep(Duration::from_secs(1));
        let rate = (PASSES.load(Ordering::Relaxed) - before) as f64 / began.elapsed().as_secs_f64();
        let (mut words, mut sum, began) = (vec![1u64; 4 << 17], 0u64, Instant::now());
        for _ in 0..256 {
            pass(&mut words, &mut sum);
        }
        let one = began.elapsed().as_secs_f64() * 1e3;
        let on = RAN_ON.load(Ordering::Relaxed);
        println!("{threads} busy threads, on logical processors {on:#x}: {rate:.0} passes a second; one more thread: 256 passes in {one:.1} ms");
    }
}
