//! Dual-CCD AMD X3D topology detection and opt-in CCD placement (`VICTORY_X3D_CCD_PIN=1`).
//!
//! Strictly opt-in: when `VICTORY_X3D_CCD_PIN` is unset (or not `"1"`), every
//! function here is a strict no-op so behavior is 100% identical to `rel/v2.2-tester`.
//!
//! Motivation (real-hardware Ryzen 9 9955HX3D 16C/32T + RTX 5090 Laptop: 44 FPS
//! indoors -> 18–22 FPS outdoors):
//! - On AMD dual-CCD X3D CPUs (`7950X3D`, `9950X3D`, `9955HX3D`, `7900X3D`, `9900X3D`),
//!   `EfficiencyClass` is uniform (`0`), so hybrid P/E-core placement (`VICTORY_HYBRID_PCORE`)
//!   treats the CPU as homogeneous (`is_hybrid == false`).
//! - Yet `GetSystemCpuSetInformation` exposes **2 distinct `LastLevelCacheIndex` groups**
//!   (CCD0 = 96 MiB 3D V-Cache, CCD1 = 32 MiB standard L3).
//! - Meanwhile, putting the *entire* process into a 7-core `SetProcessDefaultCpuSets`
//!   cage on CCD0 starves outdoor scenes where 14 Xbox title threads + 12 `victory-list`
//!   workers + 8 `victory-wide` workers + 8 `victory-land` workers all contend on 7 cores
//!   while CCD1's 8 Zen 5 cores sit nearly idle!
//! - Under `VICTORY_X3D_CCD_PIN=1`:
//!   - Detects multi-LLC uniform-class CPUs via `GetSystemCpuSetInformation` (`LastLevelCacheIndex`)
//!     plus optional `RelationCache` L3 sizes (picking the larger-L3 LLC group when asymmetric,
//!     or the first LLC group when VBS/BIOS reports uniform cache sizes).
//!   - Leaves the process uncaged so CCD1 is available without hard affinity starvation.
//!   - Softly pins `victory-submit` to CCD0 primary physical cores (`ccd0_primary_sets`)
//!     and frame-critical threads (`victory-send`, `victory-present`, `victory-late-wait`,
//!     `victory-heap-sync`, `victory-ask`, `victory-aside`) to CCD0 (`ccd0_sets`, 3D V-Cache).
//!   - Spreads parallel worker pools (`victory-list`, `victory-wide`, `victory-land`,
//!     `victory-relay`) and background pools (`victory-pipelines`, `victory-sweep`,
//!     `dstorage`, `D3D Background Thread`) cleanly onto CCD1 (`ccd1_sets`) so they stay
//!     coherently inside CCD1's L3 without starving CCD0 or bouncing across Infinity Fabric.
//!   - Strict no-op on single-CCD CPUs (e.g. Ryzen 7 9800X3D / 7800X3D) and on hybrid
//!     Intel CPUs (multiple `EfficiencyClass` values).

use std::collections::BTreeMap;
use std::sync::{Once, OnceLock};

/// One logical processor record parsed from `SYSTEM_CPU_SET_INFORMATION`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CcdCpuSet {
    pub(crate) id: u32,
    pub(crate) group: u16,
    pub(crate) logical_processor: u8,
    pub(crate) core_index: u8,
    pub(crate) last_level_cache: u8,
    pub(crate) efficiency_class: u8,
}

/// Classified dual-CCD topology for uniform-class multi-LLC CPUs (e.g. Ryzen 9 9955HX3D).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CcdTopology {
    /// True only when `EfficiencyClass` is uniform AND there are >= 2 distinct
    /// group-0 `LastLevelCacheIndex` groups (multi-CCD AMD).
    pub(crate) is_dual_ccd: bool,
    /// True when `RelationCache` confirmed asymmetric L3 sizes (e.g. 96 MiB vs 32 MiB).
    pub(crate) asymmetric_l3: bool,
    /// CpuSet IDs on CCD0 (the larger-L3 / 3D V-Cache LLC group, else the first LLC group).
    pub(crate) ccd0_sets: Vec<u32>,
    /// One primary logical processor CpuSet ID per physical core on CCD0 (lowest LP per core).
    pub(crate) ccd0_primary_sets: Vec<u32>,
    /// CpuSet IDs on CCD1 (all other LLC groups).
    pub(crate) ccd1_sets: Vec<u32>,
    /// Total logical processors observed in group 0.
    pub(crate) logical_count: usize,
}

/// Whether opt-in `VICTORY_X3D_CCD_PIN=1` is enabled (strictly false when unset).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_X3D_CCD_PIN"))
}

/// Queries group-0 `SYSTEM_CPU_SET_INFORMATION` records from Windows.
pub(crate) fn query_cpu_sets() -> Vec<CcdCpuSet> {
    use windows_sys::Win32::System::SystemInformation::{
        CpuSetInformation, GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mut bytes = 0u32;
    // SAFETY: size query followed by read into an aligned buffer of `bytes` bytes.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: buffer is aligned and holds at least `bytes` bytes.
    let ok = unsafe {
        GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0)
    };
    let mut out = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: record lies within `bytes` returned by the OS.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        if info.Type == CpuSetInformation {
            // SAFETY: tagged union checked against `CpuSetInformation`.
            let set = unsafe { &info.Anonymous.CpuSet };
            if set.Group == 0 {
                out.push(CcdCpuSet {
                    id: set.Id,
                    group: set.Group,
                    logical_processor: set.LogicalProcessorIndex,
                    core_index: set.CoreIndex,
                    last_level_cache: set.LastLevelCacheIndex,
                    efficiency_class: set.EfficiencyClass,
                });
            }
        }
        at += info.Size as usize;
    }
    out
}

/// Queries group-0 last-level cache `(mask, bytes)` entries from Windows.
fn query_last_level_caches() -> Vec<(usize, u32)> {
    use windows_sys::Win32::System::SystemInformation::{
        CACHE_RELATIONSHIP, GetLogicalProcessorInformationEx, RelationCache,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };

    let mut bytes = 0u32;
    // SAFETY: size query followed by read into an aligned buffer.
    unsafe { GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut bytes) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: buffer holds at least `bytes` bytes.
    let ok = unsafe {
        GetLogicalProcessorInformationEx(RelationCache, buffer.as_mut_ptr().cast(), &mut bytes)
    };
    let (start, bytes) = (buffer.as_ptr().cast::<u8>(), bytes as usize);
    let body = std::mem::offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous);
    let mut caches: Vec<(u8, usize, u32)> = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + body <= bytes {
        // SAFETY: record header lies inside buffer.
        let (relationship, size) = unsafe {
            (
                start.add(at).cast::<i32>().read_unaligned(),
                start.add(at + 4).cast::<u32>().read_unaligned() as usize,
            )
        };
        if size == 0 || at + size > bytes {
            break;
        }
        if relationship == RelationCache && size >= body + size_of::<CACHE_RELATIONSHIP>() {
            // SAFETY: cache relationship fits inside the record.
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

/// Pure dual-CCD classification from CPU set entries and optional L3 cache `(mask, bytes)` list.
pub(crate) fn classify_ccd_topology(
    sets: &[CcdCpuSet],
    caches: &[(usize, u32)],
) -> CcdTopology {
    let empty = CcdTopology {
        is_dual_ccd: false,
        asymmetric_l3: false,
        ccd0_sets: Vec::new(),
        ccd0_primary_sets: Vec::new(),
        ccd1_sets: Vec::new(),
        logical_count: sets.len(),
    };
    if sets.is_empty() {
        return empty;
    }

    // Hybrid Intel/ARM CPUs have multiple EfficiencyClass values: leave them to hybrid P/E-core placement.
    let first_class = sets[0].efficiency_class;
    if sets.iter().any(|s| s.efficiency_class != first_class) {
        return empty;
    }

    // Group logical processors by LastLevelCacheIndex (deterministic BTreeMap order = CCD0 first).
    let mut by_llc: BTreeMap<u8, Vec<CcdCpuSet>> = BTreeMap::new();
    for &s in sets {
        by_llc.entry(s.last_level_cache).or_default().push(s);
    }
    if by_llc.len() < 2 {
        return empty;
    }

    // Determine L3 cache bytes per LLC group from `caches` (if available).
    let llc_sizes: BTreeMap<u8, u32> = by_llc
        .iter()
        .map(|(&llc, entries)| {
            let group_mask = entries.iter().fold(0usize, |m, e| {
                if u32::from(e.logical_processor) < usize::BITS {
                    m | (1usize << e.logical_processor)
                } else {
                    m
                }
            });
            let size = caches
                .iter()
                .filter(|&&(cmask, _)| cmask & group_mask != 0)
                .map(|&(_, sz)| sz)
                .max()
                .unwrap_or(0);
            (llc, size)
        })
        .collect();

    let max_l3 = llc_sizes.values().copied().max().unwrap_or(0);
    let min_l3 = llc_sizes.values().copied().min().unwrap_or(0);
    let asymmetric_l3 = max_l3 > 0 && max_l3 > min_l3;

    // Pick the 3D V-Cache CCD: strictly largest L3 group when asymmetric, else the first LLC group (CCD0).
    let vcache_llc = if asymmetric_l3 {
        *llc_sizes
            .iter()
            .find(|&(_, &sz)| sz == max_l3)
            .map(|(llc, _)| llc)
            .unwrap()
    } else {
        *by_llc.keys().next().unwrap()
    };

    let mut ccd0_entries = by_llc.remove(&vcache_llc).unwrap_or_default();
    ccd0_entries.sort_by_key(|e| e.logical_processor);
    let ccd0_sets: Vec<u32> = ccd0_entries.iter().map(|e| e.id).collect();

    // One primary LP per physical core on CCD0 (lowest logical_processor per core_index).
    let mut by_core: BTreeMap<(u16, u8), CcdCpuSet> = BTreeMap::new();
    for &e in &ccd0_entries {
        by_core
            .entry((e.group, e.core_index))
            .and_modify(|cur| {
                if e.logical_processor < cur.logical_processor {
                    *cur = e;
                }
            })
            .or_insert(e);
    }
    let ccd0_primary_sets: Vec<u32> = by_core.into_values().map(|e| e.id).collect();

    let mut ccd1_entries: Vec<CcdCpuSet> = by_llc.into_values().flatten().collect();
    ccd1_entries.sort_by_key(|e| e.logical_processor);
    let ccd1_sets: Vec<u32> = ccd1_entries.iter().map(|e| e.id).collect();

    if ccd0_sets.is_empty() || ccd1_sets.is_empty() {
        return empty;
    }

    CcdTopology {
        is_dual_ccd: true,
        asymmetric_l3,
        ccd0_sets,
        ccd0_primary_sets,
        ccd1_sets,
        logical_count: sets.len(),
    }
}

/// Cached host dual-CCD topology.
pub(crate) fn topology() -> &'static CcdTopology {
    static TOPO: OnceLock<CcdTopology> = OnceLock::new();
    TOPO.get_or_init(|| classify_ccd_topology(&query_cpu_sets(), &query_last_level_caches()))
}

fn active_topology() -> Option<&'static CcdTopology> {
    if !enabled() {
        return None;
    }
    let topo = topology();
    topo.is_dual_ccd.then_some(topo)
}

fn apply_cpu_sets(what: &str, role: &str, sets: &[u32]) -> bool {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    if sets.is_empty() {
        return false;
    }
    // SAFETY: current thread handle and valid OS CpuSet ID slice.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), sets.as_ptr(), sets.len() as u32) } != 0;
    if ok {
        tracing::debug!(what, role, sets = sets.len(), "VICTORY_X3D_CCD_PIN=1: applied soft CCD CpuSet");
    } else {
        tracing::warn!(what, role, error = %std::io::Error::last_os_error(), "VICTORY_X3D_CCD_PIN=1: SetThreadSelectedCpuSets failed");
    }
    ok
}

/// Process-level hook for `cores::place_process()`.
///
/// When `VICTORY_X3D_CCD_PIN=1` is active on a dual-CCD CPU, returns `true` so
/// `cores::place_process()` skips caging the entire process onto CCD0 (leaving
/// CCD1 available for parallel `list`/`wide`/`land`/`relay`/`pipeline`/`dstorage`
/// workers while frame-critical threads softly pin to CCD0!).
/// Strictly returns `false` when unset or on non-dual-CCD CPUs.
pub(crate) fn try_place_process() -> bool {
    let Some(topo) = active_topology() else {
        return false;
    };
    static LOGGED: Once = Once::new();
    LOGGED.call_once(|| {
        tracing::info!(
            ccd0_lps = topo.ccd0_sets.len(),
            ccd0_primary = topo.ccd0_primary_sets.len(),
            ccd1_lps = topo.ccd1_sets.len(),
            asymmetric_l3 = topo.asymmetric_l3,
            "VICTORY_X3D_CCD_PIN=1: dual-CCD topology active (submit/send/render on CCD0 3D V-Cache; list/wide/land/relay/bg on CCD1)"
        );
    });
    true
}

/// Softly prefers CCD0 primary physical cores for `victory-submit` (3D V-Cache, minimal SMT contention).
pub(crate) fn prefer_submit_ccd0(what: &str) -> bool {
    let Some(topo) = active_topology() else {
        return false;
    };
    let sets = if !topo.ccd0_primary_sets.is_empty() {
        &topo.ccd0_primary_sets
    } else {
        &topo.ccd0_sets
    };
    apply_cpu_sets(what, "ccd0-primary", sets)
}

/// Softly prefers CCD0 (3D V-Cache) for frame-critical threads (`victory-send`,
/// `victory-present`, `victory-late-wait`, `victory-heap-sync`, `victory-ask`, `victory-aside`).
pub(crate) fn prefer_ccd0(what: &str) -> bool {
    let Some(topo) = active_topology() else {
        return false;
    };
    apply_cpu_sets(what, "ccd0", &topo.ccd0_sets)
}

/// Softly places parallel workers (`victory-list`, `victory-wide`, `victory-land`,
/// `victory-relay`) coherently onto CCD1 so they don't starve CCD0 or bounce across Infinity Fabric.
pub(crate) fn place_worker_ccd1(what: &str) -> bool {
    let Some(topo) = active_topology() else {
        return false;
    };
    apply_cpu_sets(what, "ccd1-worker", &topo.ccd1_sets)
}

/// Softly places background pools (`victory-pipelines`, `victory-sweep`, `dstorage`,
/// `D3D Background Thread`, `victory-last-file`) onto CCD1.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn place_background(what: &str) -> bool {
    let Some(topo) = active_topology() else {
        return false;
    };
    apply_cpu_sets(what, "ccd1-bg", &topo.ccd1_sets)
}

/// CCD1 CpuSet slice for background thread watchers (e.g. `D3D Background Thread`).
pub(crate) fn background_ccd1_sets() -> Option<&'static [u32]> {
    active_topology().map(|t| t.ccd1_sets.as_slice())
}

/// CCD0 logical processor count when `VICTORY_X3D_CCD_PIN=1` is active on dual-CCD.
pub(crate) fn ccd0_count() -> Option<usize> {
    active_topology().map(|t| t.ccd0_sets.len())
}

/// CCD1 logical processor count when `VICTORY_X3D_CCD_PIN=1` is active on dual-CCD.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn ccd1_count() -> Option<usize> {
    active_topology().map(|t| t.ccd1_sets.len())
}

#[cfg(test)]
mod r9_ccd_tests {
    use super::*;

    fn mask_range(start: u8, count: u8) -> usize {
        ((1usize << count) - 1) << start
    }

    /// Synthetic Ryzen 9 9955HX3D / 9950X3D / 7950X3D: 16C/32T, uniform EfficiencyClass=0,
    /// CCD0 = LP 0..15 (LastLevelCacheIndex=0, 96 MiB L3), CCD1 = LP 16..31 (LastLevelCacheIndex=16, 32 MiB L3).
    fn synthetic_9955hx3d() -> (Vec<CcdCpuSet>, Vec<(usize, u32)>) {
        let mut sets = Vec::new();
        for lp in 0..32u8 {
            sets.push(CcdCpuSet {
                id: 256 + u32::from(lp),
                group: 0,
                logical_processor: lp,
                core_index: lp / 2,
                last_level_cache: if lp < 16 { 0 } else { 16 },
                efficiency_class: 0,
            });
        }
        let caches = vec![(mask_range(0, 16), 96 << 20), (mask_range(16, 16), 32 << 20)];
        (sets, caches)
    }

    #[test]
    fn ryzen_9_9955hx3d_splits_ccd0_vcache_and_ccd1_cleanly() {
        let (sets, caches) = synthetic_9955hx3d();
        let topo = classify_ccd_topology(&sets, &caches);
        assert!(topo.is_dual_ccd);
        assert!(topo.asymmetric_l3);
        assert_eq!(topo.logical_count, 32);
        assert_eq!(topo.ccd0_sets.len(), 16);
        assert_eq!(topo.ccd0_primary_sets.len(), 8);
        assert_eq!(topo.ccd1_sets.len(), 16);
        assert_eq!(topo.ccd0_sets[0], 256);
        assert_eq!(topo.ccd0_sets[15], 271);
        assert_eq!(topo.ccd1_sets[0], 272);
        assert_eq!(topo.ccd1_sets[15], 287);
        // Primary sets pick even LPs (256, 258, ..., 270) — one per physical core.
        assert_eq!(topo.ccd0_primary_sets, vec![256, 258, 260, 262, 264, 266, 268, 270]);
    }

    #[test]
    fn dual_ccd_still_detected_when_vbs_reports_uniform_l3_cache_sizes() {
        let (sets, _) = synthetic_9955hx3d();
        // Uniform reported L3 sizes (e.g. VBS/HVCI or non-X3D 9950X): still splits by LastLevelCacheIndex.
        let uniform_caches = vec![(mask_range(0, 16), 32 << 20), (mask_range(16, 16), 32 << 20)];
        let topo = classify_ccd_topology(&sets, &uniform_caches);
        assert!(topo.is_dual_ccd);
        assert!(!topo.asymmetric_l3);
        assert_eq!(topo.ccd0_sets.len(), 16);
        assert_eq!(topo.ccd1_sets.len(), 16);
        assert_eq!(topo.ccd0_sets[0], 256);
        assert_eq!(topo.ccd1_sets[0], 272);

        // If BIOS puts 96 MiB V-Cache on the second LLC group, asymmetric_l3 picks THAT group as CCD0!
        let swapped_caches = vec![(mask_range(0, 16), 32 << 20), (mask_range(16, 16), 96 << 20)];
        let swapped = classify_ccd_topology(&sets, &swapped_caches);
        assert!(swapped.is_dual_ccd);
        assert!(swapped.asymmetric_l3);
        assert_eq!(swapped.ccd0_sets[0], 272);
        assert_eq!(swapped.ccd1_sets[0], 256);
    }

    #[test]
    fn single_ccd_and_intel_hybrid_are_strict_noops() {
        // Ryzen 7 9800X3D: 8C/16T, single LLC.
        let s_9800x3d: Vec<CcdCpuSet> = (0..16u8)
            .map(|lp| CcdCpuSet {
                id: 256 + u32::from(lp),
                group: 0,
                logical_processor: lp,
                core_index: lp / 2,
                last_level_cache: 0,
                efficiency_class: 0,
            })
            .collect();
        let topo_9800 = classify_ccd_topology(&s_9800x3d, &[(mask_range(0, 16), 96 << 20)]);
        assert!(!topo_9800.is_dual_ccd);
        assert!(topo_9800.ccd0_sets.is_empty());
        assert!(topo_9800.ccd1_sets.is_empty());

        // Intel Core Ultra 9 185H: multiple EfficiencyClass values (P + E + LP-E) -> hybrid, NOT dual-CCD.
        let mut s_185h = Vec::new();
        for lp in 0..12u8 {
            s_185h.push(CcdCpuSet { id: 256 + u32::from(lp), group: 0, logical_processor: lp, core_index: lp / 2, last_level_cache: 0, efficiency_class: 2 });
        }
        for lp in 12..20u8 {
            s_185h.push(CcdCpuSet { id: 256 + u32::from(lp), group: 0, logical_processor: lp, core_index: lp, last_level_cache: 0, efficiency_class: 1 });
        }
        for lp in 20..22u8 {
            s_185h.push(CcdCpuSet { id: 256 + u32::from(lp), group: 0, logical_processor: lp, core_index: lp, last_level_cache: 20, efficiency_class: 0 });
        }
        let topo_185h = classify_ccd_topology(&s_185h, &[(mask_range(0, 20), 24 << 20)]);
        assert!(!topo_185h.is_dual_ccd);
    }

    #[test]
    fn live_host_query_and_unset_switch_is_off() {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};

        let sets = query_cpu_sets();
        assert!(!sets.is_empty(), "host OS must return CPU sets");
        let topo = classify_ccd_topology(&sets, &query_last_level_caches());
        assert_eq!(topo.logical_count, sets.len());
        if topo.is_dual_ccd {
            assert_eq!(topo.ccd0_sets.len() + topo.ccd1_sets.len(), sets.len());
            assert!(!topo.ccd0_primary_sets.is_empty());
        }
        if std::env::var_os("VICTORY_X3D_CCD_PIN").is_none() {
            assert!(!enabled());
            assert!(!try_place_process());
            assert!(!prefer_submit_ccd0("test"));
            assert!(!prefer_ccd0("test"));
            assert!(!place_worker_ccd1("test"));
            assert!(!place_background("test"));
            assert!(background_ccd1_sets().is_none());
        }
        // Soft CpuSet placement never mutates process affinity mask.
        let (mut before, mut sys) = (0usize, 0usize);
        // SAFETY: plain query.
        assert_ne!(unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut before, &mut sys) }, 0);
        let first_id = sets[0].id;
        std::thread::spawn(move || {
            assert!(apply_cpu_sets("test-ccd", "ccd0", &[first_id]));
        })
        .join()
        .unwrap();
        let (mut after, mut sys2) = (0usize, 0usize);
        // SAFETY: plain query.
        assert_ne!(unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut after, &mut sys2) }, 0);
        assert_eq!(before, after);
    }
}
