//! Hybrid & laptop CPU topology detection, soft P-core / E-core placement,
//! smart worker scaling, zero-waste idle parking, and Xbox title affinity
//! remapping (`VICTORY_HYBRID_PCORE=1`, `VICTORY_LIST_WORKERS_SMART=1`).
//!
//! Strictly opt-in: when both switches are unset, every function here is a
//! no-op so behavior is 100% identical to `rel/v2.2-tester`.
//!
//! Motivation (real-hardware Intel Core Ultra 9 185H: 6 P-cores / 12 P-threads
//! + 8 E-cores + 2 LP-E cores = 22 logical threads):
//! 1. The Xbox Series X title (`game_scarlett_master.exe`) pins its own worker
//!    pools via `SetThreadGroupAffinity` to Xbox's 14 logical processors
//!    (`0..13`, bitmask `0x3FFF`), leaving compute-tile E-cores `14..19` at
//!    0% while packing all title threads onto CPUs `0..13`.
//! 2. Meanwhile `victory-submit`, `victory-send`, `victory-relay`, `wide` (8
//!    threads), `land` (5 threads), `victory-list` (12 threads), and
//!    `victory-pipelines` (12 threads) all contend for the same 6 P-cores
//!    (and slam shared laptop package power limits), collapsing P-core boost
//!    clocks (`4.47 GHz -> 2.47–3.11 GHz`) and starving `victory-submit`.
//!
//! Under `VICTORY_HYBRID_PCORE=1` on hybrid CPUs (`is_hybrid == true`):
//! - Critical single-thread frame pacing (`victory-submit`, `victory-send`,
//!   `victory-present`, `victory-relay`, `victory-late-wait`, title render)
//!   softly prefers P-cores via `SetThreadSelectedCpuSets` (never hard
//!   `SetThreadAffinityMask`), with `victory-submit` preferring primary
//!   physical P-core threads (`p_core_primary_sets`) to minimize SMT contention.
//! - Background shader compilation (`pipeline::make`), sweeps (`victory-sweep`),
//!   DirectStorage, and eviction threads softly target `e_core_sets` (excluding
//!   ultra-slow LP-E cores on 3-tier SoCs).
//! - Parallel `victory-list-*`, `victory-wide-*`, and `victory-land-*` pools
//!   unlock the idle compute-tile E-cores (`e_core_sets` when `>= 4` E-cores)
//!   and scale worker counts to avoid oversubscribing laptop power budgets.
//! - Title `SetThreadGroupAffinity` multi-core worker pools (`8..12`, `8..13`)
//!   are remapped off P-core SMT siblings onto all compute-tile E-cores (never
//!   LP-E), while single-core pins (such as the time-critical audio thread)
//!   remain pinned to one dedicated core.
//! - On homogeneous CPUs (e.g. Ryzen 7 5800X/7800X3D/9800X3D, single
//!   `EfficiencyClass`), CpuSet placement and title affinity remapping are
//!   strict no-ops so desktop performance is untouched.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Once, OnceLock};

/// One logical processor record parsed from Windows `SYSTEM_CPU_SET_INFORMATION`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CpuSetEntry {
    pub(crate) id: u32,
    pub(crate) group: u16,
    pub(crate) logical_processor: u8,
    pub(crate) core_index: u8,
    pub(crate) last_level_cache: u8,
    pub(crate) efficiency_class: u8,
}

/// Classified host CPU topology from `GetSystemCpuSetInformation`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CpuTopology {
    /// True when multiple distinct `EfficiencyClass` values exist (Intel
    /// 12th–15th gen P-cores + E-cores [+ LP-E cores], or hybrid AMD).
    pub(crate) is_hybrid: bool,
    /// True on homogeneous CPUs (single `EfficiencyClass`) or empty fallback:
    /// CpuSet selection is a strict no-op.
    pub(crate) is_non_hybrid: bool,
    /// CpuSet IDs of the highest `EfficiencyClass` (all logical P-core threads).
    /// Empty when `is_non_hybrid`.
    pub(crate) p_core_sets: Vec<u32>,
    /// One primary logical processor CpuSet ID per physical P-core (lowest LP
    /// index per `(group, core_index)`). Empty when `is_non_hybrid`.
    pub(crate) p_core_primary_sets: Vec<u32>,
    /// CpuSet IDs of the E-core tier (excluding ultra-slow LP-E cores when 3
    /// tiers or a separate SoC-tile LLC exist). Empty when `is_non_hybrid`.
    pub(crate) e_core_sets: Vec<u32>,
    /// CpuSet IDs of the lowest LP-E tier (e.g. Meteor Lake SoC-tile cores).
    /// Empty on 2-tier hybrid and non-hybrid CPUs.
    pub(crate) lpe_core_sets: Vec<u32>,
    /// Combined P-core + E-core CpuSet IDs (strictly excluding LP-E cores).
    /// Empty when `is_non_hybrid`.
    pub(crate) compute_tile_sets: Vec<u32>,
    /// Group-0 logical processor indices for each tier (ordered ascending).
    pub(crate) p_core_lps: Vec<u8>,
    pub(crate) p_core_primary_lps: Vec<u8>,
    pub(crate) e_core_lps: Vec<u8>,
    pub(crate) lpe_core_lps: Vec<u8>,
    /// Physical core count in the P tier (on non-hybrid, total physical cores).
    pub(crate) p_core_physical_count: usize,
    /// Physical core count in the E tier (0 on non-hybrid).
    pub(crate) e_core_physical_count: usize,
    /// Physical core count in the LP-E tier (0 on 2-tier and non-hybrid).
    pub(crate) lpe_core_physical_count: usize,
    /// Total logical processors reported.
    pub(crate) logical_count: usize,
    /// Distinct `EfficiencyClass` values found, sorted descending (fastest first).
    pub(crate) efficiency_classes: Vec<u8>,
}

/// How `victory-hle`'s `SetThreadGroupAffinity` hook behaves when
/// `VICTORY_HYBRID_PCORE=1` is active (`VICTORY_HYBRID_TITLE_AFFINITY`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TitleAffinityMode {
    /// Remap Xbox `0..13` masks onto physical P-cores + all compute-tile E-cores
    /// (default under `VICTORY_HYBRID_PCORE=1`).
    Remap,
    /// Ignore the title's hard Xbox affinity masks and let Windows schedule freely.
    Free,
    /// Pass the title's original affinity masks straight through unchanged.
    Keep,
}

/// Opt-in master switch (`VICTORY_HYBRID_PCORE=1`; strictly OFF when unset).
pub(crate) fn hybrid_pcore_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HYBRID_PCORE").is_some_and(|v| v == "1"))
}

/// Explicit opt-in switch for smart list-worker scaling & zero-waste idle parking
/// (`VICTORY_LIST_WORKERS_SMART=1`; strictly OFF when unset).
pub(crate) fn list_workers_smart_explicit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_WORKERS_SMART").is_some_and(|v| v == "1"))
}

/// True when either `VICTORY_HYBRID_PCORE=1` or `VICTORY_LIST_WORKERS_SMART=1`
/// is enabled.
pub(crate) fn list_workers_smart_enabled() -> bool {
    hybrid_pcore_enabled() || list_workers_smart_explicit()
}

/// True when zero-waste idle parking / spin clamping is enabled.
pub(crate) fn smart_idle_parking_enabled() -> bool {
    list_workers_smart_enabled()
}

/// Optional explicit override for list worker count under smart/hybrid mode
/// (`VICTORY_HYBRID_LIST_WORKERS=<1..=32>`).
fn hybrid_list_workers_override() -> Option<usize> {
    static VAL: OnceLock<Option<usize>> = OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("VICTORY_HYBRID_LIST_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, 32))
    })
}

/// Optional number of list workers kept on P-cores on hybrid CPUs with >= 4
/// E-cores (`VICTORY_HYBRID_LIST_PCORES=<n>`, default `0`: all list workers
/// run on idle E-cores so P-cores stay clean for `victory-submit` + title).
fn hybrid_list_pcores() -> usize {
    static VAL: OnceLock<usize> = OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("VICTORY_HYBRID_LIST_PCORES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
    })
}

/// Optional explicit override for background pipeline worker count on hybrid
/// CPUs (`VICTORY_HYBRID_PIPELINE_WORKERS=<1..=64>`).
fn hybrid_pipeline_workers_override() -> Option<usize> {
    static VAL: OnceLock<Option<usize>> = OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("VICTORY_HYBRID_PIPELINE_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, 64))
    })
}

/// Parses `VICTORY_HYBRID_TITLE_AFFINITY` (`remap` default, `free`, `keep`).
fn parse_title_affinity_mode(raw: Option<&str>) -> TitleAffinityMode {
    match raw.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("free") => TitleAffinityMode::Free,
        Some(v) if v.eq_ignore_ascii_case("keep") => TitleAffinityMode::Keep,
        _ => TitleAffinityMode::Remap,
    }
}

/// Effective title-affinity mode when `VICTORY_HYBRID_PCORE=1` is enabled.
pub(crate) fn title_affinity_mode() -> TitleAffinityMode {
    static MODE: OnceLock<TitleAffinityMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        parse_title_affinity_mode(std::env::var("VICTORY_HYBRID_TITLE_AFFINITY").ok().as_deref())
    })
}

/// Queries Windows `GetSystemCpuSetInformation` for the current process and
/// returns all `CpuSetInformation` entries.
pub(crate) fn query_system_cpu_sets() -> Vec<CpuSetEntry> {
    use windows_sys::Win32::System::SystemInformation::{
        CpuSetInformation, GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mut bytes = 0u32;
    // SAFETY: standard two-call size query pattern with null buffer.
    unsafe {
        GetSystemCpuSetInformation(
            std::ptr::null_mut(),
            0,
            &mut bytes,
            GetCurrentProcess(),
            0,
        );
    }
    if bytes == 0 {
        return Vec::new();
    }
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: `buffer` is 8-byte aligned and holds at least `bytes` bytes.
    let ok = unsafe {
        GetSystemCpuSetInformation(
            buffer.as_mut_ptr().cast(),
            bytes,
            &mut bytes,
            GetCurrentProcess(),
            0,
        )
    };
    if ok == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let total = bytes as usize;
    let base = buffer.as_ptr().cast::<u8>();
    let mut at = 0usize;
    while at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= total {
        // SAFETY: `at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= total` within `buffer`.
        let info = unsafe { &*base.add(at).cast::<SYSTEM_CPU_SET_INFORMATION>() };
        if info.Size == 0 || at + info.Size as usize > total {
            break;
        }
        if info.Type == CpuSetInformation {
            // SAFETY: tagged union checked against `CpuSetInformation`.
            let set = unsafe { &info.Anonymous.CpuSet };
            out.push(CpuSetEntry {
                id: set.Id,
                group: set.Group,
                logical_processor: set.LogicalProcessorIndex,
                core_index: set.CoreIndex,
                last_level_cache: set.LastLevelCacheIndex,
                efficiency_class: set.EfficiencyClass,
            });
        }
        at += info.Size as usize;
    }
    out
}

/// Counts distinct physical cores `(group, core_index)` in `entries`.
fn physical_core_count(entries: &[&CpuSetEntry]) -> usize {
    let cores: BTreeSet<(u16, u8)> = entries.iter().map(|e| (e.group, e.core_index)).collect();
    cores.len()
}

/// Selects one primary logical processor per distinct physical core
/// `(group, core_index)`, choosing the lowest `logical_processor` per core.
fn primary_per_core(entries: &[&CpuSetEntry]) -> (Vec<u32>, Vec<u8>) {
    let mut by_core: BTreeMap<(u16, u8), &CpuSetEntry> = BTreeMap::new();
    for &entry in entries {
        by_core
            .entry((entry.group, entry.core_index))
            .and_modify(|cur| {
                if entry.logical_processor < cur.logical_processor {
                    *cur = entry;
                }
            })
            .or_insert(entry);
    }
    let mut primaries: Vec<&CpuSetEntry> = by_core.into_values().collect();
    primaries.sort_by_key(|e| (e.group, e.logical_processor, e.id));
    let ids = primaries.iter().map(|e| e.id).collect();
    let lps = primaries
        .iter()
        .filter(|e| e.group == 0)
        .map(|e| e.logical_processor)
        .collect();
    (ids, lps)
}

/// Pure topology classifier operating on parsed `CpuSetEntry` records.
///
/// Classification rules:
/// - Empty or single `EfficiencyClass`: `is_non_hybrid = true`, CpuSet vectors
///   left empty (guaranteed no-op on desktop Ryzen / homogeneous Intel).
/// - 3+ distinct `EfficiencyClass` values (e.g. Intel Meteor Lake / Ultra 9
///   185H with P=2, E=1, LP-E=0): highest class = P-cores, middle class(es) =
///   E-cores, lowest class = LP-E cores (strictly excluded from `e_core_sets`).
/// - 2 distinct `EfficiencyClass` values:
///   - Highest class = P-cores.
///   - If the lower class splits into entries sharing a `(group, last_level_cache)`
///     with P-cores AND entries on a disjoint LLC (Meteor Lake / Arrow Lake OS
///     builds reporting 2 classes while keeping SoC-tile LP-E on a separate LLC),
///     the shared-LLC entries are `e_core_sets` and the disjoint-LLC entries are
///     `lpe_core_sets`.
///   - Otherwise (standard 2-tier such as i9-14900K / i7-14700K / Ultra 7 265K /
///     AMD hybrid), all lower-class entries are `e_core_sets` and `lpe_core_sets`
///     is empty.
pub(crate) fn classify_topology(entries: &[CpuSetEntry]) -> CpuTopology {
    if entries.is_empty() {
        return CpuTopology {
            is_hybrid: false,
            is_non_hybrid: true,
            p_core_sets: Vec::new(),
            p_core_primary_sets: Vec::new(),
            e_core_sets: Vec::new(),
            lpe_core_sets: Vec::new(),
            compute_tile_sets: Vec::new(),
            p_core_lps: Vec::new(),
            p_core_primary_lps: Vec::new(),
            e_core_lps: Vec::new(),
            lpe_core_lps: Vec::new(),
            p_core_physical_count: 0,
            e_core_physical_count: 0,
            lpe_core_physical_count: 0,
            logical_count: 0,
            efficiency_classes: Vec::new(),
        };
    }

    let classes: Vec<u8> = entries
        .iter()
        .map(|e| e.efficiency_class)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .rev()
        .collect();

    let all_refs: Vec<&CpuSetEntry> = entries.iter().collect();
    if classes.len() <= 1 {
        let phys = physical_core_count(&all_refs);
        return CpuTopology {
            is_hybrid: false,
            is_non_hybrid: true,
            p_core_sets: Vec::new(),
            p_core_primary_sets: Vec::new(),
            e_core_sets: Vec::new(),
            lpe_core_sets: Vec::new(),
            compute_tile_sets: Vec::new(),
            p_core_lps: Vec::new(),
            p_core_primary_lps: Vec::new(),
            e_core_lps: Vec::new(),
            lpe_core_lps: Vec::new(),
            p_core_physical_count: phys,
            e_core_physical_count: 0,
            lpe_core_physical_count: 0,
            logical_count: entries.len(),
            efficiency_classes: classes,
        };
    }

    let p_class = classes[0];
    let mut p_entries: Vec<&CpuSetEntry> = entries
        .iter()
        .filter(|e| e.efficiency_class == p_class)
        .collect();
    p_entries.sort_by_key(|e| (e.group, e.logical_processor, e.id));

    let (mut e_entries, mut lpe_entries): (Vec<&CpuSetEntry>, Vec<&CpuSetEntry>) =
        if classes.len() >= 3 {
            let lpe_class = *classes.last().expect("len >= 3");
            let e_list = entries
                .iter()
                .filter(|e| e.efficiency_class < p_class && e.efficiency_class > lpe_class)
                .collect();
            let lpe_list = entries
                .iter()
                .filter(|e| e.efficiency_class == lpe_class)
                .collect();
            (e_list, lpe_list)
        } else {
            // 2 efficiency classes: check for SoC-tile LP-E cores with a disjoint
            // LLC alongside compute-tile E-cores that share the P-cores' LLC.
            let p_llcs: BTreeSet<(u16, u8)> = p_entries
                .iter()
                .map(|e| (e.group, e.last_level_cache))
                .collect();
            let lower: Vec<&CpuSetEntry> = entries
                .iter()
                .filter(|e| e.efficiency_class < p_class)
                .collect();
            let (same_llc, other_llc): (Vec<&CpuSetEntry>, Vec<&CpuSetEntry>) = lower
                .iter()
                .copied()
                .partition(|e| p_llcs.contains(&(e.group, e.last_level_cache)));
            if !same_llc.is_empty() && !other_llc.is_empty() {
                (same_llc, other_llc)
            } else {
                (lower, Vec::new())
            }
        };

    e_entries.sort_by_key(|e| (e.group, e.logical_processor, e.id));
    lpe_entries.sort_by_key(|e| (e.group, e.logical_processor, e.id));

    let p_core_sets: Vec<u32> = p_entries.iter().map(|e| e.id).collect();
    let e_core_sets: Vec<u32> = e_entries.iter().map(|e| e.id).collect();
    let lpe_core_sets: Vec<u32> = lpe_entries.iter().map(|e| e.id).collect();
    let (p_core_primary_sets, p_core_primary_lps) = primary_per_core(&p_entries);

    let mut compute_tile_sets = Vec::with_capacity(p_core_sets.len() + e_core_sets.len());
    compute_tile_sets.extend_from_slice(&p_core_sets);
    compute_tile_sets.extend_from_slice(&e_core_sets);

    let p_core_lps = p_entries
        .iter()
        .filter(|e| e.group == 0)
        .map(|e| e.logical_processor)
        .collect();
    let e_core_lps = e_entries
        .iter()
        .filter(|e| e.group == 0)
        .map(|e| e.logical_processor)
        .collect();
    let lpe_core_lps = lpe_entries
        .iter()
        .filter(|e| e.group == 0)
        .map(|e| e.logical_processor)
        .collect();

    CpuTopology {
        is_hybrid: true,
        is_non_hybrid: false,
        p_core_sets,
        p_core_primary_sets,
        e_core_sets,
        lpe_core_sets,
        compute_tile_sets,
        p_core_lps,
        p_core_primary_lps,
        e_core_lps,
        lpe_core_lps,
        p_core_physical_count: physical_core_count(&p_entries),
        e_core_physical_count: physical_core_count(&e_entries),
        lpe_core_physical_count: physical_core_count(&lpe_entries),
        logical_count: entries.len(),
        efficiency_classes: classes,
    }
}

/// Cached host CPU topology.
pub(crate) fn topology() -> &'static CpuTopology {
    static TOPO: OnceLock<CpuTopology> = OnceLock::new();
    TOPO.get_or_init(|| classify_topology(&query_system_cpu_sets()))
}

/// Applies soft `SetThreadSelectedCpuSets` to the calling thread.
/// Never touches hard `SetThreadAffinityMask`, so Windows may still spill
/// over if all preferred cores are momentarily unavailable (zero deadlock risk).
fn apply_selected_cpu_sets(what: &str, tier: &str, sets: &[u32]) -> bool {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    if sets.is_empty() {
        return false;
    }
    // SAFETY: current thread pseudo-handle and a valid slice of system CpuSet IDs.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), sets.as_ptr(), sets.len() as u32) };
    if ok == 0 {
        tracing::warn!(
            what,
            tier,
            count = sets.len(),
            error = %std::io::Error::last_os_error(),
            "VICTORY_HYBRID_PCORE: SetThreadSelectedCpuSets failed"
        );
        false
    } else {
        tracing::debug!(
            what,
            tier,
            count = sets.len(),
            "VICTORY_HYBRID_PCORE: applied soft CpuSet preference"
        );
        true
    }
}

/// Softly prefers primary physical P-core threads for `victory-submit` on hybrid
/// CPUs (`p_core_primary_sets` when `>= 4` physical P-cores, else `p_core_sets`)
/// so `victory-submit` avoids SMT sibling contention on the critical frame path.
/// Returns `true` if a soft preference was applied.
pub(crate) fn prefer_submit_p_cores(what: &str) -> bool {
    if !hybrid_pcore_enabled() {
        return false;
    }
    let topo = topology();
    if topo.is_non_hybrid || !topo.is_hybrid {
        return false;
    }
    let target = if topo.p_core_physical_count >= 4 && !topo.p_core_primary_sets.is_empty() {
        topo.p_core_primary_sets.as_slice()
    } else {
        topo.p_core_sets.as_slice()
    };
    apply_selected_cpu_sets(what, "p-core-primary", target)
}

/// Softly prefers P-cores (`p_core_sets`) for critical frame-pacing threads
/// (`victory-send`, `victory-present`, `victory-relay`, `victory-late-wait`,
/// title render thread) on hybrid CPUs. Strict no-op when off or non-hybrid.
/// Returns `true` if a soft preference was applied.
pub(crate) fn prefer_p_cores(what: &str) -> bool {
    if !hybrid_pcore_enabled() {
        return false;
    }
    let topo = topology();
    if !topo.is_hybrid {
        return false;
    }
    apply_selected_cpu_sets(what, "p-core", &topo.p_core_sets)
}

/// One-time thread-local P-core preference for a recurring title entry point
/// (e.g. main render/present thread): zero syscall overhead after first call.
pub(crate) fn prefer_p_cores_once(what: &str) {
    if !hybrid_pcore_enabled() {
        return;
    }
    thread_local! {
        static APPLIED: Cell<bool> = const { Cell::new(false) };
    }
    if !APPLIED.replace(true) {
        prefer_p_cores(what);
    }
}

/// Softly hints background / shader-compile / sweep / eviction threads onto
/// `e_core_sets` (when `is_hybrid && e_core_sets.len() >= 2`, strictly
/// excluding ultra-slow LP-E cores). Returns `true` if applied.
pub(crate) fn hint_e_cores(what: &str) -> bool {
    if !hybrid_pcore_enabled() {
        return false;
    }
    let topo = topology();
    if !topo.is_hybrid || topo.e_core_sets.len() < 2 {
        return false;
    }
    apply_selected_cpu_sets(what, "e-core", &topo.e_core_sets)
}

/// E-core CpuSet IDs for `crate::cores::background_sets()` (`dstorage`,
/// `victory-sweep`, `victory-slot-look`, `victory-last-file`,
/// `victory-pipeline-warmup`, `D3D Background Thread`, etc.) when
/// `VICTORY_HYBRID_PCORE=1` on hybrid CPUs with `>= 2` E-cores.
pub(crate) fn background_e_core_sets() -> Option<&'static [u32]> {
    if !hybrid_pcore_enabled() {
        return None;
    }
    let topo = topology();
    (topo.is_hybrid && topo.e_core_sets.len() >= 2).then_some(topo.e_core_sets.as_slice())
}

/// Places a `victory-list-{i}` worker under `VICTORY_HYBRID_PCORE=1`:
/// - On hybrid CPUs with `>= 4` compute-tile E-cores (e.g. Ultra 9 185H with 8E,
///   i9-14900K with 16E): unlocks the idle E-cores by softly routing list workers
///   onto `e_core_sets` (keeping optional first `VICTORY_HYBRID_LIST_PCORES`
///   workers on P-cores; default 0) so the physical P-cores stay clean for
///   `victory-submit` + critical title threads.
/// - On 3-tier hybrid CPUs with `< 4` E-cores: steers onto `compute_tile_sets`
///   (P+E) so list workers never stall on SoC LP-E cores.
/// - Returns `true` if placement was handled here, `false` to fall through.
pub(crate) fn place_list_worker(what: &str, worker_index: usize) -> bool {
    if !hybrid_pcore_enabled() {
        return false;
    }
    let topo = topology();
    if !topo.is_hybrid {
        return false;
    }
    if topo.e_core_sets.len() >= 4 {
        if worker_index < hybrid_list_pcores() {
            return apply_selected_cpu_sets(what, "list-p-core", &topo.p_core_sets);
        }
        return apply_selected_cpu_sets(what, "list-e-core", &topo.e_core_sets);
    }
    if !topo.lpe_core_sets.is_empty() && !topo.compute_tile_sets.is_empty() {
        return apply_selected_cpu_sets(what, "list-compute-tile", &topo.compute_tile_sets);
    }
    false
}

/// Places a `victory-wide-*` helper under `VICTORY_HYBRID_PCORE=1`:
/// on hybrid CPUs with `>= 4` E-cores, softly steers wide copy/compare helpers
/// onto `e_core_sets` (same shared L3 / DRAM bandwidth) so 4–8 `ABOVE_NORMAL`
/// helpers do not pile onto `victory-submit`'s 6 P-cores.
pub(crate) fn place_wide_worker(what: &str) -> bool {
    if !hybrid_pcore_enabled() {
        return false;
    }
    let topo = topology();
    if topo.is_hybrid && topo.e_core_sets.len() >= 4 {
        return apply_selected_cpu_sets(what, "wide-e-core", &topo.e_core_sets);
    }
    false
}

/// Places a `victory-land-*` helper under `VICTORY_HYBRID_PCORE=1`:
/// on hybrid CPUs with `>= 4` E-cores, softly steers landing helpers onto
/// `e_core_sets` while `victory-relay` itself stays on P-cores.
pub(crate) fn place_land_worker(what: &str) -> bool {
    if !hybrid_pcore_enabled() {
        return false;
    }
    let topo = topology();
    if topo.is_hybrid && topo.e_core_sets.len() >= 4 {
        return apply_selected_cpu_sets(what, "land-e-core", &topo.e_core_sets);
    }
    false
}

/// Places auxiliary parallel pools (`victory-views`, `victory-texpar`) onto
/// `e_core_sets` on hybrid CPUs with `>= 4` E-cores under `VICTORY_HYBRID_PCORE=1`.
pub(crate) fn place_aux_worker(what: &str) -> bool {
    if !hybrid_pcore_enabled() {
        return false;
    }
    let topo = topology();
    if topo.is_hybrid && topo.e_core_sets.len() >= 4 {
        return apply_selected_cpu_sets(what, "aux-e-core", &topo.e_core_sets);
    }
    false
}

/// Pure smart list-worker scaling calculation.
///
/// - `explicit_hybrid`: `VICTORY_HYBRID_LIST_WORKERS` override (always wins).
/// - On hybrid CPUs: caps oversubscription (e.g. launcher's `VICTORY_THIN_THREADS=12`)
///   to `p_core_physical_count.clamp(4, 8)` (for `p_cores <= 8`, or
///   `p_core_physical_count.min(12)` above 8), also bounded by `e_core_sets.len()`
///   when list workers run on E-cores (`e_core_sets.len() >= 4`), without inflating
///   above `requested`.
///   - Intel Core Ultra 9 185H (6P+8E+2LPE, requested 12 or default 8) -> `6`.
///   - Intel Core i9-14900K (8P+16E, requested 12) -> `8`.
/// - On non-hybrid CPUs:
///   - Under `VICTORY_HYBRID_PCORE=1` alone (`smart_explicit == false`): strict
///     no-op (`requested.unwrap_or(8).clamp(1, 32)`), preserving desktop behavior.
///   - Under explicit `VICTORY_LIST_WORKERS_SMART=1` (`smart_explicit == true`):
///     caps at `(logical_count * 3 / 4).clamp(4, 12)` (`12` on 8c/16t desktops
///     like Ryzen 9800X3D so `VICTORY_THIN_THREADS=12` is preserved, `9` on
///     6c/12t, `6` on 4c/8t).
pub(crate) fn smart_list_worker_count_for(
    topo: &CpuTopology,
    requested: Option<usize>,
    explicit_hybrid: Option<usize>,
    smart_explicit: bool,
) -> usize {
    if let Some(n) = explicit_hybrid {
        return n.clamp(1, 32);
    }
    let base = requested.unwrap_or(8).clamp(1, 32);
    if topo.is_hybrid {
        let p_cap = if topo.p_core_physical_count <= 8 {
            topo.p_core_physical_count.clamp(4, 8)
        } else {
            topo.p_core_physical_count.min(12)
        };
        let cap = if topo.e_core_sets.len() >= 4 {
            p_cap.min(topo.e_core_sets.len())
        } else {
            p_cap
        };
        return base.min(cap).max(1);
    }
    if smart_explicit {
        let lps = topo.logical_count.max(2);
        let cap = (lps * 3 / 4).clamp(4, 12);
        return base.min(cap).max(1);
    }
    base
}

/// Runtime smart list-worker count (only called when `list_workers_smart_enabled()`).
pub(crate) fn smart_list_worker_count(requested: Option<usize>) -> usize {
    smart_list_worker_count_for(
        topology(),
        requested,
        hybrid_list_workers_override(),
        list_workers_smart_explicit(),
    )
}

/// Pure smart pipeline-worker scaling for hybrid CPUs under `VICTORY_HYBRID_PCORE=1`.
/// Returns `None` on non-hybrid CPUs (strict no-op).
/// On hybrid CPUs with `>= 2` E-cores, bounds background shader compilation to
/// half the E-core count (`(e_cores / 2).clamp(2, 8)`, or `<= 4` on limited RAM)
/// so 12 launcher-requested compilers never slam laptop package TDP:
/// - Ultra 9 185H (8 E-cores): `12 -> 4`.
/// - i7-14700K (12 E-cores): `12 -> 6` (`4` on limited RAM).
/// - i9-14900K (16 E-cores): `12 -> 8` (`4` on limited RAM).
pub(crate) fn smart_pipeline_worker_count_for(
    topo: &CpuTopology,
    requested: Option<usize>,
    explicit_hybrid: Option<usize>,
    limited_ram: bool,
) -> Option<usize> {
    if !topo.is_hybrid {
        return None;
    }
    if let Some(n) = explicit_hybrid {
        return Some(n.clamp(1, 64));
    }
    if topo.e_core_sets.len() < 2 {
        return None;
    }
    let max_e = if limited_ram { 4 } else { 8 };
    let e_cap = (topo.e_core_sets.len() / 2).clamp(2, max_e);
    let base = requested.unwrap_or_else(|| {
        let lps = topo.logical_count.max(2);
        if limited_ram {
            (lps * 3 / 4).clamp(2, 8)
        } else {
            (lps * 2 / 3).clamp(2, 16)
        }
    });
    Some(base.clamp(1, 64).min(e_cap))
}

/// Runtime smart pipeline-worker count under `VICTORY_HYBRID_PCORE=1`.
pub(crate) fn smart_pipeline_worker_count(
    requested: Option<usize>,
    limited_ram: bool,
) -> Option<usize> {
    if !hybrid_pcore_enabled() {
        return None;
    }
    smart_pipeline_worker_count_for(
        topology(),
        requested,
        hybrid_pipeline_workers_override(),
        limited_ram,
    )
}

/// Pure smart `victory-wide` helper count for hybrid CPUs when
/// `VICTORY_WIDE_THREADS` is unset: avoids spawning 8 competing helpers on 6P
/// laptops (Ultra 9 185H: `4` helpers on 8 E-cores; 14900K: `4` helpers).
/// Returns `None` on non-hybrid CPUs or when `requested.is_some()`.
pub(crate) fn smart_wide_worker_count_for(
    topo: &CpuTopology,
    requested: Option<usize>,
) -> Option<usize> {
    if !topo.is_hybrid || requested.is_some() || topo.p_core_physical_count > 8 {
        return None;
    }
    if topo.e_core_sets.len() >= 4 {
        Some((topo.e_core_sets.len() / 2).clamp(2, 4))
    } else {
        Some((topo.p_core_physical_count / 2).clamp(2, 4))
    }
}

/// Runtime smart `victory-wide` helper count under `VICTORY_HYBRID_PCORE=1`.
pub(crate) fn smart_wide_worker_count(requested: Option<usize>) -> Option<usize> {
    if !hybrid_pcore_enabled() {
        return None;
    }
    smart_wide_worker_count_for(topology(), requested)
}

/// Caps between-pass idle spin duration on hybrid CPUs when smart idle parking
/// is enabled: keeps active wake-up latency `< 5 us` (`<= 4 us`) while preventing
/// multi-hundred-microsecond / millisecond spin wattage burn on laptops.
pub(crate) fn zero_waste_spin_cap_us_for(
    topo: &CpuTopology,
    smart_on: bool,
    requested_us: u64,
) -> u64 {
    if smart_on && topo.is_hybrid {
        requested_us.min(4)
    } else {
        requested_us
    }
}

/// Runtime zero-waste spin cap in microseconds.
pub(crate) fn zero_waste_spin_cap_us(requested_us: u64) -> u64 {
    if !smart_idle_parking_enabled() {
        return requested_us;
    }
    zero_waste_spin_cap_us_for(topology(), true, requested_us)
}

/// Pure backoff action chosen by [`smart_spin_backoff`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpinBackoffAction {
    Spin,
    Yield,
    Sleep1Ms,
}

/// Pure backoff policy for bounded waits (`watch::change_over` /
/// `wait_open_done_with`, 2 ms bound):
/// - Non-hybrid desktops (`!is_hybrid`): NEVER invoke `Sleep(1)` (which turns
///   50–200 us remaps into 1–2 ms micro-hitches after ~20 us); spin briefly
///   (`iter < 16`) then yield (`SwitchToThread`).
/// - Hybrid CPUs (`is_hybrid`, laptop TDP protection): short spin (`iter < 8`),
///   generous `yield_now()` window (`8..256`, ~200–500 us so normal remaps
///   complete without sleeping), then `Sleep(1)` only if genuinely stalled.
#[inline]
pub(crate) fn spin_backoff_action(is_hybrid: bool, iter: u32) -> SpinBackoffAction {
    if !is_hybrid {
        if iter < 16 {
            SpinBackoffAction::Spin
        } else {
            SpinBackoffAction::Yield
        }
    } else if iter < 8 {
        SpinBackoffAction::Spin
    } else if iter < 256 {
        SpinBackoffAction::Yield
    } else {
        SpinBackoffAction::Sleep1Ms
    }
}

/// Bounded-wait spin backoff (`watch.rs`), respecting [`spin_backoff_action`].
pub(crate) fn smart_spin_backoff(iter: u32) {
    match spin_backoff_action(topology().is_hybrid, iter) {
        SpinBackoffAction::Spin => {
            for _ in 0..16 {
                std::hint::spin_loop();
            }
        }
        SpinBackoffAction::Yield => {
            std::thread::yield_now();
        }
        SpinBackoffAction::Sleep1Ms => {
            // SAFETY: plain yield/sleep on the calling thread.
            unsafe { windows_sys::Win32::System::Threading::Sleep(1) };
        }
    }
}

/// Pure Xbox title `SetThreadGroupAffinity` mask remapper for hybrid CPUs.
///
/// The Xbox Series X title pins its threads to bits `0..13` (`0x3FFF`):
/// - Single-core pins (`mask.count_ones() == 1`, e.g. main thread `1 << 0`,
///   render `1 << 1`, time-critical audio `1 << 13`): mapped 1-to-1 through
///   `[p_core_primary_lps, p_core_smt_lps, e_core_lps, lpe_core_lps]` so
///   single-core threads stay dedicated to one core (never roaming) and low
///   indices land on distinct physical P-cores.
/// - Multi-core worker pools (`mask.count_ones() >= 2`, e.g. `0x00FF` for
///   `0..7`, `0x1F00` for `8..12`, `0x3F00` for `8..13`):
///   - Bits `< p_core_physical_count` map to primary physical P-core LPs
///     (1 thread per physical P-core, minimizing SMT contention with
///     `victory-submit`).
///   - Bits `>= p_core_physical_count` spread across ALL compute-tile E-cores
///     (`e_core_lps`, strictly excluding LP-E cores!), unlocking E-cores
///     `14..19` on Ultra 9 185H and all 16 E-cores on i9-14900K.
/// - Non-hybrid CPUs (`!topo.is_hybrid`): returns `mask` unchanged (no-op).
pub(crate) fn remap_title_affinity_mask_for(topo: &CpuTopology, mask: usize) -> usize {
    if !topo.is_hybrid || mask == 0 {
        return mask;
    }
    // Single-core ordering: primary P-core LPs -> SMT P-core LPs -> E-core LPs -> LP-E LPs.
    let mut single_order = Vec::with_capacity(
        topo.p_core_lps.len() + topo.e_core_lps.len() + topo.lpe_core_lps.len(),
    );
    single_order.extend_from_slice(&topo.p_core_primary_lps);
    for &lp in &topo.p_core_lps {
        if !topo.p_core_primary_lps.contains(&lp) {
            single_order.push(lp);
        }
    }
    single_order.extend_from_slice(&topo.e_core_lps);
    single_order.extend_from_slice(&topo.lpe_core_lps);

    if single_order.is_empty() {
        return mask;
    }

    if mask.count_ones() == 1 {
        let i = mask.trailing_zeros() as usize;
        let to = single_order.get(i).copied().map_or(i, usize::from);
        return if to < usize::BITS as usize {
            1usize << to
        } else {
            mask
        };
    }

    let all_e_mask = topo
        .e_core_lps
        .iter()
        .filter(|&&lp| u32::from(lp) < usize::BITS)
        .fold(0usize, |m, &lp| m | (1usize << lp));
    let p_slots = topo.p_core_primary_lps.len();

    let mut out = 0usize;
    for i in 0..usize::BITS as usize {
        if mask & (1usize << i) == 0 {
            continue;
        }
        if i < p_slots {
            let lp = topo.p_core_primary_lps[i] as usize;
            if lp < usize::BITS as usize {
                out |= 1usize << lp;
            }
        } else if all_e_mask != 0 && i < single_order.len() {
            out |= all_e_mask;
        } else {
            let to = single_order.get(i).copied().map_or(i, usize::from);
            if to < usize::BITS as usize {
                out |= 1usize << to;
            }
        }
    }
    if out != 0 { out } else { mask }
}

/// Runtime Xbox title affinity mask remapper (`VICTORY_HYBRID_PCORE=1`).
pub(crate) fn remap_title_affinity_mask(mask: usize) -> usize {
    if !hybrid_pcore_enabled() {
        return mask;
    }
    remap_title_affinity_mask_for(topology(), mask)
}

/// Formats the single privacy-safe startup topology summary line.
pub(crate) fn format_startup_line(topo: &CpuTopology, list_workers: usize) -> String {
    format!(
        "hybrid={}, p_cores={}, e_cores={}, lpe_cores={}, list_workers={}",
        topo.is_hybrid,
        topo.p_core_physical_count,
        topo.e_core_physical_count,
        topo.lpe_core_physical_count,
        list_workers,
    )
}

/// Emits the single privacy-safe startup `INFO` line once when
/// `VICTORY_HYBRID_PCORE=1` or `VICTORY_LIST_WORKERS_SMART=1` is enabled.
pub(crate) fn log_startup_topology(list_workers: usize) {
    if !list_workers_smart_enabled() {
        return;
    }
    static LOGGED: Once = Once::new();
    LOGGED.call_once(|| {
        let topo = topology();
        let summary = format_startup_line(topo, list_workers);
        tracing::info!(
            hybrid_pcore = hybrid_pcore_enabled(),
            smart_list = list_workers_smart_explicit(),
            tiers = topo.efficiency_classes.len(),
            "cpu topology ({summary})"
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic Intel Core Ultra 9 185H (Meteor Lake):
    /// 6 P-cores (12 LPs, class 2, LLC 0) + 8 E-cores (8 LPs, class 1, LLC 0)
    /// + 2 LP-E cores (2 LPs, class 0, LLC 1) = 22 logical threads.
    fn synthetic_ultra_9_185h_3tier() -> Vec<CpuSetEntry> {
        let mut out = Vec::with_capacity(22);
        // 6 P-cores: LPs 0..11, SMT pairs share CoreIndex 0..5.
        for lp in 0..12u8 {
            out.push(CpuSetEntry {
                id: 256 + u32::from(lp),
                group: 0,
                logical_processor: lp,
                core_index: lp / 2,
                last_level_cache: 0,
                efficiency_class: 2,
            });
        }
        // 8 compute-tile E-cores: LPs 12..19, CoreIndex 6..13, shared LLC 0.
        for e in 0..8u8 {
            let lp = 12 + e;
            out.push(CpuSetEntry {
                id: 256 + u32::from(lp),
                group: 0,
                logical_processor: lp,
                core_index: 6 + e,
                last_level_cache: 0,
                efficiency_class: 1,
            });
        }
        // 2 SoC-tile LP-E cores: LPs 20..21, CoreIndex 14..15, disjoint LLC 1.
        for lpe in 0..2u8 {
            let lp = 20 + lpe;
            out.push(CpuSetEntry {
                id: 256 + u32::from(lp),
                group: 0,
                logical_processor: lp,
                core_index: 14 + lpe,
                last_level_cache: 1,
                efficiency_class: 0,
            });
        }
        out
    }

    /// Synthetic Intel Core Ultra 9 185H when Windows exposes only 2
    /// `EfficiencyClass` values (`1` = P, `0` = E + LP-E) with LP-E on a
    /// separate SoC-tile `LastLevelCacheIndex`.
    fn synthetic_ultra_9_185h_2class_llc_split() -> Vec<CpuSetEntry> {
        let mut entries = synthetic_ultra_9_185h_3tier();
        for e in &mut entries {
            e.efficiency_class = if e.efficiency_class == 2 { 1 } else { 0 };
        }
        entries
    }

    /// Synthetic Intel Core i9-14900K (Raptor Lake):
    /// 8 P-cores (16 LPs, class 1, LLC 0) + 16 E-cores (16 LPs, class 0, LLC 0) = 32T.
    fn synthetic_i9_14900k() -> Vec<CpuSetEntry> {
        let mut out = Vec::with_capacity(32);
        for lp in 0..16u8 {
            out.push(CpuSetEntry {
                id: 256 + u32::from(lp),
                group: 0,
                logical_processor: lp,
                core_index: lp / 2,
                last_level_cache: 0,
                efficiency_class: 1,
            });
        }
        for e in 0..16u8 {
            let lp = 16 + e;
            out.push(CpuSetEntry {
                id: 256 + u32::from(lp),
                group: 0,
                logical_processor: lp,
                core_index: 8 + e,
                last_level_cache: 0,
                efficiency_class: 0,
            });
        }
        out
    }

    /// Synthetic Intel Core Ultra 7 265K (Arrow Lake, non-contiguous P-cores, no SMT):
    /// 8 P-cores at LPs 0, 1, 6, 7, 8, 9, 18, 19 (class 1) + 12 E-cores at
    /// 2..5, 10..17 (class 0) = 20T.
    fn synthetic_ultra_7_265k() -> Vec<CpuSetEntry> {
        const FAST: [u8; 8] = [0, 1, 6, 7, 8, 9, 18, 19];
        (0..20u8)
            .map(|lp| CpuSetEntry {
                id: 256 + u32::from(lp),
                group: 0,
                logical_processor: lp,
                core_index: lp,
                last_level_cache: 0,
                efficiency_class: u8::from(FAST.contains(&lp)),
            })
            .collect()
    }

    /// Synthetic AMD Ryzen 7 9800X3D / 7800X3D / 5800X:
    /// 8 physical cores / 16 logical threads, homogeneous `EfficiencyClass = 0`.
    fn synthetic_ryzen_8c_homogeneous() -> Vec<CpuSetEntry> {
        (0..16u8)
            .map(|lp| CpuSetEntry {
                id: 256 + u32::from(lp),
                group: 0,
                logical_processor: lp,
                core_index: lp / 2,
                last_level_cache: 0,
                efficiency_class: 0,
            })
            .collect()
    }

    #[test]
    fn ultra_9_185h_3tier_topology_scaling_and_affinity() {
        let topo = classify_topology(&synthetic_ultra_9_185h_3tier());
        assert!(topo.is_hybrid);
        assert!(!topo.is_non_hybrid);
        assert_eq!(topo.logical_count, 22);
        assert_eq!(topo.efficiency_classes, vec![2, 1, 0]);
        assert_eq!(topo.p_core_physical_count, 6);
        assert_eq!(topo.e_core_physical_count, 8);
        assert_eq!(topo.lpe_core_physical_count, 2);
        assert_eq!(topo.p_core_sets.len(), 12);
        assert_eq!(topo.p_core_primary_sets, vec![256, 258, 260, 262, 264, 266]);
        assert_eq!(topo.p_core_primary_lps, vec![0, 2, 4, 6, 8, 10]);
        // E-cores are LPs 12..19 (ids 268..275); LP-E 20..21 (ids 276..277) strictly excluded!
        assert_eq!(topo.e_core_sets, (268..276).collect::<Vec<_>>());
        assert_eq!(topo.lpe_core_sets, vec![276, 277]);
        assert_eq!(topo.compute_tile_sets.len(), 20);
        assert!(!topo.e_core_sets.contains(&276));
        assert!(!topo.e_core_sets.contains(&277));

        // Smart worker scaling avoids 12-list + 12-pipeline power-limit collapse.
        assert_eq!(smart_list_worker_count_for(&topo, Some(12), None, false), 6);
        assert_eq!(smart_list_worker_count_for(&topo, None, None, false), 6);
        assert_eq!(smart_list_worker_count_for(&topo, Some(4), None, false), 4);
        assert_eq!(smart_list_worker_count_for(&topo, Some(12), Some(5), false), 5);
        assert_eq!(smart_pipeline_worker_count_for(&topo, Some(12), None, false), Some(4));
        assert_eq!(smart_pipeline_worker_count_for(&topo, Some(12), None, true), Some(4));
        assert_eq!(smart_pipeline_worker_count_for(&topo, Some(12), Some(3), false), Some(3));
        assert_eq!(smart_wide_worker_count_for(&topo, None), Some(4));
        assert_eq!(smart_wide_worker_count_for(&topo, Some(6)), None);

        // Title affinity remapping unlocks E-cores 14..19 and never touches LP-E 20..21!
        let all_e_mask: usize = (12..20).fold(0, |m, lp| m | (1 << lp));
        let all_p_primary: usize = [0, 2, 4, 6, 8, 10].iter().fold(0, |m, &lp| m | (1 << lp));
        let lpe_mask: usize = (1 << 20) | (1 << 21);

        // Xbox job pools 8..12 (0x1F00) and 8..13 (0x3F00) spread across all 8 E-cores!
        assert_eq!(remap_title_affinity_mask_for(&topo, 0x1F00), all_e_mask);
        assert_eq!(remap_title_affinity_mask_for(&topo, 0x3F00), all_e_mask);
        // Xbox 0..7 (0x00FF) gets all 6 primary physical P-cores + all 8 E-cores (no LP-E).
        let mapped_0_7 = remap_title_affinity_mask_for(&topo, 0x00FF);
        assert_eq!(mapped_0_7, all_p_primary | all_e_mask);
        assert_eq!(mapped_0_7 & lpe_mask, 0);
        // Single-core pins stay pinned to exactly 1 core (no roaming stutter!).
        assert_eq!(remap_title_affinity_mask_for(&topo, 1 << 0), 1 << 0);
        assert_eq!(remap_title_affinity_mask_for(&topo, 1 << 1), 1 << 2);
        let tc13 = remap_title_affinity_mask_for(&topo, 1 << 13);
        assert_eq!(tc13.count_ones(), 1);
        assert_eq!(tc13 & lpe_mask, 0);

        // Startup log format check.
        assert_eq!(
            format_startup_line(&topo, 6),
            "hybrid=true, p_cores=6, e_cores=8, lpe_cores=2, list_workers=6"
        );

        // Smaller 4P+8E laptop (e.g. i5-1340P): 4 list workers, 4 pipeline workers, 4 wide.
        let mut s_4p_8e = Vec::new();
        for lp in 0..8u8 {
            s_4p_8e.push(CpuSetEntry {
                id: 256 + u32::from(lp),
                group: 0,
                logical_processor: lp,
                core_index: lp / 2,
                last_level_cache: 0,
                efficiency_class: 1,
            });
        }
        for e in 0..8u8 {
            let lp = 8 + e;
            s_4p_8e.push(CpuSetEntry {
                id: 256 + u32::from(lp),
                group: 0,
                logical_processor: lp,
                core_index: 4 + e,
                last_level_cache: 0,
                efficiency_class: 0,
            });
        }
        let topo_4p8e = classify_topology(&s_4p_8e);
        assert_eq!(smart_list_worker_count_for(&topo_4p8e, Some(12), None, false), 4);
        assert_eq!(smart_pipeline_worker_count_for(&topo_4p8e, Some(12), None, false), Some(4));
        assert_eq!(smart_wide_worker_count_for(&topo_4p8e, None), Some(4));
    }

    #[test]
    fn ultra_9_185h_2class_llc_split_excludes_soc_lpe() {
        let topo = classify_topology(&synthetic_ultra_9_185h_2class_llc_split());
        assert!(topo.is_hybrid);
        assert_eq!(topo.p_core_physical_count, 6);
        assert_eq!(topo.e_core_physical_count, 8);
        assert_eq!(topo.lpe_core_physical_count, 2);
        assert_eq!(topo.e_core_sets, (268..276).collect::<Vec<_>>());
        assert_eq!(topo.lpe_core_sets, vec![276, 277]);
    }

    #[test]
    fn i9_14900k_8p_16e_topology_scaling_and_affinity() {
        let topo = classify_topology(&synthetic_i9_14900k());
        assert!(topo.is_hybrid);
        assert!(!topo.is_non_hybrid);
        assert_eq!(topo.logical_count, 32);
        assert_eq!(topo.p_core_physical_count, 8);
        assert_eq!(topo.e_core_physical_count, 16);
        assert_eq!(topo.lpe_core_physical_count, 0);
        assert_eq!(topo.p_core_sets.len(), 16);
        assert_eq!(topo.p_core_primary_sets.len(), 8);
        assert_eq!(topo.e_core_sets.len(), 16);
        assert!(topo.lpe_core_sets.is_empty());

        assert_eq!(smart_list_worker_count_for(&topo, Some(12), None, false), 8);
        assert_eq!(smart_list_worker_count_for(&topo, None, None, false), 8);
        assert_eq!(smart_pipeline_worker_count_for(&topo, Some(12), None, false), Some(8));
        assert_eq!(smart_pipeline_worker_count_for(&topo, Some(12), None, true), Some(4));
        assert_eq!(smart_wide_worker_count_for(&topo, None), Some(4));

        // 0..7 maps onto all 8 primary P-cores (zero SMT contention); 8..13 spreads onto all 16 E-cores.
        let p_primary: usize = (0..8).fold(0, |m, c| m | (1 << (c * 2)));
        let all_e: usize = (16..32).fold(0, |m, lp| m | (1 << lp));
        assert_eq!(remap_title_affinity_mask_for(&topo, 0x00FF), p_primary);
        assert_eq!(remap_title_affinity_mask_for(&topo, 0x1F00), all_e);
        assert_eq!(remap_title_affinity_mask_for(&topo, 0x3F00), all_e);
        assert_eq!(
            format_startup_line(&topo, 8),
            "hybrid=true, p_cores=8, e_cores=16, lpe_cores=0, list_workers=8"
        );
    }

    #[test]
    fn ultra_7_265k_non_contiguous_pcores_remap_cleanly() {
        let topo = classify_topology(&synthetic_ultra_7_265k());
        assert!(topo.is_hybrid);
        assert_eq!(topo.p_core_physical_count, 8);
        assert_eq!(topo.e_core_physical_count, 12);
        assert_eq!(topo.p_core_primary_lps, vec![0, 1, 6, 7, 8, 9, 18, 19]);
        let expected_p: usize = [0, 1, 6, 7, 8, 9, 18, 19].iter().fold(0, |m, &p| m | (1 << p));
        let expected_e: usize = [2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 16, 17]
            .iter()
            .fold(0, |m, &p| m | (1 << p));
        assert_eq!(remap_title_affinity_mask_for(&topo, 0x00FF), expected_p);
        assert_eq!(remap_title_affinity_mask_for(&topo, 0x3F00), expected_e);
    }

    #[test]
    fn ryzen_8c_homogeneous_is_strict_noop() {
        let topo = classify_topology(&synthetic_ryzen_8c_homogeneous());
        assert!(!topo.is_hybrid);
        assert!(topo.is_non_hybrid);
        assert_eq!(topo.logical_count, 16);
        assert_eq!(topo.p_core_physical_count, 8);
        assert_eq!(topo.e_core_physical_count, 0);
        assert_eq!(topo.lpe_core_physical_count, 0);
        assert!(topo.p_core_sets.is_empty());
        assert!(topo.p_core_primary_sets.is_empty());
        assert!(topo.e_core_sets.is_empty());
        assert!(topo.lpe_core_sets.is_empty());

        // Under VICTORY_HYBRID_PCORE=1 alone on desktop, worker counts stay untouched.
        assert_eq!(smart_list_worker_count_for(&topo, Some(12), None, false), 12);
        assert_eq!(smart_list_worker_count_for(&topo, None, None, false), 8);
        // Under explicit VICTORY_LIST_WORKERS_SMART=1 on 16T non-hybrid desktop,
        // cap is (16 * 3 / 4).clamp(4, 12) = 12, preserving 12 list workers.
        assert_eq!(smart_list_worker_count_for(&topo, Some(12), None, true), 12);
        assert_eq!(smart_list_worker_count_for(&topo, None, None, true), 8);
        // Smaller non-hybrid CPUs still scale cleanly (6c/12t -> 9, 4c/8t -> 6).
        let mut topo_12t = topo.clone();
        topo_12t.logical_count = 12;
        assert_eq!(smart_list_worker_count_for(&topo_12t, Some(12), None, true), 9);
        let mut topo_8t = topo.clone();
        topo_8t.logical_count = 8;
        assert_eq!(smart_list_worker_count_for(&topo_8t, Some(12), None, true), 6);
        assert_eq!(smart_pipeline_worker_count_for(&topo, Some(12), None, false), None);
        assert_eq!(smart_wide_worker_count_for(&topo, None), None);
        // Title masks and spin settings untouched on non-hybrid desktop.
        for mask in [0x1usize, 0x00FF, 0x1F00, 0x3F00, 1 << 13, 0xFFFF] {
            assert_eq!(remap_title_affinity_mask_for(&topo, mask), mask);
        }
        assert_eq!(zero_waste_spin_cap_us_for(&topo, true, 500), 500);
        // Non-hybrid desktop never calls Sleep(1) in smart_spin_backoff.
        assert_eq!(spin_backoff_action(false, 0), SpinBackoffAction::Spin);
        assert_eq!(spin_backoff_action(false, 15), SpinBackoffAction::Spin);
        assert_eq!(spin_backoff_action(false, 16), SpinBackoffAction::Yield);
        assert_eq!(spin_backoff_action(false, 32), SpinBackoffAction::Yield);
        assert_eq!(spin_backoff_action(false, 10_000), SpinBackoffAction::Yield);
        // Hybrid CPUs spin < 8, yield 8..256, then Sleep(1) at >= 256.
        assert_eq!(spin_backoff_action(true, 7), SpinBackoffAction::Spin);
        assert_eq!(spin_backoff_action(true, 8), SpinBackoffAction::Yield);
        assert_eq!(spin_backoff_action(true, 32), SpinBackoffAction::Yield);
        assert_eq!(spin_backoff_action(true, 255), SpinBackoffAction::Yield);
        assert_eq!(spin_backoff_action(true, 256), SpinBackoffAction::Sleep1Ms);
        assert_eq!(
            format_startup_line(&topo, 12),
            "hybrid=false, p_cores=8, e_cores=0, lpe_cores=0, list_workers=12"
        );
    }

    #[test]
    fn empty_and_fallback_topology_are_safe() {
        let topo = classify_topology(&[]);
        assert!(!topo.is_hybrid);
        assert!(topo.is_non_hybrid);
        assert_eq!(topo.logical_count, 0);
        assert_eq!(topo.p_core_physical_count, 0);
        assert_eq!(topo.e_core_physical_count, 0);
        assert_eq!(topo.lpe_core_physical_count, 0);
        assert!(topo.p_core_sets.is_empty());
        assert!(topo.e_core_sets.is_empty());
        assert_eq!(smart_list_worker_count_for(&topo, None, None, false), 8);
        assert_eq!(smart_list_worker_count_for(&topo, Some(12), None, true), 4);
        assert_eq!(smart_pipeline_worker_count_for(&topo, Some(12), None, false), None);
        assert_eq!(smart_wide_worker_count_for(&topo, None), None);
        assert_eq!(remap_title_affinity_mask_for(&topo, 0x3FFF), 0x3FFF);
        assert_eq!(remap_title_affinity_mask_for(&topo, 0), 0);
        assert_eq!(zero_waste_spin_cap_us_for(&topo, true, 100), 100);
        assert_eq!(parse_title_affinity_mode(None), TitleAffinityMode::Remap);
        assert_eq!(parse_title_affinity_mode(Some("free")), TitleAffinityMode::Free);
        assert_eq!(parse_title_affinity_mode(Some("KEEP")), TitleAffinityMode::Keep);
    }

    #[test]
    fn zero_waste_spin_cap_limits_hybrid_idle_burn_under_5us() {
        let hybrid = classify_topology(&synthetic_ultra_9_185h_3tier());
        assert_eq!(zero_waste_spin_cap_us_for(&hybrid, true, 0), 0);
        assert_eq!(zero_waste_spin_cap_us_for(&hybrid, true, 2), 2);
        assert_eq!(zero_waste_spin_cap_us_for(&hybrid, true, 4), 4);
        assert_eq!(zero_waste_spin_cap_us_for(&hybrid, true, 2000), 4);
        assert_eq!(zero_waste_spin_cap_us_for(&hybrid, false, 2000), 2000);
    }

    #[test]
    fn live_host_get_system_cpu_set_information_and_soft_placement() {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};

        let entries = query_system_cpu_sets();
        assert!(!entries.is_empty(), "host OS must report at least one CPU set");
        let topo = classify_topology(&entries);
        assert_eq!(topo.is_hybrid, !topo.is_non_hybrid);
        assert_eq!(topo.logical_count, entries.len());
        assert!(topo.p_core_physical_count >= 1);
        assert!(topo.p_core_physical_count <= topo.logical_count);
        if topo.is_hybrid {
            assert!(!topo.p_core_sets.is_empty());
            assert!(!topo.p_core_primary_sets.is_empty());
            assert!(topo.e_core_sets.len() + topo.lpe_core_sets.len() >= 1);
            assert_eq!(
                topo.p_core_sets.len() + topo.e_core_sets.len() + topo.lpe_core_sets.len(),
                topo.logical_count
            );
        } else {
            assert!(topo.p_core_sets.is_empty());
            assert!(topo.e_core_sets.is_empty());
            assert!(topo.lpe_core_sets.is_empty());
        }

        // Verify soft placement never modifies hard process affinity mask.
        let (mut before, mut sys) = (0usize, 0usize);
        // SAFETY: plain process affinity query.
        assert_ne!(unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut before, &mut sys) }, 0);
        let p_sets = topo.p_core_sets.clone();
        let e_sets = topo.e_core_sets.clone();
        std::thread::spawn(move || {
            if !p_sets.is_empty() {
                assert!(apply_selected_cpu_sets("test-live-p", "p-core", &p_sets));
            }
            if !e_sets.is_empty() {
                assert!(apply_selected_cpu_sets("test-live-e", "e-core", &e_sets));
            }
            let _ = prefer_submit_p_cores("test-submit");
            let _ = prefer_p_cores("test-send");
            prefer_p_cores_once("test-render");
            let _ = hint_e_cores("test-bg");
            let _ = place_list_worker("test-list", 0);
            let _ = place_wide_worker("test-wide");
            let _ = place_land_worker("test-land");
            smart_spin_backoff(0);
            smart_spin_backoff(8);
        })
        .join()
        .unwrap();
        let (mut after, mut sys2) = (0usize, 0usize);
        // SAFETY: plain process affinity query.
        assert_ne!(unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut after, &mut sys2) }, 0);
        assert_eq!(before, after, "soft CpuSet placement must never alter process affinity");

        // Opt-in switches stay strictly OFF when unset.
        if std::env::var_os("VICTORY_HYBRID_PCORE").is_none() {
            assert!(!hybrid_pcore_enabled());
        }
        if std::env::var_os("VICTORY_LIST_WORKERS_SMART").is_none() {
            assert!(!list_workers_smart_explicit());
        }
    }
}
