//! Atomic DXGI adapter selection for hybrid iGPU + dGPU laptops and desktops.
//!
//! Why this exists outside `victory-shader`:
//! - On AMD Ryzen + NVIDIA RTX laptops (e.g. Ryzen 9 9955HX3D + RTX 5090 Laptop 24 GB),
//!   the laptop display is wired to the AMD Radeon 610M/780M/890M iGPU (`EnumOutputs(0)`
//!   succeeds on the iGPU while the discrete RTX GPU has no direct output in MSHybrid mode).
//!   If the BIOS UMA frame buffer is >= 2 GiB, a monitor-first `own >= 2 GiB` rule picks
//!   the integrated GPU over the 24 GB RTX 5090!
//! - Enumerating through `IDXGIFactory6::EnumAdapterByGpuPreference(HIGH_PERFORMANCE)`
//!   and partitioning discrete vs integrated GPUs guarantees the discrete GPU wins on
//!   every hybrid laptop/desktop, while preserving the desktop dual-dGPU monitor rule
//!   (e.g. RTX 5070 12 GB with monitor beats RTX 5060 Ti 16 GB without monitor) and
//!   honoring `VICTORY_ADAPTER` overrides atomically across `host::create`, Streamline,
//!   `victory play`, `victory warm`, and `known::library_stamp`.

use windows::Win32::Foundation::LUID;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
    IDXGIAdapter1, IDXGIFactory1, IDXGIFactory6,
};
use windows::core::Interface;

/// Dedicated VRAM threshold from which an adapter is treated as discrete if not
/// matched by a known integrated/virtual name.
const CARD_MEMORY: u64 = 2 << 30;

/// One candidate hardware adapter seen during DXGI enumeration.
#[derive(Clone, Debug)]
pub struct AdapterCandidate<A> {
    pub adapter: A,
    pub name: String,
    pub dedicated_bytes: u64,
    pub has_monitor: bool,
    pub luid: LUID,
    pub high_perf_rank: usize,
}

/// One atomically resolved adapter record: name, VRAM, LUID, and handle all
/// belong to the exact same adapter.
#[derive(Clone, Debug)]
pub struct SelectedAdapter<A> {
    pub adapter: A,
    pub name: String,
    pub dedicated_bytes: u64,
    pub luid: LUID,
}

/// Returns true for virtual/software display adapters that must not beat a real GPU.
pub fn is_virtual_gpu(name: &str) -> bool {
    let u = name.to_ascii_uppercase();
    u.contains("MICROSOFT BASIC DISPLAY")
        || u.contains("MICROSOFT BASIC RENDER")
        || u.contains("VIRTUAL DISPLAY")
        || u.contains("PARSEC")
        || u.contains("CITRIX")
        || u.contains("VMWARE")
        || u.contains("REMOTE DISPLAY")
        || u.contains("IDDSAMPLE")
        || u.contains("RDPDD")
        || u.contains("META VIRTUAL")
        || u.contains("OCULUS VIRTUAL")
}

/// Returns true for known discrete GPU brands/families that must never be
/// classified as integrated.
fn is_known_discrete_name(upper: &str) -> bool {
    if upper.contains("NVIDIA")
        || upper.contains("GEFORCE")
        || upper.contains("QUADRO")
        || upper.contains("TITAN")
        || upper.contains("TESLA")
        || upper.contains("RADEON RX")
        || upper.contains("RADEON(TM) RX")
        || upper.contains("RADEON PRO")
        || upper.contains("RADEON(TM) PRO")
        || upper.contains("RADEON VII")
        || upper.contains("INSTINCT")
    {
        return true;
    }
    // Discrete Intel Arc A-series / B-series (e.g. "Intel(R) Arc(TM) A770 Graphics", "Arc B580").
    if let Some(at) = upper.find("ARC") {
        let rest = upper[at + 3..]
            .trim_start_matches("(TM)")
            .trim_start();
        let mut chars = rest.chars();
        if matches!(chars.next(), Some('A' | 'B'))
            && chars.take(3).filter(char::is_ascii_digit).count() == 3
        {
            return true;
        }
    }
    false
}

/// Returns true for integrated GPUs (AMD Ryzen iGPUs such as Radeon 610M/780M/890M
/// or "AMD Radeon(TM) Graphics", Intel UHD/Iris/HD/integrated Arc Graphics) and
/// virtual display adapters.
pub fn is_integrated_gpu(name: &str) -> bool {
    if name.trim().is_empty() {
        return false;
    }
    if is_virtual_gpu(name) {
        return true;
    }
    let u = name.to_ascii_uppercase();
    if is_known_discrete_name(&u) {
        return false;
    }
    // Plain AMD Ryzen desktop/laptop iGPU ("AMD Radeon(TM) Graphics" / "AMD Radeon Graphics").
    if u.starts_with("AMD RADEON(TM) GRAPHICS") || u.starts_with("AMD RADEON GRAPHICS") {
        return true;
    }
    // AMD integrated mobile/APU SKUs: Radeon(TM) 610M, 660M, 680M, 740M, 760M, 780M, 880M, 890M,
    // 8050S, 8060S, Vega 8 Graphics, R7 Graphics, etc. (discrete "Radeon RX ...M" already excluded above).
    if let Some(at) = u.find("RADEON") {
        let rest = u[at + 6..].trim_start_matches("(TM)").trim_start();
        if rest.starts_with("VEGA") && rest.contains("GRAPHICS") {
            return true;
        }
        if rest.starts_with("8050S") || rest.starts_with("8060S") {
            return true;
        }
        let token = rest.split_whitespace().next().unwrap_or("");
        if token.len() == 4
            && token.ends_with('M')
            && token[..3].bytes().all(|b| b.is_ascii_digit())
        {
            return true;
        }
    }
    // Intel integrated GPUs (UHD, Iris, HD, plain Intel Graphics, Core Ultra Arc Graphics / 130V / 140V / 140T).
    if u.contains("INTEL") {
        if u.contains("UHD GRAPHICS")
            || u.contains("IRIS")
            || u.contains("HD GRAPHICS")
            || u == "INTEL(R) GRAPHICS"
            || u == "INTEL GRAPHICS"
            || u.contains("ARC(TM) GRAPHICS")
            || u.contains("ARC GRAPHICS")
            || u.contains("130V")
            || u.contains("140V")
            || u.contains("140T")
        {
            return true;
        }
    }
    false
}

fn is_discrete_candidate<A>(c: &AdapterCandidate<A>) -> bool {
    if is_integrated_gpu(&c.name) {
        return false;
    }
    c.dedicated_bytes >= CARD_MEMORY || is_known_discrete_name(&c.name.to_ascii_uppercase())
}

/// Pure, deterministic adapter selection from an enumerated candidate list.
///
/// Selection rules:
/// 1. If `named` (`VICTORY_ADAPTER`) is non-empty, return the first hardware adapter
///    whose name contains `named` (case-insensitive).
/// 2. Exclude virtual/software adapters whenever any real hardware adapter exists.
/// 3. If one or more discrete GPUs exist, choose strictly among discrete GPUs (an
///    integrated GPU with a display attached and >= 2 GiB UMA never beats a discrete GPU).
/// 4. Among multiple discrete GPUs, prefer the first with `has_monitor && dedicated_bytes >= 2 GiB`
///    (desktop dual-dGPU rule: play on the card the monitor is plugged into).
/// 5. Otherwise pick the candidate with the largest `dedicated_bytes`, breaking ties by
///    `DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE` rank (`high_perf_rank`).
pub fn select_adapter<A>(
    all: Vec<AdapterCandidate<A>>,
    named: Option<&str>,
) -> Option<SelectedAdapter<A>> {
    let named = named.map(str::trim).filter(|n| !n.is_empty()).map(str::to_ascii_lowercase);
    if let Some(ref needle) = named {
        if let Some(pos) = all.iter().position(|c| c.name.to_ascii_lowercase().contains(needle.as_str())) {
            let c = all.into_iter().nth(pos)?;
            return Some(SelectedAdapter {
                adapter: c.adapter,
                name: c.name,
                dedicated_bytes: c.dedicated_bytes,
                luid: c.luid,
            });
        }
    }

    let has_non_virtual = all.iter().any(|c| !is_virtual_gpu(&c.name));
    let hw: Vec<AdapterCandidate<A>> = if has_non_virtual {
        all.into_iter().filter(|c| !is_virtual_gpu(&c.name)).collect()
    } else {
        all
    };
    if hw.is_empty() {
        return None;
    }

    let has_discrete = hw.iter().any(is_discrete_candidate);
    let pool: Vec<AdapterCandidate<A>> = if has_discrete {
        hw.into_iter().filter(is_discrete_candidate).collect()
    } else {
        hw
    };

    // Multiple discrete GPUs (e.g. desktop RTX 5070 with monitor + RTX 5060 Ti without monitor):
    // keep the monitor-attached card so frames are not copied across PCIe.
    let winner_pos = if pool.len() > 1 {
        pool.iter()
            .position(|c| c.has_monitor && c.dedicated_bytes >= CARD_MEMORY)
    } else {
        None
    };

    let idx = winner_pos.unwrap_or_else(|| {
        pool.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                a.dedicated_bytes
                    .cmp(&b.dedicated_bytes)
                    .then_with(|| b.high_perf_rank.cmp(&a.high_perf_rank))
            })
            .map_or(0, |(i, _)| i)
    });

    let c = pool.into_iter().nth(idx)?;
    Some(SelectedAdapter {
        adapter: c.adapter,
        name: c.name,
        dedicated_bytes: c.dedicated_bytes,
        luid: c.luid,
    })
}

/// Enumerates hardware DXGI adapters preferring `IDXGIFactory6::EnumAdapterByGpuPreference(HIGH_PERFORMANCE)`
/// (falling back to `IDXGIFactory1::EnumAdapters1`) and selects the single adapter the game uses.
pub fn hardware_adapter_with_luid() -> Option<(IDXGIAdapter1, String, u64, LUID)> {
    // SAFETY: plain DXGI queries.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let mut all = Vec::new();
        let mut rank = 0usize;

        if let Ok(factory6) = factory.cast::<IDXGIFactory6>() {
            for i in 0.. {
                let Ok(adapter): Result<IDXGIAdapter1, _> =
                    factory6.EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
                else {
                    break;
                };
                let Ok(desc) = adapter.GetDesc1() else { continue };
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                    continue;
                }
                let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
                let name = String::from_utf16_lossy(&desc.Description[..len]);
                let has_monitor = adapter.EnumOutputs(0).is_ok();
                all.push(AdapterCandidate {
                    adapter,
                    name,
                    dedicated_bytes: desc.DedicatedVideoMemory as u64,
                    has_monitor,
                    luid: desc.AdapterLuid,
                    high_perf_rank: rank,
                });
                rank += 1;
            }
        }

        if all.is_empty() {
            for i in 0.. {
                let Ok(adapter) = factory.EnumAdapters1(i) else { break };
                let Ok(desc) = adapter.GetDesc1() else { continue };
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                    continue;
                }
                let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
                let name = String::from_utf16_lossy(&desc.Description[..len]);
                let has_monitor = adapter.EnumOutputs(0).is_ok();
                all.push(AdapterCandidate {
                    adapter,
                    name,
                    dedicated_bytes: desc.DedicatedVideoMemory as u64,
                    has_monitor,
                    luid: desc.AdapterLuid,
                    high_perf_rank: rank,
                });
                rank += 1;
            }
        }

        let sel = select_adapter(all, std::env::var("VICTORY_ADAPTER").ok().as_deref())?;
        Some((sel.adapter, sel.name, sel.dedicated_bytes, sel.luid))
    }
}

/// Selected hardware adapter handle, name, and dedicated video memory in bytes.
pub fn hardware_adapter() -> Option<(IDXGIAdapter1, String, u64)> {
    hardware_adapter_with_luid().map(|(a, name, bytes, _)| (a, name, bytes))
}

/// Atomically returns `(name, dedicated_mb)` of the single card the game selects.
pub fn selected_card() -> Option<(String, u64)> {
    hardware_adapter_with_luid().map(|(_, name, bytes, _)| (name, bytes >> 20))
}

#[cfg(test)]
mod r9_adapter_tests {
    use super::*;

    fn cand(
        name: &str,
        dedicated_mb: u64,
        has_monitor: bool,
        rank: usize,
    ) -> AdapterCandidate<usize> {
        AdapterCandidate {
            adapter: rank,
            name: name.to_owned(),
            dedicated_bytes: dedicated_mb << 20,
            has_monitor,
            luid: LUID { LowPart: rank as u32, HighPart: 0 },
            high_perf_rank: rank,
        }
    }

    #[test]
    fn hybrid_ryzen_9955hx3d_with_rtx_5090_laptop_always_picks_rtx_5090() {
        // Even when AMD Radeon 610M has >= 2 GB BIOS UMA and owns the laptop display (MSHybrid),
        // the discrete RTX 5090 Laptop GPU must win atomically (name + 24463 MB + LUID).
        let cards = vec![
            cand("AMD Radeon(TM) 610M", 2048, true, 1),
            cand("NVIDIA GeForce RTX 5090 Laptop GPU", 24463, false, 0),
        ];
        let sel = select_adapter(cards, None).expect("adapter selected");
        assert_eq!(sel.name, "NVIDIA GeForce RTX 5090 Laptop GPU");
        assert_eq!(sel.dedicated_bytes >> 20, 24463);
        assert_eq!(sel.adapter, 0);

        // Same even when Windows enumerates the iGPU first (rank 0) and gives it 4 GB UMA.
        let igpu_first = vec![
            cand("AMD Radeon(TM) 610M", 4096, true, 0),
            cand("NVIDIA GeForce RTX 5090 Laptop GPU", 24463, false, 1),
        ];
        let sel2 = select_adapter(igpu_first, None).expect("adapter selected");
        assert_eq!(sel2.name, "NVIDIA GeForce RTX 5090 Laptop GPU");
        assert_eq!(sel2.dedicated_bytes >> 20, 24463);
        assert_eq!(sel2.adapter, 1);
    }

    #[test]
    fn explicit_victory_adapter_override_selects_matching_card_atomically() {
        let cards = vec![
            cand("AMD Radeon(TM) 610M", 512, true, 1),
            cand("NVIDIA GeForce RTX 5090 Laptop GPU", 24463, false, 0),
        ];
        let sel = select_adapter(cards, Some("610m")).expect("override matched");
        assert_eq!(sel.name, "AMD Radeon(TM) 610M");
        assert_eq!(sel.dedicated_bytes >> 20, 512);
        assert_eq!(sel.adapter, 1);
    }

    #[test]
    fn desktop_dual_discrete_keeps_monitor_card_and_ignores_igpu() {
        let cards = vec![
            cand("AMD Radeon(TM) Graphics", 2048, true, 2),
            cand("NVIDIA GeForce RTX 5070", 12288, true, 1),
            cand("NVIDIA GeForce RTX 5060 Ti", 16384, false, 0),
        ];
        let sel = select_adapter(cards, None).expect("adapter selected");
        assert_eq!(sel.name, "NVIDIA GeForce RTX 5070");
        assert_eq!(sel.dedicated_bytes >> 20, 12288);
    }

    #[test]
    fn apu_only_and_intel_hybrid_and_amd_dgpu_classify_cleanly() {
        assert!(is_integrated_gpu("AMD Radeon(TM) 610M"));
        assert!(is_integrated_gpu("AMD Radeon(TM) 780M"));
        assert!(is_integrated_gpu("AMD Radeon(TM) 890M"));
        assert!(is_integrated_gpu("AMD Radeon(TM) Graphics"));
        assert!(is_integrated_gpu("Intel(R) Arc(TM) Graphics"));
        assert!(is_integrated_gpu("Intel(R) UHD Graphics 770"));
        assert!(!is_integrated_gpu("NVIDIA GeForce RTX 5090 Laptop GPU"));
        assert!(!is_integrated_gpu("AMD Radeon(TM) RX 7900M"));
        assert!(!is_integrated_gpu("AMD Radeon RX 7900 XTX"));
        assert!(!is_integrated_gpu("Intel(R) Arc(TM) A770 Graphics"));
        assert!(!is_integrated_gpu("Intel(R) Arc(TM) B580 Graphics"));

        // APU-only laptop still picks its Radeon 780M.
        let apu = vec![cand("AMD Radeon(TM) 780M", 4096, true, 0)];
        let sel = select_adapter(apu, None).unwrap();
        assert_eq!(sel.name, "AMD Radeon(TM) 780M");
        assert_eq!(sel.dedicated_bytes >> 20, 4096);

        // Core Ultra 9 185H integrated Arc + RTX 4070 Laptop -> RTX 4070 Laptop.
        let intel_hybrid = vec![
            cand("Intel(R) Arc(TM) Graphics", 2048, true, 1),
            cand("NVIDIA GeForce RTX 4070 Laptop GPU", 8188, false, 0),
        ];
        let sel = select_adapter(intel_hybrid, None).unwrap();
        assert_eq!(sel.name, "NVIDIA GeForce RTX 4070 Laptop GPU");
        assert_eq!(sel.dedicated_bytes >> 20, 8188);
    }

    #[test]
    fn live_host_selected_card_matches_hardware_adapter() {
        let a = hardware_adapter();
        let b = selected_card();
        assert_eq!(
            a.as_ref().map(|(_, n, bytes)| (n.as_str(), *bytes >> 20)),
            b.as_ref().map(|(n, mb)| (n.as_str(), *mb))
        );
    }
}
