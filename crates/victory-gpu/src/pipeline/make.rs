//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost. Passes over the
//! screen (no vertex input, no depth) have workers and a longer budget of
//! their own ([`screen_budget`]): the title fills its lighting tables with
//! such draws once, at the world's first frame, and behind a world's worth of
//! pipelines they were dropped; that run had no lamps and no diffuse light to
//! its end (run textures-d2, the first after a new translation; Belobug
//! 18e57db8 found the same).

pub(super) mod guard;

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Arc<GraphicsState>>,
    queue_state: AtomicU8,
    retry_at: AtomicU64,
    retries: AtomicU8,
    /// Taken by a worker from [`Queue::slow`].
    was_slow: AtomicBool,
    made: OnceLock<Option<Box<HostPipeline>>>,
    /// Speculatively built `EARLY` host pipeline awaiting its first bind under
    /// `VICTORY_CACHE_DIET=1`; promoted to `made` on first bind or evicted
    /// off-thread if still unused 30 s after 3D rendering starts.
    early_made: Mutex<Option<Box<HostPipeline>>>,
    early_ready: AtomicBool,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    key: String,
    used: AtomicBool,
    /// A pass over the screen ([`GraphicsState::screen_pass`]) or a confirmed
    /// opening-scene / bake producer that must never sit behind cold RT shaders.
    screen: bool,
    /// Confirmed first-scene / bake producer prepared early even on a cold cache.
    scene_input: bool,
    /// Per-frame RT material-hit shading variant (`CS_RaytracingResolve`, ~1,000
    /// pipelines): under `VICTORY_HW_RT_FAST_LOAD`, compiled via the frame wait
    /// budget instead of blocking synchronously in `compute_waits()`.
    rt_resolve: bool,
    /// Core RT trace/temporal/miss compute shader (~40-60 pipelines): under
    /// `VICTORY_HW_RT_FAST_LOAD`, queued `EARLY` at pipeline creation behind
    /// the loading screen.
    rt_core: bool,
    /// Why this pipeline is intentionally skipped (e.g. RT resolve without BVH).
    left_out: Option<&'static str>,
    /// The in-scattering pass or the under-water picture (`super::scatter`), decided here once: read at each
    /// dispatch before the host pipeline is looked up. `Role::None` unless `VICTORY_SCATTER_UNDER_WATER=1` acts.
    pub(super) water: super::scatter::Role,
    /// The last title frame a draw asked for it and found it not made
    /// ([`newest`]).
    asked_frame: AtomicU64,
    /// The title frame a draw first waited for it in ([`wait_once`];
    /// `u64::MAX`: none yet), and whether a later frame's draw not waiting
    /// for it was logged.
    waited_frame: AtomicU64,
    wait_skip_logged: AtomicBool,
}

const FLAG_RT_RESOLVE: u8 = 1 << 1;
const FLAG_ACTIVATE_RAYS: u8 = 1 << 2;
const DEAD_RT_SHIFT: u8 = 3;
const DEAD_RT_MASK: u8 = 0x7;
const FLAG_RT_CORE: u8 = 1 << 6;
/// Traced-shadow compute shaders (`CS_RTShadowTrace*`, `CS_RTDistantShadow*`,
/// `CS_GenerateShadowMasks_RaytracedCheckerboard`, `CS_SetRTShadowsIndirectArgs`)
/// skipped under `VICTORY_RT_SHADOW_SKIP=1` / `VICTORY_INDOOR_BLOOM_FIX=1`
/// when BVH is off (34 shaders from Darner contributors `77e13a974` / SmXme
/// `f36877d2e`, GPL-3.0-or-later). Uses bit 7 (`1 << 7`) so it stays disjoint
/// from `FLAG_RT_CORE` (`1 << 6`), `DEAD_RT` (bits `3..=5`),
/// `FLAG_ACTIVATE_RAYS` (`1 << 2`), `FLAG_RT_RESOLVE` (`1 << 1`), and
/// `FLAG_BUILDER` (`1 << 0` in `pipeline.rs`).
const FLAG_RT_SHADOW: u8 = 1 << 7;

const RT_CORE_NEEDLES: &[&[u8]] = &[
    b"CS_RaytraceVBuffer",
    b"CS_ScreenProbes_TraceRays",
    b"CS_RaytraceShadows",
    b"CS_RTShadowTrace",
    b"CS_RayMiss",
    b"CS_ResolveScreenSpace",
    b"CS_TemporalResolve",
];

fn is_rt_shadow(container: &[u8]) -> bool {
    let has = |needle: &[u8]| container.windows(needle.len()).any(|w| w == needle);
    has(b"CS_RTShadowTrace")
        || has(b"CS_RTDistantShadow")
        || has(b"CS_GenerateShadowMasks_RaytracedCheckerboard")
        || has(b"CS_SetRTShadowsIndirectArgs")
}

pub(super) fn compute_flags_for(container: &[u8]) -> u8 {
    let has = |needle: &[u8]| container.windows(needle.len()).any(|w| w == needle);
    let mut flags = 0u8;
    if has(b"CS_RaytracingResolve") {
        flags |= FLAG_RT_RESOLVE;
    }
    if has(b"CS_ScreenProbes_ActivateRays") {
        flags |= FLAG_ACTIVATE_RAYS;
    }
    if RT_CORE_NEEDLES.iter().any(|n| has(n)) {
        flags |= FLAG_RT_CORE;
    }
    if is_rt_shadow(container) {
        flags |= FLAG_RT_SHADOW;
    }
    let code: u8 = match dead_rt_kind(container) {
        None => 0,
        Some(DeadRtKind::Skin) => 1,
        Some(DeadRtKind::Hair) => 2,
        Some(DeadRtKind::ProbeTraceBvh) => 3,
        Some(DeadRtKind::RaytraceVBuffer) => 4,
        Some(DeadRtKind::PrimaryGatherCopy) => 5,
    };
    flags | (code << DEAD_RT_SHIFT)
}

fn dead_rt_from_flags(flags: u8) -> Option<DeadRtKind> {
    match (flags >> DEAD_RT_SHIFT) & DEAD_RT_MASK {
        1 => Some(DeadRtKind::Skin),
        2 => Some(DeadRtKind::Hair),
        3 => Some(DeadRtKind::ProbeTraceBvh),
        4 => Some(DeadRtKind::RaytraceVBuffer),
        5 => Some(DeadRtKind::PrimaryGatherCopy),
        _ => None,
    }
}

fn has_compute_flag(shaders: &[Arc<Shader>], flag: u8) -> bool {
    shaders
        .iter()
        .any(|s| s.stage == "compute" && s.compute_flags & flag != 0)
}

/// Core RT trace, shadow, miss, and temporal-resolve compute shaders that run
/// every frame under `VICTORY_HW_RT=1` (~40-60 pipelines, excluding the ~1,000
/// `CS_RaytracingResolve` material-hit variants).
fn is_rt_core(shaders: &[Arc<Shader>]) -> bool {
    has_compute_flag(shaders, FLAG_RT_CORE)
}

/// Compute shader classes that only feed or walk ray-tracing structures and
/// produce unused work when the structure builder is off and every ray misses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeadRtKind {
    /// `CSComputeSkinning*`: poses animated meshes solely for BVH input.
    /// Non-RT skinning (`CS_PedStandardSkinning*`, `CS_PosOnlyLodSkinning*`,
    /// `computeclothSkinning`) uses different names and never matches.
    Skin,
    /// `CSGenerateHairVB`: generates hair geometry for BVH input.
    Hair,
    /// `CS_ScreenProbes_TraceRays*_BVH*`: traces screen probes against BVH
    /// (voxel and fallback forms do not walk BVH and must keep running).
    ProbeTraceBvh,
    /// `CS_RaytraceVBuffer*` (non-Voxels, non-Fallback): traces reflections
    /// against BVH.
    RaytraceVBuffer,
    /// `CS_Primary_GatherCopy`: primary probe gather/copy (opt-in skip via
    /// `VICTORY_RT_SKIP_GATHER_COPY=1`).
    PrimaryGatherCopy,
}

fn dead_rt_kind(container: &[u8]) -> Option<DeadRtKind> {
    let has = |needle: &[u8]| container.windows(needle.len()).any(|w| w == needle);
    if has(b"CSComputeSkinning") {
        Some(DeadRtKind::Skin)
    } else if has(b"CSGenerateHairVB") {
        Some(DeadRtKind::Hair)
    } else if has(b"CS_ScreenProbes_TraceRays")
        && has(b"_BVH")
        && !has(b"Voxels")
        && !has(b"Fallback")
    {
        Some(DeadRtKind::ProbeTraceBvh)
    } else if has(b"CS_RaytraceVBuffer") && !has(b"Voxels") && !has(b"Fallback") {
        Some(DeadRtKind::RaytraceVBuffer)
    } else if has(b"CS_Primary_GatherCopy") {
        Some(DeadRtKind::PrimaryGatherCopy)
    } else {
        None
    }
}

/// Configuration for opt-in skipping of ray-tracing compute passes while the
/// structure builder is off. Independently selectable from `VICTORY_BVH_NO_HIT`
/// so miss-only shaders and skipped producers can be A/B compared separately
/// against the same baseline; always off when `VICTORY_BVH_BUILDER=1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeadRtPolicy {
    skip_dead: bool,
    skip_gather_copy: bool,
}

impl DeadRtPolicy {
    fn from_env(
        builder_env: Option<&std::ffi::OsStr>,
        skip_dead_env: Option<&std::ffi::OsStr>,
        skip_gather_copy_env: Option<&std::ffi::OsStr>,
    ) -> Self {
        let builder_on = builder_env.is_some_and(|v| v == "1");
        let skip_dead = !builder_on && skip_dead_env.is_some_and(|v| v == "1");
        let skip_gather_copy = !builder_on && skip_gather_copy_env.is_some_and(|v| v == "1");
        Self {
            skip_dead,
            skip_gather_copy,
        }
    }

    fn current() -> Self {
        static POLICY: OnceLock<DeadRtPolicy> = OnceLock::new();
        *POLICY.get_or_init(|| {
            // Hardware ray tracing (`VICTORY_HW_RT=1`) has real structures too.
            let hw = crate::hwrt::requested().then(|| std::ffi::OsString::from("1"));
            let policy = Self::from_env(
                hw.as_deref().or(std::env::var_os("VICTORY_BVH_BUILDER").as_deref()),
                std::env::var_os("VICTORY_RT_SKIP_DEAD").as_deref(),
                std::env::var_os("VICTORY_RT_SKIP_GATHER_COPY").as_deref(),
            );
            if policy.skip_dead || policy.skip_gather_copy {
                tracing::info!(
                    skip_dead = policy.skip_dead,
                    skip_gather_copy = policy.skip_gather_copy,
                    "opt-in ray-tracing compute pass skipping enabled while BVH builder is off"
                );
            }
            policy
        })
    }
}

fn dead_rt_left_out(shaders: &[Arc<Shader>], policy: DeadRtPolicy) -> Option<&'static str> {
    if !policy.skip_dead && !policy.skip_gather_copy {
        return None;
    }
    for shader in shaders {
        if shader.stage != "compute" {
            continue;
        }
        match dead_rt_from_flags(shader.compute_flags) {
            Some(DeadRtKind::Skin) if policy.skip_dead => {
                return Some("ray-tracing skinning pass without BVH, left out");
            }
            Some(DeadRtKind::Hair) if policy.skip_dead => {
                return Some("ray-tracing hair geometry pass without BVH, left out");
            }
            Some(DeadRtKind::ProbeTraceBvh) if policy.skip_dead => {
                return Some("screen-probe BVH trace pass without BVH, left out");
            }
            Some(DeadRtKind::RaytraceVBuffer) if policy.skip_dead => {
                return Some("ray-tracing vbuffer pass without BVH, left out");
            }
            Some(DeadRtKind::PrimaryGatherCopy) if policy.skip_gather_copy => {
                return Some("primary probe gather-copy pass without BVH, left out");
            }
            _ => {}
        }
    }
    None
}

/// Shader hashes whose pipelines are left out in every build
/// (`VICTORY_LEAVE_OUT=<16 hex digits>[,..]`; `VICTORY_SKIP_PIPELINES` does
/// the same in diagnostics builds only). The decal heap's
/// `CS_DefragHeap_ComputeRelocations` (02384a60fda6f2d0), translatable for
/// 32-lane hosts through host waves that meet by spinning, took 11.85 ms of
/// the card a frame in the first gameplay area (timing run, 2026-11-26).
fn leave_out() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        std::env::var("VICTORY_LEAVE_OUT")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .collect()
    })
}

/// The light in the water's volume, in tiles (`water_shading:CS_TransmissionVolumetrics_Tiled`
/// and `_Tiled_LocalLights`, GTA VI 1.0.2.1): programs of one 64-lane wave a group, which a
/// host of 32-lane waves gets in the wave-wide form only (`victory_shader::emit`, 4 and 7
/// branches taken wave-wide). In that form they leave whole tiles of open water dark, around
/// boats, along shores and under bridges, and take about 15 ms of the card a frame (RTX 5070,
/// runs r_water1 and r_water3 of 2026-11-26: 25 fps with them, 30 without, the blocks gone;
/// fxceless/victory-fork's README of 2026-11-27 names the same two programs and form). Left
/// out there, the water has no light of its own depth (darker, bluer) and no blocks.
/// foxhound 0.2.0-pre.3 fixed the blocks (64-lane programs on 32-lane waves:
/// `VICTORY_LOOPS_WAVE`, `VICTORY_LDS_FIRST_INIT`), so they run now unless
/// `VICTORY_WATER_LIGHT=0` (an empty value, an earlier version's saved OFF, runs them too).
const WATER_LIGHT: [&str; 2] = ["5dc3b25986622949", "6f225b641c5b0708"];

fn water_light_left_out(shaders: &[Arc<Shader>]) -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| std::env::var_os("VICTORY_WATER_LIGHT").is_some_and(|v| v == "0"))
        && victory_shader::emit::host_settings()[0] == 32
        && shaders.iter().any(|s| WATER_LIGHT.contains(&s.hash.as_str()))
}

/// Whether `hash` is named in `VICTORY_LEAVE_OUT`.
pub(super) fn named_to_leave_out(hash: &str) -> bool {
    leave_out().iter().any(|h| h == hash)
}

/// `VICTORY_RT_SHADOW_SKIP=1` (opt-in; off by default; also enabled by
/// `VICTORY_INDOOR_BLOOM_FIX=1` unless explicitly set to `0`): skips the 34
/// ray-traced shadow compute shaders (`CS_RTShadowTrace*`,
/// `CS_RTDistantShadow*`, `CS_GenerateShadowMasks_RaytracedCheckerboard`,
/// `CS_SetRTShadowsIndirectArgs`) when BVH is off (`!VICTORY_BVH_BUILDER` and
/// `!VICTORY_HW_RT`). Without BVH, every ray misses (100% unoccluded), causing
/// rooms to whiten depending on view angle (Darner contributors `77e13a974` / SmXme
/// `f36877d2e`, GPL-3.0-or-later).
fn rt_shadow_skip_from(
    builder_env: Option<&std::ffi::OsStr>,
    hw_rt_env: Option<&std::ffi::OsStr>,
    shadow_skip_env: Option<&std::ffi::OsStr>,
    indoor_bloom_fix: bool,
) -> bool {
    let rt_on = builder_env.is_some_and(|v| v == "1") || hw_rt_env.is_some_and(|v| v == "1");
    if rt_on {
        return false;
    }
    match shadow_skip_env.and_then(|v| v.to_str()).map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        Some(v) if v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => false,
        _ => indoor_bloom_fix,
    }
}

fn rt_shadow_skip() -> bool {
    static SKIP: OnceLock<bool> = OnceLock::new();
    *SKIP.get_or_init(|| {
        let on = rt_shadow_skip_from(
            std::env::var_os("VICTORY_BVH_BUILDER").as_deref(),
            std::env::var_os("VICTORY_HW_RT").as_deref(),
            std::env::var_os("VICTORY_RT_SHADOW_SKIP").as_deref(),
            crate::ambient::indoor_bloom_fix(),
        );
        if on {
            tracing::info!(
                "skipping 34 RT traced-shadow compute shaders while BVH is off (VICTORY_RT_SHADOW_SKIP / VICTORY_INDOOR_BLOOM_FIX)"
            );
        }
        on
    })
}

fn left_out(shaders: &[Arc<Shader>], dead_rt: DeadRtPolicy) -> Option<&'static str> {
    left_out_with(shaders, dead_rt, rt_shadow_skip())
}

fn left_out_with(shaders: &[Arc<Shader>], dead_rt: DeadRtPolicy, skip_rt_shadow: bool) -> Option<&'static str> {
    // VICTORY_SCATTER_UNDER_WATER=1: the in-scattering pass is made, and left out per dispatch above water
    // (`super::scatter`).
    let exempt = |s: &Shader| s.hash == super::scatter::SCATTER && super::scatter::gated();
    if !leave_out().is_empty() && shaders.iter().any(|s| leave_out().contains(&s.hash) && !exempt(s)) {
        return Some("named in VICTORY_LEAVE_OUT, left out");
    }
    if water_light_left_out(shaders) {
        return Some("the water's tiled light on a host of 32-lane waves, left out (VICTORY_WATER_LIGHT=0)");
    }
    static SKIP_RT_RESOLVE: OnceLock<bool> = OnceLock::new();
    let skip_rt = *SKIP_RT_RESOLVE.get_or_init(|| {
        let builder = std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1")
            || crate::hwrt::requested();
        if builder {
            return false;
        }
        // Without BVH, ~1,000 CS_RaytracingResolve shaders shade no hits while
        // clogging the cold compiler queue; skip unless VICTORY_RT_RESOLVE=1.
        std::env::var_os("VICTORY_RT_RESOLVE").is_none_or(|v| v == "0")
    });
    if skip_rt && has_compute_flag(shaders, FLAG_RT_RESOLVE) {
        return Some("shades ray-tracing hits without BVH, left out");
    }
    if skip_rt_shadow && has_compute_flag(shaders, FLAG_RT_SHADOW) {
        return Some("traces ray-traced shadows without BVH, left out (VICTORY_RT_SHADOW_SKIP)");
    }
    // The screen probes' ray activation runs without the structure builder
    // too: left out, the probes kept stale values and surfaces lit mostly by
    // them took a magenta or violet cast (papers on a wall, irises), at no
    // frame-rate gain (bisected and measured by a tester, issue #2 of the
    // public repository, 2026-11-27). `VICTORY_ACTIVATE_RAYS=0`: left out,
    // as before.
    static SKIP_ACTIVATE_RAYS: OnceLock<bool> = OnceLock::new();
    let skip_activate =
        *SKIP_ACTIVATE_RAYS.get_or_init(|| std::env::var_os("VICTORY_ACTIVATE_RAYS").is_some_and(|v| v == "0"));
    if skip_activate && has_compute_flag(shaders, FLAG_ACTIVATE_RAYS) {
        return Some("ray activation shader without BVH, left out");
    }
    if let Some(reason) = dead_rt_left_out(shaders, dead_rt) {
        return Some(reason);
    }
    None
}

/// Confirmed first-scene producers. Prepare these at creation even on a cold
/// launch so cutscene lighting, tiling, and bakes never miss their first frame.
///
/// `61e54e90adccaf6a` is the compute program that builds the heads' blend-shape
/// map, which the title dispatches once: a dispatch dropped while its pipeline
/// was still being made left the faces without their skin, eyes and teeth
/// floating (the pipeline was made 29.8 s after its first bind on an RTX 4090,
/// TaynanGT/Vice-Tay#372; avatarmanz/VIctory-7900XTX#166). Made at creation it
/// was ready 48 s before that bind there.
fn scene_input(shaders: &[Arc<Shader>]) -> bool {
    shaders.iter().any(|s| {
        matches!(
            s.hash.as_str(),
            "970c4fbb3b017c0e"
                | "068c90badc86f1fd"
                | "e4a7e088c7780ce8"
                | "ebe4e53f031f5249"
                | "2cc4c197ee29e291"
                | "369cbe906ea72764"
                | HEAD_BLEND_SHAPE_MAP
        ) || crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str())
    })
}

/// The compute program that builds the heads' blend-shape map ([`scene_input`]).
const HEAD_BLEND_SHAPE_MAP: &str = "61e54e90adccaf6a";

/// PS_VirtualTextureWrite fills three RGBA8 targets. The page table can
/// already point to a page when the draw that should fill it is dropped.
const VT_WRITE_PIXEL_SHADER: &str = "7684dd778f02c82f";

fn vt_write_wait_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VT_WRITE_WAIT").is_some_and(|v| v == "1"))
}

fn wait_for_vt_write(enabled: bool, shaders: &[Arc<Shader>]) -> bool {
    enabled && shaders.iter().any(|s| s.stage == "pixel" && s.hash == VT_WRITE_PIXEL_SHADER)
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

fn oom_retry_for(env: Option<&str>, vram_tight: bool) -> bool {
    match env.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => vram_tight,
    }
}

fn oom_retry() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("VICTORY_PSO_OOM_RETRY").ok();
        oom_retry_for(raw.as_deref(), crate::residency::vram_tight())
    })
}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        Self::new_with(shaders, graphics, DeadRtPolicy::current())
    }

    fn new_with(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Box<GraphicsState>>,
        dead_rt: DeadRtPolicy,
    ) -> Pending {
        let mut key = blake3::Hasher::new();
        for s in &shaders {
            key.update(s.stage.as_bytes());
            key.update(s.hash.as_bytes());
        }
        if let Some(g) = graphics.as_ref() {
            if super::pso_lookup_fast() {
                thread_local! {
                    static DESCRIBE_SCRATCH: std::cell::RefCell<String> =
                        const { std::cell::RefCell::new(String::new()) };
                }
                DESCRIBE_SCRATCH.with(|cell| {
                    let mut buf = cell.borrow_mut();
                    buf.clear();
                    g.write_describe(&mut *buf);
                    key.update(buf.as_bytes());
                    if buf.capacity() > 16_384 {
                        buf.shrink_to(2_048);
                    }
                });
            } else {
                key.update(g.describe().as_bytes());
            }
        }
        let graphics = graphics.map(super::host::intern_graphics);
        let scene_input = scene_input(&shaders);
        let rt_resolve = has_compute_flag(&shaders, FLAG_RT_RESOLVE);
        let rt_core = !rt_resolve && is_rt_core(&shaders);
        let screen = (graphics.as_ref().is_some_and(|g| g.screen_pass())
            && shaders.iter().all(|s| s.stage != "mesh"))
            || scene_input;
        let left_out = left_out(&shaders, dead_rt);
        let water = super::scatter::role(&shaders);
        Pending {
            water,
            screen,
            scene_input,
            rt_resolve,
            rt_core,
            left_out,
            shaders,
            graphics,
            retry_at: AtomicU64::new(0),
            retries: AtomicU8::new(0),
            queue_state: AtomicU8::new(NOT_QUEUED),
            was_slow: AtomicBool::new(false),
            asked_frame: AtomicU64::new(0),
            waited_frame: AtomicU64::new(u64::MAX),
            wait_skip_logged: AtomicBool::new(false),
            made: OnceLock::new(),
            early_made: Mutex::new(None),
            early_ready: AtomicBool::new(false),
            key: key.finalize().to_hex()[..32].to_owned(),
            used: AtomicBool::new(false),
        }
    }

    pub(super) fn key(&self) -> &str {
        &self.key
    }

    #[inline]
    pub(super) fn is_left_out(&self) -> bool {
        self.left_out.is_some()
    }

    /// True only once `made` is permanently finalized as `Some(None)` (never while pending or retrying).
    #[inline]
    pub(super) fn is_refused(&self) -> bool {
        matches!(self.made.get(), Some(None))
    }

    fn has_result(&self) -> bool {
        self.made.get().is_some() || self.early_ready.load(Ordering::Acquire)
    }

    /// Promotes a speculatively built `early_made` PSO into the permanently
    /// pinned `made` `OnceLock` on first bind (`VICTORY_CACHE_DIET=1`).
    fn promote_early(&self) {
        if !super::cache_diet() {
            return;
        }
        let mut slot = self.early_made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hp) = slot.take() {
            self.early_ready.store(false, Ordering::Release);
            let _ = self.made.set(Some(hp));
            if super::pso_lookup_fast() {
                super::bump_pso_cache_epoch();
            }
        }
    }

    /// Publishes a finished build result. When `VICTORY_CACHE_DIET=1` and
    /// `allow_early_evict` is true and no draw has bound this pipeline yet,
    /// parks non-pinned early PSOs in `early_made` so unused early PSOs can be
    /// evicted off-thread under OS commit pressure.
    pub(super) fn store_result(self: &Arc<Self>, result: Option<HostPipeline>, allow_early_evict: bool) {
        let pinned = self.scene_input
            || self.rt_core
            || self.water == super::scatter::Role::Scatter;
        if allow_early_evict
            && !pinned
            && super::cache_diet()
            && !self.used.load(Ordering::Acquire)
            && let Some(hp) = result
        {
            let mut slot = self.early_made.lock().unwrap_or_else(|e| e.into_inner());
            if self.used.load(Ordering::Acquire) {
                drop(slot);
                let _ = self.made.set(Some(Box::new(hp)));
                if super::pso_lookup_fast() {
                    super::bump_pso_cache_epoch();
                }
                wake_waiters();
                return;
            }
            *slot = Some(Box::new(hp));
            self.early_ready.store(true, Ordering::Release);
            drop(slot);
            track_early_built(self);
            if super::pso_lookup_fast() {
                super::bump_pso_cache_epoch();
            }
            wake_waiters();
            return;
        }
        let _ = self.made.set(result.map(Box::new));
        if super::pso_lookup_fast() {
            super::bump_pso_cache_epoch();
        }
        wake_waiters();
    }

    /// Whether an unused speculative `EARLY` PSO may be parked for 30 s
    /// off-thread eviction (`VICTORY_CACHE_DIET=1`). Critical texture/screen
    /// producers (`scene_input`, `screen`, `VT_WRITE_PIXEL_SHADER`) stay pinned
    /// so rapid cutscene transitions never drop texture/VT-write passes waiting
    /// to recompile them.
    fn allow_early_evict(&self) -> bool {
        !self.scene_input
            && !self.screen
            && !self.shaders.iter().any(|s| s.stage == "pixel" && s.hash == VT_WRITE_PIXEL_SHADER)
    }

    // Enabled builds have one owner through the existing queue claim.
    // A retry deadline leaves made empty and releases all current callers.
    fn try_build(self: &Arc<Self>) {
        if self.has_result() {
            wake_waiters();
            return;
        }
        self.try_with_publish(
            crate::host::now_ms,
            |oom| {
                self.caught(|| {
                    let began = Instant::now();
                    let result = HostPipeline::build(&self.shaders, self.graphics.as_deref(), Some(oom));
                    super::library::note_time(&self.key, began.elapsed().as_millis() as u64);
                    result
                })
            },
            |result| self.store_result(result, self.allow_early_evict()),
        );
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn try_with<T>(
        &self,
        made: &OnceLock<Option<T>>,
        clock: impl FnOnce() -> u64,
        build: impl FnOnce(&mut Option<bool>) -> Option<T>,
    ) {
        self.try_with_publish(clock, build, |result| {
            let _ = made.set(result);
            wake_waiters();
        });
    }

    fn try_with_publish<T>(
        &self,
        clock: impl FnOnce() -> u64,
        build: impl FnOnce(&mut Option<bool>) -> Option<T>,
        publish: impl FnOnce(Option<T>),
    ) {
        static OOMS: AtomicU64 = AtomicU64::new(0);
        static RETRIES: AtomicU64 = AtomicU64::new(0);
        static RECOVERED: AtomicU64 = AtomicU64::new(0);
        static GIVEN_UP: AtomicU64 = AtomicU64::new(0);
        let attempt = self.retries.load(Ordering::Relaxed);
        if attempt > 0 {
            RETRIES.fetch_add(1, Ordering::Relaxed);
        }
        let mut live_oom = None;
        let result = build(&mut live_oom);
        let success = result.is_some();
        if live_oom.is_some() {
            OOMS.fetch_add(1, Ordering::Relaxed);
        }
        let deferred = !success && live_oom == Some(true) && attempt < 3;
        if deferred {
            self.retries.store(attempt + 1, Ordering::Relaxed);
            self.retry_at.store(clock().saturating_add(1000), Ordering::Release);
            wake_waiters();
        } else {
            if success && attempt > 0 {
                RECOVERED.fetch_add(1, Ordering::Relaxed);
            } else if !success && (attempt > 0 || live_oom.is_some()) {
                GIVEN_UP.fetch_add(1, Ordering::Relaxed);
            }
            publish(result);
        }
        if attempt > 0 || live_oom.is_some() {
            tracing::info!(key = %self.key, attempt, oom_seen = OOMS.load(Ordering::Relaxed),
                retries_made = RETRIES.load(Ordering::Relaxed), recovered = RECOVERED.load(Ordering::Relaxed),
                given_up = GIVEN_UP.load(Ordering::Relaxed), "pipeline allocation retry");
        }
    }

    fn make(self: &Arc<Self>) {
        if oom_retry() {
            self.try_build();
            return;
        }
        self.make_with(|| self.build());
    }

    fn build(&self) -> Option<HostPipeline> {
        let began = Instant::now();
        let made = HostPipeline::new(&self.shaders, self.graphics.as_deref());
        super::library::note_time(&self.key, began.elapsed().as_millis() as u64);
        made
    }

    fn make_with(self: &Arc<Self>, build: impl FnOnce() -> Option<HostPipeline>) {
        if self.has_result() {
            wake_waiters();
            return;
        }
        let result = self.caught(build);
        self.store_result(result, self.allow_early_evict());
    }

    fn caught(&self, build: impl FnOnce() -> Option<HostPipeline>) -> Option<HostPipeline> {
        match catch_unwind(AssertUnwindSafe(build)) {
            Ok(pipeline) => pipeline,
            Err(_) => {
                tracing::warn!(shaders = ?self.shaders, "host pipeline build panicked");
                None
            }
        }
    }

    fn retry_due(&self, priority: u8, clock: impl FnOnce() -> u64) -> bool {
        let deadline = self.retry_at.load(Ordering::Acquire);
        deadline == 0 || (priority == REQUESTED && clock() >= deadline)
    }

    fn release_deferred(&self) {
        if self.retry_at.load(Ordering::Acquire) != 0 {
            self.was_slow.store(false, Ordering::Relaxed);
            self.queue_state.store(NOT_QUEUED, Ordering::Release);
        }
    }

    fn waiting(&self) -> bool {
        !self.has_result() && self.retry_at.load(Ordering::Acquire) == 0
    }

    fn wait_for_attempt<T>(&self, made: &OnceLock<Option<T>>) {
        let (lock, done) = &DONE;
        let held = lock.lock().unwrap_or_else(|e| e.into_inner());
        drop(done.wait_while(held, |_| {
            made.get().is_none()
                && !self.early_ready.load(Ordering::Acquire)
                && self.retry_at.load(Ordering::Acquire) == 0
        })
            .unwrap_or_else(|e| e.into_inner()));
    }

    fn make_or_wait(self: &Arc<Self>) {
        if oom_retry() {
            start(self, REQUESTED);
            self.wait_for_attempt(&self.made);
            self.promote_early();
        } else if guard::on() {
            start(self, REQUESTED);
            self.made.wait();
            self.promote_early();
        } else {
            self.make();
        }
    }
}

/// Speculatively built `EARLY` pipelines tracked for off-thread eviction when
/// `VICTORY_CACHE_DIET=1` and never bound after 30 s of 3D rendering.
static EARLY_BUILT: Mutex<VecDeque<Weak<Pending>>> = Mutex::new(VecDeque::new());
static FIRST_READY_MS: AtomicU64 = AtomicU64::new(0);
static EARLY_EVICTED: AtomicU64 = AtomicU64::new(0);

fn track_early_built(p: &Arc<Pending>) {
    EARLY_BUILT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back(Arc::downgrade(p));
}

fn evict_one_early(p: &Pending) -> bool {
    if p.used.load(Ordering::Acquire) {
        return false;
    }
    let evicted = {
        let mut slot = p.early_made.lock().unwrap_or_else(|e| e.into_inner());
        if p.used.load(Ordering::Acquire) {
            return false;
        }
        let taken = slot.take();
        if taken.is_some() {
            p.queue_state.store(NOT_QUEUED, Ordering::Release);
            p.early_ready.store(false, Ordering::Release);
        }
        taken
    };
    let did = evicted.is_some();
    drop(evicted);
    did
}

/// Pure gate for [`evict_unused_early`]: only evict pre-warmed early PSOs under
/// genuine OS commit emergency (`critical_commit`), never during normal gameplay
/// where evicting pre-warmed `early-pipelines.txt` turn/camera PSOs causes
/// synchronous 25–35 ms live compile stutters when the player first pans.
fn should_evict_early(first: u64, frame: u64, waiting: u64, now_ms: u64, critical_commit: bool) -> bool {
    critical_commit
        && first != 0
        && frame >= 120
        && waiting == 0
        && now_ms >= first.saturating_add(30_000)
}

/// Paced off-thread eviction of never-bound (`used == false`) early
/// `ID3D12PipelineState` objects (`VICTORY_CACHE_DIET=1`), called 1 Hz from
/// `pipeline::trim_library()`. Only runs under genuine OS commit emergency
/// (`residency::critical_commit()`) at least 30 s after first 3D frame once the
/// pipeline queue is idle; evicts at most 32 PSOs per sweep so it never
/// contends with gameplay.
pub(super) fn evict_unused_early() {
    let first = FIRST_READY_MS.load(Ordering::Relaxed);
    if !should_evict_early(
        first,
        crate::frame::current(),
        waiting(),
        crate::host::now_ms(),
        crate::residency::critical_commit(),
    ) {
        return;
    }
    const PER_SWEEP: usize = 32;
    let batch: Vec<Weak<Pending>> = {
        let mut list = EARLY_BUILT.lock().unwrap_or_else(|e| e.into_inner());
        if list.is_empty() {
            return;
        }
        let take = list.len().min(PER_SWEEP);
        list.drain(..take).collect()
    };
    let mut freed = 0u64;
    for weak in batch {
        if let Some(p) = weak.upgrade()
            && evict_one_early(&p)
        {
            freed += 1;
        }
    }
    if freed > 0 {
        let total = EARLY_EVICTED.fetch_add(freed, Ordering::Relaxed) + freed;
        let left = EARLY_BUILT.lock().unwrap_or_else(|e| e.into_inner()).len();
        if left == 0 || (total - freed) / 128 != total / 128 {
            tracing::info!(
                evicted_total = total,
                remaining = left,
                "cache diet: evicted never-bound early host pipelines (VICTORY_CACHE_DIET=1)"
            );
        }
    }
}

/// Why a pipeline has no host pipeline (diagnostics): left out on purpose
/// ([`left_out`]), its shaders that do not translate, else "refused" or
/// "being made"; `None` if it has one. (A pipeline left out is never made:
/// it was counted as "being made" in every frame, some 630 indirect
/// ray-tracing resolves a frame in gameplay, while no pipeline was queued.)
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    if let Some(why) = p.left_out {
        return Some(format!("left out on purpose: {why}"));
    }
    if p.early_ready.load(Ordering::Acquire) {
        return None;
    }
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// The hashes of the shaders `p` is made of.
pub(crate) fn hashes(p: &Pending) -> String {
    let hashes: Vec<&str> = p.shaders.iter().map(|s| s.hash.as_str()).collect();
    hashes.join("+")
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

fn wake_waiters() {
    let (lock, done) = &DONE;
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    done.notify_all();
}

/// Waiting allowed per title frame, over all threads.
fn wait_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(500);
        tracing::info!(millis, "host pipeline wait budget per frame");
        Duration::from_millis(millis)
    })
}

/// As [`wait_budget`], for passes over the screen (`VICTORY_SCREEN_WAIT_MS`,
/// 10 s; 0: like the others). Below the title's 30 s watchdog.
fn screen_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_SCREEN_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(10_000);
        Duration::from_millis(millis)
    })
}

/// Whether passes over the screen go before the others.
fn screens_first() -> bool {
    !screen_budget().is_zero()
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Draws and dispatches (direct and indirect) asked of a pipeline left out on
/// purpose ([`left_out`]), since the last [`take_left_out`].
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
static LEFT_OUT_FAST: [super::PaddedAtomicU64; super::COUNTER_STRIPES] =
    [const { super::PaddedAtomicU64::new(0) }; super::COUNTER_STRIPES];

/// Cache-line-striped left-out counter used when `VICTORY_PSO_LOOKUP_FAST=1`.
#[inline]
pub(super) fn note_left_out_fast() {
    LEFT_OUT_FAST[super::thread_stripe()]
        .0
        .fetch_add(1, Ordering::Relaxed);
}

/// A dispatch left out on purpose per dispatch, not at creation (`super::scatter`), counted with [`LEFT_OUT`].
pub(super) fn note_left_out() {
    if super::pso_lookup_fast() {
        note_left_out_fast();
        return;
    }
    LEFT_OUT.fetch_add(1, Ordering::Relaxed);
}

/// See [`LEFT_OUT`] (for the frame line).
pub(crate) fn take_left_out() -> u64 {
    let mut total = LEFT_OUT.swap(0, Ordering::Relaxed);
    for stripe in &LEFT_OUT_FAST {
        total += stripe.0.swap(0, Ordering::Relaxed);
    }
    total
}

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    if crate::pm4_fast::on() && p.used.load(Ordering::Relaxed)
        && let Some(made) = p.made.get()
    {
        return made.as_deref();
    }
    if p.left_out.is_some() {
        if super::pso_lookup_fast() {
            note_left_out_fast();
        } else {
            LEFT_OUT.fetch_add(1, Ordering::Relaxed);
        }
        return None;
    }
    // Hot path: already permanently pinned after first bind.
    if let Some(made) = p.made.get() {
        return made.as_deref();
    }
    if FIRST_READY_MS.load(Ordering::Relaxed) == 0 {
        let _ = FIRST_READY_MS.compare_exchange(
            0,
            crate::host::now_ms().max(1),
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
    }
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.load(Ordering::Acquire) && !p.used.swap(true, Ordering::AcqRel) {
        super::warmup::start();
        super::library::note_used(&p.key);
    }
    p.promote_early();
    if p.made.get().is_none() {
        let frame = crate::frame::current();
        p.asked_frame.store(frame, Ordering::Relaxed);
        start(p, REQUESTED);
        let sync_compute = p.graphics.is_none()
            && compute_waits()
            && !(crate::hwrt::fast_load_on() && p.rt_resolve);
        if sync_compute {
            // Made here, or waited for while a worker makes it.
            let started = crate::host::long_frames::enabled().then(Instant::now);
            p.make_or_wait();
            if let Some(start) = started {
                crate::host::long_frames::pipeline_wait(start.elapsed());
            }
        } else if wait_for_vt_write(vt_write_wait_enabled(), &p.shaders) {
            static WAITS: AtomicU64 = AtomicU64::new(0);
            let started = Instant::now();
            p.make_or_wait();
            crate::host::long_frames::pipeline_wait(started.elapsed());
            tracing::info!(
                waits = WAITS.fetch_add(1, Ordering::Relaxed) + 1,
                ms = started.elapsed().as_secs_f64() * 1000.0,
                ready = p.made.get().is_some_and(Option::is_some),
                "waited for the virtual texture writer (VICTORY_VT_WRITE_WAIT=1)"
            );
        } else {
            wait(p, crate::frame::current());
        }
        p.promote_early();
    }
    p.made.get()?.as_deref()
}

/// Whether a dispatch waits for its compute pipeline until it is made,
/// whatever the frame's budget ([`wait_budget`]); a draw still waits within
/// the budget and is dropped while its pipeline is not there.
///
/// A dropped draw is drawn again in the next frame. A dropped dispatch may
/// not be: the title runs some compute passes once, when a scene changes
/// (a buffer reset or cleared), and what they leave is read for as long as
/// the scene lasts. In the prison corridor a compute program met for the
/// first time took 4.4 s to make on a 16 GB machine; its one dispatch was
/// dropped after the half second of budget, and the windows of the room
/// before stayed blended over the whole picture for minutes (run 195).
/// A wait of seconds once (the pipeline library has it on the next run)
/// against a picture wrong until the scene ends.
/// On by default; `VICTORY_PIPELINE_COMPUTE_WAIT=0`: within the budget, as
/// before.
fn compute_waits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_COMPUTE_WAIT").is_none_or(|v| v != "0"))
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    if p.left_out.is_some() {
        return false;
    }
    p.used.store(true, Ordering::Release);
    p.promote_early();
    if p.made.get().is_none() {
        p.make_or_wait();
        p.promote_early();
    }
    p.made.get().is_some_and(|made| made.is_some())
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it),
/// or if it is a confirmed opening-scene / bake producer.
pub(crate) fn early(p: &Arc<Pending>) {
    if p.left_out.is_some() || p.has_result() {
        return;
    }
    if p.shaders.is_empty() {
        return;
    }
    // The in-scattering pass made at once under VICTORY_SCATTER_UNDER_WATER=1: ready when the player dives, not made
    // on the title's thread at its first dispatch (`super::scatter`).
    let scatter = p.water == super::scatter::Role::Scatter;
    let vt_writer = wait_for_vt_write(vt_write_wait_enabled(), &p.shaders);
    let rt_early = crate::hwrt::fast_load_on() && p.rt_core;
    if p.scene_input || scatter || vt_writer || rt_early || super::library::wanted_early(&p.key) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, if p.scene_input { REQUESTED } else { EARLY });
    } else {
        super::warmup::offer(p);
    }
}

/// Pure guard for [`prefetch`]: never re-enqueue a pipeline that is left out,
/// already has a ready result (in `made` OR `early_made`), or is the
/// under-water `SCATTER` pass (which is skipped above water and otherwise
/// cycled through evict/rebuild every second under `VICTORY_CACHE_DIET=1`).
fn should_prefetch(p: &Pending) -> bool {
    p.left_out.is_none()
        && !p.has_result()
        && p.water != super::scatter::Role::Scatter
}

/// Non-blocking prefetch: enqueues `p` at `REQUESTED` priority so worker
/// threads compile all pipelines bound on Frame 1 in parallel while the title
/// finishes recording (used under `VICTORY_HW_RT_FAST_LOAD`).
pub(crate) fn prefetch(p: &Arc<Pending>) {
    if should_prefetch(p) {
        start(p, REQUESTED);
    }
}

impl Pending {
    /// Compare shader stages and bytes and the full owned graphics state before
    /// handing a completed speculative pipeline to the live title object.
    pub(super) fn matches_live(&self, live: &Pending) -> bool {
        if self.left_out != live.left_out || self.shaders.len() != live.shaders.len()
            || !self.shaders.iter().zip(&live.shaders).all(|(a, b)| {
                Arc::ptr_eq(a, b) || (a.stage == b.stage && a.container_eq(b))
            })
        {
            return false;
        }
        match (&self.graphics, &live.graphics) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                if Arc::ptr_eq(a, b) {
                    return true;
                }
                let (mut first, mut second) = (Vec::new(), Vec::new());
                a.put(&mut first);
                b.put(&mut second);
                a.inputs.len() == b.inputs.len() && a.names == b.names && first == second
            }
            _ => false,
        }
    }

    /// Leave a live pipeline available for the normal demand path if the
    /// speculative driver call fails or a recording races this worker.
    pub(super) fn warm_live(self: &Arc<Self>) -> bool {
        if self.has_result() || self.queue_state.load(Ordering::Relaxed) != NOT_QUEUED {
            return false;
        }
        if guard::on() || oom_retry() {
            return now(self);
        }
        let Ok(Some(made)) = catch_unwind(AssertUnwindSafe(|| self.build())) else { return false };
        if self.made.set(Some(Box::new(made))).is_err() {
            return false;
        }
        if super::pso_lookup_fast() {
            super::bump_pso_cache_epoch();
        }
        wake_waiters();
        true
    }

    #[cfg(test)]
    pub(super) fn test_mark_making(&self) {
        self.queue_state.store(MAKING, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(super) fn test_finish_none(&self) {
        let _ = self.made.set(None);
    }

    #[cfg(test)]
    pub(super) fn test_set_left_out(&mut self, why: &'static str) {
        self.left_out = Some(why);
    }
}

/// Whether the frame's budget is one for all threads together: a thread
/// that waits takes what is left of it and gives back what it did not
/// use. Counted only when a wait had ended, the budget was one per thread:
/// each of the title's five recording threads began its first wait of a
/// frame with nothing counted yet and waited the whole half second, 2.5 s
/// of waiting in every frame in which pipelines were being made (runs
/// 34-49: "2504 ms waiting for pipelines" in each such frame).
/// On by default; `VICTORY_PIPELINE_WAIT_SHARED=0` counts as before.
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

/// `VICTORY_PIPELINE_WAIT_ONCE=1` (default off; `VICTORY_AB` can flip it):
/// a draw waits for its graphics pipeline (not a pass over the screen, not a
/// compute one) only in the first title frame in which a draw waited for it;
/// in later frames it is dropped at once while the pipeline is still being
/// made, as a draw past the budget is.
///
/// Why (perf squad, 30 Nov 2026, from `owner-play-0003.log` and the code): one
/// mesh pipeline first bound at 00:07:28.45 was made at 00:07:31.86, 3.4 s
/// later (its translation took 13 ms, from the shader cache; `slow-pipelines.txt`
/// has it at 3,404 ms; never made in a run before, so not in the library: a
/// driver compile, although `victory warm` had made it). Its draw waited the whole 500 ms budget in each of the 6-7 frames
/// before it was there, then was dropped: frames of ~535 ms for 3.4 s, the
/// session's only stall. With the switch: one frame of ~500 ms, then frames
/// as usual with that draw missing until made (the same draw that was dropped
/// after its 500 ms in each of those frames before). A draw the title makes
/// in one frame only (a bake) gets the same wait as before: its first frame
/// is the only one. Pipelines made within the first frame's wait are
/// unaffected: in a cell turn's first 30 s (`bench-vram-c4-ctl1`) each of the
/// ~55 made on first sight was there 5-205 ms after its first bind.
fn wait_once() -> bool {
    crate::asked_for!("VICTORY_PIPELINE_WAIT_ONCE")
}

/// Outcome of reserving per-frame wait budget in [`wait`].
#[derive(Debug, PartialEq, Eq)]
enum ReserveWait {
    /// Proceed with waiting up to the returned duration.
    Wait(Duration),
    /// This frame's wait budget is already exhausted (when `once == true`,
    /// `p.waited_frame` has still been stamped to `frame` so cold PSO batches
    /// never serialize across consecutive frames).
    BudgetExhausted,
    /// `VICTORY_PIPELINE_WAIT_ONCE=1`: `p` already had its one wait-eligible
    /// frame (`first_waited`).
    SkippedOnce(u64),
}

fn reserve_wait_budget(
    p: &Pending,
    frame: u64,
    budget: Duration,
    once: bool,
    shared: bool,
    spent: &mut (u64, Duration),
) -> ReserveWait {
    if once {
        let first = p.waited_frame.load(Ordering::Relaxed);
        if first != u64::MAX && first != frame {
            return ReserveWait::SkippedOnce(first);
        }
    }
    if spent.0 != frame {
        *spent = (frame, Duration::ZERO);
    }
    let left = budget.saturating_sub(spent.1);
    if once {
        // Stamp `waited_frame` BEFORE checking `left.is_zero()`: when K cold
        // PSOs arrive in frame F, PSO #1 reserves the shared budget and PSOs
        // #2..#K record frame F as their one wait-eligible frame instead of
        // leaving `waited_frame == u64::MAX` and stealing full-budget waits
        // on consecutive frames F+1..F+K-1.
        let _ = p
            .waited_frame
            .compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed);
    }
    if left.is_zero() {
        return ReserveWait::BudgetExhausted;
    }
    if shared {
        spent.1 += left;
    }
    ReserveWait::Wait(left)
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
    let screen = p.screen && screens_first();
    let budget = if screen { screen_budget() } else { wait_budget() };
    if budget.is_zero() {
        return;
    }
    let once = !p.screen && p.graphics.is_some() && wait_once();
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now); of the passes over the screen too.
    static SPENT: [Mutex<(u64, Duration)>; 2] = [const { Mutex::new((u64::MAX, Duration::ZERO)) }; 2];
    let spent_of = &SPENT[usize::from(screen)];
    let shared = shared_budget();
    let left = {
        let mut spent = spent_of.lock().unwrap_or_else(|e| e.into_inner());
        // All wait-once callers use the non-screen budget. Decide ownership
        // under its lock before a different frame can reset or reserve it.
        match reserve_wait_budget(p, frame, budget, once, shared, &mut spent) {
            ReserveWait::Wait(left) => left,
            ReserveWait::BudgetExhausted => return,
            ReserveWait::SkippedOnce(first) => {
                drop(spent);
                if !p.wait_skip_logged.swap(true, Ordering::Relaxed) {
                    tracing::info!(
                        shaders = ?p.shaders,
                        first_waited = first,
                        frame,
                        "a draw's pipeline still being made after its first frame's wait: dropped without waiting (VICTORY_PIPELINE_WAIT_ONCE=1)"
                    );
                }
                return;
            }
        }
    };
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.waiting() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(held);
    let elapsed = started.elapsed();
    crate::host::long_frames::pipeline_wait(elapsed);
    let waited = elapsed.min(left);
    if screen && waited > Duration::from_millis(500) {
        tracing::info!(
            ms = waited.as_millis() as u64,
            made = p.made.get().is_some(),
            shaders = ?p.shaders,
            "a pass over the screen was waited for (VICTORY_SCREEN_WAIT_MS=0: dropped past half a second a frame)"
        );
    }
    {
        let mut spent = spent_of.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            if shared {
                spent.1 = spent.1.saturating_sub(left - waited);
            } else {
                spent.1 += waited;
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

/// How many workers may make pipelines at once that are known to take long
/// and that no draw has asked for: a quarter of them. On a fresh cache (a
/// change of the translator or the driver) the early list begins with
/// programs that take tens of seconds each: all 16 workers were in them
/// through the whole of the title's loading, 97 pipelines made in 20 s, and
/// the first minute and a half of the world ran at 0.5 to 1.6 s a frame,
/// dropping up to 2,900 draws a frame (run shaders-1).
/// `VICTORY_PIPELINE_SLOW=0`: in the order the title creates them, as before.
fn slow_limit_for(env: Option<&str>, workers: usize) -> usize {
    if env.is_some_and(|v| v.trim() == "0") {
        // Under a tight worker pool (<= 6 workers, e.g. Mode 16's
        // `VICTORY_PIPELINE_WORKERS=6` or `4` layered over a global `SLOW=0`),
        // keep half the pool free from speculative slow `EARLY` compiles so
        // newly requested cutscene shaders are not starved behind multi-second
        // builds while leaving 12-worker profiles untouched at `usize::MAX`.
        if workers <= 6 {
            (workers / 2).max(1)
        } else {
            usize::MAX
        }
    } else {
        (workers / 4).max(1).min(workers.saturating_sub(1).max(1))
    }
}

fn slow_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let raw = std::env::var("VICTORY_PIPELINE_SLOW").ok();
        slow_limit_for(raw.as_deref(), configured_workers())
    })
}

struct Queue {
    /// Requested passes over the screen: before all others, and the only ones
    /// [`SCREEN_WORKERS`] take.
    screen: VecDeque<Arc<Pending>>,
    early: VecDeque<Arc<Pending>>,
    /// Those of the early ones known to take long, and how many of them are
    /// being made ([`slow_limit`]).
    slow: VecDeque<Arc<Pending>>,
    slow_now: usize,
    requested: VecDeque<Arc<Pending>>,
    /// Workers currently sleeping on `AVAILABLE_GENERAL` / `AVAILABLE_SCREEN`
    /// (used under `VICTORY_PSO_LOOKUP_FAST=1` to avoid thundering-herd wakes).
    general_waiters: usize,
    screen_waiters: usize,
}

impl Queue {
    const fn new() -> Self {
        Self {
            screen: VecDeque::new(),
            early: VecDeque::new(),
            slow: VecDeque::new(),
            slow_now: 0,
            requested: VecDeque::new(),
            general_waiters: 0,
            screen_waiters: 0,
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        self.push_as(p, priority, slow_limit() != usize::MAX && super::library::slow(&p.key))
    }

    fn push_as(&mut self, p: &Arc<Pending>, priority: u8, slow: bool) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED && p.screen && screens_first() {
            self.screen.push_back(p.clone());
        } else if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if slow {
            self.slow.push_back(p.clone());
        } else {
            self.early.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    /// Targeted wakeup under `VICTORY_PSO_LOOKUP_FAST=1`: wakes exactly one
    /// worker of the matching class instead of thundering-herding all workers.
    fn notify_for_push(&self, is_screen: bool, slow_lim: usize) {
        self.notify_for_push_on(is_screen, slow_lim, &AVAILABLE_GENERAL, &AVAILABLE_SCREEN);
    }

    fn notify_for_push_on(
        &self,
        is_screen: bool,
        slow_lim: usize,
        general_cv: &Condvar,
        screen_cv: &Condvar,
    ) {
        if is_screen {
            if self.screen_waiters > 0 {
                screen_cv.notify_one();
            }
            if (self.screen_waiters == 0 || self.screen.len() > self.screen_waiters)
                && self.general_waiters > 0
            {
                general_cv.notify_one();
            }
        } else if self.general_waiters > 0
            && (!self.requested.is_empty()
                || !self.early.is_empty()
                || (!self.slow.is_empty() && self.slow_now < slow_lim))
        {
            general_cv.notify_one();
        }
    }

    fn pop(&mut self, screens_only: bool, slow_limit: usize) -> Option<Arc<Pending>> {
        // An early entry can have been promoted and claimed already.
        let unclaimed = |list: &mut VecDeque<Arc<Pending>>| {
            std::iter::from_fn(|| list.pop_front()).find(|p| p.queue_state.load(Ordering::Relaxed) == EARLY)
        };
        let mut p = self.screen.pop_front();
        if p.is_none() && !screens_only {
            p = newest(&mut self.requested).or_else(|| unclaimed(&mut self.early));
            if p.is_none() && self.slow_now < slow_limit {
                p = unclaimed(&mut self.slow);
                if let Some(p) = &p {
                    p.was_slow.store(true, Ordering::Relaxed);
                    self.slow_now += 1;
                }
            }
        }
        let p = p?;
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }
}

/// `VICTORY_PIPELINE_NOW_FIRST=1`: of the requested pipelines, the first
/// one a draw of this frame or the one before asked for, else the oldest.
/// In the order asked alone, a cold library had the world's requests waiting
/// 10 to 175 s behind requests of scenes the title had already left, and the
/// frame on screen got none of its own until those were made. Off: in the
/// order asked, as before.
fn now_first_for(env: Option<&str>, workers: usize) -> bool {
    match env.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => workers <= 6,
    }
}

fn now_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("VICTORY_PIPELINE_NOW_FIRST").ok();
        now_first_for(raw.as_deref(), configured_workers())
    })
}

fn newest(list: &mut VecDeque<Arc<Pending>>) -> Option<Arc<Pending>> {
    if !now_first() {
        return list.pop_front();
    }
    let since = crate::frame::current().saturating_sub(1);
    let at = list.iter().position(|p| p.asked_frame.load(Ordering::Relaxed) >= since);
    match at {
        Some(at) => list.remove(at),
        None => list.pop_front(),
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();
static AVAILABLE_GENERAL: Condvar = Condvar::new();
static AVAILABLE_SCREEN: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if p.queue_state.load(Ordering::Relaxed) >= priority || !p.retry_due(priority, crate::host::now_ms) {
        return;
    }
    if !workers() {
        if p.queue_state.compare_exchange(NOT_QUEUED, MAKING, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            if !p.retry_due(priority, crate::host::now_ms) {
                p.queue_state.store(NOT_QUEUED, Ordering::Release);
                return;
            }
            p.retry_at.store(0, Ordering::Release);
            if guard::on() {
                let _ = p.made.set(None);
                if super::pso_lookup_fast() {
                    super::bump_pso_cache_epoch();
                }
                wake_waiters();
            } else {
                p.make();
                p.release_deferred();
            }
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if !p.retry_due(priority, crate::host::now_ms) {
        return;
    }
    if let Some(new) = queue.push(p, priority) {
        p.retry_at.store(0, Ordering::Release);
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        if super::pso_lookup_fast() {
            let is_screen = priority == REQUESTED && p.screen && screens_first();
            queue.notify_for_push(is_screen, slow_limit());
            #[cfg(test)]
            AVAILABLE.notify_all();
        } else {
            // (One woken could be a worker that takes passes over the screen
            // alone: it would leave the pipeline to nobody.)
            AVAILABLE.notify_all();
        }
    }
}

/// Workers that make passes over the screen alone, besides the others.
const SCREEN_WORKERS: usize = 2;

fn next(screens_only: bool) -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(p) = queue.pop(screens_only, slow_limit()) {
            return p;
        }
        if super::pso_lookup_fast() {
            if screens_only {
                queue.screen_waiters += 1;
                queue = AVAILABLE_SCREEN.wait(queue).unwrap_or_else(|e| e.into_inner());
                queue.screen_waiters -= 1;
            } else {
                queue.general_waiters += 1;
                queue = AVAILABLE_GENERAL.wait(queue).unwrap_or_else(|e| e.into_inner());
                queue.general_waiters -= 1;
            }
        } else {
            queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// How many workers make pipelines: `asked` (`VICTORY_PIPELINE_WORKERS`, 1 to
/// 64), else two thirds of the logical processors, 2 to 16. They run below the
/// title's own threads, and a cold cache queues hundreds at once.
fn worker_count(asked: Option<usize>, processors: usize) -> usize {
    worker_count_for(asked, processors, false)
}

fn worker_count_for(asked: Option<usize>, processors: usize, limited_ram: bool) -> usize {
    match asked {
        Some(n) => n.clamp(1, 64),
        None if limited_ram => (processors * 3 / 4).clamp(2, 8),
        None => (processors * 2 / 3).clamp(2, 16),
    }
}

fn configured_workers() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(|| {
        let asked = std::env::var("VICTORY_PIPELINE_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse().ok());
        let limited_ram = crate::residency::limited_host_ram();
        crate::host::affinity::smart_pipeline_worker_count(asked, limited_ram).unwrap_or_else(|| {
            worker_count_for(
                asked,
                std::thread::available_parallelism().map_or(2, |n| n.get()),
                limited_ram,
            )
        })
    })
}

/// Starts the workers ([`worker_count`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let workers = configured_workers();
        tracing::info!(workers, "pipeline workers");
        let screens = if screens_first() { SCREEN_WORKERS } else { 0 };
        for i in 0..workers + screens {
            if i >= workers && !running && guard::on() {
                break;
            }
            running |= spawn_worker(i, i >= workers);
        }
        running
    })
}

fn spawn_worker(i: usize, screens_only: bool) -> bool {
    let spawned = std::thread::Builder::new()
        .name(format!("victory-pipelines-{i}"))
        .spawn(move || {
            // Below the title's own threads (loading, recording),
            // and the streaming one, which is below normal itself
            // (`VICTORY_PIPELINE_LOWEST=0`: level with it, as before).
            let lowest = !screens_only && std::env::var_os("VICTORY_PIPELINE_LOWEST").is_none_or(|v| v != "0");
            if !screens_only && !crate::host::affinity::hint_e_cores("victory-pipelines") {
                crate::cores::keep_off_the_frames_cores("victory-pipelines");
            }
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let priority = if lowest { THREAD_PRIORITY_LOWEST } else { THREAD_PRIORITY_BELOW_NORMAL };
                let _ = SetThreadPriority(GetCurrentThread(), priority);
            }
            loop {
                let p = next(screens_only);
                if guard::on() {
                    guard::build(i, screens_only, &p);
                } else {
                    p.make();
                }
                super::library::save_more_early();
                if finish_job(&p) {
                    drained();
                } else {
                    super::library::save_while_busy();
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "no pipeline worker");
        false
    } else {
        true
    }
}

/// Release queue accounting once. The watcher must never save the driver's library.
fn finish_job(p: &Pending) -> bool {
    if p.was_slow.load(Ordering::Relaxed) {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        queue.slow_now -= 1;
        if super::pso_lookup_fast() {
            if !queue.slow.is_empty() && queue.general_waiters > 0 {
                AVAILABLE_GENERAL.notify_one();
            }
        } else {
            AVAILABLE.notify_all();
        }
    }
    p.release_deferred();
    WAITING.fetch_sub(1, Ordering::Relaxed) == 1
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, GUARDED_LOADED, GUARDED_STORED, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            static_guarded_loaded = GUARDED_LOADED.load(Ordering::Relaxed),
            static_guarded_stored = GUARDED_STORED.load(Ordering::Relaxed),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warm_handoff_checks_the_inputs_even_when_the_history_key_matches() {
        let from = |bytes: &[u8], stage, mask| {
            // Same historical shader ID, separately owned containers.
            let s = super::super::owned_shader(stage, blake3::hash(b"same id"), bytes.to_vec());
            let g = GraphicsState { sample_mask: mask, ..Default::default() };
            Pending::new(vec![s], Some(Box::new(g)))
        };
        let saved = from(b"one", "pixel", 7);
        assert!(saved.matches_live(&from(b"one", "pixel", 7)));
        let changed = from(b"two", "pixel", 7);
        assert_eq!(saved.key(), changed.key());
        assert!(!saved.matches_live(&changed));
        assert!(!saved.matches_live(&from(b"one", "vertex", 7)));
        assert!(!saved.matches_live(&from(b"one", "pixel", 8)));
    }

    #[test]
    fn worker_count_follows_the_processors_and_the_switch() {
        assert_eq!(worker_count(None, 1), 2);
        assert_eq!(worker_count(None, 24), 16);
        assert_eq!(worker_count(None, 64), 16);
        assert_eq!(worker_count(Some(0), 24), 1);
        assert_eq!(worker_count(Some(20), 24), 20);
        assert_eq!(worker_count_for(None, 8, true), 6);
        assert_eq!(worker_count_for(None, 16, true), 8);
        assert_eq!(worker_count_for(None, 24, true), 8);
        assert_eq!(worker_count_for(Some(12), 8, true), 12);
    }

    #[test]
    fn allocation_retry_releases_requesters_and_bounds_attempts() {
        // None is a permanent failure; Some(false) is OOM on a removed device.
        for (failure, succeed_on, attempts) in [
            (Some(true), 2, 2), (Some(true), 0, 4), (None, 0, 1), (Some(false), 0, 1),
        ] {
            let p = Arc::new(Pending::new(Vec::new(), None));
            let made = OnceLock::new();
            let queue = Mutex::new(Queue::new());
            for n in 1..=attempts {
                let time = n * 1000;
                std::thread::scope(|threads| {
                    let (sent, results) = std::sync::mpsc::channel();
                    for _ in 0..4 {
                        let sent = sent.clone();
                        let (queue, p, made) = (&queue, &p, &made);
                        threads.spawn(move || {
                            let mut q = queue.lock().unwrap();
                            if q.push_as(p, REQUESTED, false) == Some(true) {
                                p.retry_at.store(0, Ordering::Release);
                            }
                            drop(q);
                            p.wait_for_attempt(made);
                            sent.send(()).unwrap();
                        });
                    }
                    loop {
                        if queue.lock().unwrap().pop(false, 1).is_some() { break; }
                        std::thread::yield_now();
                    }
                    p.try_with(&made, || time, |oom| {
                        if n == succeed_on { Some(7) } else { *oom = failure; None }
                    });
                    for _ in 0..4 {
                        results.recv_timeout(Duration::from_secs(3)).expect("requester released");
                    }
                });
                assert!(queue.lock().unwrap().pop(false, 1).is_none());
                if n < attempts {
                    assert!(made.get().is_none());
                    assert!(!p.retry_due(REQUESTED, || time + 999));
                    assert!(p.retry_due(REQUESTED, || time + 1000));
                    p.release_deferred();
                }
            }
            assert_eq!(made.get(), Some(&((succeed_on != 0).then_some(7))));
            assert_eq!(u64::from(p.retries.load(Ordering::Relaxed)), attempts - 1);
        }
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A panic inside a build must not take the worker thread with it, nor
    /// leave the queue entry open for ever.
    #[test]
    fn a_panicking_pipeline_is_refused_and_the_worker_continues() {
        let bad = Arc::new(Pending::new(Vec::new(), None));
        let good = Arc::new(Pending::new(Vec::new(), None));
        let failed = bad.clone();
        let next = good.clone();
        let worker = std::thread::spawn(move || {
            failed.make_with(|| panic!("synthetic pipeline build panic"));
            next.make_with(|| None);
        });

        worker.join().expect("the pipeline worker should survive");
        assert!(matches!(bad.made.get(), Some(None)));
        assert!(matches!(good.made.get(), Some(None)));

        bad.make_with(|| panic!("the refused pipeline should stay complete"));
        assert!(matches!(bad.made.get(), Some(None)));
    }

    /// A pipeline left out on purpose (a ray-tracing resolve without the structure builder)
    /// is never queued, so never made: it is counted as left out, and named so, not as
    /// "being made" (some 630 indirect dispatches a frame were, in every gameplay frame).
    #[test]
    fn pipelines_left_out_are_counted_and_never_queued() {
        let mut p = Pending::new(Vec::new(), None);
        p.left_out = Some("shades ray-tracing hits without BVH, left out");
        let p = Arc::new(p);
        let before = LEFT_OUT.load(Ordering::Relaxed);
        assert!(ready(&p).is_none());
        assert!(ready(&p).is_none());
        assert!(!now(&p));
        assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert!(p.made.get().is_none());
        assert!(LEFT_OUT.load(Ordering::Relaxed) >= before + 2);
        #[cfg(feature = "diagnostics")]
        assert_eq!(
            missing(&p).as_deref(),
            Some("left out on purpose: shades ray-tracing hits without BVH, left out")
        );
    }

    fn test_shader(stage: &'static str, hash: &str) -> Arc<Shader> {
        Shader::for_test(stage, hash, Vec::new(), OnceLock::new())
    }

    #[test]
    fn only_the_enabled_virtual_texture_writer_waits_for_its_graphics_pipeline() {
        let writer = [test_shader("vertex", "1c03e8fd7afed32d"), test_shader("pixel", VT_WRITE_PIXEL_SHADER)];
        assert!(wait_for_vt_write(true, &writer));
        assert!(!wait_for_vt_write(false, &writer));
        assert!(!wait_for_vt_write(true, &[test_shader("vertex", VT_WRITE_PIXEL_SHADER)]));
        assert!(!wait_for_vt_write(true, &[test_shader("pixel", "0123456789abcdef")]));
    }

    /// The heads' blend-shape map is a first-scene producer: started when the
    /// title creates its pipeline, first in the workers' queue, and its dispatch
    /// waits with the passes over the screen's budget, not the ordinary one.
    #[test]
    fn the_head_blend_shape_map_is_made_at_creation() {
        let head = Pending::new(vec![test_shader("compute", HEAD_BLEND_SHAPE_MAP)], None);
        assert!(head.scene_input && head.screen, "made at creation, with the screen passes' budget");
        let other = Pending::new(vec![test_shader("compute", "0123456789abcdef")], None);
        assert!(!other.scene_input && !other.screen);
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        // Guarded synchronous callers wait for the worker. Complete its
        // simulated claim instead of leaving a nonexistent worker in MAKING.
        let completion = (guard::on() && compute_waits()).then(|| {
            let p = p.clone();
            std::thread::spawn(move || {
                let _ = p.made.set(None);
                wake_waiters();
            })
        });
        let r = ready(&p);
        if let Some(worker) = completion {
            worker.join().unwrap();
        }
        if compute_waits() {
            // A compute pipeline is made on the asking thread (#243,
            // `VICTORY_PIPELINE_COMPUTE_WAIT`, on by default): nothing waits
            // for the next launch.
            assert!(p.made.get().is_some());
            return;
        }
        assert!(r.is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &requested));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &earlier));
        assert!(queue.pop(false, 1).is_none());
    }

    #[test]
    fn pipelines_known_to_take_long_leave_workers_for_the_others() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (long, longer, asked, quick) = (new(), new(), new(), new());
        let mut queue = Queue::new();
        for p in [&long, &longer, &asked] {
            assert_eq!(queue.push_as(p, EARLY, true), Some(true));
        }
        assert_eq!(queue.push_as(&quick, EARLY, false), Some(true));
        // The quick one first, then one long one at a time; one a draw asks
        // for waits for nobody.
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &quick));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &long));
        assert!(queue.pop(false, 1).is_none());
        assert_eq!(queue.push_as(&asked, REQUESTED, true), Some(false));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &asked));
        assert!(!asked.was_slow.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        queue.slow_now -= 1;
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &longer));
        assert!(queue.pop(false, 1).is_none());
    }

    /// Passes over the screen go before all others, and workers of their own
    /// take nothing else.
    #[test]
    fn passes_over_the_screen_go_first() {
        let of = |screen| {
            let mut p = Pending::new(Vec::new(), None);
            p.screen = screen;
            Arc::new(p)
        };
        let (world, screen) = (of(false), of(true));
        let mut queue = Queue::new();
        assert_eq!(queue.push(&world, REQUESTED), Some(true));
        assert_eq!(queue.push(&screen, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(true, 1).unwrap(), &screen));
        assert!(queue.pop(true, 1).is_none());
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &world));
    }

    #[test]
    fn dead_rt_container_matcher_skips_only_rt_passes_and_never_non_rt_skinning() {
        assert_eq!(
            dead_rt_kind(b"..\0CSComputeSkinningRigidVelocity_1c34db0a_Wrapped\0.."),
            Some(DeadRtKind::Skin)
        );
        assert_eq!(
            dead_rt_kind(b"..\0CSComputeSkinningTreeAnimVelocity_a1b2c3d4_Wrapped\0.."),
            Some(DeadRtKind::Skin)
        );
        assert_eq!(
            dead_rt_kind(b"..\0CSComputeSkinningPedSecMotionVelocity_deadbeef_Wrapped\0.."),
            Some(DeadRtKind::Skin)
        );
        assert_eq!(
            dead_rt_kind(b"..\0CSGenerateHairVB_c88a8f19_Wrapped\0.."),
            Some(DeadRtKind::Hair)
        );

        // Non-RT raster/cloth skinning passes must NEVER match.
        assert_eq!(
            dead_rt_kind(b"..\0CS_PedStandardSkinning_3_00aa11bb_Wrapped\0.."),
            None
        );
        assert_eq!(
            dead_rt_kind(b"..\0CS_PosOnlyLodSkinning_01234567_Wrapped\0.."),
            None
        );
        assert_eq!(dead_rt_kind(b"..\0computeclothSkinning\0.."), None);
        assert_eq!(dead_rt_kind(b"..\0PS_PedSkin_0001\0.."), None);

        // BVH trace passes match, while Voxels / Fallback / TemporalResolve NEVER match.
        assert_eq!(
            dead_rt_kind(b"..\0CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed\0.."),
            Some(DeadRtKind::ProbeTraceBvh)
        );
        assert_eq!(
            dead_rt_kind(b"..\0CS_ScreenProbes_TraceRays_Voxels\0.."),
            None
        );
        assert_eq!(
            dead_rt_kind(b"..\0CS_ScreenProbes_TraceRays_Fallback\0.."),
            None
        );
        assert_eq!(
            dead_rt_kind(b"..\0CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped\0.."),
            None
        );
        assert_eq!(
            dead_rt_kind(b"..\0CS_RaytraceVBuffer_ShaderBinning_WithFar\0.."),
            Some(DeadRtKind::RaytraceVBuffer)
        );
        assert_eq!(
            dead_rt_kind(b"..\0CS_RaytraceVBuffer_Voxels_RayBinning\0.."),
            None
        );
        assert_eq!(
            dead_rt_kind(b"..\0CS_RaytraceVBuffer_Fallback\0.."),
            None
        );

        // Primary gather-copy is classified separately (opt-in only).
        assert_eq!(
            dead_rt_kind(b"..\0CS_Primary_GatherCopy_00112233_Wrapped\0.."),
            Some(DeadRtKind::PrimaryGatherCopy)
        );
    }

    #[test]
    fn dead_rt_policy_is_opt_in_independent_and_blocked_when_builder_is_on() {
        use std::ffi::OsStr;
        let s = OsStr::new;

        assert_eq!(
            DeadRtPolicy::from_env(None, None, None),
            DeadRtPolicy {
                skip_dead: false,
                skip_gather_copy: false,
            }
        );
        assert_eq!(
            DeadRtPolicy::from_env(Some(s("0")), Some(s("0")), Some(s("0"))),
            DeadRtPolicy {
                skip_dead: false,
                skip_gather_copy: false,
            }
        );
        assert_eq!(
            DeadRtPolicy::from_env(None, Some(s("1")), None),
            DeadRtPolicy {
                skip_dead: true,
                skip_gather_copy: false,
            }
        );
        assert_eq!(
            DeadRtPolicy::from_env(None, None, Some(s("1"))),
            DeadRtPolicy {
                skip_dead: false,
                skip_gather_copy: true,
            }
        );
        assert_eq!(
            DeadRtPolicy::from_env(Some(s("0")), Some(s("1")), Some(s("1"))),
            DeadRtPolicy {
                skip_dead: true,
                skip_gather_copy: true,
            }
        );
        assert_eq!(
            DeadRtPolicy::from_env(Some(s("1")), Some(s("1")), Some(s("1"))),
            DeadRtPolicy {
                skip_dead: false,
                skip_gather_copy: false,
            }
        );
    }

    #[test]
    fn dead_rt_policy_gates_pending_pipelines_by_stage_and_opt_in() {
        let shader = |stage: &'static str, name: &[u8]| {
            Shader::for_test(stage, "1122334455667788", name.to_vec(), OnceLock::from(None))
        };
        let skip_dead_only = DeadRtPolicy {
            skip_dead: true,
            skip_gather_copy: false,
        };
        let gather_only = DeadRtPolicy {
            skip_dead: false,
            skip_gather_copy: true,
        };
        let default_off = DeadRtPolicy {
            skip_dead: false,
            skip_gather_copy: false,
        };

        let rt_skin = Pending::new_with(
            vec![shader("compute", b"CSComputeSkinningRigidVelocity_1")],
            None,
            skip_dead_only,
        );
        assert!(rt_skin.left_out.is_some());

        let non_compute = Pending::new_with(
            vec![shader("vertex", b"CSComputeSkinningRigidVelocity_1")],
            None,
            skip_dead_only,
        );
        assert_eq!(non_compute.left_out, None);

        let ped_skin = Pending::new_with(
            vec![shader("compute", b"CS_PedStandardSkinning_3")],
            None,
            skip_dead_only,
        );
        assert_eq!(ped_skin.left_out, None);

        let gather_without_opt_in = Pending::new_with(
            vec![shader("compute", b"CS_Primary_GatherCopy_1")],
            None,
            skip_dead_only,
        );
        assert_eq!(gather_without_opt_in.left_out, None);

        let gather_independent = Pending::new_with(
            vec![shader("compute", b"CS_Primary_GatherCopy_1")],
            None,
            gather_only,
        );
        assert!(gather_independent.left_out.is_some());

        let rt_skin_under_gather_only = Pending::new_with(
            vec![shader("compute", b"CSComputeSkinningRigidVelocity_1")],
            None,
            gather_only,
        );
        assert_eq!(rt_skin_under_gather_only.left_out, None);

        let rt_skin_default = Pending::new_with(
            vec![shader("compute", b"CSComputeSkinningRigidVelocity_1")],
            None,
            default_off,
        );
        assert_eq!(rt_skin_default.left_out, None);
    }

    #[test]
    fn ram_tex_deep_pending_compute_flags_and_eviction_guards() {
        // Boxed HostPipeline keeps unbuilt Pending slots compact (16-24 bytes vs ~184+ inline).
        assert!(std::mem::size_of::<OnceLock<Option<Box<HostPipeline>>>>() <= 24);

        let f_rt = compute_flags_for(b"CS_RaytracingResolve_foo");
        assert_ne!(f_rt & FLAG_RT_RESOLVE, 0);
        assert_eq!(dead_rt_from_flags(f_rt), None);

        let f_act = compute_flags_for(b"CS_ScreenProbes_ActivateRays");
        assert_ne!(f_act & FLAG_ACTIVATE_RAYS, 0);

        let f_skin = compute_flags_for(b"CSComputeSkinning_0");
        assert_eq!(dead_rt_from_flags(f_skin), Some(DeadRtKind::Skin));

        let f_bvh = compute_flags_for(b"CS_ScreenProbes_TraceRays_BVH");
        assert_eq!(dead_rt_from_flags(f_bvh), Some(DeadRtKind::ProbeTraceBvh));

        let f_voxel = compute_flags_for(b"CS_ScreenProbes_TraceRays_BVH_Voxels");
        assert_eq!(dead_rt_from_flags(f_voxel), None);

        // `evict_one_early` never touches a pipeline with `used == true` or empty `early_made`.
        let p = Pending::new(Vec::new(), None);
        assert!(!evict_one_early(&p));
        p.used.store(true, Ordering::Release);
        assert!(!evict_one_early(&p));
    }

    #[test]
    fn mode16_four_workers_slow_limit_now_first_oom_retry_and_cache_diet_pins() {
        // BUG #6a: slow_limit scales with actual configured workers (not raw host CPUs)
        // and keeps half of a tight <= 6 worker pool (Mode 16's 6 or 4 workers) free
        // for requested cutscene shaders even when a global profile sets VICTORY_PIPELINE_SLOW=0.
        assert_eq!(slow_limit_for(None, 4), 1);
        assert_eq!(slow_limit_for(None, 6), 1);
        assert_eq!(slow_limit_for(None, 12), 3);
        assert_eq!(slow_limit_for(None, 16), 4);
        assert_eq!(slow_limit_for(None, 2), 1);
        assert_eq!(slow_limit_for(None, 1), 1);
        assert_eq!(slow_limit_for(Some("0"), 4), 2);
        assert_eq!(slow_limit_for(Some("0"), 6), 3);
        assert_eq!(slow_limit_for(Some("0"), 12), usize::MAX);

        // BUG #6b: now_first defaults ON for tight <= 6 worker pools unless overridden.
        assert!(now_first_for(None, 6));
        assert!(now_first_for(None, 4));
        assert!(now_first_for(None, 2));
        assert!(!now_first_for(Some("0"), 6));
        assert!(!now_first_for(Some("0"), 4));
        assert!(!now_first_for(None, 12));
        assert!(now_first_for(Some("1"), 12));

        // BUG #6d: PSO OOM retry defaults ON under VICTORY_VRAM_TIGHT=1 unless "0".
        assert!(oom_retry_for(None, true));
        assert!(!oom_retry_for(None, false));
        assert!(!oom_retry_for(Some("0"), true));
        assert!(oom_retry_for(Some("1"), false));

        // BUG #6c: CACHE_DIET never early-evicts scene_input, screen, or VT writer PSOs.
        let ordinary = Pending::new(vec![test_shader("pixel", "0123456789abcdef")], None);
        assert!(ordinary.allow_early_evict());

        let head = Pending::new(vec![test_shader("compute", HEAD_BLEND_SHAPE_MAP)], None);
        assert!(!head.allow_early_evict(), "scene_input PSO must stay pinned");

        let vt_writer = Pending::new(
            vec![
                test_shader("vertex", "1c03e8fd7afed32d"),
                test_shader("pixel", VT_WRITE_PIXEL_SHADER),
            ],
            None,
        );
        assert!(!vt_writer.allow_early_evict(), "VT_WRITE_PIXEL_SHADER PSO must stay pinned");

        let mut screen = Pending::new(vec![test_shader("pixel", "abcdef0123456789")], None);
        screen.screen = true;
        assert!(!screen.allow_early_evict(), "screen-pass PSO must stay pinned");
    }

    #[test]
    fn robbery_bloom_rt_shadow_skip_matches_exact_set_and_respects_opt_in() {
        let s = std::ffi::OsStr::new;
        // Bitflag layout invariant: FLAG_RT_CORE (1<<6) and FLAG_RT_SHADOW (1<<7)
        // must never collide with each other or with DEAD_RT / RT_RESOLVE / ACTIVATE_RAYS / FLAG_BUILDER (1<<0).
        let dead_rt_bits = DEAD_RT_MASK << DEAD_RT_SHIFT;
        let all_bits = [1u8 << 0, FLAG_RT_RESOLVE, FLAG_ACTIVATE_RAYS, dead_rt_bits, FLAG_RT_CORE, FLAG_RT_SHADOW];
        let mut seen = 0u8;
        for bits in all_bits {
            assert_eq!(seen & bits, 0, "compute_flags bit collision on mask {bits:#x}");
            seen |= bits;
        }
        assert_eq!(FLAG_RT_CORE, 1 << 6);
        assert_eq!(FLAG_RT_SHADOW, 1 << 7);

        // Strictly off when unset (matches rel/v2.3-16gb-tester-1).
        assert!(!rt_shadow_skip_from(None, None, None, false));
        assert!(!rt_shadow_skip_from(None, None, Some(s("0")), false));
        // Enabled by direct switch or master switch, unless explicitly disabled or RT is ON.
        assert!(rt_shadow_skip_from(None, None, Some(s("1")), false));
        assert!(rt_shadow_skip_from(None, None, None, true));
        assert!(!rt_shadow_skip_from(None, None, Some(s("0")), true));
        assert!(!rt_shadow_skip_from(Some(s("1")), None, Some(s("1")), true));
        assert!(!rt_shadow_skip_from(None, Some(s("1")), Some(s("1")), true));

        let shader = |stage: &'static str, name: &[u8]| {
            Shader::for_test(stage, "1122334455667788", name.to_vec(), OnceLock::from(None))
        };
        let off = DeadRtPolicy {
            skip_dead: false,
            skip_gather_copy: false,
        };
        // Live Series S RT-shadow shaders from bench-v22b-tester-{heavy-counts,boat}.log
        // and smxme rt_off_hashes.txt MUST be flagged and skipped only when enabled.
        for name in [
            b"CS_RTDistantShadowTrace32_Tiled_d6296256_Wrapped".as_slice(),
            b"CS_RTDistantShadowTraceTemporalUpsample4X32_Tiled_d6296256_Wrapped",
            b"CS_RTDistantShadowTraceLeakPlug32_Tiled_d6296256_Wrapped",
            b"CS_RTDistantShadowTraceLeakPlugTemporalUpsample4X32_Tiled_d6296256_Wrapped",
            b"CS_RTDistantShadowCopyDepthHalfRes_939a81a3_Wrapped",
            b"CS_RTDistantShadowFinalUpsample_588514d8_Wrapped",
            b"CS_RTShadowTrace32TemporalHQ_Tiled_bfd3b062_Wrapped",
            b"CS_GenerateShadowMasks_RaytracedCheckerboard_fdb70279_Wrapped",
            b"CS_SetRTShadowsIndirectArgs_ff2d820e_Wrapped",
        ] {
            let f = compute_flags_for(name);
            assert_ne!(f & FLAG_RT_SHADOW, 0, "expected FLAG_RT_SHADOW for {:?}", std::str::from_utf8(name));
            let list = vec![shader("compute", name)];
            assert_eq!(left_out_with(&list, off, false), None, "unset must not skip");
            assert!(left_out_with(&list, off, true).is_some(), "opt-in must skip");
        }
        // CS_RTShadowTrace sets both FLAG_RT_CORE and FLAG_RT_SHADOW independently;
        // CS_RaytraceShadows sets FLAG_RT_CORE without FLAG_RT_SHADOW.
        let both = compute_flags_for(b"CS_RTShadowTrace32TemporalHQ_Tiled_bfd3b062_Wrapped");
        assert_ne!(both & FLAG_RT_CORE, 0);
        assert_ne!(both & FLAG_RT_SHADOW, 0);
        let core_only = compute_flags_for(b"CS_RaytraceShadows_Mixed_22f3acbc_Wrapped");
        assert_ne!(core_only & FLAG_RT_CORE, 0);
        assert_eq!(core_only & FLAG_RT_SHADOW, 0);

        // Non-RT shadow masks, CSM, and screen probes must NEVER be matched.
        for keep in [
            b"CS_GenerateShadowMasks_Checkerboard_5e982407_Wrapped".as_slice(),
            b"CS_GenerateShadowMasks_HairOnly_13d14336_Wrapped",
            b"CS_ShadowRenderTiledCascadesAlphaCBPPPC",
            b"CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped",
            b"CS_RaytraceShadows_Mixed_22f3acbc_Wrapped",
            b"CS_IrradianceCache_ShadowTrace_WithFar_ad5ad774_Wrapped",
        ] {
            let f = compute_flags_for(keep);
            assert_eq!(f & FLAG_RT_SHADOW, 0, "must not flag {:?}", std::str::from_utf8(keep));
        }
    }

    #[test]
    fn zero_stutter_cache_diet_eviction_and_prefetch_guards() {
        // Never evict pre-warmed early PSOs during healthy commit headroom.
        assert!(!should_evict_early(1_000, 500, 0, 120_000, false));
        // Under critical commit pressure, still respect 30 s, frame >= 120, and idle queue.
        assert!(!should_evict_early(0, 500, 0, 120_000, true));
        assert!(!should_evict_early(1_000, 119, 0, 120_000, true));
        assert!(!should_evict_early(1_000, 500, 1, 120_000, true));
        assert!(!should_evict_early(1_000, 500, 0, 30_999, true));
        assert!(should_evict_early(1_000, 500, 0, 31_000, true));

        // `should_prefetch` skips early_ready PSOs (already built in `early_made`) and `Role::Scatter`.
        let mut p = Pending::new(Vec::new(), None);
        assert!(should_prefetch(&p));
        p.early_ready.store(true, Ordering::Release);
        assert!(!should_prefetch(&p));
        p.early_ready.store(false, Ordering::Release);
        p.water = crate::pipeline::scatter::Role::Scatter;
        assert!(!should_prefetch(&p));
    }

    #[test]
    fn pso_targeted_condvar_wake_and_idle_zero_spurious_wakes() {
        use std::sync::atomic::AtomicUsize;

        let queue = Arc::new(Mutex::new(Queue::new()));
        let general_cv = Arc::new(Condvar::new());
        let screen_cv = Arc::new(Condvar::new());
        let stop = Arc::new(AtomicBool::new(false));
        let general_wakes = Arc::new(AtomicUsize::new(0));
        let screen_wakes = Arc::new(AtomicUsize::new(0));
        let general_claimed = Arc::new(AtomicUsize::new(0));
        let screen_claimed = Arc::new(AtomicUsize::new(0));
        let hold_screen = Arc::new(AtomicBool::new(false));

        std::thread::scope(|scope| {
            // Spawn 4 general workers and 2 screen-only workers using the exact `next()` wait protocol.
            for screens_only in [false, false, false, false, true, true] {
                let queue = queue.clone();
                let general_cv = general_cv.clone();
                let screen_cv = screen_cv.clone();
                let stop = stop.clone();
                let wakes = if screens_only { screen_wakes.clone() } else { general_wakes.clone() };
                let claimed = if screens_only { screen_claimed.clone() } else { general_claimed.clone() };
                let hold_screen = hold_screen.clone();
                scope.spawn(move || {
                    let mut q = queue.lock().unwrap();
                    loop {
                        if let Some(_p) = q.pop(screens_only, 1) {
                            claimed.fetch_add(1, Ordering::AcqRel);
                            drop(q);
                            while screens_only && hold_screen.load(Ordering::Acquire) {
                                std::thread::yield_now();
                            }
                            q = queue.lock().unwrap();
                            continue;
                        }
                        if stop.load(Ordering::Acquire) {
                            break;
                        }
                        if screens_only {
                            q.screen_waiters += 1;
                            q = screen_cv.wait(q).unwrap();
                            q.screen_waiters -= 1;
                        } else {
                            q.general_waiters += 1;
                            q = general_cv.wait(q).unwrap();
                            q.general_waiters -= 1;
                        }
                        wakes.fetch_add(1, Ordering::AcqRel);
                    }
                });
            }

            // Wait until all 6 workers are parked asleep on their condvars.
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                let q = queue.lock().unwrap();
                if q.general_waiters == 4 && q.screen_waiters == 2 {
                    break;
                }
                drop(q);
                assert!(Instant::now() < deadline, "workers did not park");
                std::thread::yield_now();
            }

            // 1. Steady-state idle (`Pipelines being made = 0`): 0 wakes over 25 ms -> 0.000 ms CPU.
            std::thread::sleep(Duration::from_millis(25));
            assert_eq!(general_wakes.load(Ordering::Acquire), 0);
            assert_eq!(screen_wakes.load(Ordering::Acquire), 0);

            // 2. Push 1 non-screen job: wakes ONLY 1 general worker, 0 screen workers!
            let p_world = Arc::new(Pending::new(Vec::new(), None));
            {
                let mut q = queue.lock().unwrap();
                assert_eq!(q.push_as(&p_world, REQUESTED, false), Some(true));
                q.notify_for_push_on(false, 1, &general_cv, &screen_cv);
            }
            let deadline = Instant::now() + Duration::from_secs(3);
            while general_claimed.load(Ordering::Acquire) < 1 {
                assert!(Instant::now() < deadline, "general worker did not claim non-screen job");
                std::thread::yield_now();
            }
            // Wait for worker to re-park.
            loop {
                let q = queue.lock().unwrap();
                if q.general_waiters == 4 {
                    break;
                }
                drop(q);
                std::thread::yield_now();
            }
            assert_eq!(general_wakes.load(Ordering::Acquire), 1, "expected 1 general wake (no thundering herd)");
            assert_eq!(screen_wakes.load(Ordering::Acquire), 0, "non-screen job must never wake screen workers");

            // 3. Push 1 screen job while screen workers are parked: wakes ONLY 1 screen worker!
            let mut s1 = Pending::new(Vec::new(), None);
            s1.screen = true;
            let s1 = Arc::new(s1);
            {
                let mut q = queue.lock().unwrap();
                assert_eq!(q.push_as(&s1, REQUESTED, false), Some(true));
                q.notify_for_push_on(true, 1, &general_cv, &screen_cv);
            }
            let deadline = Instant::now() + Duration::from_secs(3);
            while screen_claimed.load(Ordering::Acquire) < 1 {
                assert!(Instant::now() < deadline, "screen worker did not claim screen job");
                std::thread::yield_now();
            }
            loop {
                let q = queue.lock().unwrap();
                if q.screen_waiters == 2 {
                    break;
                }
                drop(q);
                std::thread::yield_now();
            }
            assert_eq!(screen_wakes.load(Ordering::Acquire), 1);
            assert_eq!(general_wakes.load(Ordering::Acquire), 1, "screen job with idle screen worker must not wake general workers");

            // 4. Slow-limit gating: when slow_now == slow_lim, pushing a slow EARLY job wakes 0 workers.
            let p_slow = Arc::new(Pending::new(Vec::new(), None));
            {
                let mut q = queue.lock().unwrap();
                q.slow_now = 1;
                assert_eq!(q.push_as(&p_slow, EARLY, true), Some(true));
                q.notify_for_push_on(false, 1, &general_cv, &screen_cv);
            }
            std::thread::sleep(Duration::from_millis(15));
            assert_eq!(general_wakes.load(Ordering::Acquire), 1, "throttled slow job must not spuriously wake workers");
            assert_eq!(general_claimed.load(Ordering::Acquire), 1);
            {
                let mut q = queue.lock().unwrap();
                q.slow_now = 0;
                if !q.slow.is_empty() && q.general_waiters > 0 {
                    general_cv.notify_one();
                }
            }
            let deadline = Instant::now() + Duration::from_secs(3);
            while general_claimed.load(Ordering::Acquire) < 2 {
                assert!(Instant::now() < deadline, "slow job was not claimed after slow slot freed");
                std::thread::yield_now();
            }

            // 5. Fallback: saturate both screen workers, then push a 3rd screen job -> general worker picks it up!
            hold_screen.store(true, Ordering::Release);
            let mut s2 = Pending::new(Vec::new(), None);
            s2.screen = true;
            let mut s3 = Pending::new(Vec::new(), None);
            s3.screen = true;
            let mut s4 = Pending::new(Vec::new(), None);
            s4.screen = true;
            let (s2, s3, s4) = (Arc::new(s2), Arc::new(s3), Arc::new(s4));
            {
                let mut q = queue.lock().unwrap();
                q.push_as(&s2, REQUESTED, false);
                q.notify_for_push_on(true, 1, &general_cv, &screen_cv);
                q.push_as(&s3, REQUESTED, false);
                q.notify_for_push_on(true, 1, &general_cv, &screen_cv);
            }
            let deadline = Instant::now() + Duration::from_secs(3);
            while screen_claimed.load(Ordering::Acquire) < 3 {
                assert!(Instant::now() < deadline, "both screen workers should claim jobs");
                std::thread::yield_now();
            }
            {
                let mut q = queue.lock().unwrap();
                q.push_as(&s4, REQUESTED, false);
                q.notify_for_push_on(true, 1, &general_cv, &screen_cv);
            }
            let deadline = Instant::now() + Duration::from_secs(3);
            while general_claimed.load(Ordering::Acquire) < 3 {
                assert!(Instant::now() < deadline, "general worker should pick up overflow screen job");
                std::thread::yield_now();
            }
            hold_screen.store(false, Ordering::Release);

            // Clean shutdown.
            {
                let _q = queue.lock().unwrap();
                stop.store(true, Ordering::Release);
                general_cv.notify_all();
                screen_cv.notify_all();
            }
        });
    }

    #[test]
    fn wait_once_stamps_all_cold_psos_when_frame_budget_exhausted() {
        let psos: Vec<Pending> = (0..4).map(|_| Pending::new(Vec::new(), None)).collect();
        let budget = Duration::from_millis(33);
        let mut spent = (u64::MAX, Duration::ZERO);

        // Frame 100: PSO #0 reserves the full shared budget; PSOs #1..#3 see
        // budget exhausted AND still get stamped with `waited_frame = 100`.
        assert_eq!(
            reserve_wait_budget(&psos[0], 100, budget, true, true, &mut spent),
            ReserveWait::Wait(budget)
        );
        for p in &psos[1..] {
            assert_eq!(
                reserve_wait_budget(p, 100, budget, true, true, &mut spent),
                ReserveWait::BudgetExhausted
            );
        }
        for p in &psos {
            assert_eq!(p.waited_frame.load(Ordering::Relaxed), 100);
        }

        // Frame 101: ALL 4 PSOs are immediately skipped (0 ms spent on frame 101).
        for p in &psos {
            assert_eq!(
                reserve_wait_budget(p, 101, budget, true, true, &mut spent),
                ReserveWait::SkippedOnce(100)
            );
        }
        // Frame 101's shared budget was untouched!
        assert_eq!(spent.0, 100);

        // A brand-new cold PSO #4 in frame 101 still gets frame 101's full budget.
        let fresh = Pending::new(Vec::new(), None);
        assert_eq!(
            reserve_wait_budget(&fresh, 101, budget, true, true, &mut spent),
            ReserveWait::Wait(budget)
        );
        assert_eq!(fresh.waited_frame.load(Ordering::Relaxed), 101);
        // Same-frame re-bind of PSO #0 in frame 100 when budget remains still allowed.
        let p_same = Pending::new(Vec::new(), None);
        let mut spent2 = (200, Duration::from_millis(10));
        assert_eq!(
            reserve_wait_budget(&p_same, 200, budget, true, false, &mut spent2),
            ReserveWait::Wait(Duration::from_millis(23))
        );
        assert_eq!(
            reserve_wait_budget(&p_same, 200, budget, true, false, &mut spent2),
            ReserveWait::Wait(Duration::from_millis(23))
        );
        assert_eq!(
            reserve_wait_budget(&p_same, 201, budget, true, false, &mut spent2),
            ReserveWait::SkippedOnce(200)
        );
    }
}
