//! A stand-in for the indirect light the title traces rays for.
//!
//! With the ray-tracing structure builder off (`crate::pipeline::builder_runs`)
//! the title's rays find nothing. Its program that resolves the diffuse light
//! of its screen probes (`CS_ScreenProbes_TemporalResolve_*`) then leaves the
//! sky's light outdoors, nothing indoors (walls are black where no lamp or
//! sun reaches) and, in blocks of the picture's tiles, what the probes'
//! memory held. Right after that program the light is raised to an estimate
//! and bounded by a multiple of it.
//!
//! That a stand-in can be put there, and in which of the program's images,
//! is beloooo's find (VIctory-Belobug-AMD, 06031237, 4f45ab88, cd9f78ce,
//! GPL-3.0-or-later), which puts a constant there, shaded in creases from the
//! scene's depth. The estimate here is worked out from the frame instead, so
//! it follows the hour, the room and its lamps by itself: the light the
//! visible surfaces send out (the title keeps it for its own screen traces:
//! `CS_CacheScreenSpaceRadiance`, the frame before) is averaged in 64x36
//! cells, and every point gets the mean of the cells weighted by the share of
//! its surroundings they cover, as a directional value (first-order harmonics
//! at 160x90 points, taken between them by depth).
//!
//! What it assumes: what is not on screen sends out what is (with a slow
//! mean of the last seconds, so that turning into a dark corner is not black
//! at once). No occlusion but the creases'.
//!
//! `VICTORY_AMBIENT`:
//! - unset or `0`/`off`: the title's own output.
//! - a number: that share of the estimate (1: all of it).
//! - `constant:<level>`: the constant, as beloooo's fork has it.
//!
//! `VICTORY_PROBE_NEUTRAL=<level>` replaces diffuse screen-probe light with
//! neutral irradiance (positive finite, capped at 2; unset/0: unchanged).
//! This opt-in workaround removes stale flashing colour and valid indirect
//! colour alike. It follows only direct, nonempty diffuse resolves, requires
//! the existing stand-in to be enabled, and does not read depth or UI pixels.
//!
//! `VICTORY_AMBIENT_SHADE=<strength>,<radius in metres>` sets the creases.
//! `VICTORY_AMBIENT_ONCE=1`: one bounce of the title's own light, without the
//! stand-in's light coming back to it ([`once`]).
//!
//! The air of a room is lit by the same probes: without rays they hold the
//! sky's light indoors too, a brown veil at sunset. `VICTORY_AMBIENT_AIR`
//! bounds what the air scatters by a multiple of the light around.
//!
//! Reflections are traced too, at half the picture's size: rays the
//! title's screen-space march resolves (`CS_ResolveScreenSpace`) take the
//! light seen on screen; the others go to the structures, find nothing, and
//! `CS_RayMiss` gives each the sky's light from the sky's cube maps (in a
//! cutscene frame, capture haze2: 10 to 30 against 0.01 to 0.1 for the room
//! the eyes and floors are in, and blue). `VICTORY_AMBIENT_SPECULAR` puts in,
//! right after that program, the same estimate taken along the reflected
//! direction ([`Role::Miss`]); the screen-space resolve that comes next
//! still writes what it found over it.
//!
//! Opt-in `r5/reflect-v2` reflection & atmosphere controls (all off by default;
//! unset preserves the exact `rel/v2.2-tester` path):
//! - `VICTORY_AMBIENT_FAST=1`: 64-thread `groupshared`-tiled `gather` (exact
//!   equivalence to the 16-thread untiled loop), reuses `Role::Resolve`'s
//!   per-frame `points[]` in `Role::Miss` (eliminating redundant `place+gather`
//!   dispatches), skips dead `u31` UAV reads when `sky == 0`, and invalidates
//!   `State::last_depth_state` after `Role::Miss` depth transitions.
//! - `VICTORY_REFLECT_MISS_SEED=1` (or `opaque`): seeds `u31` with the
//!   directional room-light estimate (`sky = 0`) in place of skipped opaque /
//!   alpha `CS_RayMiss` dispatches before `CS_ResolveScreenSpace` writes SSR
//!   hits.
//! - `VICTORY_AMBIENT_SPECULAR=<share>[,<sky>[,<cap>]]`: optional 3rd `<cap>`
//!   (default `1.0` when omitted) caps `CS_RayMiss` sky luminance to
//!   `<cap> * room_luma` instead of `1.0 * room_luma`.
//! - `VICTORY_AMBIENT_HOLD=<0..0.9>`: holds the room slow mean higher and
//!   darkens 4x slower when lamps leave view (Darner `671677d`, Darner contributors).
//! - `VICTORY_AMBIENT_GUARD=1`: guards ambient & mirror passes on GPU readiness
//!   flags (`cells[CELLS].a`, `points[POINTS_READY].x`) instead of CPU atomics
//!   (Darner PR #139 `a080db6`, hamb).
//! - `VICTORY_AMBIENT_ALPHA=<multiple>`: bounds `CS_SpatialFilterAlpha`
//!   (indoor particles/dust/transparents) by a multiple of room light (Darner
//!   `d3c4b78`, hingeowl / VIctory-xmem `e5a00326`, lobomfz).

use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host};

/// Programs of the title the stand-in follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// Resolves the diffuse light.
    Resolve,
    /// Keeps the light visible surfaces send out.
    Radiance,
    /// Adds the lamps' light to what the air scatters (the last program
    /// that writes that volume before it is summed up along the view).
    Air,
    /// Filters the light transparent surfaces and particles get, a volume
    /// before the eye (`CS_SpatialFilterAlpha`; `VICTORY_AMBIENT_ALPHA` /
    /// `VICTORY_INDOOR_BLOOM_FIX`).
    Alpha,
    /// Writes the title's glossy opaque reflections history
    /// (`CS_TemporalResolve2_Opaque*` / `CS_TemporalResolveOpaque*`;
    /// `VICTORY_AMBIENT_REFLECT` / `VICTORY_INDOOR_BLOOM_FIX`).
    Reflect,
    /// Gives the reflection rays that found nothing the sky's light
    /// (`CS_RayMiss`, not `CS_RayMiss_Volumetrics` nor the screen probes').
    Miss,
}

/// The program's part in this, by its name in the container.
pub(crate) fn role(container: &[u8]) -> Option<Role> {
    role_with_opts(container, alpha() > 0.0, reflect_cap() > 0.0)
}

#[cfg(test)]
fn role_with_alpha(container: &[u8], alpha_on: bool) -> Option<Role> {
    role_with_opts(container, alpha_on, false)
}

fn role_with_opts(container: &[u8], alpha_on: bool, reflect_on: bool) -> Option<Role> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    if has(b"CS_ScreenProbes_TemporalResolve") {
        Some(Role::Resolve)
    } else if has(b"CS_CacheScreenSpaceRadiance") {
        Some(Role::Radiance)
    } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
        Some(Role::Air)
    } else if alpha_on && has(b"CS_SpatialFilterAlpha") {
        Some(Role::Alpha)
    } else if reflect_on
        && (has(b"CS_TemporalResolve2_Opaque") || has(b"CS_TemporalResolveOpaque"))
    {
        Some(Role::Reflect)
    } else if is_miss(container) {
        Some(Role::Miss)
    } else {
        None
    }
}

/// `CS_RayMiss_` and the eight hex digits of a variant's hash.
fn is_miss(container: &[u8]) -> bool {
    const NAME: &[u8] = b"CS_RayMiss_";
    container.windows(NAME.len() + 9).any(|w| {
        w.starts_with(NAME) && w[NAME.len()..NAME.len() + 8].iter().all(u8::is_ascii_hexdigit) && w[NAME.len() + 8] == b'_'
    })
}

/// Where the resolve writes the diffuse light (R9G9B9E5 as 32-bit integers)
/// and reads the scene's depth, and where the other writes the light of
/// visible surfaces: root parameter and place in its table, in dwords.
pub(crate) const LIGHT: (u8, u32) = (1, 176);
pub(crate) const DEPTH: (u8, u32) = (0, 464);
pub(crate) const RADIANCE: (u8, u32) = (1, 16);
/// Where the light the air scatters is.
pub(crate) const AIR: (u8, u32) = (1, 32);
/// Where `CS_SpatialFilterAlpha` writes the light of transparent surfaces and
/// particles (a 3D volume of `R11G11B10_FLOAT`).
pub(crate) const ALPHA: (u8, u32) = (1, 24);
/// Where `CS_TemporalResolve2_Opaque_FrameStatistics` (`71883e40620a567a`)
/// writes the opaque glossy reflection outputs (verified from GFX10
/// disassembly: `s[72:73]+0x240` packed `R9G9B9E5` in `R32_UINT`, and
/// `s[72:73]+0x200` float `R11G11B10_FLOAT`).
pub(crate) const REFLECT_PACKED: (u8, u32) = (1, 144);
pub(crate) const REFLECT_FLOAT: (u8, u32) = (1, 128);
/// Where the miss program writes the reflected light (R11G11B10, half the
/// picture's size) and where it reads the depth it is given (a 32-bit depth
/// of the picture's size).
pub(crate) const MISS_LIGHT: (u8, u32) = (1, 104);
pub(crate) const MISS_DEPTH: (u8, u32) = (0, 1000);
/// The miss program's first root constant: which surfaces its rays are of.
pub(crate) const MISS_OPAQUE: u32 = 0;
pub(crate) const MISS_ALPHA: u32 = 1;
pub(crate) const MISS_WATER: u32 = 2;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Set {
    Off,
    Estimate(f32),
    Constant(f32),
}

fn parse(set: &str) -> Set {
    let set = set.trim();
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    match set.strip_prefix("constant:") {
        Some(level) => number(level).map_or(Set::Off, Set::Constant),
        None => number(set).map_or(Set::Off, Set::Estimate),
    }
}

fn set() -> Set {
    static SET: OnceLock<Set> = OnceLock::new();
    *SET.get_or_init(|| parse(&std::env::var("VICTORY_AMBIENT").unwrap_or_default()))
}

/// Whether a stand-in is on (for the diffuse light or for reflections):
/// set, and the title's rays find nothing.
pub(crate) fn on() -> bool {
    #[cfg(windows)]
    let rays = crate::pipeline::rays_found();
    #[cfg(not(windows))]
    let rays = false;
    (set() != Set::Off || specular().is_some()) && !rays
}

/// `VICTORY_AMBIENT_SPECULAR=<share>[,<sky>[,<cap>]]`: reflections whose rays
/// found nothing take `share` of the estimate along the reflected direction
/// instead of the sky's light; `sky` (0 to 1, 0 if not given) of them stays
/// the title's sky, made no brighter than `cap` times the estimate (`cap`
/// defaults to 1.0 when omitted, matching `rel/v2.2-tester`). Unset or 0:
/// the title's sky.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Specular {
    share: f32,
    sky: f32,
    cap: f32,
}

fn parse_specular(set: &str) -> Option<Specular> {
    let mut parts = set.split(',').map(|t| t.trim().parse::<f32>().ok().filter(|v| v.is_finite()));
    let share = parts.next().flatten().filter(|v| *v > 0.0)?;
    let sky = parts.next().flatten().map_or(0.0, |v| v.clamp(0.0, 1.0));
    let cap = parts
        .next()
        .flatten()
        .filter(|v| *v > 0.0)
        .map_or(1.0, |v| v.clamp(0.1, 8.0));
    Some(Specular { share, sky, cap })
}

fn specular() -> Option<Specular> {
    static SET: OnceLock<Option<Specular>> = OnceLock::new();
    *SET.get_or_init(|| parse_specular(&std::env::var("VICTORY_AMBIENT_SPECULAR").unwrap_or_default()))
}

/// Master opt-in switch (`VICTORY_INDOOR_BLOOM_FIX=1`, off by default; auto-off
/// when `VICTORY_BVH_BUILDER=1` or `VICTORY_HW_RT=1`): zero-shader-cache-bump,
/// zero-hitch cure for blinding pure-white indoor bloom/glow in RT-OFF scenes
/// (e.g. store robbery "CASH HERE"):
/// - Skips the 34 unoccluded RT traced-shadow compute shaders (`VICTORY_RT_SHADOW_SKIP`),
/// - Breaks diffuse ambient positive feedback (`VICTORY_AMBIENT_ONCE=1`), caps
///   directional SH & unoccluded screen-probe sky leaks (`INDOOR_BLOOM_CAP`,
///   `VICTORY_AMBIENT_MOST=1.5`), stabilizes slow room mean (`VICTORY_AMBIENT_HOLD=0.5`),
///   guards GPU readiness (`VICTORY_AMBIENT_GUARD=1`), caps near indoor fog
///   (`VICTORY_AMBIENT_AIR_ROOM=1`) and `CS_SpatialFilterAlpha` (`VICTORY_AMBIENT_ALPHA=1`),
/// - Speeds up `gather` with 64-thread `groupshared` tiling (`VICTORY_AMBIENT_FAST=1`),
/// - Wipes stale half-res reflection `u31` in-heap with 0 `SetDescriptorHeaps`
///   (`VICTORY_REFLECT_FAST_CLEAR=zero`), and clamps runaway `CS_UpdateHistory`
///   specular reflection spikes (`VICTORY_AMBIENT_REFLECT=3`).
pub(crate) fn indoor_bloom_fix() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = indoor_bloom_fix_from(
            std::env::var_os("VICTORY_INDOOR_BLOOM_FIX").as_deref(),
            std::env::var_os("VICTORY_BVH_BUILDER").as_deref(),
            std::env::var_os("VICTORY_HW_RT").as_deref(),
        );
        if on {
            tracing::info!(
                "indoor white-bloom & RT-OFF reflection/shadow fix enabled (VICTORY_INDOOR_BLOOM_FIX=1)"
            );
        }
        on
    })
}

fn indoor_bloom_fix_from(
    fix: Option<&std::ffi::OsStr>,
    builder: Option<&std::ffi::OsStr>,
    hw_rt: Option<&std::ffi::OsStr>,
) -> bool {
    let rt_on = builder.is_some_and(|v| v == "1") || hw_rt.is_some_and(|v| v == "1");
    !rt_on && fix.is_some_and(|v| v == "1")
}

fn opt_bool(raw: Option<&std::ffi::OsStr>, default_on: bool) -> bool {
    match raw.and_then(|v| v.to_str()).map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        Some(v) if v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => false,
        _ => default_on,
    }
}

fn opt_pos_f32(raw: Option<&str>, default_val: f32, max_val: f32) -> f32 {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => default_val,
        Some(v) if v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => 0.0,
        Some(v) => v
            .parse::<f32>()
            .ok()
            .filter(|x| x.is_finite() && *x > 0.0)
            .map_or(default_val, |x| x.min(max_val)),
    }
}

/// `VICTORY_AMBIENT_FAST=1` (off when unset; `1` under `VICTORY_INDOOR_BLOOM_FIX=1`
/// unless explicitly `0`): 64-thread `[numthreads(8,8,1)]` `groupshared`-tiled
/// `gather` (~0.5 ms/f faster GPU, exact `< 2e-4` equivalence), reuses
/// `Role::Resolve`'s per-frame `points` in `Role::Miss`, skips dead `u31` UAV
/// reads when `sky == 0`, and invalidates `State::last_depth_state` after
/// ambient depth transitions.
pub(crate) fn fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_bool(std::env::var_os("VICTORY_AMBIENT_FAST").as_deref(), indoor_bloom_fix());
        if on {
            tracing::info!("fast tiled ambient gather and point reuse enabled (VICTORY_AMBIENT_FAST=1)");
        }
        on
    })
}

/// `VICTORY_REFLECT_MISS_SEED` (off by default): when `CS_RayMiss` for
/// opaque/alpha surfaces is left out (`!VICTORY_RAYMISS_KEEP`), seed `u31`
/// with the directional room-light estimate (`constant = 0.0`, no sky blend)
/// before `CS_ResolveScreenSpace` overwrites SSR hits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MissSeed {
    Off,
    All,
    OpaqueOnly,
}

pub(crate) fn reflect_miss_seed() -> MissSeed {
    static MODE: OnceLock<MissSeed> = OnceLock::new();
    *MODE.get_or_init(|| reflect_miss_seed_for(std::env::var_os("VICTORY_REFLECT_MISS_SEED").as_deref()))
}

fn reflect_miss_seed_for(env: Option<&std::ffi::OsStr>) -> MissSeed {
    match env.and_then(|v| v.to_str()).map(str::trim) {
        Some("1") => MissSeed::All,
        Some(v) if v.eq_ignore_ascii_case("opaque") => MissSeed::OpaqueOnly,
        _ => MissSeed::Off,
    }
}

pub(crate) fn miss_seed_covers(mode: MissSeed, layer: u32) -> bool {
    match mode {
        MissSeed::Off => false,
        MissSeed::All => matches!(layer, MISS_OPAQUE | MISS_ALPHA),
        MissSeed::OpaqueOnly => layer == MISS_OPAQUE,
    }
}

/// `(share, constant, cap)` for `Role::Miss`. When `force_zero_sky` is true
/// (`VICTORY_REFLECT_MISS_SEED`, where `CS_RayMiss` did not run), `constant`
/// is forced to `0.0` so stale previous-frame bytes in `u31` are overwritten
/// outright rather than blended.
fn miss_params(specular: Option<Specular>, force_zero_sky: bool) -> Option<(f32, f32, f32)> {
    let Specular { share, sky, cap } = specular?;
    Some((share, if force_zero_sky { 0.0 } else { sky }, cap))
}

/// `VICTORY_AMBIENT_GUARD=1` (off when unset; `1` under `VICTORY_INDOOR_BLOOM_FIX=1`
/// unless explicitly `0`): guards ambient and mirror lighting on GPU readiness
/// flags (`cells[CELLS].a`, `points[POINTS_READY].x`) instead of CPU atomics
/// (Darner PR #139 `a080db6`, hamb, GPL-3.0-or-later).
pub(crate) fn guard() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_bool(std::env::var_os("VICTORY_AMBIENT_GUARD").as_deref(), indoor_bloom_fix());
        if on {
            tracing::info!("ambient lighting guarded on GPU readiness (VICTORY_AMBIENT_GUARD=1)");
        }
        on
    })
}

/// `VICTORY_AMBIENT_AIR_ROOM=1` (off when unset; `1` under `VICTORY_INDOOR_BLOOM_FIX=1`
/// unless explicitly `0`): caps near indoor volumetric fog in `clear_air` to
/// `min(room_luma, seen_luma)` instead of `room_luma` alone (Darner PR #18
/// `e9a1a77`, Jesper-A / dheerajc8073, GPL-3.0-or-later).
fn air_room() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_bool(std::env::var_os("VICTORY_AMBIENT_AIR_ROOM").as_deref(), indoor_bloom_fix());
        if on {
            tracing::info!("indoor near-air room cap enabled (VICTORY_AMBIENT_AIR_ROOM=1)");
        }
        on
    })
}

/// `VICTORY_AMBIENT_HOLD=<0..0.9>` (off when unset; `0.5` under
/// `VICTORY_INDOOR_BLOOM_FIX=1` unless explicitly `0`): weights slow room mean
/// higher and darkens 4x slower when bright lights rotate out of view
/// (Darner `671677d`, Darner contributors, GPL-3.0-or-later).
fn hold() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let def = if indoor_bloom_fix() { 0.5 } else { 0.0 };
        let share = opt_pos_f32(std::env::var("VICTORY_AMBIENT_HOLD").ok().as_deref(), def, 0.9);
        if share > 0.0 {
            tracing::info!(share, "the stand-in holds the room's light (VICTORY_AMBIENT_HOLD)");
        }
        share
    })
}

/// `VICTORY_AMBIENT_ALPHA=<multiple>` (off when unset; `1.0` under
/// `VICTORY_INDOOR_BLOOM_FIX=1` unless explicitly `0`): bounds
/// `CS_SpatialFilterAlpha` (3D indoor transparent/dust/particle light volume
/// at `(1, 24)`) by a multiple of local room light (Darner PR #94 `d3c4b78`,
/// hingeowl / VIctory-xmem `e5a00326`, GPL-3.0-or-later).
fn alpha() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let def = if indoor_bloom_fix() { 1.0 } else { 0.0 };
        let val = opt_pos_f32(std::env::var("VICTORY_AMBIENT_ALPHA").ok().as_deref(), def, 16.0);
        if val > 0.0 {
            tracing::info!(val, "bounding transparent/particle volume light (VICTORY_AMBIENT_ALPHA)");
        }
        val
    })
}

/// `VICTORY_AMBIENT_REFLECT=<multiple>` (off when unset; `3.0` under
/// `VICTORY_INDOOR_BLOOM_FIX=1` unless explicitly `0`): scrubs NaN/Inf and
/// clamps runaway specular reflection spikes written by
/// `CS_TemporalResolve2_Opaque*` / `CS_TemporalResolveOpaque*` (`Role::Reflect`,
/// `(1, 144)` packed `R9G9B9E5` in `R32_UINT` and `(1, 128)` `R11G11B10_FLOAT`)
/// to a multiple of local/room radiance while keeping normal reflections intact.
fn reflect_cap() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let def = if indoor_bloom_fix() { 3.0 } else { 0.0 };
        opt_pos_f32(std::env::var("VICTORY_AMBIENT_REFLECT").ok().as_deref(), def, 16.0)
    })
}

/// `VICTORY_AMBIENT_MOST=<multiple>` (default `4.0` when unset; `1.5` under
/// `VICTORY_INDOOR_BLOOM_FIX=1` unless explicitly overridden): ceiling on the
/// title's `CS_ScreenProbes_TemporalResolve` leftover (`was`) relative to the
/// stand-in estimate (`found`).
fn most() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        most_from(std::env::var("VICTORY_AMBIENT_MOST").ok().as_deref(), indoor_bloom_fix())
    })
}

fn most_from(raw: Option<&str>, indoor_bloom_fix: bool) -> f32 {
    let def = if indoor_bloom_fix { 1.5 } else { 4.0 };
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => def,
        Some(v) => v
            .parse::<f32>()
            .ok()
            .filter(|x| x.is_finite() && *x >= 0.0)
            .map_or(def, |x| x.min(16.0)),
    }
}

#[cfg(test)]
fn fast_for(env: Option<&std::ffi::OsStr>) -> bool {
    opt_bool(env, false)
}

#[cfg(test)]
fn guard_for(env: Option<&std::ffi::OsStr>) -> bool {
    opt_bool(env, false)
}

#[cfg(test)]
fn air_room_for(env: Option<&std::ffi::OsStr>) -> bool {
    opt_bool(env, false)
}

#[cfg(test)]
fn parse_hold(set: Option<&str>) -> f32 {
    opt_pos_f32(set, 0.0, 0.9)
}

#[cfg(test)]
fn alpha_from(set: &str) -> f32 {
    opt_pos_f32(Some(set), 0.0, 16.0)
}
/// `VICTORY_AMBIENT_ONCE=1`: the estimate is one bounce of the light the
/// title's own lighting put there, not of the stand-in's too.
///
/// The light the visible surfaces send out (the estimate's source) is that of
/// the frame before, which the stand-in had raised: its own light comes back
/// to it, reflected. With a share `level` of what surfaces send out, and
/// surfaces sending out a share `a` of the light they get (`e` their own),
/// the light settles at `level * e / (1 - level * a)` instead of
/// `level * (a * l + e)`: at 0.8 and walls that send out 0.6, 1.9 times
/// one bounce, more near pale surfaces and lamps (the overexposed rooms).
/// With this switch the raise notes, at the 25 places of each cell that the
/// next keep reads, which share of the light there is the title's own; the
/// keep counts each place's light by that share. Light that is the
/// surface's own (lamps) is counted down as well where the stand-in raised
/// it: shortcut, no albedo to tell the two apart.
fn once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| opt_bool(std::env::var_os("VICTORY_AMBIENT_ONCE").as_deref(), indoor_bloom_fix()))
}

/// The most the air scatters, as a multiple of the light around
/// (`VICTORY_AMBIENT_AIR=<multiple>`; unset or 0: what the title has).
fn air() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_AIR").unwrap_or_default();
        set.trim().parse().ok().filter(|v: &f32| v.is_finite() && *v > 0.0).unwrap_or(0.0)
    })
}

/// Opt-in chromatic probe-garbage scrub (`VICTORY_AMBIENT_CHROMA_SCRUB=1`; off
/// by default): drops acid-green and electric-cyan spikes left by unbuilt or
/// stale screen probes on thin foliage edges while preserving neutral daylight,
/// blue sky, coastal/deep water tones, warm lighting, and natural foliage
/// bounce.
fn chroma_scrub() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| chroma_scrub_for(std::env::var_os("VICTORY_AMBIENT_CHROMA_SCRUB").as_deref()))
}

fn chroma_scrub_for(env: Option<&std::ffi::OsStr>) -> bool {
    env.is_some_and(|v| v == "1")
}

/// Which colours of what the probes' memory held are taken as garbage and
/// dropped (`VICTORY_AMBIENT_FILTER`): `0` none; `1` (unset) magenta and deep
/// blue, as before; `2` neon green too (`green > 1.8 * max(r, b) && g > 0.05`,
/// targeting surfaces lit mostly by probes such as vehicles and glass drawn
/// flat green). Ported from FoxHound `9255946` (`readmet3xt-lab`, after
/// `VIctory-xmem` `5a60834` by `lobomfz`, GPL-3.0-or-later).
fn ambient_filter() -> u32 {
    static SET: OnceLock<u32> = OnceLock::new();
    *SET.get_or_init(|| {
        let kinds = parse_ambient_filter(std::env::var("VICTORY_AMBIENT_FILTER").ok().as_deref());
        if std::env::var_os("VICTORY_AMBIENT_FILTER").is_some() {
            tracing::info!(
                kinds,
                "probe colours taken as garbage: 0 none, 1 magenta and deep blue, 2 neon green too (VICTORY_AMBIENT_FILTER)"
            );
        }
        kinds
    })
}

fn parse_ambient_filter(raw: Option<&str>) -> u32 {
    raw.and_then(|v| v.trim().parse::<u32>().ok()).filter(|&v| v <= 2).unwrap_or(1)
}

/// Encodes `chroma_scrub` and `ambient_filter` into `words[12]` of `SOURCE`
/// without changing the root signature:
/// - bit 0 (`1`): `VICTORY_AMBIENT_CHROMA_SCRUB=1` (acid-green `>2.5x`, cyan `<0.35x`)
/// - bit 1 (`2`): `VICTORY_AMBIENT_FILTER=2` (neon-green `>1.8x` probe garbage)
/// - bit 2 (`4`): `VICTORY_AMBIENT_FILTER=0` (disable default magenta/deep-blue drop)
/// Unset defaults produce `0` (exact legacy path).
fn probe_filter_flags(chroma: bool, filter: u32) -> u32 {
    let mut flags = u32::from(chroma);
    if filter >= 2 {
        flags |= 2;
    } else if filter == 0 {
        flags |= 4;
    }
    flags
}

/// Strength and radius of the creases' shade.
fn shade() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| {
        let mut shade = [1.0, 0.6];
        let set = std::env::var("VICTORY_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        shade
    })
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=13, b0), DescriptorTable(SRV(t0, flags=DESCRIPTORS_VOLATILE)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2)"
#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define PX 160
#define PY 90
#define POINTS_READY (PX * PY * 3)
cbuffer Set : register(b0) {
    float level; float constant; float strength; float radius;
    float near; float tan_y; uint width; uint height;
    float follow; float most; float air; float once;
    uint chroma_scrub;
};
Texture2D<float> depth : register(t0);
// Cells: the light they send out (then, at CELLS, the slow mean), from
// CELLS + 1 on where they are, from SHARES on the share of the title's own
// light at each of the 25 places of a cell the keep reads (x; y: written).
#define SHARES (2 * CELLS + 1)
RWStructuredBuffer<float4> cells : register(u1);
// Three a point: red, green and blue, each a mean and a direction.
RWStructuredBuffer<float4> points : register(u2);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
#ifdef HOLD
static const float MEAN_SHARE = HOLD;
#else
static const float MEAN_SHARE = 0.2;
#endif

// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = min(near / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}

#ifdef KEEP
RWTexture2D<float3> radiance : register(u0);
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    radiance.GetDimensions(w, h);
    float3 sum = 0;
    for (uint y = 0; y < 5; y++) for (uint x = 0; x < 5; x++) {
        uint2 p = uint2((float2(at.xy) + (float2(x, y) + 0.5) / 5.0) * float2(w, h) / float2(CX, CY));
        float3 c = max(radiance[p], 0.0);
        c = any(isnan(c)) || any(isinf(c)) ? 0.0 : c;
        // Lamps and glints count, but not for everything.
        c /= max(1.0, dot(c, LUMA) / 20.0);
        // Not the stand-in's own light, reflected (`once`).
        float4 share = cells[SHARES + (at.y * CX + at.x) * 25 + y * 5 + x];
        sum += once > 0.0 && share.y > 0.0 ? c * saturate(share.x) : c;
    }
    cells[at.y * CX + at.x] = float4(sum / 25.0, 1.0);
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void mean() {
    float3 sum = 0;
    for (uint i = 0; i < CELLS; i++) sum += cells[i].rgb;
    float4 was = cells[CELLS];
    float3 now = sum / CELLS;
#ifdef HOLD
    float rate = dot(now, LUMA) < dot(was.rgb, LUMA) ? follow * 0.25 : follow;
    cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, rate) : now, 1.0);
#else
    cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, follow) : now, 1.0);
#endif
}
#endif

#ifdef PLACE
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), size);
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, p.z * p.z);
}
#endif

#ifdef GATHER
#ifdef AMBIENT_FAST
groupshared float4 tile_pos[64];
groupshared float3 tile_lit[64];
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void gather(uint3 at : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    bool active = at.x < PX && at.y < PY;
#ifdef AMBIENT_GUARD
    // Keep GroupMemoryBarrierWithGroupSync in statically uniform control flow (FXC X3663).
    if (cells[CELLS].a == 0.0) active = false;
#endif
    float2 size = float2(width, height);
    uint2 clamped_at = min(at.xy, uint2(PX - 1, PY - 1));
    float3 p = seen(int2((float2(clamped_at) + 0.5) * size / float2(PX, PY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    uint lid = gtid.y * 8 + gtid.x;
    for (uint base = 0; base < CELLS; base += 64) {
        uint idx = base + lid;
        tile_pos[lid] = cells[CELLS + 1 + idx];
        tile_lit[lid] = cells[idx].rgb;
        GroupMemoryBarrierWithGroupSync();
        if (active) {
            for (uint k = 0; k < 64; k++) {
                float4 c = tile_pos[k];
                float3 L = tile_lit[k];
                float3 d = c.xyz - p;
                float dd = dot(d, d);
                float w = c.w / (dd + r2);
                float3 dir = d * rsqrt(dd + 0.25 * r2);
                whole += w;
                toward += w * dir;
                light += w * L;
                red += w * L.r * dir;
                green += w * L.g * dir;
                blue += w * L.b * dir;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (active) {
        whole = max(whole, 1e-6);
        light /= whole;
        toward /= whole;
        uint at0 = (at.y * PX + at.x) * 3;
        points[at0] = float4(red / whole - light.r * toward, light.r);
        points[at0 + 1] = float4(green / whole - light.g * toward, light.g);
        points[at0 + 2] = float4(blue / whole - light.b * toward, light.b);
#ifdef AMBIENT_GUARD
        if (at.x == 0 && at.y == 0) points[POINTS_READY] = float4(1.0, 0.0, 0.0, 0.0);
#endif
    }
}
#else
[RootSignature(RS)]
[numthreads(8, 2, 1)]
void gather(uint3 at : SV_DispatchThreadID) {
#ifdef AMBIENT_GUARD
    // The CPU can record a keep ahead of a gather that executes first.
    if (cells[CELLS].a == 0.0) return;
#endif
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(PX, PY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    for (uint i = 0; i < CELLS; i++) {
        float4 c = cells[CELLS + 1 + i];
        float3 L = cells[i].rgb;
        float3 d = c.xyz - p;
        float dd = dot(d, d);
        float w = c.w / (dd + r2);
        float3 dir = d / sqrt(dd + 0.25 * r2);
        whole += w;
        toward += w * dir;
        light += w * L;
        red += w * L.r * dir;
        green += w * L.g * dir;
        blue += w * L.b * dir;
    }
    whole = max(whole, 1e-6);
    light /= whole;
    toward /= whole;
    uint at0 = (at.y * PX + at.x) * 3;
    points[at0] = float4(red / whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green / whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue / whole - light.b * toward, light.b);
#ifdef AMBIENT_GUARD
    if (at.x == 0 && at.y == 0) points[POINTS_READY] = float4(1.0, 0.0, 0.0, 0.0);
#endif
}
#endif
#endif

#ifdef AIR
RWTexture3D<float3> scattered : register(u0);
// No more than a multiple of the light around: of the room as the last
// seconds showed it, and of the surface seen in this direction (towards a
// window the air outside may be as bright as the sky is).
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
#ifdef AMBIENT_GUARD
    float4 room = cells[CELLS];
    if (room.a == 0.0) return;
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 seen_there = room.rgb;
    if (points[POINTS_READY].x > 0.0) {
        seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    }
    float far = float(at.z) / float(d);
#ifdef AMBIENT_AIR_ROOM
    float seen_luma = max(dot(seen_there, LUMA), 0.0);
    float room_luma = min(max(dot(room.rgb, LUMA), 0.0), seen_luma);
    float cap = air * lerp(room_luma, seen_luma, far);
#else
    float cap = air * lerp(dot(room.rgb, LUMA), dot(seen_there, LUMA), far);
#endif
#else
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    float far = float(at.z) / float(d);
#ifdef AMBIENT_AIR_ROOM
    float seen_luma = max(dot(seen_there, LUMA), 0.0);
    float room_luma = min(max(dot(cells[CELLS].rgb, LUMA), 0.0), seen_luma);
    float cap = air * lerp(room_luma, seen_luma, far);
#else
    float cap = air * lerp(dot(cells[CELLS].rgb, LUMA), dot(seen_there, LUMA), far);
#endif
#endif
    float3 c = scattered[at];
    if (any(isnan(c)) || any(isinf(c))) { scattered[at] = 0.0; return; }
    float has = dot(max(c, 0.0), LUMA);
    if (has > cap) scattered[at] = c * (cap / has);
}
#endif

#ifdef REFLECT
RWTexture2D<float3> reflected : register(u0);
// Each texel of the reflections' image (half the picture's size): the light
// the points around send along the reflected direction, as `raise` takes it
// along the normal; `level` is the share, `constant` the share of the
// title's sky kept, made no brighter than that.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void reflect_light(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
#ifdef AMBIENT_GUARD
    if (cells[CELLS].a == 0.0 || points[POINTS_READY].x == 0.0) return;
#endif
    float2 size = float2(width, height);
    int2 p = int2((float2(at.xy) + 0.5) * size / float2(w, h));
    float3 c = seen(p, size);
    // Nothing is reflected by the sky.
    if (c.z >= 999.0) return;
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    float3 v = normalize(c);
    float3 ray = v - 2.0 * dot(v, n) * n;
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float wgt = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += wgt * points[at0];
        sg += wgt * points[at0 + 1];
        sb += wgt * points[at0 + 2];
        sum += wgt;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    // Radiance from the first moments: three times the direction's share
    // for an even spread of directions, a little less for a smooth image.
    float3 found = all + 2.0 * float3(dot(sr.xyz, ray), dot(sg.xyz, ray), dot(sb.xyz, ray)) / sum;
    found = clamp(found, 0.1 * all, 3.0 * all);
    found = lerp(found, cells[CELLS].rgb, MEAN_SHARE) * level;
    found = any(isnan(found)) || any(isinf(found)) ? 0.0 : max(found, 0.0);
#ifdef AMBIENT_FAST
    if (constant <= 0.0) {
        reflected[at.xy] = found;
        return;
    }
#endif
    float3 was = reflected[at.xy];
    was = any(isnan(was)) || any(isinf(was)) ? 0.0 : max(was, 0.0);
    // Bit 1 of `chroma_scrub` (`VICTORY_AMBIENT_FILTER=2`): replace flat neon-green
    // probe/miss garbage on glossy surfaces (e.g. car paint) with `found`.
    if ((chroma_scrub & 2) != 0 && was.g > 1.8 * max(was.r, was.b) && was.g > 0.05) {
        was = found;
    }
    float has = dot(was, LUMA);
#ifdef AMBIENT_SKY_CAP
    was *= min(1.0, dot(found, LUMA) * most / max(has, 1e-6));
#else
    was *= min(1.0, dot(found, LUMA) / max(has, 1e-6));
#endif
    reflected[at.xy] = lerp(found, was, constant);
}
#endif

#ifdef BOUND
RWTexture2D<float3> reflected : register(u0);
// The same image where the scene's depth was not among the program's tables
// (no point, no normal, so no reflected direction): each texel takes the
// light the points around the surface seen there hold, whatever its
// direction, and the room's slow mean before any point was gathered
// (`strength`: 1 once they were, or `points[POINTS_READY]` when guarded).
// `level` and `constant` as above.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void bound_light(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
#ifdef AMBIENT_GUARD
    float4 room = cells[CELLS];
    if (room.a == 0.0) return;
    float3 found = room.rgb;
    if (points[POINTS_READY].x > 0.0) {
#else
    float3 found = cells[CELLS].rgb;
    if (strength > 0.0) {
#endif
        uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
        uint at0 = (q.y * PX + q.x) * 3;
        float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
        found = lerp(seen_there, found, MEAN_SHARE);
    }
    found *= level;
    found = any(isnan(found)) || any(isinf(found)) ? 0.0 : max(found, 0.0);
#ifdef AMBIENT_FAST
    if (constant <= 0.0) {
        reflected[at.xy] = found;
        return;
    }
#endif
    float3 was = reflected[at.xy];
    was = any(isnan(was)) || any(isinf(was)) ? 0.0 : max(was, 0.0);
    // Bit 1 of `chroma_scrub` (`VICTORY_AMBIENT_FILTER=2`): replace flat neon-green
    // probe/miss garbage on glossy surfaces (e.g. car paint) with `found`.
    if ((chroma_scrub & 2) != 0 && was.g > 1.8 * max(was.r, was.b) && was.g > 0.05) {
        was = found;
    }
    float has = dot(was, LUMA);
#ifdef AMBIENT_SKY_CAP
    was *= min(1.0, dot(found, LUMA) * most / max(has, 1e-6));
#else
    was *= min(1.0, dot(found, LUMA) / max(has, 1e-6));
#endif
    reflected[at.xy] = lerp(found, was, constant);
}
#endif

#if defined(RAISE) || defined(CLAMP_REFLECT)
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
#endif

#ifdef CLAMP_REFLECT
RWTexture2D<uint> reflected_hist : register(u0);
// Runs after `CS_TemporalResolve2_Opaque*` (`Role::Reflect`, `(1, 144)`,
// R9G9B9E5 in R32_UINT): scrubs non-finite values and clamps runaway specular
// reflection explosions (10-1000x sky/stale/NaN spikes on glossy floors,
// counters, and Fresnel rims) to `air` times the bounded local/room radiance
// while leaving normal specular highlights and neon reflections intact.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void clamp_reflect(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected_hist.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
#ifdef AMBIENT_GUARD
    if (cells[CELLS].a == 0.0) return;
#endif
    float3 room = max(cells[CELLS].rgb, 0.0);
    float room_luma = dot(room, LUMA);
    float around = room_luma;
#ifdef AMBIENT_GUARD
    if (points[POINTS_READY].x > 0.0) {
#endif
        uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
        uint at0 = (q.y * PX + q.x) * 3;
        float3 local_l = max(float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w), 0.0);
        around = min(max(dot(local_l, LUMA), room_luma), room_luma * 2.0);
#ifdef AMBIENT_GUARD
    }
#endif
    float cap = max(air * max(around * level, 0.15), 0.25);
    float3 c = unpack(reflected_hist[at.xy]);
    if (any(isnan(c)) || any(isinf(c))) {
        reflected_hist[at.xy] = 0u;
        return;
    }
    c = max(c, 0.0);
    // Bit 1 of `chroma_scrub` (`VICTORY_AMBIENT_FILTER=2`): drop flat neon-green
    // reflection-probe garbage (matching `raise()`'s threshold) while leaving
    // default `chroma_scrub == 0` untouched.
    if ((chroma_scrub & 2) != 0 && c.g > 1.8 * max(c.r, c.b) && c.g > 0.05) {
        reflected_hist[at.xy] = 0u;
        return;
    }
    float has = dot(c, LUMA);
    if (has > cap) {
        reflected_hist[at.xy] = pack(c * (cap / has));
    }
}
#endif

#ifdef CLAMP_REFLECT_F32
RWTexture2D<float3> reflected_f32 : register(u0);
// Float `R11G11B10_FLOAT` counterpart for `CS_TemporalResolve2_Opaque*`
// (`Role::Reflect`, `(1, 128)`): scrubs NaN/Inf, caps runaway white specular
// explosions, and enforces R11G11B10 blue-channel safety (`<= 64512.0`).
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void clamp_reflect_f32(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected_f32.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
#ifdef AMBIENT_GUARD
    if (cells[CELLS].a == 0.0) return;
#endif
    float3 room = max(cells[CELLS].rgb, 0.0);
    float room_luma = dot(room, LUMA);
    float around = room_luma;
#ifdef AMBIENT_GUARD
    if (points[POINTS_READY].x > 0.0) {
#endif
        uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
        uint at0 = (q.y * PX + q.x) * 3;
        float3 local_l = max(float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w), 0.0);
        around = min(max(dot(local_l, LUMA), room_luma), room_luma * 2.0);
#ifdef AMBIENT_GUARD
    }
#endif
    float cap = max(air * max(around * level, 0.15), 0.25);
    float3 c = reflected_f32[at.xy];
    if (any(isnan(c)) || any(isinf(c))) {
        reflected_f32[at.xy] = 0.0;
        return;
    }
    c = clamp(c, 0.0, 64512.0);
    if ((chroma_scrub & 2) != 0 && c.g > 1.8 * max(c.r, c.b) && c.g > 0.05) {
        reflected_f32[at.xy] = 0.0;
        return;
    }
    float has = dot(c, LUMA);
    if (has > cap) {
        reflected_f32[at.xy] = c * (cap / has);
    }
}
#endif

#ifdef RAISE
RWTexture2D<uint> light : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    if (at.x >= width || at.y >= height) return;
#ifdef AMBIENT_GUARD
    if (constant == 0.0 && (cells[CELLS].a == 0.0 || points[POINTS_READY].x == 0.0)) return;
#endif
    int2 p = int2(at.xy);
    float3 c = seen(p, size);
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    // How open it is (as in beloooo's cd9f78ce).
    float open = 1.0;
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = 12;
        for (int i = 0; i < N; i++) {
            float a = i * 2.399963 + noise * 6.2831853;
            float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5) / N) * px);
            float3 v = seen(p + int2(round(o)), size) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - 0.004 * c.z - 0.005;
            sum += max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (radius * radius));
        }
        open = saturate(1.0 - strength * 2.0 * sum / N);
    }
    float3 found;
    if (constant > 0.0) {
        found = float3(1.0, 0.98, 0.94) * constant * open;
        light[p] = pack(found);
        return;
    }
    // Between the four points around, those at its own depth first; which
    // four is dithered a little.
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += w * points[at0];
        sg += w * points[at0 + 1];
        sb += w * points[at0 + 2];
        sum += w;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    found = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;
#ifdef INDOOR_BLOOM_CAP
    found = clamp(found, 0.25 * all, 1.8 * all);
#else
    found = clamp(found, 0.2 * all, 2.5 * all);
#endif
    found = lerp(found, cells[CELLS].rgb, MEAN_SHARE) * level * open;
    found = (isnan(found) || isinf(found)) ? 0.0 : max(found, 0.0);
#ifdef INDOOR_BLOOM_CAP
    float room_luma = dot(max(cells[CELLS].rgb, 0.0), LUMA);
    float found_cap = max(room_luma * level * 2.5, 0.25);
    float found_luma = dot(found, LUMA);
    if (found_luma > found_cap) {
        found *= found_cap / found_luma;
    }
#endif
    float3 was = unpack(light[p]);
    was = (isnan(was) || isinf(was)) ? 0.0 : max(was, 0.0);
    // Magenta/violet garbage the probes' memory held (green far under red and
    // blue): dropped, as VIctory-Belobug-AMD does (ambient.rs, "Filter magenta
    // garbage probes"). Seen on an RTX 5080 as a purple-blue glow on a lit
    // sheet of paper in the prison cell; not an AMD-only fault.
    // Bit 2 of `chroma_scrub` disables default filtering (`VICTORY_AMBIENT_FILTER=0`).
    if ((chroma_scrub & 4) == 0) {
        if (was.g < 0.5 * min(was.r, was.b) && max(was.r, was.b) > 0.02) was = 0.0;
        // And the bluer kind of it (blue over 2.5x green and over red): left as
        // a faint violet by the line above. The sky's light keeps green above
        // 0.4x blue, sunsets keep blue low, so neither is touched.
        if (was.b > 2.5 * was.g && was.b > was.r && was.b > 0.02) was = 0.0;
    }
    // Bit 1 of `chroma_scrub` enables neon-green probe filtering (`VICTORY_AMBIENT_FILTER=2`,
    // FoxHound 9255946 after VIctory-xmem 5a60834): surfaces lit mostly by probes
    // (vehicles, glass) drawn flat green.
    if ((chroma_scrub & 2) != 0) {
        if (was.g > 1.8 * max(was.r, was.b) && was.g > 0.05) was = 0.0;
    }
    if ((chroma_scrub & 1) != 0) {
        // Opt-in chromatic probe-garbage scrub (`VICTORY_AMBIENT_CHROMA_SCRUB=1`):
        // acid-green (> 2.5x max(r, b)) and electric-cyan (r < 0.35 * min(g, b))
        // spikes left by unbuilt/stale screen probes on thin foliage edges.
        // Daylight, blue sky, coastal/deep water tones, warm sunset/lamp light,
        // and natural foliage bounce stay within these channel ratios.
        if (was.g > 2.5 * max(was.r, was.b) && was.g > 0.02) was = 0.0;
        if (was.r < 0.35 * min(was.g, was.b) && max(was.g, was.b) > 0.02) was = 0.0;
    }
    // What the program left counts as far as it can be true: the sky's light
    // outdoors, not the blocks of other memory.
    float top = max(dot(found, LUMA) * most, 1e-6);
#ifdef INDOOR_BLOOM_CAP
    float sky_cap = max(room_luma * level * 3.0, 0.25);
    top = min(top, sky_cap);
#endif
    float has = dot(was, LUMA);
    was *= min(1.0, top / max(has, 1e-6));
    float3 now = max(was, found);
    light[p] = pack(now);
    if (once > 0.0) {
        // At the places the next keep reads, the share of the light that is
        // the title's own.
        float2 gc = (float2(p) + 0.5) / size * float2(CX, CY);
        uint2 cell = min(uint2(gc), uint2(CX - 1, CY - 1));
        uint2 k = min(uint2((gc - float2(cell)) * 5.0), uint2(4, 4));
        uint2 q = uint2((float2(cell) + (float2(k) + 0.5) / 5.0) * size / float2(CX, CY));
        if (q.x == uint(p.x) && q.y == uint(p.y)) {
            float share = dot(was, LUMA) / max(dot(now, LUMA), 1e-6);
            cells[SHARES + (cell.y * CX + cell.x) * 25 + k.y * 5 + k.x] = float4(share, 1.0, 0.0, 0.0);
        }
    }
}
#endif
"#;

/// Bytes of the cells' buffer and of the points' (+1 float4 tail slot for
/// `POINTS_READY` under `VICTORY_AMBIENT_GUARD`).
const CELLS: u64 = 64 * 36;
const CELL_BYTES: u64 = (2 * CELLS + 1 + 25 * CELLS) * 16;
const POINT_BYTES: u64 = 160 * 90 * 48;
/// Includes the GPU readiness element at `POINTS_READY` when `VICTORY_AMBIENT_GUARD=1`.
const POINT_BYTES_GUARDED: u64 = (160 * 90 * 3 + 1) * 16;

fn point_bytes(guarded: bool) -> u64 {
    if guarded { POINT_BYTES_GUARDED } else { POINT_BYTES }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ShaderOpts {
    fast: bool,
    guard: bool,
    air_room: bool,
    hold: f32,
    sky_cap: bool,
    indoor_cap: bool,
    clamp_reflect: bool,
}

impl ShaderOpts {
    fn current() -> Self {
        Self {
            fast: fast(),
            guard: guard(),
            air_room: air_room(),
            hold: hold(),
            sky_cap: specular().is_some_and(|s| s.cap != 1.0),
            indoor_cap: indoor_bloom_fix(),
            clamp_reflect: reflect_cap() > 0.0,
        }
    }
}

fn shader_source_for(part: &str, opts: ShaderOpts) -> String {
    let mut src = format!("#define {part}\n");
    if opts.fast {
        src.push_str("#define AMBIENT_FAST 1\n");
    }
    if opts.guard {
        src.push_str("#define AMBIENT_GUARD 1\n");
    }
    if opts.air_room {
        src.push_str("#define AMBIENT_AIR_ROOM 1\n");
    }
    if opts.hold > 0.0 {
        src.push_str(&format!("#define HOLD {:.6}\n", opts.hold));
    }
    if opts.sky_cap {
        src.push_str("#define AMBIENT_SKY_CAP 1\n");
    }
    if opts.indoor_cap {
        src.push_str("#define INDOOR_BLOOM_CAP 1\n");
    }
    src.push_str(SOURCE);
    src
}

#[cfg(test)]
fn shader_source(part: &str, guarded: bool, hold_share: f32, fast: bool, sky_cap: bool) -> String {
    shader_source_for(
        part,
        ShaderOpts {
            fast,
            guard: guarded,
            air_room: false,
            hold: hold_share,
            sky_cap,
            indoor_cap: false,
            clamp_reflect: false,
        },
    )
}

const fn gather_dispatch(fast: bool) -> (u32, u32, u32) {
    if fast { (20, 12, 1) } else { (20, 45, 1) }
}

fn should_gather_in_miss(
    fast: bool,
    skip_gather: bool,
    estimate_diffuse: bool,
    guarded: bool,
    gathered_once: bool,
) -> bool {
    if skip_gather {
        return false;
    }
    if fast {
        !estimate_diffuse || (!guarded && !gathered_once)
    } else {
        true
    }
}

struct Pass {
    root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    raise: ID3D12PipelineState,
    air: ID3D12PipelineState,
    reflect: ID3D12PipelineState,
    /// `None`: it did not compile (the others stand all the same).
    bound: Option<ID3D12PipelineState>,
    /// `Some` when `VICTORY_AMBIENT_REFLECT > 0` or `VICTORY_INDOOR_BLOOM_FIX=1`.
    clamp_reflect: Option<ID3D12PipelineState>,
    clamp_reflect_f32: Option<ID3D12PipelineState>,
    fast: bool,
    cells: ID3D12Resource,
    points: ID3D12Resource,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn make(device: &ID3D12Device, buffer: impl Fn(u64) -> Option<ID3D12Resource>) -> windows::core::Result<Pass> {
    make_with(device, buffer, ShaderOpts::current())
}

fn make_with(
    device: &ID3D12Device,
    buffer: impl Fn(u64) -> Option<ID3D12Resource>,
    opts: ShaderOpts,
) -> windows::core::Result<Pass> {
    let mut root: Option<ID3D12RootSignature> = None;
    let mut pipeline = |part: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
        let code = crate::host::compile(&shader_source_for(part, opts), entry, s!("cs_5_1"))?;
        // SAFETY: the root signature is inside the shader; plain creations.
        unsafe {
            if root.is_none() {
                root = Some(device.CreateRootSignature(0, &code)?);
            }
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        }
    };
    let keep = pipeline("KEEP", s!("keep"))?;
    let mean = pipeline("KEEP", s!("mean"))?;
    let place = pipeline("PLACE", s!("place"))?;
    let gather = pipeline("GATHER", s!("gather"))?;
    let raise = pipeline("RAISE", s!("raise"))?;
    let air = pipeline("AIR", s!("clear_air"))?;
    let reflect = pipeline("REFLECT", s!("reflect_light"))?;
    let bound = pipeline("BOUND", s!("bound_light"))
        .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for reflections without the scene's depth"))
        .ok();
    let clamp_reflect = opts
        .clamp_reflect
        .then(|| {
            pipeline("CLAMP_REFLECT", s!("clamp_reflect"))
                .inspect_err(|e| tracing::warn!(error = %e, "no packed reflection luminance clamp pass"))
                .ok()
        })
        .flatten();
    let clamp_reflect_f32 = opts
        .clamp_reflect
        .then(|| {
            pipeline("CLAMP_REFLECT_F32", s!("clamp_reflect_f32"))
                .inspect_err(|e| tracing::warn!(error = %e, "no float reflection luminance clamp pass"))
                .ok()
        })
        .flatten();
    let made = |bytes| buffer(bytes).ok_or_else(windows::core::Error::empty);
    Ok(Pass {
        root: root.ok_or_else(windows::core::Error::empty)?,
        keep,
        mean,
        place,
        gather,
        raise,
        air,
        reflect,
        bound,
        clamp_reflect,
        clamp_reflect_f32,
        fast: opts.fast,
        cells: made(CELL_BYTES)?,
        points: made(point_bytes(opts.guard))?,
    })
}

/// The `cells` buffer holding the 64x36 screen-space radiance grid (`0..CELLS`)
/// and slow room mean (`cells[CELLS]`), once initialized (never triggers lazy
/// shader compilation). Used by `crate::reflect_fast` (`VICTORY_REFLECT_FAST_CLEAR`).
pub(crate) fn cells_buffer() -> Option<&'static ID3D12Resource> {
    if !guard() && !KEPT.load(AtomicOrdering::Relaxed) {
        return None;
    }
    PASS.get()?.as_ref().map(|p| &p.cells)
}

/// The stand-in's cells (their slow mean at `CELLS`) and gathered points
/// (`w` holds each colour's light), both in UAV state, plus the estimate share
/// and constant level. `None` while the diffuse stand-in is off or unready.
pub(crate) fn around() -> Option<(&'static ID3D12Resource, &'static ID3D12Resource, f32, f32)> {
    let (level, constant) = match set() {
        Set::Off => return None,
        Set::Estimate(level) => (level, 0.0),
        Set::Constant(level) => (0.0, level),
    };
    if !guard() && constant == 0.0 && !KEPT.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let pass = pass()?;
    Some((&pass.cells, &pass.points, level, constant))
}

static PASS: OnceLock<Option<Pass>> = OnceLock::new();

fn build() -> Option<Pass> {
    let host = host()?;
    make(&host.device, |bytes| host.uav_buffer(bytes))
        .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for the indirect light"))
        .ok()
}

/// Whether the passes are made by a thread of ours and left out until they
/// are (`VICTORY_AMBIENT_ASIDE=1`). Made by the list thread that first wants
/// them, the seven creations took the driver as long as the title's own
/// pipelines in a run with an empty cache, tens of seconds; the list threads
/// behind it waited too, the submission they were translating stood at the
/// head of the line, and the present behind it with the title's thread in it
/// past the title's 30 s watchdog.
fn aside() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_ASIDE").is_some_and(|v| v == "1"))
}

fn pass() -> Option<&'static Pass> {
    if !aside() {
        return PASS.get_or_init(build).as_ref();
    }
    static ASKED: std::sync::Once = std::sync::Once::new();
    ASKED.call_once(|| {
        let made = std::thread::Builder::new()
            .name("victory-ambient".into())
            .spawn(|| {
                let began = std::time::Instant::now();
                PASS.get_or_init(build);
                tracing::info!(
                    ms = began.elapsed().as_millis() as u64,
                    "the passes of the stand-in for the indirect light are made"
                );
            });
        if let Err(e) = made {
            tracing::warn!(error = %e, "no thread to make the stand-in for the indirect light");
            let _ = PASS.set(None);
        }
    });
    PASS.get()?.as_ref()
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

fn parse_neutral(value: &str) -> Option<f32> {
    value.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0).map(|v| v.min(2.0))
}

pub(crate) fn neutral_level() -> Option<f32> {
    static LEVEL: OnceLock<Option<f32>> = OnceLock::new();
    *LEVEL.get_or_init(|| parse_neutral(&std::env::var("VICTORY_PROBE_NEUTRAL").unwrap_or_default()))
}

fn neutral_image(role: Role, desc: &D3D12_RESOURCE_DESC) -> bool {
    role == Role::Resolve
        && desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT
        && desc.SampleDesc.Count == 1
        && desc.DepthOrArraySize == 1
        && desc.Width > 0 && desc.Width <= u64::from(u32::MAX) && desc.Height > 0
}

/// A default UAV uses mip zero; explicit views must name a 2D R32_UINT
/// mip-zero colour plane so full-resource dispatch bounds are valid.
pub(crate) fn neutral_uav(words: Option<&[u32; 10]>) -> bool {
    words.is_none_or(|d| crate::resource::pc_format(d[0]) == 42 && d[1] == 4 && d[4] == 0 && d[5] == 0)
}

const NEUTRAL_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=3, b0), DescriptorTable(UAV(u0))"
cbuffer Params : register(b0) { float level; uint width; uint height; };
RWTexture2D<uint> light : register(u0);
uint pack(float3 c) {
    float peak = max(c.r, max(c.g, c.b));
    int exponent = max(-16, int(floor(log2(max(peak, 1e-9))))) + 1;
    float scale = exp2(float(exponent - 9));
    uint3 m = uint3(floor(c / scale + 0.5));
    if (max(m.r, max(m.g, m.b)) > 511) {
        exponent++; scale *= 2; m = uint3(floor(c / scale + 0.5));
    }
    return (uint(exponent + 15) << 27) | m.r | (m.g << 9) | (m.b << 18);
}
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void neutral(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height) return;
    light[at.xy] = pack(float3(1.0, 0.98, 0.94) * level);
}
"#;

struct NeutralPass {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

fn make_neutral(device: &ID3D12Device) -> windows::core::Result<NeutralPass> {
    let code = crate::host::compile(NEUTRAL_SOURCE, s!("neutral"), s!("cs_5_1"))?;
    // SAFETY: the shader contains its root signature; the code lives through creation.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        };
        Ok(NeutralPass { root, pipeline: device.CreateComputePipelineState(&desc)? })
    }
}

/// Replaces only the diffuse probe UAV, before materials and the UI are composed.
/// Called after a direct nonempty dispatch, even when no matching depth exists.
pub(crate) fn neutral_after(list: &HostList, role: Role, desc: &D3D12_RESOURCE_DESC, image: D3D12_GPU_DESCRIPTOR_HANDLE) -> bool {
    let Some(level) = neutral_level().filter(|_| neutral_image(role, desc)) else { return false };
    static PASS: OnceLock<Option<NeutralPass>> = OnceLock::new();
    let Some(pass) = PASS.get_or_init(|| {
        make_neutral(&host()?.device)
            .inspect_err(|error| tracing::warn!(%error, "neutral probe replacement unavailable"))
            .ok()
    }) else { return false };
    let words = [level.to_bits(), desc.Width as u32, desc.Height];
    let l = &list.list;
    list.card_kind(crate::host::card_times::Kind::OwnAmbient, 0);
    // SAFETY: the title just wrote this UAV; its heap remains set and its
    // lifetime is held by the title's dispatch. No depth descriptor is bound.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 3, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, image);
        l.SetPipelineState(&pass.pipeline);
        l.Dispatch((desc.Width as u32).div_ceil(8), desc.Height.div_ceil(8), 1);
        uav_barrier(l);
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::info!(level, "neutral probe replacement recorded (VICTORY_PROBE_NEUTRAL)"));
    true
}

/// Whether the light of a frame has been kept: the estimate has something
/// to begin with.
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the points have been gathered once (by either stand-in): what
/// [`without_depth`] may read of them.
static GATHERED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `VICTORY_AMBIENT_SPECULAR_BOUND=1` (off by default): a dispatch of the miss
/// program whose tables hold the rays' image and no depth of the picture is
/// followed all the same, by [`without_depth`].
///
/// Why: in the title's first minutes (the office of the opening, sessions
/// 2026-11-28 00:37 and 00:45) the place of the depth held a 1x1 texture and
/// no table entry was a depth of twice the image's size, so the stand-in ran
/// in no frame for about three minutes: 241 to 570 dispatches every ten
/// seconds left with the sky's light, in a room a hundred times darker. Skin,
/// glasses and eyes mirrored the sky.
fn bound_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_SPECULAR_BOUND").is_some_and(|v| v == "1"))
}

/// What the passes read and write, as views in the heap the list has set.
pub(crate) struct Views {
    /// The image the title's program just wrote.
    pub(crate) image: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The scene's depth, for [`Role::Resolve`].
    pub(crate) depth: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The size of the image, and how many slices it has.
    pub(crate) size: [u32; 2],
    pub(crate) slices: u32,
    /// The size of the depth (the image's but for [`Role::Miss`]).
    pub(crate) depth_size: [u32; 2],
}

/// For the line every ten seconds: what the stand-in for reflections did.
struct Said {
    /// Dispatches of the miss program it followed, frames they were in,
    /// and those it left as they were: of water, and before a frame's
    /// light was kept (or no tables).
    ran: AtomicU64,
    frames: AtomicU64,
    water: AtomicU64,
    not_ready: AtomicU64,
    /// Those followed without a depth ([`without_depth`]).
    bound: AtomicU64,
    last_frame: AtomicU64,
    /// Bit 0 opaque surfaces, 1 alpha, 2 water, 3 others.
    layers: AtomicU64,
}

static SAID_MISS: Said = Said {
    ran: AtomicU64::new(0),
    frames: AtomicU64::new(0),
    water: AtomicU64::new(0),
    not_ready: AtomicU64::new(0),
    bound: AtomicU64::new(0),
    last_frame: AtomicU64::new(u64::MAX),
    layers: AtomicU64::new(0),
};

/// What came of a dispatch of the miss program, counted for the line.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum MissNote {
    Ran(u32),
    Water,
    NotReady,
    /// Followed without a depth ([`without_depth`]).
    Bound,
}

/// Counts what came of a dispatch of the miss program; every ten seconds an
/// info line says it, so a run shows that the stand-in ran and where.
pub(crate) fn note_miss(note: MissNote) {
    use AtomicOrdering::Relaxed;
    if specular().is_none() {
        return;
    }
    let s = &SAID_MISS;
    match note {
        MissNote::Ran(layer) => {
            s.ran.fetch_add(1, Relaxed);
            s.layers.fetch_or(1 << layer.min(3), Relaxed);
            let frame = crate::frame::current();
            if s.last_frame.swap(frame, Relaxed) != frame {
                s.frames.fetch_add(1, Relaxed);
            }
        }
        MissNote::Water => {
            s.water.fetch_add(1, Relaxed);
        }
        MissNote::NotReady => {
            s.not_ready.fetch_add(1, Relaxed);
        }
        MissNote::Bound => {
            s.bound.fetch_add(1, Relaxed);
        }
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let Some(since) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(since).as_secs_f32() < 10.0 {
        return;
    }
    *last = Some(now);
    let layers = s.layers.swap(0, Relaxed);
    let named: Vec<&str> = [(1, "opaque"), (2, "alpha"), (4, "water"), (8, "other")]
        .iter()
        .filter(|(bit, _)| layers & bit != 0)
        .map(|(_, name)| *name)
        .collect();
    let Specular { share, sky, cap } = specular().unwrap_or(Specular { share: 0.0, sky: 0.0, cap: 1.0 });
    tracing::info!(
        "a stand-in for reflections (VICTORY_AMBIENT_SPECULAR={share},{sky},{cap}) in the last {:.0} s: \
         {} frames, {} dispatches of CS_RayMiss followed (surfaces: {}), each by an estimate along \
         the reflected direction put in right after it (before CS_ResolveScreenSpace); {} of water or the alpha layer \
         and {} before a frame's light was kept left as the title had them; {} without a depth among their tables \
         given the light around instead, whatever its direction (VICTORY_AMBIENT_SPECULAR_BOUND=1: now {})",
        now.duration_since(since).as_secs_f32(),
        s.frames.swap(0, Relaxed),
        s.ran.swap(0, Relaxed),
        if named.is_empty() { "none".to_owned() } else { named.join(", ") },
        s.water.swap(0, Relaxed),
        s.not_ready.swap(0, Relaxed),
        s.bound.swap(0, Relaxed),
        if bound_asked() { "on" } else { "off" },
    );
}

/// After a dispatch of the miss program whose tables hold the rays' image
/// (`views.image`) and no depth of the picture, in `list` with the program's
/// view heap set ([`bound_asked`]). No point and no normal can be had, so no
/// reflected direction: every texel takes the light the points gathered
/// around the surface seen there (last frame's, by its place on screen), and
/// the room's slow mean before any were gathered. The screen-space resolve
/// that comes next still writes what it found over it, as after [`after`].
/// Replaces the list's compute root signature and pipeline; false if it
/// recorded nothing (the switch is off, or no frame's light was kept yet).
pub(crate) fn without_depth(list: &HostList, views: &Views) -> bool {
    without_depth_with(list, views, false)
}

/// Like [`without_depth`]; when `seed` is true (`VICTORY_REFLECT_MISS_SEED`),
/// `CS_RayMiss` was skipped, so this runs without requiring
/// `VICTORY_AMBIENT_SPECULAR_BOUND=1` and forces `sky = 0.0` to overwrite stale
/// UAV bytes completely.
pub(crate) fn without_depth_with(list: &HostList, views: &Views, seed: bool) -> bool {
    use std::sync::atomic::Ordering;
    let Some((share, sky, cap)) = miss_params(specular(), seed) else {
        return false;
    };
    let guarded = guard();
    if (!seed && !bound_asked()) || (!guarded && !KEPT.load(Ordering::Relaxed)) {
        return false;
    }
    let Some(pass) = pass() else {
        return false;
    };
    let Some(bound) = &pass.bound else {
        return false;
    };
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::info!(
            size = ?views.size,
            share,
            sky,
            cap,
            seed,
            "a stand-in for reflections without the scene's depth (VICTORY_AMBIENT_SPECULAR_BOUND=1)"
        );
    });
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let gathered = if GATHERED.load(Ordering::Relaxed) { 1.0f32 } else { 0.0 };
    let mut words = [0u32; 13];
    for (to, v) in words.iter_mut().zip([share, sky, gathered]) {
        *to = v.to_bits();
    }
    words[9] = cap.to_bits();
    words[12] = probe_filter_flags(chroma_scrub(), ambient_filter());
    let l = &list.list;
    list.card_kind(crate::host::card_times::Kind::OwnAmbient, 0);
    // SAFETY: an open list with the heap of the view set; the title's program
    // has just written the image through this view, so its texture is in the
    // state the view needs; the pass reads no depth (the table is given the
    // image's view, as the keep is: `draw.rs`); buffers the list keeps.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 13, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.image);
        l.SetComputeRootDescriptorTable(2, views.image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        l.SetPipelineState(bound);
        l.Dispatch(views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
        uav_barrier(l);
    }
    true
}

/// Clamps a reflection UAV (`packed = true` for `R32_UINT` `R9G9B9E5` at
/// [`REFLECT_PACKED`]; `packed = false` for `R11G11B10_FLOAT` at
/// [`REFLECT_FLOAT`]) after `CS_TemporalResolve2_Opaque*` (`Role::Reflect`).
pub(crate) fn clamp_reflect_after(list: &HostList, views: &Views, packed: bool) -> bool {
    use std::sync::atomic::Ordering;
    let cap = reflect_cap();
    if cap <= 0.0 {
        return false;
    }
    let level = match set() {
        Set::Estimate(level) => level,
        _ => return false,
    };
    if !guard() && !KEPT.load(Ordering::Relaxed) {
        return false;
    }
    let Some(pass) = pass() else {
        return false;
    };
    let Some(pso) = (if packed { pass.clamp_reflect.as_ref() } else { pass.clamp_reflect_f32.as_ref() }) else {
        return false;
    };
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::info!(
            size = ?views.size,
            packed,
            cap,
            "opaque glossy reflection luminance clamp enabled (VICTORY_AMBIENT_REFLECT)"
        );
    });
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let mut words = [0u32; 13];
    words[0] = level.to_bits();
    words[10] = cap.to_bits();
    words[12] = probe_filter_flags(chroma_scrub(), ambient_filter());
    let l = &list.list;
    list.card_kind(crate::host::card_times::Kind::OwnAmbient, 0);
    // SAFETY: an open list with the program's view heap set; the title's
    // program just wrote `views.image` with matching format/dimension.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 13, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.image);
        l.SetComputeRootDescriptorTable(2, views.image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        l.SetPipelineState(pso);
        l.Dispatch(views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
        uav_barrier(l);
    }
    true
}

/// After the title's program of that role, in `list` with the program's view
/// heap set. Replaces the list's compute root signature and pipeline; false
/// if it recorded nothing.
pub(crate) fn after(list: &HostList, role: Role, views: &Views) -> bool {
    after_with(list, role, views, false, false)
}

/// Like [`after`], with explicit `force_zero_sky` (`VICTORY_REFLECT_MISS_SEED`)
/// and per-list `skip_gather` deduplication.
pub(crate) fn after_with(
    list: &HostList,
    role: Role,
    views: &Views,
    force_zero_sky: bool,
    skip_gather: bool,
) -> bool {
    if role == Role::Reflect {
        return clamp_reflect_after(list, views, true);
    }
    use std::sync::atomic::Ordering;
    let Some(pass) = pass() else {
        return false;
    };
    // The share of the estimate, the constant (for reflections: the share of
    // the title's sky kept), and the sky luminance cap multiple.
    let (level, constant, sky_cap) = match (role, set(), miss_params(specular(), force_zero_sky)) {
        (Role::Miss, _, Some((share, sky, cap))) => (share, sky, cap),
        (Role::Miss, _, None) => return false,
        (Role::Radiance, Set::Off, Some(_)) => (0.0, 0.0, 1.0),
        (_, Set::Off, _) => return false,
        (_, Set::Estimate(level), _) => (level, 0.0f32, 1.0),
        (_, Set::Constant(level), _) => (0.0, level, 1.0),
    };
    let estimate = role == Role::Miss || constant == 0.0;
    let guarded = guard();
    if role != Role::Radiance && estimate && !guarded && !KEPT.load(Ordering::Relaxed) {
        if role == Role::Miss {
            note_miss(MissNote::NotReady);
        }
        return false;
    }
    if role == Role::Air && (constant > 0.0 || air() == 0.0) {
        return false;
    }
    if role == Role::Alpha && (constant > 0.0 || alpha() == 0.0) {
        return false;
    }
    static SAID: Mutex<u32> = Mutex::new(0);
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if *said < 8 {
            *said += 1;
            tracing::info!(?role, size = ?views.size, level, constant, sky_cap, "a stand-in for the indirect light");
        }
    }
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let [strength, radius] = shade();
    let floats = [level, constant, strength, radius, 0.1, 0.45];
    let mut words = [0u32; 13];
    for (to, v) in words.iter_mut().zip(floats) {
        *to = v.to_bits();
    }
    words[6] = views.depth_size[0];
    words[7] = views.depth_size[1];
    words[8] = 0.04f32.to_bits();
    words[9] = if role == Role::Miss { sky_cap } else { most() }.to_bits();
    words[10] = match role {
        Role::Alpha => alpha(),
        Role::Reflect => reflect_cap(),
        _ => air(),
    }
    .to_bits();
    words[11] = if once() { 1.0f32 } else { 0.0 }.to_bits();
    words[12] = probe_filter_flags(chroma_scrub(), ambient_filter());
    let l = &list.list;
    list.card_kind(crate::host::card_times::Kind::OwnAmbient, 0);
    let (gx, gy, gz) = gather_dispatch(pass.fast);
    // SAFETY: an open list with the heap of the views set; the title's
    // program has just used both views, so their textures are in the states
    // these views need; buffers the list keeps.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 13, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.depth);
        l.SetComputeRootDescriptorTable(2, views.image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        let run = |pso: &ID3D12PipelineState, x, y, z| {
            l.SetPipelineState(pso);
            l.Dispatch(x, y, z);
            uav_barrier(l);
        };
        match role {
            Role::Radiance => {
                run(&pass.keep, 8, 9, 1);
                run(&pass.mean, 1, 1, 1);
                KEPT.store(true, Ordering::Relaxed);
            }
            Role::Air | Role::Alpha => {
                run(&pass.air, views.size[0].div_ceil(8), views.size[1].div_ceil(8), views.slices.div_ceil(2))
            }
            Role::Reflect => {}
            Role::Resolve => {
                if constant == 0.0 {
                    run(&pass.place, 8, 9, 1);
                    run(&pass.gather, gx, gy, gz);
                    GATHERED.store(true, Ordering::Relaxed);
                }
                run(&pass.raise, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
            }
            Role::Miss => {
                let need_gather = should_gather_in_miss(
                    pass.fast,
                    skip_gather,
                    matches!(set(), Set::Estimate(_)),
                    guarded,
                    GATHERED.load(Ordering::Relaxed),
                );
                if need_gather {
                    run(&pass.place, 8, 9, 1);
                    run(&pass.gather, gx, gy, gz);
                    GATHERED.store(true, Ordering::Relaxed);
                }
                run(&pass.reflect, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every pass compiles: one that did not would take the stand-in away
    /// at the first frame (and the one without a depth, itself alone).
    #[test]
    fn the_passes_compile() {
        let passes = [
            ("KEEP", s!("keep")),
            ("KEEP", s!("mean")),
            ("PLACE", s!("place")),
            ("GATHER", s!("gather")),
            ("RAISE", s!("raise")),
            ("AIR", s!("clear_air")),
            ("REFLECT", s!("reflect_light")),
            ("BOUND", s!("bound_light")),
        ];
        for (part, entry) in passes {
            let code = crate::host::compile(&format!("#define {part}
{SOURCE}"), entry, s!("cs_5_1"));
            assert!(code.is_ok(), "{part}: {:?}", code.err());
        }
    }

    #[test]
    fn neutral_probe_settings_and_image_scope() {
        for value in ["", "0", "off", "-1", "nan", "inf", "constant:0.3"] {
            assert_eq!(parse_neutral(value), None, "{value}");
        }
        assert_eq!(parse_neutral(" 0.3 "), Some(0.3));
        assert_eq!(parse_neutral("100"), Some(2.0));
        assert!(neutral_uav(None));
        let mut view = [0u32; 10];
        view[0] = 42;
        view[1] = 4;
        assert!(neutral_uav(Some(&view)));
        for (word, value) in [(0, 26), (1, 5), (4, 1), (5, 1)] {
            let mut invalid = view;
            invalid[word] = value;
            assert!(!neutral_uav(Some(&invalid)));
        }
        let image = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
            Width: 1280, Height: 720, DepthOrArraySize: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        assert!(neutral_image(Role::Resolve, &image));
        for role in [Role::Radiance, Role::Air, Role::Miss] {
            assert!(!neutral_image(role, &image));
        }
        for bad in [
            D3D12_RESOURCE_DESC { Width: 0, ..image },
            D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..image },
            D3D12_RESOURCE_DESC { Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT, ..image },
            D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..image },
        ] {
            assert!(!neutral_image(Role::Resolve, &bad));
        }
    }

    #[test]
    fn neutral_probe_replaces_colour_without_depth_and_preserves_bounds() {
        use crate::indirect::tests::WarpHarness;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC};

        let mut gpu = WarpHarness::new().expect("a D3D12 WARP adapter");
        let pass = make_neutral(&gpu.device).unwrap();
        let (initial, initial_bytes, _) = gpu.shared_buffer(256);
        let (readback, readback_bytes, _) = gpu.shared_buffer(256);
        // Synthetic RGB9E5: ~0.6 gray, bright gray, saturated RGB and magenta.
        // These catch both accidental luminance caps and colour rejection.
        let gray = (15u32 << 27) | 307 | (307 << 9) | (307 << 18);
        let bright = (19u32 << 27) | 256 | (256 << 9) | (256 << 18);
        let red = (19u32 << 27) | 256;
        let green = (19u32 << 27) | (256 << 9);
        let blue = (19u32 << 27) | (256 << 18);
        let magenta = red | blue;
        let sentinel = 0xdeadbeef;
        // SAFETY: live mapped buffers and D3D12 objects, all kept until the
        // submitted command list completes. No depth descriptor exists here.
        unsafe {
            std::ptr::copy_nonoverlapping([0, gray, bright, red, green, blue, magenta, sentinel].as_ptr(), initial_bytes.cast(), 8);
            let mut texture = None;
            gpu.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 8, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                    Format: DXGI_FORMAT_R32_UINT,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST, None, &mut texture,
            ).unwrap();
            let texture: ID3D12Resource = texture.unwrap();
            let heap: ID3D12DescriptorHeap = gpu.device.CreateDescriptorHeap(
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, ..Default::default()
                },
            ).unwrap();
            gpu.device.CreateUnorderedAccessView(
                &texture, None::<&ID3D12Resource>, None, heap.GetCPUDescriptorHandleForHeapStart(),
            );
            let placed = |r: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(r),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R32_UINT, Width: 8, Height: 1, Depth: 1, RowPitch: 256,
                        },
                    },
                },
            };
            let image = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let l = &gpu.list;
            l.CopyTextureRegion(&image, 0, 0, 0, &placed(&initial), None);
            l.ResourceBarrier(&[crate::host::transition(&texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            l.SetDescriptorHeaps(&[Some(heap.clone())]);
            l.SetComputeRootSignature(&pass.root);
            let mut words = [0u32; 3];
            words[0] = 0.3f32.to_bits();
            words[1] = 7;
            words[2] = 1;
            l.SetComputeRoot32BitConstants(0, 3, words.as_ptr().cast(), 0);
            l.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
            l.SetPipelineState(&pass.pipeline);
            l.Dispatch(1, 1, 1);
            l.ResourceBarrier(&[crate::host::transition(&texture, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            l.CopyTextureRegion(&placed(&readback), 0, 0, 0, &image, None);
            gpu.submit_and_wait();
            let pixels = std::slice::from_raw_parts(readback_bytes.cast::<u32>(), 8);
            let rgb = |v: u32| {
                let scale = 2.0f32.powi((v >> 27) as i32 - 24);
                [v & 511, (v >> 9) & 511, (v >> 18) & 511].map(|n| n as f32 * scale)
            };
            let neutral = |pixel| {
                for (value, wanted) in rgb(pixel).iter().zip([0.3, 0.294, 0.282]) {
                    assert!((value - wanted).abs() < 0.002, "neutral ambient {:?}", rgb(pixel));
                }
            };
            for pixel in &pixels[..7] { neutral(*pixel); }
            assert_eq!(pixels[7], sentinel, "pixels outside the declared size stay intact");
            eprintln!("depth-free ambient readback: {:?}", rgb(pixels[0]));
        }
    }

    #[test]
    fn settings() {
        assert_eq!(parse(""), Set::Off);
        assert_eq!(parse("off"), Set::Off);
        assert_eq!(parse("0"), Set::Off);
        assert_eq!(parse("0.8"), Set::Estimate(0.8));
        assert_eq!(parse("constant:0.3"), Set::Constant(0.3));
        assert_eq!(parse("constant:nan"), Set::Off);
    }

    #[test]
    fn specular_settings() {
        assert_eq!(parse_specular(""), None);
        assert_eq!(parse_specular("0"), None);
        assert_eq!(parse_specular("off"), None);
        assert_eq!(parse_specular("1"), Some(Specular { share: 1.0, sky: 0.0, cap: 1.0 }));
        assert_eq!(parse_specular("0.6, 0.25"), Some(Specular { share: 0.6, sky: 0.25, cap: 1.0 }));
        assert_eq!(parse_specular("0.6,7"), Some(Specular { share: 0.6, sky: 1.0, cap: 1.0 }));
        assert_eq!(parse_specular("0.6,x"), Some(Specular { share: 0.6, sky: 0.0, cap: 1.0 }));
        assert_eq!(parse_specular("1, 0.6, 1.5"), Some(Specular { share: 1.0, sky: 0.6, cap: 1.5 }));
        assert_eq!(parse_specular("1, 0.6, 99"), Some(Specular { share: 1.0, sky: 0.6, cap: 8.0 }));
        assert_eq!(parse_specular("1, 0.6, 0.01"), Some(Specular { share: 1.0, sky: 0.6, cap: 0.1 }));
        assert_eq!(parse_specular("1, 0.6, -2"), Some(Specular { share: 1.0, sky: 0.6, cap: 1.0 }));
    }

    #[test]
    fn roles_by_name() {
        assert_eq!(role(b"..CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped.."), Some(Role::Resolve));
        assert_eq!(role(b"..CS_CacheScreenSpaceRadiance_eed2fc35.."), Some(Role::Radiance));
        assert_eq!(role(b"CS_AccumulateLocalLightInscatteringVolume_7e2f5eef"), Some(Role::Air));
        assert_eq!(role(b"CS_TemporalResolve"), None);
        assert_eq!(role(b"..CS_RayMiss_de6b91a6_Wrapped.."), Some(Role::Miss));
        assert_eq!(role(b"..CS_RayMiss_Volumetrics_3c5d8c00_Wrapped.."), None);
        assert_eq!(role(b"..CS_ScreenProbe_RayMiss_80a88544_Wrapped.."), None);
    }

    /// The keep and raise as they act on the light, frame after frame, for
    /// surfaces that send out `a` of the light they get and the title's own
    /// light `title` on each (`VICTORY_AMBIENT_ONCE`'s model): the light it
    /// settles at on each surface.
    fn settle(level: f32, a: f32, title: &[f32], once: bool) -> Vec<f32> {
        let mut light = title.to_vec();
        let mut share = vec![1.0f32; title.len()];
        for _ in 0..500 {
            // Keep: what the surfaces sent out (the frame before), counted by
            // the share of the title's own light there with `once`.
            let sent: f32 = light
                .iter()
                .zip(&share)
                .map(|(l, s)| a * l * if once { *s } else { 1.0 })
                .sum::<f32>()
                / title.len() as f32;
            // Raise: never below the title's own light.
            for (i, t) in title.iter().enumerate() {
                light[i] = t.max(level * sent);
                share[i] = t / light[i].max(1e-6);
            }
        }
        light
    }

    /// Without it the stand-in's own light comes back to it: a lit wall and a
    /// dark one settle at `level a t / 2 / (1 - level a / 2)` on the dark one,
    /// a third more than one bounce at walls that send out 0.6, three
    /// quarters more at 0.9. With it, one bounce of the title's light.
    #[test]
    fn once_is_one_bounce_of_the_titles_light() {
        for a in [0.6f32, 0.9] {
            let one_bounce = 0.8 * a * 1.0 / 2.0;
            let fed = settle(0.8, a, &[1.0, 0.0], false)[1];
            let once = settle(0.8, a, &[1.0, 0.0], true)[1];
            assert!(
                (fed - one_bounce / (1.0 - 0.8 * a / 2.0)).abs() < 1e-4,
                "a={a}: fed back {fed}"
            );
            assert!((once - one_bounce).abs() < 1e-4, "a={a}: once {once}");
            assert!(fed > 1.3 * once);
        }
        // Where the title's light is above the estimate nothing changes.
        assert_eq!(settle(0.8, 0.6, &[1.0, 1.0], true), vec![1.0, 1.0]);
    }

    /// A single NaN, Inf, or negative channel is scrubbed without zeroing
    /// the remaining valid channels.
    #[test]
    fn scrub_channel_keeps_valid_channels() {
        let scrub = |v: [f32; 3]| -> [f32; 3] {
            v.map(|c| if c.is_nan() || c.is_infinite() { 0.0 } else { c.max(0.0) })
        };
        assert_eq!(scrub([f32::NAN, 0.4, 0.8]), [0.0, 0.4, 0.8]);
        assert_eq!(scrub([0.3, f32::INFINITY, 0.7]), [0.3, 0.0, 0.7]);
        assert_eq!(scrub([0.2, -0.5, 0.9]), [0.2, 0.0, 0.9]);
    }

    /// The passes compile with the system's compiler and the host takes them.
    #[test]
    fn the_passes_build() {
        let Some(host) = host() else {
            return;
        };
        make(&host.device, |bytes| host.uav_buffer(bytes)).expect("the passes");
    }

    fn pack_rgb9e5(c: [f32; 3]) -> u32 {
        let c = c.map(|v| v.clamp(0.0, 65408.0));
        let top = c[0].max(c[1]).max(c[2]);
        let mut e = (top.max(1e-9).log2().floor() as i32 + 16).clamp(0, 31);
        let mut scale = ((24 - e) as f32).exp2();
        if top * scale >= 511.5 {
            e = (e + 1).min(31);
            scale = ((24 - e) as f32).exp2();
        }
        let m = c.map(|v| ((v * scale + 0.5) as u32).min(511));
        m[0] | (m[1] << 9) | (m[2] << 18) | ((e as u32) << 27)
    }

    fn unpack_rgb9e5(v: u32) -> [f32; 3] {
        let scale = (((v >> 27) as f32) - 24.0).exp2();
        [
            (v & 511) as f32 * scale,
            ((v >> 9) & 511) as f32 * scale,
            ((v >> 18) & 511) as f32 * scale,
        ]
    }

    #[test]
    fn chroma_scrub_is_opt_in() {
        use std::ffi::OsStr;
        let s = OsStr::new;
        assert!(!chroma_scrub_for(None));
        assert!(!chroma_scrub_for(Some(s(""))));
        assert!(!chroma_scrub_for(Some(s("0"))));
        assert!(!chroma_scrub_for(Some(s("off"))));
        assert!(chroma_scrub_for(Some(s("1"))));
    }

    #[test]
    fn rt_flicker_ambient_filter_parses_and_encodes_flags() {
        assert_eq!(parse_ambient_filter(None), 1);
        assert_eq!(parse_ambient_filter(Some("")), 1);
        assert_eq!(parse_ambient_filter(Some("0")), 0);
        assert_eq!(parse_ambient_filter(Some("1")), 1);
        assert_eq!(parse_ambient_filter(Some("2")), 2);
        assert_eq!(parse_ambient_filter(Some("3")), 1);
        // Unset defaults (chroma=false, filter=1) -> exact 0 (legacy shader path).
        assert_eq!(probe_filter_flags(false, 1), 0);
        assert_eq!(probe_filter_flags(true, 1), 1);
        assert_eq!(probe_filter_flags(false, 2), 2);
        assert_eq!(probe_filter_flags(true, 2), 3);
        assert_eq!(probe_filter_flags(false, 0), 4);
    }

    #[test]
    fn rt_flicker_ambient_filter_hlsl_compiles_cleanly() {
        // Ensures the updated `SOURCE` raise shader with `VICTORY_AMBIENT_FILTER`
        // bitflags compiles cleanly with D3DCompile (SM 5.1).
        for (part, entry) in [("KEEP", s!("keep")), ("GATHER", s!("gather")), ("RAISE", s!("raise"))] {
            let code = crate::host::compile(&format!("#define {part}\n{SOURCE}"), entry, s!("cs_5_1"));
            assert!(code.is_ok(), "{part}: {:?}", code.err());
        }
    }

    /// Runs the compiled `RAISE` compute shader on D3D12 hardware and WARP in
    /// both default (scrub off) and opt-in (`VICTORY_AMBIENT_CHROMA_SCRUB=1`)
    /// modes, proving:
    /// - default mode keeps existing magenta/violet probe filtering verbatim
    ///   while leaving acid-green/electric-cyan untouched;
    /// - opt-in mode additionally scrubs acid-green and electric-cyan spikes;
    /// - neutral daylight, blue sky, coastal/deep water tones, warm sunset/lamp
    ///   lighting, and natural/deep foliage bounce are preserved in both modes.
    #[test]
    fn raise_opt_in_chroma_scrub_filters_spikes_and_preserves_scene_tones_on_hardware_and_warp() {
        use crate::host::transition;
        use crate::indirect::tests::WarpHarness;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC,
        };
        use windows::core::Interface;

        let debug = cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DEBUG");
        if debug {
            let _ = host();
        }

        // Spatial estimate `found` is uniform (0.2, 0.2, 0.2), `most = 4.0`,
        // so `top = 0.8`. Every input below has luminance < 0.75 so the
        // luminance cap alone would NOT reject any of them.
        // Columns: (name, input rgb, scrubbed_when_off, scrubbed_when_on).
        let inputs: [(&str, [f32; 3], bool, bool); 12] = [
            ("magenta_garbage", [0.70, 0.05, 0.70], true, true),
            ("violet_garbage", [0.10, 0.10, 0.80], true, true),
            ("acid_green_garbage", [0.05, 0.70, 0.05], false, true),
            ("electric_cyan_garbage", [0.02, 0.60, 0.70], false, true),
            ("neutral_daylight", [0.55, 0.54, 0.52], false, false),
            ("blue_sky", [0.25, 0.42, 0.75], false, false),
            ("coastal_water", [0.22, 0.48, 0.56], false, false),
            ("deep_water", [0.16, 0.36, 0.58], false, false),
            ("warm_sunset", [0.75, 0.45, 0.22], false, false),
            ("warm_lamp", [0.78, 0.52, 0.28], false, false),
            ("natural_foliage_bounce", [0.28, 0.52, 0.24], false, false),
            ("deep_foliage_bounce", [0.24, 0.56, 0.22], false, false),
        ];

        let mut ran = 0;
        for (label, software) in [("hardware", false), ("warp", true)] {
            let Some(mut harness) = WarpHarness::on(software) else {
                eprintln!("no {label} D3D12 device; skipped");
                continue;
            };
            let pass = make(&harness.device, |bytes| Some(harness.default_uav(bytes)))
                .expect("ambient passes build");

            // SAFETY: plain D3D12 resource/descriptor creation and mapped buffers.
            unsafe {
                if let Ok(queue) = harness.device.cast::<ID3D12InfoQueue>() {
                    queue.ClearStoredMessages();
                }
                let make_buf = |heap_type, width, state| -> ID3D12Resource {
                    let mut res: Option<ID3D12Resource> = None;
                    harness
                        .device
                        .CreateCommittedResource(
                            &D3D12_HEAP_PROPERTIES {
                                Type: heap_type,
                                ..Default::default()
                            },
                            D3D12_HEAP_FLAG_NONE,
                            &D3D12_RESOURCE_DESC {
                                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                                Width: width,
                                Height: 1,
                                DepthOrArraySize: 1,
                                MipLevels: 1,
                                SampleDesc: DXGI_SAMPLE_DESC {
                                    Count: 1,
                                    Quality: 0,
                                },
                                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                                ..Default::default()
                            },
                            state,
                            None,
                            &mut res,
                        )
                        .unwrap();
                    res.unwrap()
                };
                let make_tex = |format, flags| -> ID3D12Resource {
                    let mut res: Option<ID3D12Resource> = None;
                    harness
                        .device
                        .CreateCommittedResource(
                            &D3D12_HEAP_PROPERTIES {
                                Type: D3D12_HEAP_TYPE_DEFAULT,
                                ..Default::default()
                            },
                            D3D12_HEAP_FLAG_NONE,
                            &D3D12_RESOURCE_DESC {
                                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                                Width: 12,
                                Height: 1,
                                DepthOrArraySize: 1,
                                MipLevels: 1,
                                Format: format,
                                SampleDesc: DXGI_SAMPLE_DESC {
                                    Count: 1,
                                    Quality: 0,
                                },
                                Flags: flags,
                                ..Default::default()
                            },
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut res,
                        )
                        .unwrap();
                    res.unwrap()
                };

                let light = make_tex(
                    DXGI_FORMAT_R32_UINT,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                );
                let depth = make_tex(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE);
                let up_light = make_buf(
                    D3D12_HEAP_TYPE_UPLOAD,
                    256,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                let up_depth = make_buf(
                    D3D12_HEAP_TYPE_UPLOAD,
                    256,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                let up_cells = make_buf(
                    D3D12_HEAP_TYPE_UPLOAD,
                    CELL_BYTES,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                let up_points = make_buf(
                    D3D12_HEAP_TYPE_UPLOAD,
                    POINT_BYTES,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                let readback = make_buf(
                    D3D12_HEAP_TYPE_READBACK,
                    256,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );

                let mut ptr = std::ptr::null_mut();
                up_light.Map(0, None, Some(&mut ptr)).unwrap();
                for (i, &(_, rgb, _, _)) in inputs.iter().enumerate() {
                    ptr.cast::<u32>().add(i).write(pack_rgb9e5(rgb));
                }
                up_light.Unmap(0, None);

                up_depth.Map(0, None, Some(&mut ptr)).unwrap();
                for i in 0..12usize {
                    ptr.cast::<f32>().add(i).write(0.1);
                }
                up_depth.Unmap(0, None);

                up_cells.Map(0, None, Some(&mut ptr)).unwrap();
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, CELL_BYTES as usize);
                let mean_at = ptr.cast::<f32>().add((CELLS as usize) * 4);
                std::ptr::copy_nonoverlapping([0.2f32, 0.2, 0.2, 1.0].as_ptr(), mean_at, 4);
                up_cells.Unmap(0, None);

                up_points.Map(0, None, Some(&mut ptr)).unwrap();
                let floats = ptr.cast::<f32>();
                let count = (POINT_BYTES / 16) as usize;
                for i in 0..count {
                    std::ptr::copy_nonoverlapping(
                        [0.0f32, 0.0, 0.0, 0.2].as_ptr(),
                        floats.add(i * 4),
                        4,
                    );
                }
                up_points.Unmap(0, None);

                let heap: ID3D12DescriptorHeap = harness
                    .device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 2,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        ..Default::default()
                    })
                    .unwrap();
                let step = harness
                    .device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    as usize;
                let cpu0 = heap.GetCPUDescriptorHandleForHeapStart();
                let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu0.ptr + step,
                };
                harness.device.CreateShaderResourceView(&depth, None, cpu0);
                harness.device.CreateUnorderedAccessView(
                    &light,
                    None::<&ID3D12Resource>,
                    None,
                    cpu1,
                );
                let gpu0 = heap.GetGPUDescriptorHandleForHeapStart();
                let gpu1 = D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: gpu0.ptr + step as u64,
                };

                let placed = |resource: &ID3D12Resource, format| D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(resource),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: format,
                                Width: 12,
                                Height: 1,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let sub = |resource: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(resource),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                };

                // Upload depth, cells, and points once.
                harness.list.CopyTextureRegion(
                    &sub(&depth),
                    0,
                    0,
                    0,
                    &placed(&up_depth, DXGI_FORMAT_R32_FLOAT),
                    None,
                );
                harness.list.CopyBufferRegion(&pass.cells, 0, &up_cells, 0, CELL_BYTES);
                harness.list.CopyBufferRegion(&pass.points, 0, &up_points, 0, POINT_BYTES);
                harness.list.ResourceBarrier(&[
                    transition(
                        &depth,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    ),
                    transition(
                        &pass.cells,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ),
                    transition(
                        &pass.points,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ),
                ]);
                harness.submit_and_wait();

                for scrub_on in [false, true] {
                    let list = &harness.list;
                    list.CopyTextureRegion(
                        &sub(&light),
                        0,
                        0,
                        0,
                        &placed(&up_light, DXGI_FORMAT_R32_UINT),
                        None,
                    );
                    list.ResourceBarrier(&[transition(
                        &light,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )]);

                    // RS: RootConstants(13, b0), SRV(t0)=depth, UAV(u0)=light, UAV(u1)=cells, UAV(u2)=points.
                    let mut words = [0u32; 13];
                    words[0] = 1.0f32.to_bits(); // level
                    words[1] = 0.0f32.to_bits(); // constant
                    words[2] = 0.0f32.to_bits(); // strength
                    words[3] = 0.6f32.to_bits(); // radius
                    words[4] = 0.1f32.to_bits(); // near
                    words[5] = 0.45f32.to_bits(); // tan_y
                    words[6] = 12; // width
                    words[7] = 1; // height
                    words[8] = 0.04f32.to_bits(); // follow
                    words[9] = 4.0f32.to_bits(); // most
                    words[10] = 0.0f32.to_bits(); // air
                    words[11] = 0.0f32.to_bits(); // once
                    words[12] = u32::from(scrub_on); // chroma_scrub

                    list.SetDescriptorHeaps(&[Some(heap.clone())]);
                    list.SetComputeRootSignature(&pass.root);
                    list.SetPipelineState(&pass.raise);
                    list.SetComputeRoot32BitConstants(0, 13, words.as_ptr().cast(), 0);
                    list.SetComputeRootDescriptorTable(1, gpu0);
                    list.SetComputeRootDescriptorTable(2, gpu1);
                    list.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
                    list.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
                    list.Dispatch(2, 1, 1);

                    list.ResourceBarrier(&[transition(
                        &light,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    list.CopyTextureRegion(
                        &placed(&readback, DXGI_FORMAT_R32_UINT),
                        0,
                        0,
                        0,
                        &sub(&light),
                        None,
                    );
                    list.ResourceBarrier(&[transition(
                        &light,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                    harness.submit_and_wait();

                    readback.Map(0, None, Some(&mut ptr)).unwrap();
                    let got = std::slice::from_raw_parts(ptr.cast::<u32>(), 12);
                    for (i, &(name, input_rgb, scrub_off, scrub_when_on)) in
                        inputs.iter().enumerate()
                    {
                        let out_rgb = unpack_rgb9e5(got[i]);
                        let should_scrub = if scrub_on { scrub_when_on } else { scrub_off };
                        let want = if should_scrub {
                            [0.2, 0.2, 0.2]
                        } else {
                            input_rgb.map(|c| c.max(0.2))
                        };
                        for ch in 0..3 {
                            assert!(
                                (out_rgb[ch] - want[ch]).abs() < 0.015,
                                "{label} scrub={scrub_on} pixel {i} ({name}) ch {ch}: got {out_rgb:?}, want {want:?}"
                            );
                        }
                    }
                    readback.Unmap(0, None);
                }

                if let Ok(queue) = harness.device.cast::<ID3D12InfoQueue>() {
                    let mut severities = [
                        D3D12_MESSAGE_SEVERITY_CORRUPTION,
                        D3D12_MESSAGE_SEVERITY_ERROR,
                    ];
                    let filter = D3D12_INFO_QUEUE_FILTER {
                        AllowList: D3D12_INFO_QUEUE_FILTER_DESC {
                            NumSeverities: severities.len() as u32,
                            pSeverityList: severities.as_mut_ptr(),
                            ..Default::default()
                        },
                        ..Default::default()
                    };
                    queue.PushRetrievalFilter(&filter).unwrap();
                    assert_eq!(
                        queue.GetNumStoredMessagesAllowedByRetrievalFilter(),
                        0,
                        "{label}: D3D12 debug layer errors"
                    );
                    queue.PopRetrievalFilter();
                } else {
                    assert!(
                        !debug,
                        "{label}: expected D3D12 info queue under VICTORY_D3D12_DEBUG=1"
                    );
                }
            }
            ran += 1;
        }
        assert!(ran > 0, "no D3D12 device available for ambient chroma test");
    }

    #[test]
    fn robbery_bloom_switches_opt_in_and_unset_exact_parity() {
        use std::ffi::OsStr;
        let s = OsStr::new;
        // Master switch is strictly opt-in and auto-off under RT-ON.
        assert!(!indoor_bloom_fix_from(None, None, None));
        assert!(!indoor_bloom_fix_from(Some(s("0")), None, None));
        assert!(indoor_bloom_fix_from(Some(s("1")), None, None));
        assert!(!indoor_bloom_fix_from(Some(s("1")), Some(s("1")), None));
        assert!(!indoor_bloom_fix_from(Some(s("1")), None, Some(s("1"))));

        // Sub-switch helpers honor master default and allow explicit =0 override.
        assert!(!opt_bool(None, false));
        assert!(opt_bool(None, true));
        assert!(!opt_bool(Some(s("0")), true));
        assert!(!opt_bool(Some(s("off")), true));
        assert!(opt_bool(Some(s("1")), false));

        assert_eq!(opt_pos_f32(None, 0.0, 16.0), 0.0);
        assert_eq!(opt_pos_f32(None, 3.0, 16.0), 3.0);
        assert_eq!(opt_pos_f32(Some("0"), 3.0, 16.0), 0.0);
        assert_eq!(opt_pos_f32(Some("off"), 3.0, 16.0), 0.0);
        assert_eq!(opt_pos_f32(Some("2.5"), 0.0, 16.0), 2.5);
        assert_eq!(opt_pos_f32(Some("99"), 0.0, 16.0), 16.0);

        assert_eq!(most_from(None, false), 4.0);
        assert_eq!(most_from(None, true), 1.5);
        assert_eq!(most_from(Some("2.25"), true), 2.25);

        // Role matching stays strictly opt-in when Alpha/Reflect are off.
        assert_eq!(role_with_opts(b"..CS_SpatialFilterAlpha_08e7839f..", false, false), None);
        assert_eq!(
            role_with_opts(b"..CS_TemporalResolve2_Opaque_FrameStatistics_357e0818..", false, false),
            None
        );
        assert_eq!(
            role_with_opts(b"..CS_SpatialFilterAlpha_08e7839f..", true, false),
            Some(Role::Alpha)
        );
        assert_eq!(
            role_with_opts(b"..CS_TemporalResolve2_Opaque_FrameStatistics_357e0818..", false, true),
            Some(Role::Reflect)
        );
        assert_eq!(
            role_with_opts(b"..CS_TemporalResolveOpaque_6297ed0c..", false, true),
            Some(Role::Reflect)
        );
        // Bilateral shadow/SSS UpdateHistory must NOT be matched as glossy Reflect.
        assert_eq!(role_with_opts(b"..CS_UpdateHistory_e877ef6e..", true, true), None);

        // Gather dispatch geometry.
        assert_eq!(gather_dispatch(false), (20, 45, 1));
        assert_eq!(gather_dispatch(true), (20, 12, 1));

        // Unset ShaderOpts produces byte-identical legacy HLSL source.
        let legacy = ShaderOpts {
            fast: false,
            guard: false,
            air_room: false,
            hold: 0.0,
            sky_cap: false,
            indoor_cap: false,
            clamp_reflect: false,
        };
        assert_eq!(shader_source_for("RAISE", legacy), format!("#define RAISE\n{SOURCE}"));
        assert_eq!(shader_source_for("GATHER", legacy), format!("#define GATHER\n{SOURCE}"));
        assert_eq!(shader_source_for("AIR", legacy), format!("#define AIR\n{SOURCE}"));
    }

    #[test]
    fn robbery_bloom_all_ambient_passes_compile_legacy_and_fixed() {
        let legacy = ShaderOpts {
            fast: false,
            guard: false,
            air_room: false,
            hold: 0.0,
            sky_cap: false,
            indoor_cap: false,
            clamp_reflect: false,
        };
        let fixed = ShaderOpts {
            fast: true,
            guard: true,
            air_room: true,
            hold: 0.5,
            sky_cap: true,
            indoor_cap: true,
            clamp_reflect: true,
        };
        let passes = [
            ("KEEP", s!("keep")),
            ("KEEP", s!("mean")),
            ("PLACE", s!("place")),
            ("GATHER", s!("gather")),
            ("RAISE", s!("raise")),
            ("AIR", s!("clear_air")),
            ("REFLECT", s!("reflect_light")),
            ("BOUND", s!("bound_light")),
            ("CLAMP_REFLECT", s!("clamp_reflect")),
            ("CLAMP_REFLECT_F32", s!("clamp_reflect_f32")),
        ];
        for (label, opts) in [("legacy", legacy), ("fixed", fixed)] {
            for (part, entry) in passes {
                let code = crate::host::compile(&shader_source_for(part, opts), entry, s!("cs_5_1"));
                assert!(code.is_ok(), "{label} {part}: {:?}", code.err());
            }
        }
    }

    /// Live D3D12 WARP GPU reproducer for the indoor robbery blinding-white
    /// bloom bug:
    /// 1. Reproduces legacy `raise` blowing out an indoor store (`room_luma=0.35`)
    ///    next to a sunlit window (`all=5.0`, left-aligned SH) with unoccluded
    ///    `CS_ScreenProbe_RayMiss` sky leak (`was=30.0..64.0`) to >25.0 HDR white,
    ///    and proves `VICTORY_INDOOR_BLOOM_FIX=1` caps it cleanly (`<= 0.88`,
    ///    >30x reduction) while leaving warm lamps and bright outdoor scenes
    ///    (`room_luma=4.0`) untouched.
    /// 2. Verifies `clamp_reflect` (`R9G9B9E5`) & `clamp_reflect_f32`
    ///    (`R11G11B10_FLOAT`) crush 64.0 floor-slab specular explosions to
    ///    `<= 1.75` even right beside a 5.0-luma storefront window while keeping
    ///    green "CASH HERE" neon reflections (`[0.10, 0.80, 0.15]`) intact.
    /// 3. Verifies `clear_air` (`AMBIENT_AIR_ROOM`) caps near indoor fog to
    ///    `min(room_luma, seen_luma)` and scrubs `NaN` to `0.0`.
    /// 4. Verifies 64-thread `groupshared`-tiled `gather` (`AMBIENT_FAST`)
    ///    matches legacy 16-thread `gather` within `< 1e-3` and sets
    ///    `points[POINTS_READY].x == 1.0`.
    #[test]
    fn robbery_bloom_reproduces_indoor_white_blowout_and_verifies_fix_on_gpu() {
        use crate::host::transition;
        use crate::indirect::tests::WarpHarness;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_FLOAT,
            DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC,
        };

        let mut gpu = WarpHarness::new().expect("a D3D12 WARP adapter");
        let legacy_opts = ShaderOpts {
            fast: false,
            guard: false,
            air_room: false,
            hold: 0.0,
            sky_cap: false,
            indoor_cap: false,
            clamp_reflect: false,
        };
        let fixed_opts = ShaderOpts {
            fast: true,
            guard: true,
            air_room: true,
            hold: 0.5,
            sky_cap: false,
            indoor_cap: true,
            clamp_reflect: true,
        };
        let legacy = make_with(&gpu.device, |b| Some(gpu.default_uav(b)), legacy_opts)
            .expect("legacy ambient pass");
        let fixed = make_with(&gpu.device, |b| Some(gpu.default_uav(b)), fixed_opts)
            .expect("fixed ambient pass");

        let luma = |c: [f32; 3]| c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722;
        let f32_to_f16 = |v: f32| -> u16 {
            if v.is_nan() {
                return 0x7e00;
            }
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let mant = (bits >> 13) & 0x3ff;
            if exp <= 0 {
                sign
            } else if exp >= 31 {
                sign | 0x7c00
            } else {
                sign | ((exp as u16) << 10) | (mant as u16)
            }
        };
        let f16_to_f32 = |h: u16| -> f32 {
            let sign = u32::from(h & 0x8000) << 16;
            let exp = (h >> 10) & 0x1f;
            let mant = u32::from(h & 0x3ff);
            if exp == 0 {
                f32::from_bits(sign)
            } else if exp == 31 {
                f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
            } else {
                f32::from_bits(sign | ((u32::from(exp) + 112) << 23) | (mant << 13))
            }
        };

        // SAFETY: plain D3D12 WARP resource/descriptor setup and synchronous submit_and_wait.
        unsafe {
            let make_buf = |heap_type, width, state| -> ID3D12Resource {
                let mut res: Option<ID3D12Resource> = None;
                gpu.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: width,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut res,
                    )
                    .unwrap();
                res.unwrap()
            };
            let make_tex2d = |w, h, fmt: DXGI_FORMAT, flags| -> ID3D12Resource {
                let mut res: Option<ID3D12Resource> = None;
                gpu.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: w,
                            Height: h,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: fmt,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Flags: flags,
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut res,
                    )
                    .unwrap();
                res.unwrap()
            };
            let make_tex3d = |w, h, d, fmt: DXGI_FORMAT| -> ID3D12Resource {
                let mut res: Option<ID3D12Resource> = None;
                gpu.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                            Width: w,
                            Height: h,
                            DepthOrArraySize: d,
                            MipLevels: 1,
                            Format: fmt,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut res,
                    )
                    .unwrap();
                res.unwrap()
            };

            let light = make_tex2d(8, 1, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            let f16_tex = make_tex2d(8, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            let depth = make_tex2d(8, 1, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE);
            let vol = make_tex3d(4, 4, 4, DXGI_FORMAT_R16G16B16A16_FLOAT);

            let up_light = make_buf(D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_STATE_GENERIC_READ);
            let up_f16 = make_buf(D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_STATE_GENERIC_READ);
            let up_depth = make_buf(D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_STATE_GENERIC_READ);
            let up_vol = make_buf(D3D12_HEAP_TYPE_UPLOAD, 4096, D3D12_RESOURCE_STATE_GENERIC_READ);
            let up_cells = make_buf(D3D12_HEAP_TYPE_UPLOAD, CELL_BYTES, D3D12_RESOURCE_STATE_GENERIC_READ);
            let up_points = make_buf(D3D12_HEAP_TYPE_UPLOAD, POINT_BYTES_GUARDED, D3D12_RESOURCE_STATE_GENERIC_READ);
            let rb_light = make_buf(D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_STATE_COPY_DEST);
            let rb_f16 = make_buf(D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_STATE_COPY_DEST);
            let rb_vol = make_buf(D3D12_HEAP_TYPE_READBACK, 4096, D3D12_RESOURCE_STATE_COPY_DEST);
            let rb_pts_a = make_buf(D3D12_HEAP_TYPE_READBACK, POINT_BYTES, D3D12_RESOURCE_STATE_COPY_DEST);
            let rb_pts_b = make_buf(D3D12_HEAP_TYPE_READBACK, POINT_BYTES_GUARDED, D3D12_RESOURCE_STATE_COPY_DEST);

            // Heap slots: 0=depth SRV, 1=light UAV, 2=f16_tex UAV, 3=vol UAV.
            let heap: ID3D12DescriptorHeap = gpu
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 4,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .unwrap();
            let step = gpu.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + i * step,
            };
            let gpu_h = |i: usize| D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: heap.GetGPUDescriptorHandleForHeapStart().ptr + (i * step) as u64,
            };
            gpu.device.CreateShaderResourceView(&depth, None, cpu(0));
            gpu.device.CreateUnorderedAccessView(&light, None::<&ID3D12Resource>, None, cpu(1));
            gpu.device.CreateUnorderedAccessView(&f16_tex, None::<&ID3D12Resource>, None, cpu(2));
            gpu.device.CreateUnorderedAccessView(&vol, None::<&ID3D12Resource>, None, cpu(3));

            let placed_2d = |res: &ID3D12Resource, fmt, w, pitch| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(res),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: fmt,
                            Width: w,
                            Height: 1,
                            Depth: 1,
                            RowPitch: pitch,
                        },
                    },
                },
            };
            let placed_3d = |res: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(res),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                            Width: 4,
                            Height: 4,
                            Depth: 4,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let sub0 = |res: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(res),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };

            let mut ptr = std::ptr::null_mut();
            up_depth.Map(0, None, Some(&mut ptr)).unwrap();
            for i in 0..8usize {
                ptr.cast::<f32>().add(i).write(0.1);
            }
            up_depth.Unmap(0, None);
            gpu.list.CopyTextureRegion(&sub0(&depth), 0, 0, 0, &placed_2d(&up_depth, DXGI_FORMAT_R32_FLOAT, 8, 256), None);
            gpu.list.ResourceBarrier(&[transition(
                &depth,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            gpu.submit_and_wait();

            // Helper to upload room mean + directional SH points into both passes.
            let upload_env = |gpu: &mut WarpHarness, room: [f32; 3], sh_dir: [f32; 3], sh_all: f32| {
                let mut p = std::ptr::null_mut();
                up_cells.Map(0, None, Some(&mut p)).unwrap();
                std::ptr::write_bytes(p.cast::<u8>(), 0, CELL_BYTES as usize);
                let mean_at = p.cast::<f32>().add((CELLS as usize) * 4);
                std::ptr::copy_nonoverlapping([room[0], room[1], room[2], 1.0].as_ptr(), mean_at, 4);
                up_cells.Unmap(0, None);

                up_points.Map(0, None, Some(&mut p)).unwrap();
                let floats = p.cast::<f32>();
                let n_sh = (160 * 90 * 3) as usize;
                for i in 0..n_sh {
                    std::ptr::copy_nonoverlapping([sh_dir[0], sh_dir[1], sh_dir[2], sh_all].as_ptr(), floats.add(i * 4), 4);
                }
                std::ptr::copy_nonoverlapping([1.0f32, 0.0, 0.0, 0.0].as_ptr(), floats.add(n_sh * 4), 4);
                up_points.Unmap(0, None);

                gpu.list.CopyBufferRegion(&legacy.cells, 0, &up_cells, 0, CELL_BYTES);
                gpu.list.CopyBufferRegion(&legacy.points, 0, &up_points, 0, POINT_BYTES);
                gpu.list.CopyBufferRegion(&fixed.cells, 0, &up_cells, 0, CELL_BYTES);
                gpu.list.CopyBufferRegion(&fixed.points, 0, &up_points, 0, POINT_BYTES_GUARDED);
                gpu.list.ResourceBarrier(&[
                    transition(&legacy.cells, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    transition(&legacy.points, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    transition(&fixed.cells, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    transition(&fixed.points, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                ]);
                gpu.submit_and_wait();
            };

            let run_raise = |gpu: &mut WarpHarness, pass: &Pass, pixels: &[[f32; 3]; 4], most_v: f32, once_v: f32| -> [[f32; 3]; 4] {
                let mut p = std::ptr::null_mut();
                up_light.Map(0, None, Some(&mut p)).unwrap();
                for (i, &rgb) in pixels.iter().enumerate() {
                    p.cast::<u32>().add(i).write(pack_rgb9e5(rgb));
                }
                up_light.Unmap(0, None);
                gpu.list.CopyTextureRegion(&sub0(&light), 0, 0, 0, &placed_2d(&up_light, DXGI_FORMAT_R32_UINT, 8, 256), None);
                gpu.list.ResourceBarrier(&[transition(
                    &light,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                let mut w = [0u32; 13];
                w[0] = 0.8f32.to_bits(); // level
                w[3] = 0.6f32.to_bits(); // radius
                w[4] = 0.1f32.to_bits(); // near
                w[5] = 0.45f32.to_bits(); // tan_y
                w[6] = 4; // width
                w[7] = 1; // height
                w[8] = 0.04f32.to_bits(); // follow
                w[9] = most_v.to_bits();
                w[11] = once_v.to_bits();
                gpu.list.SetDescriptorHeaps(&[Some(heap.clone())]);
                gpu.list.SetComputeRootSignature(&pass.root);
                gpu.list.SetPipelineState(&pass.raise);
                gpu.list.SetComputeRoot32BitConstants(0, 13, w.as_ptr().cast(), 0);
                gpu.list.SetComputeRootDescriptorTable(1, gpu_h(0));
                gpu.list.SetComputeRootDescriptorTable(2, gpu_h(1));
                gpu.list.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
                gpu.list.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
                gpu.list.Dispatch(1, 1, 1);
                gpu.list.ResourceBarrier(&[transition(
                    &light,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                gpu.list.CopyTextureRegion(&placed_2d(&rb_light, DXGI_FORMAT_R32_UINT, 8, 256), 0, 0, 0, &sub0(&light), None);
                gpu.list.ResourceBarrier(&[transition(
                    &light,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
                gpu.submit_and_wait();
                rb_light.Map(0, None, Some(&mut p)).unwrap();
                let raw = std::slice::from_raw_parts(p.cast::<u32>(), 4);
                let out = [
                    unpack_rgb9e5(raw[0]),
                    unpack_rgb9e5(raw[1]),
                    unpack_rgb9e5(raw[2]),
                    unpack_rgb9e5(raw[3]),
                ];
                rb_light.Unmap(0, None);
                out
            };

            // --- Part A: Robbery indoor store blowout reproducer + fix ---
            // Dark indoor store (room_luma=0.35), bright sunlit storefront window
            // (all=5.0, SH aligned with surface normal (0,0,-1)).
            upload_env(&mut gpu, [0.35, 0.35, 0.35], [0.0, 0.0, -5.0], 5.0);
            let robbery_in = [
                [30.0, 30.0, 30.0], // unoccluded screen-probe sky leak
                [64.0, 64.0, 64.0], // nuclear white blowout
                [0.05, 0.05, 0.05], // dark store wall / Lucia's left torso edge
                [0.70, 0.45, 0.25], // warm indoor lamp bounce
            ];
            let legacy_out = run_raise(&mut gpu, &legacy, &robbery_in, 4.0, 0.0);
            assert!(
                luma(legacy_out[0]) > 25.0 && luma(legacy_out[1]) > 28.0 && luma(legacy_out[2]) > 7.0,
                "legacy raise must reproduce nuclear indoor white blowout, got {legacy_out:?}"
            );

            let fixed_out = run_raise(&mut gpu, &fixed, &robbery_in, 1.5, 1.0);
            assert!(
                luma(fixed_out[0]) <= 0.88 && luma(fixed_out[1]) <= 0.88,
                "fixed raise must crush 30-64x sky leak to <= 0.88 (sky_cap=0.84), got {fixed_out:?}"
            );
            assert!(
                luma(fixed_out[2]) <= 0.74 && luma(fixed_out[2]) >= 0.55,
                "fixed raise must bound dark wall bounce near window to ~0.70, got {fixed_out:?}"
            );
            assert!(
                luma(fixed_out[3]) >= 0.45,
                "fixed raise must preserve warm indoor lamp bounce, got {fixed_out:?}"
            );

            // Bright outdoor preservation check (room_luma=4.0, all=4.0).
            gpu.list.ResourceBarrier(&[
                transition(&legacy.cells, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
                transition(&legacy.points, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
                transition(&fixed.cells, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
                transition(&fixed.points, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            gpu.submit_and_wait();
            upload_env(&mut gpu, [4.0, 4.0, 4.0], [0.0, 0.0, 0.0], 4.0);
            let outdoor_out = run_raise(&mut gpu, &fixed, &[[4.5, 4.5, 4.5]; 4], 1.5, 1.0);
            assert!(
                luma(outdoor_out[0]) > 4.2,
                "bright outdoor scene must stay bright under INDOOR_BLOOM_CAP, got {outdoor_out:?}"
            );

            // --- Part B: CLAMP_REFLECT (R9G9B9E5) & CLAMP_REFLECT_F32 (float) ---
            gpu.list.ResourceBarrier(&[
                transition(&legacy.cells, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
                transition(&legacy.points, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
                transition(&fixed.cells, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
                transition(&fixed.points, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            gpu.submit_and_wait();
            upload_env(&mut gpu, [0.35, 0.35, 0.35], [0.0, 0.0, 0.0], 5.0);

            let refl_in = [
                [64.0, 64.0, 64.0], // nuclear white floor reflection slab
                [0.10, 0.80, 0.15], // green "CASH HERE" neon reflection
                [0.30, 0.30, 0.30], // subtle glossy counter reflection
                [600.0, 600.0, 600.0], // extreme specular spike
            ];
            up_light.Map(0, None, Some(&mut ptr)).unwrap();
            for (i, &rgb) in refl_in.iter().enumerate() {
                ptr.cast::<u32>().add(i).write(pack_rgb9e5(rgb));
            }
            up_light.Unmap(0, None);
            up_f16.Map(0, None, Some(&mut ptr)).unwrap();
            let h = ptr.cast::<u16>();
            for (i, &rgb) in refl_in.iter().enumerate() {
                let c = if i == 3 { [f32::NAN, 10.0, 10.0] } else { rgb };
                h.add(i * 4).write(f32_to_f16(c[0]));
                h.add(i * 4 + 1).write(f32_to_f16(c[1]));
                h.add(i * 4 + 2).write(f32_to_f16(c[2]));
                h.add(i * 4 + 3).write(f32_to_f16(1.0));
            }
            up_f16.Unmap(0, None);

            gpu.list.CopyTextureRegion(&sub0(&light), 0, 0, 0, &placed_2d(&up_light, DXGI_FORMAT_R32_UINT, 8, 256), None);
            gpu.list.CopyTextureRegion(&sub0(&f16_tex), 0, 0, 0, &placed_2d(&up_f16, DXGI_FORMAT_R16G16B16A16_FLOAT, 8, 256), None);
            gpu.list.ResourceBarrier(&[
                transition(&light, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                transition(&f16_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ]);
            let mut rw = [0u32; 13];
            rw[0] = 0.8f32.to_bits(); // level
            rw[10] = 3.0f32.to_bits(); // air = reflect_cap = 3.0
            gpu.list.SetDescriptorHeaps(&[Some(heap.clone())]);
            gpu.list.SetComputeRootSignature(&fixed.root);
            gpu.list.SetComputeRoot32BitConstants(0, 13, rw.as_ptr().cast(), 0);
            gpu.list.SetComputeRootUnorderedAccessView(3, fixed.cells.GetGPUVirtualAddress());
            gpu.list.SetComputeRootUnorderedAccessView(4, fixed.points.GetGPUVirtualAddress());

            gpu.list.SetPipelineState(fixed.clamp_reflect.as_ref().expect("clamp_reflect PSO"));
            gpu.list.SetComputeRootDescriptorTable(1, gpu_h(1));
            gpu.list.SetComputeRootDescriptorTable(2, gpu_h(1));
            gpu.list.Dispatch(1, 1, 1);

            gpu.list.SetPipelineState(fixed.clamp_reflect_f32.as_ref().expect("clamp_reflect_f32 PSO"));
            gpu.list.SetComputeRootDescriptorTable(1, gpu_h(2));
            gpu.list.SetComputeRootDescriptorTable(2, gpu_h(2));
            gpu.list.Dispatch(1, 1, 1);

            gpu.list.ResourceBarrier(&[
                transition(&light, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&f16_tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            gpu.list.CopyTextureRegion(&placed_2d(&rb_light, DXGI_FORMAT_R32_UINT, 8, 256), 0, 0, 0, &sub0(&light), None);
            gpu.list.CopyTextureRegion(&placed_2d(&rb_f16, DXGI_FORMAT_R16G16B16A16_FLOAT, 8, 256), 0, 0, 0, &sub0(&f16_tex), None);
            gpu.submit_and_wait();

            rb_light.Map(0, None, Some(&mut ptr)).unwrap();
            let got_packed = std::slice::from_raw_parts(ptr.cast::<u32>(), 4);
            let p0 = unpack_rgb9e5(got_packed[0]);
            let p1 = unpack_rgb9e5(got_packed[1]);
            let p2 = unpack_rgb9e5(got_packed[2]);
            let p3 = unpack_rgb9e5(got_packed[3]);
            rb_light.Unmap(0, None);
            // cap = 3.0 * (min(5.0, 0.35*2.0) * 0.8) = 1.68
            assert!(luma(p0) <= 1.75 && luma(p3) <= 1.75, "packed floor slab not capped: p0={p0:?} p3={p3:?}");
            assert!((p1[1] - 0.80).abs() < 0.02 && p1[0] < 0.12, "green neon reflection distorted: {p1:?}");
            assert!((p2[0] - 0.30).abs() < 0.02, "subtle reflection distorted: {p2:?}");

            rb_f16.Map(0, None, Some(&mut ptr)).unwrap();
            let got_h = std::slice::from_raw_parts(ptr.cast::<u16>(), 16);
            let f0 = [f16_to_f32(got_h[0]), f16_to_f32(got_h[1]), f16_to_f32(got_h[2])];
            let f1 = [f16_to_f32(got_h[4]), f16_to_f32(got_h[5]), f16_to_f32(got_h[6])];
            let f3 = [f16_to_f32(got_h[12]), f16_to_f32(got_h[13]), f16_to_f32(got_h[14])];
            rb_f16.Unmap(0, None);
            assert!(luma(f0) <= 1.75, "float floor slab not capped: {f0:?}");
            assert!((f1[1] - 0.80).abs() < 0.02, "float neon reflection distorted: {f1:?}");
            assert_eq!(f3, [0.0, 0.0, 0.0], "float NaN not scrubbed to 0: {f3:?}");

            // --- Part C: clear_air (AMBIENT_AIR_ROOM + NaN scrub) ---
            // Dark corner seen_luma=0.10 inside room_luma=0.35: slice z=0 must cap at min(0.35, 0.10) = 0.10.
            gpu.list.ResourceBarrier(&[
                transition(&legacy.cells, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
                transition(&legacy.points, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
                transition(&fixed.cells, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
                transition(&fixed.points, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            gpu.submit_and_wait();
            upload_env(&mut gpu, [0.35, 0.35, 0.35], [0.0, 0.0, 0.0], 0.10);

            up_vol.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::write_bytes(ptr.cast::<u8>(), 0, 4096);
            // Voxel (0,0,0) = [10, 10, 10]; Voxel (1,0,0) = [NaN, 5, 5].
            let vh = ptr.cast::<u16>();
            for ch in 0..3 {
                vh.add(ch).write(f32_to_f16(10.0));
            }
            vh.add(4).write(0x7e00);
            vh.add(5).write(f32_to_f16(5.0));
            vh.add(6).write(f32_to_f16(5.0));
            up_vol.Unmap(0, None);

            gpu.list.CopyTextureRegion(&sub0(&vol), 0, 0, 0, &placed_3d(&up_vol), None);
            gpu.list.ResourceBarrier(&[transition(
                &vol,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            let mut aw = [0u32; 13];
            aw[10] = 1.0f32.to_bits(); // air/alpha cap = 1.0
            gpu.list.SetDescriptorHeaps(&[Some(heap.clone())]);
            gpu.list.SetComputeRootSignature(&fixed.root);
            gpu.list.SetPipelineState(&fixed.air);
            gpu.list.SetComputeRoot32BitConstants(0, 13, aw.as_ptr().cast(), 0);
            gpu.list.SetComputeRootDescriptorTable(1, gpu_h(3));
            gpu.list.SetComputeRootDescriptorTable(2, gpu_h(3));
            gpu.list.SetComputeRootUnorderedAccessView(3, fixed.cells.GetGPUVirtualAddress());
            gpu.list.SetComputeRootUnorderedAccessView(4, fixed.points.GetGPUVirtualAddress());
            gpu.list.Dispatch(1, 1, 2);
            gpu.list.ResourceBarrier(&[transition(
                &vol,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            gpu.list.CopyTextureRegion(&placed_3d(&rb_vol), 0, 0, 0, &sub0(&vol), None);
            gpu.submit_and_wait();

            rb_vol.Map(0, None, Some(&mut ptr)).unwrap();
            let got_v = std::slice::from_raw_parts(ptr.cast::<u16>(), 8);
            let v0 = [f16_to_f32(got_v[0]), f16_to_f32(got_v[1]), f16_to_f32(got_v[2])];
            let v1 = [f16_to_f32(got_v[4]), f16_to_f32(got_v[5]), f16_to_f32(got_v[6])];
            rb_vol.Unmap(0, None);
            assert!(
                luma(v0) <= 0.11,
                "AMBIENT_AIR_ROOM must cap near fog at min(room=0.35, seen=0.10)=0.10, got {v0:?}"
            );
            assert_eq!(v1, [0.0, 0.0, 0.0], "clear_air must scrub NaN voxel to 0, got {v1:?}");

            // --- Part D: 64-thread tiled gather (AMBIENT_FAST) equivalence + POINTS_READY ---
            gpu.list.ResourceBarrier(&[
                transition(&legacy.cells, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
                transition(&fixed.cells, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
                transition(&fixed.points, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            gpu.submit_and_wait();
            up_points.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::write_bytes(ptr.cast::<u8>(), 0, POINT_BYTES_GUARDED as usize);
            up_points.Unmap(0, None);
            up_cells.Map(0, None, Some(&mut ptr)).unwrap();
            let cf = ptr.cast::<f32>();
            for i in 0..(CELLS as usize) {
                let x = (i % 64) as f32;
                let y = (i / 64) as f32;
                let bright = if x < 16.0 { 4.0 } else { 0.25 };
                std::ptr::copy_nonoverlapping([bright, bright * 0.9, bright * 0.8, 1.0].as_ptr(), cf.add(i * 4), 4);
                let pos = [(x - 32.0) * 0.2, (y - 18.0) * 0.2, 2.0 + (i % 5) as f32 * 0.5];
                std::ptr::copy_nonoverlapping(
                    [pos[0], pos[1], pos[2], pos[2] * pos[2]].as_ptr(),
                    cf.add((CELLS as usize + 1 + i) * 4),
                    4,
                );
            }
            std::ptr::copy_nonoverlapping([0.5f32, 0.5, 0.5, 1.0].as_ptr(), cf.add((CELLS as usize) * 4), 4);
            up_cells.Unmap(0, None);

            gpu.list.CopyBufferRegion(&legacy.cells, 0, &up_cells, 0, CELL_BYTES);
            gpu.list.CopyBufferRegion(&fixed.cells, 0, &up_cells, 0, CELL_BYTES);
            gpu.list.CopyBufferRegion(&fixed.points, 0, &up_points, 0, POINT_BYTES_GUARDED);
            gpu.list.ResourceBarrier(&[
                transition(&legacy.cells, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                transition(&fixed.cells, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                transition(&fixed.points, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ]);

            let mut gw = [0u32; 13];
            gw[4] = 0.1f32.to_bits();
            gw[5] = 0.45f32.to_bits();
            gw[6] = 8;
            gw[7] = 1;
            gpu.list.SetDescriptorHeaps(&[Some(heap.clone())]);

            gpu.list.SetComputeRootSignature(&legacy.root);
            gpu.list.SetPipelineState(&legacy.gather);
            gpu.list.SetComputeRoot32BitConstants(0, 13, gw.as_ptr().cast(), 0);
            gpu.list.SetComputeRootDescriptorTable(1, gpu_h(0));
            gpu.list.SetComputeRootDescriptorTable(2, gpu_h(1));
            gpu.list.SetComputeRootUnorderedAccessView(3, legacy.cells.GetGPUVirtualAddress());
            gpu.list.SetComputeRootUnorderedAccessView(4, legacy.points.GetGPUVirtualAddress());
            let (lx, ly, lz) = gather_dispatch(false);
            gpu.list.Dispatch(lx, ly, lz);

            gpu.list.SetComputeRootSignature(&fixed.root);
            gpu.list.SetPipelineState(&fixed.gather);
            gpu.list.SetComputeRoot32BitConstants(0, 13, gw.as_ptr().cast(), 0);
            gpu.list.SetComputeRootDescriptorTable(1, gpu_h(0));
            gpu.list.SetComputeRootDescriptorTable(2, gpu_h(1));
            gpu.list.SetComputeRootUnorderedAccessView(3, fixed.cells.GetGPUVirtualAddress());
            gpu.list.SetComputeRootUnorderedAccessView(4, fixed.points.GetGPUVirtualAddress());
            let (fx, fy, fz) = gather_dispatch(true);
            gpu.list.Dispatch(fx, fy, fz);

            gpu.list.ResourceBarrier(&[
                transition(&legacy.points, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&fixed.points, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            gpu.list.CopyBufferRegion(&rb_pts_a, 0, &legacy.points, 0, POINT_BYTES);
            gpu.list.CopyBufferRegion(&rb_pts_b, 0, &fixed.points, 0, POINT_BYTES_GUARDED);
            gpu.submit_and_wait();

            let mut pa = std::ptr::null_mut();
            let mut pb = std::ptr::null_mut();
            rb_pts_a.Map(0, None, Some(&mut pa)).unwrap();
            rb_pts_b.Map(0, None, Some(&mut pb)).unwrap();
            let a = std::slice::from_raw_parts(pa.cast::<f32>(), (POINT_BYTES / 4) as usize);
            let b = std::slice::from_raw_parts(pb.cast::<f32>(), (POINT_BYTES_GUARDED / 4) as usize);
            let mut max_diff = 0.0f32;
            for i in 0..(160 * 90 * 3 * 4) {
                max_diff = max_diff.max((a[i] - b[i]).abs());
            }
            let ready = b[160 * 90 * 3 * 4];
            rb_pts_a.Unmap(0, None);
            rb_pts_b.Unmap(0, None);
            assert!(max_diff < 1e-3, "tiled 64-thread gather diverged from legacy by {max_diff}");
            assert_eq!(ready, 1.0, "AMBIENT_GUARD must mark POINTS_READY == 1.0");
        }
    }

    #[test]
    fn reflect_v2_switches_opt_in_and_unset_exact_source() {
        use std::ffi::OsStr;

        // Unset / non-opt-in values stay OFF.
        assert!(!fast_for(None));
        assert!(!fast_for(Some(OsStr::new("0"))));
        assert!(!fast_for(Some(OsStr::new("true"))));
        assert!(fast_for(Some(OsStr::new("1"))));

        assert_eq!(reflect_miss_seed_for(None), MissSeed::Off);
        assert_eq!(reflect_miss_seed_for(Some(OsStr::new("0"))), MissSeed::Off);
        assert_eq!(reflect_miss_seed_for(Some(OsStr::new("true"))), MissSeed::Off);
        assert_eq!(reflect_miss_seed_for(Some(OsStr::new("1"))), MissSeed::All);
        assert_eq!(reflect_miss_seed_for(Some(OsStr::new("opaque"))), MissSeed::OpaqueOnly);
        assert_eq!(reflect_miss_seed_for(Some(OsStr::new("OPAQUE"))), MissSeed::OpaqueOnly);

        assert!(!miss_seed_covers(MissSeed::Off, MISS_OPAQUE));
        assert!(miss_seed_covers(MissSeed::All, MISS_OPAQUE));
        assert!(miss_seed_covers(MissSeed::All, MISS_ALPHA));
        assert!(!miss_seed_covers(MissSeed::All, 2));
        assert!(miss_seed_covers(MissSeed::OpaqueOnly, MISS_OPAQUE));
        assert!(!miss_seed_covers(MissSeed::OpaqueOnly, MISS_ALPHA));

        assert_eq!(miss_params(None, true), None);
        assert_eq!(
            miss_params(Some(Specular { share: 1.0, sky: 0.6, cap: 1.5 }), false),
            Some((1.0, 0.6, 1.5))
        );
        assert_eq!(
            miss_params(Some(Specular { share: 1.0, sky: 0.6, cap: 1.5 }), true),
            Some((1.0, 0.0, 1.5))
        );

        assert_eq!(parse_hold(None), 0.0);
        assert_eq!(parse_hold(Some("")), 0.0);
        assert_eq!(parse_hold(Some("0")), 0.0);
        assert_eq!(parse_hold(Some("0.6")), 0.6);
        assert_eq!(parse_hold(Some("5.0")), 0.9);
        assert_eq!(parse_hold(Some("-1")), 0.0);
        assert_eq!(parse_hold(Some("nan")), 0.0);

        assert!(!guard_for(None));
        assert!(!guard_for(Some(OsStr::new("0"))));
        assert!(guard_for(Some(OsStr::new("1"))));

        assert_eq!(alpha_from(""), 0.0);
        assert_eq!(alpha_from("0"), 0.0);
        assert_eq!(alpha_from("off"), 0.0);
        assert_eq!(alpha_from("-1"), 0.0);
        assert_eq!(alpha_from("1"), 1.0);
        assert_eq!(alpha_from("0.75"), 0.75);
        assert_eq!(role_with_alpha(b"..CS_SpatialFilterAlpha_1234abcd..", false), None);
        assert_eq!(role_with_alpha(b"..CS_SpatialFilterAlpha_1234abcd..", true), Some(Role::Alpha));

        assert_eq!(point_bytes(false), POINT_BYTES);
        assert_eq!(point_bytes(true), POINT_BYTES + 16);
        assert_eq!(gather_dispatch(false), (20, 45, 1));
        assert_eq!(gather_dispatch(true), (20, 12, 1));

        // Gather policy in Role::Miss:
        // - legacy (!fast): always gathers unless deduped (`skip_gather`).
        assert!(should_gather_in_miss(false, false, true, false, true));
        assert!(!should_gather_in_miss(false, true, true, false, true));
        // - fast + diffuse estimate + guarded: never runs redundant gather in Role::Miss.
        assert!(!should_gather_in_miss(true, false, true, true, false));
        assert!(!should_gather_in_miss(true, false, true, true, true));
        // - fast + diffuse estimate + unguarded: gathers once before first Resolve, then skips.
        assert!(should_gather_in_miss(true, false, true, false, false));
        assert!(!should_gather_in_miss(true, false, true, false, true));
        // - fast without diffuse estimate (`VICTORY_AMBIENT=0` or `constant:...`): still gathers (deduped).
        assert!(should_gather_in_miss(true, false, false, true, true));
        assert!(!should_gather_in_miss(true, true, false, true, true));

        // Unset default preserves exact legacy shader source string.
        assert_eq!(shader_source("GATHER", false, 0.0, false, false), format!("#define GATHER\n{SOURCE}"));
        assert_eq!(shader_source("REFLECT", false, 0.0, false, false), format!("#define REFLECT\n{SOURCE}"));
    }

    #[test]
    fn reflect_v2_all_passes_compile_all_variants() {
        let passes = [
            ("KEEP", s!("keep")),
            ("KEEP", s!("mean")),
            ("PLACE", s!("place")),
            ("GATHER", s!("gather")),
            ("RAISE", s!("raise")),
            ("AIR", s!("clear_air")),
            ("REFLECT", s!("reflect_light")),
            ("BOUND", s!("bound_light")),
        ];
        for (guarded, hold_share, fast_mode, sky_cap) in [
            (false, 0.0, false, false),
            (true, 0.0, false, false),
            (false, 0.6, false, false),
            (false, 0.0, true, false),
            (false, 0.0, false, true),
            (true, 0.6, true, true),
        ] {
            for (part, entry) in passes {
                let src = shader_source(part, guarded, hold_share, fast_mode, sky_cap);
                let code = crate::host::compile(&src, entry, s!("cs_5_1"));
                assert!(
                    code.is_ok(),
                    "part={part} guard={guarded} hold={hold_share} fast={fast_mode} cap={sky_cap}: {:?}",
                    code.err()
                );
            }
        }
    }

    fn pack_r11g11b10_bits(c: [f32; 3]) -> u32 {
        fn enc(v: f32, mbits: u32) -> u32 {
            let bits = v.to_bits();
            let sign = bits >> 31;
            let exp = ((bits >> 23) & 0xff) as i32;
            let mant = bits & 0x7fffff;
            if exp == 0xff {
                let e = 0x1f << mbits;
                return if mant != 0 { e | 1 } else if sign != 0 { 0 } else { e };
            }
            if sign != 0 {
                return 0;
            }
            let e = exp - 127 + 15;
            if e <= 0 {
                0
            } else if e >= 31 {
                (30 << mbits) | ((1 << mbits) - 1)
            } else {
                ((e as u32) << mbits) | (mant >> (23 - mbits))
            }
        }
        enc(c[0], 6) | (enc(c[1], 6) << 11) | (enc(c[2], 5) << 22)
    }

    fn unpack_r11g11b10_bits(word: u32) -> [f32; 3] {
        fn dec(v: u32, mbits: u32) -> f32 {
            let e = (v >> mbits) & 0x1f;
            let m = v & ((1 << mbits) - 1);
            if e == 0 {
                (m as f32) * 2.0f32.powi(-14 - mbits as i32)
            } else if e == 31 {
                if m == 0 { f32::INFINITY } else { f32::NAN }
            } else {
                (1.0 + (m as f32) / ((1 << mbits) as f32)) * 2.0f32.powi(e as i32 - 15)
            }
        }
        [dec(word & 0x7ff, 6), dec((word >> 11) & 0x7ff, 6), dec((word >> 22) & 0x3ff, 5)]
    }

    #[test]
    fn reflect_v2_tiled_gather_matches_legacy_and_guards_on_hardware_and_warp() {
        use crate::host::transition;
        use crate::indirect::tests::WarpHarness;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_FLOAT, DXGI_SAMPLE_DESC};
        use windows::core::Interface;

        let debug = cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DEBUG");
        if debug {
            let _ = host();
        }

        let mut ran = 0;
        for (label, software) in [("hardware", false), ("warp", true)] {
            let Some(mut harness) = WarpHarness::on(software) else {
                eprintln!("no {label} D3D12 device; skipped");
                continue;
            };
            let legacy = make_with(
                &harness.device,
                |b| Some(harness.default_uav(b)),
                ShaderOpts {
                    fast: false,
                    guard: false,
                    air_room: false,
                    hold: 0.0,
                    sky_cap: false,
                    indoor_cap: false,
                    clamp_reflect: false,
                },
            )
            .expect("legacy pass builds");
            let tiled = make_with(
                &harness.device,
                |b| Some(harness.default_uav(b)),
                ShaderOpts {
                    fast: true,
                    guard: true,
                    air_room: false,
                    hold: 0.0,
                    sky_cap: false,
                    indoor_cap: false,
                    clamp_reflect: false,
                },
            )
            .expect("tiled guarded pass builds");

            // SAFETY: plain D3D12 resource/descriptor creation and mapped buffers.
            unsafe {
                if let Ok(queue) = harness.device.cast::<ID3D12InfoQueue>() {
                    queue.ClearStoredMessages();
                }
                let make_buf = |heap_type, width, state| -> ID3D12Resource {
                    let mut res: Option<ID3D12Resource> = None;
                    harness
                        .device
                        .CreateCommittedResource(
                            &D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() },
                            D3D12_HEAP_FLAG_NONE,
                            &D3D12_RESOURCE_DESC {
                                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                                Width: width,
                                Height: 1,
                                DepthOrArraySize: 1,
                                MipLevels: 1,
                                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                                ..Default::default()
                            },
                            state,
                            None,
                            &mut res,
                        )
                        .unwrap();
                    res.unwrap()
                };

                let w = 160u32;
                let h = 90u32;
                let row_pitch = ((w * 4 + 255) & !255) as usize;
                let mut depth_res: Option<ID3D12Resource> = None;
                harness
                    .device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: u64::from(w),
                            Height: h,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_R32_FLOAT,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut depth_res,
                    )
                    .unwrap();
                let depth = depth_res.unwrap();

                let up_depth = make_buf(
                    D3D12_HEAP_TYPE_UPLOAD,
                    (row_pitch * h as usize) as u64,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                let up_cells = make_buf(D3D12_HEAP_TYPE_UPLOAD, CELL_BYTES, D3D12_RESOURCE_STATE_GENERIC_READ);
                let up_points_zero = make_buf(
                    D3D12_HEAP_TYPE_UPLOAD,
                    POINT_BYTES_GUARDED,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                let rb_legacy = make_buf(D3D12_HEAP_TYPE_READBACK, POINT_BYTES, D3D12_RESOURCE_STATE_COPY_DEST);
                let rb_tiled = make_buf(
                    D3D12_HEAP_TYPE_READBACK,
                    POINT_BYTES_GUARDED,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );

                // Non-uniform depth gradient + varied 2,304 cell positions and RGB lights.
                let mut ptr = std::ptr::null_mut();
                up_depth.Map(0, None, Some(&mut ptr)).unwrap();
                let base = ptr.cast::<u8>();
                for y in 0..h as usize {
                    let row = base.add(y * row_pitch).cast::<f32>();
                    for x in 0..w as usize {
                        let d = 0.01 + 0.09 * ((x * 7 + y * 13) % 100) as f32 / 100.0;
                        row.add(x).write(d);
                    }
                }
                up_depth.Unmap(0, None);

                up_cells.Map(0, None, Some(&mut ptr)).unwrap();
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, CELL_BYTES as usize);
                let f = ptr.cast::<f32>();
                for i in 0..CELLS as usize {
                    let cx = (i % 64) as f32;
                    let cy = (i / 64) as f32;
                    let r = 0.2 + 0.8 * ((i * 17) % 31) as f32 / 31.0;
                    let g = 0.1 + 0.7 * ((i * 23) % 29) as f32 / 29.0;
                    let b = 0.15 + 0.6 * ((i * 11) % 37) as f32 / 37.0;
                    std::ptr::copy_nonoverlapping([r, g, b, 1.0].as_ptr(), f.add(i * 4), 4);
                    let px = (cx - 32.0) * 0.15;
                    let py = (18.0 - cy) * 0.15;
                    let pz = 2.0 + ((i * 19) % 40) as f32 * 0.2;
                    std::ptr::copy_nonoverlapping(
                        [px, py, pz, pz * pz].as_ptr(),
                        f.add((CELLS as usize + 1 + i) * 4),
                        4,
                    );
                }
                // First test guarded gather with `cells[CELLS].a = 0.0` (unready).
                std::ptr::copy_nonoverlapping([0.4f32, 0.35, 0.3, 0.0].as_ptr(), f.add((CELLS as usize) * 4), 4);
                up_cells.Unmap(0, None);

                up_points_zero.Map(0, None, Some(&mut ptr)).unwrap();
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, POINT_BYTES_GUARDED as usize);
                up_points_zero.Unmap(0, None);

                let heap: ID3D12DescriptorHeap = harness
                    .device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 2,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .unwrap();
                let cpu0 = heap.GetCPUDescriptorHandleForHeapStart();
                harness.device.CreateShaderResourceView(
                    &depth,
                    Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_FLOAT,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                        },
                    }),
                    cpu0,
                );
                let gpu0 = heap.GetGPUDescriptorHandleForHeapStart();

                let l = &harness.list;
                l.CopyTextureRegion(
                    &D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&depth),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                    },
                    0,
                    0,
                    0,
                    &D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&up_depth),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: 0,
                                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                    Format: DXGI_FORMAT_R32_FLOAT,
                                    Width: w,
                                    Height: h,
                                    Depth: 1,
                                    RowPitch: row_pitch as u32,
                                },
                            },
                        },
                    },
                    None,
                );
                l.CopyBufferRegion(&tiled.cells, 0, &up_cells, 0, CELL_BYTES);
                l.CopyBufferRegion(&tiled.points, 0, &up_points_zero, 0, POINT_BYTES_GUARDED);
                l.ResourceBarrier(&[
                    transition(&depth, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    transition(&tiled.cells, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    transition(&tiled.points, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                ]);

                let mut words = [0u32; 13];
                for (to, v) in words.iter_mut().zip([1.0f32, 0.0, 0.0, 0.6, 0.1, 0.45]) {
                    *to = v.to_bits();
                }
                words[6] = w;
                words[7] = h;

                // 1) Guarded tiled gather with `cells[CELLS].a == 0.0` must skip cleanly.
                l.SetDescriptorHeaps(&[Some(heap.clone())]);
                l.SetComputeRootSignature(&tiled.root);
                l.SetComputeRoot32BitConstants(0, 13, words.as_ptr().cast(), 0);
                l.SetComputeRootDescriptorTable(1, gpu0);
                l.SetComputeRootDescriptorTable(2, gpu0);
                l.SetComputeRootUnorderedAccessView(3, tiled.cells.GetGPUVirtualAddress());
                l.SetComputeRootUnorderedAccessView(4, tiled.points.GetGPUVirtualAddress());
                l.SetPipelineState(&tiled.gather);
                let (gx, gy, gz) = gather_dispatch(true);
                l.Dispatch(gx, gy, gz);
                l.ResourceBarrier(&[transition(
                    &tiled.points,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                l.CopyBufferRegion(&rb_tiled, 0, &tiled.points, 0, POINT_BYTES_GUARDED);
                l.ResourceBarrier(&[transition(
                    &tiled.points,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                harness.submit_and_wait();

                rb_tiled.Map(0, None, Some(&mut ptr)).unwrap();
                let ready_uninit = ptr.cast::<f32>().add((POINT_BYTES / 4) as usize).read();
                let p0_uninit = ptr.cast::<f32>().add(3).read();
                rb_tiled.Unmap(0, None);
                assert_eq!(ready_uninit, 0.0, "{label}: unready tiled gather set POINTS_READY");
                assert_eq!(p0_uninit, 0.0, "{label}: unready tiled gather wrote points[0]");

                // 2) Mark `cells[CELLS].a = 1.0`, run BOTH legacy and tiled gather, compare all 43,200 float4s.
                up_cells.Map(0, None, Some(&mut ptr)).unwrap();
                ptr.cast::<f32>().add((CELLS as usize) * 4 + 3).write(1.0);
                up_cells.Unmap(0, None);

                let l = &harness.list;
                // Buffers decay to COMMON after submit_and_wait(); implicit promotion to COPY_DEST.
                l.CopyBufferRegion(&legacy.cells, 0, &up_cells, 0, CELL_BYTES);
                l.CopyBufferRegion(&tiled.cells, 0, &up_cells, 0, CELL_BYTES);
                l.ResourceBarrier(&[
                    transition(&legacy.cells, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    transition(&tiled.cells, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                ]);

                l.SetDescriptorHeaps(&[Some(heap.clone())]);
                l.SetComputeRootSignature(&legacy.root);
                l.SetComputeRoot32BitConstants(0, 13, words.as_ptr().cast(), 0);
                l.SetComputeRootDescriptorTable(1, gpu0);
                l.SetComputeRootDescriptorTable(2, gpu0);
                l.SetComputeRootUnorderedAccessView(3, legacy.cells.GetGPUVirtualAddress());
                l.SetComputeRootUnorderedAccessView(4, legacy.points.GetGPUVirtualAddress());
                l.SetPipelineState(&legacy.gather);
                let (lx, ly, lz) = gather_dispatch(false);
                l.Dispatch(lx, ly, lz);

                l.SetComputeRootSignature(&tiled.root);
                l.SetComputeRoot32BitConstants(0, 13, words.as_ptr().cast(), 0);
                l.SetComputeRootDescriptorTable(1, gpu0);
                l.SetComputeRootDescriptorTable(2, gpu0);
                l.SetComputeRootUnorderedAccessView(3, tiled.cells.GetGPUVirtualAddress());
                l.SetComputeRootUnorderedAccessView(4, tiled.points.GetGPUVirtualAddress());
                l.SetPipelineState(&tiled.gather);
                l.Dispatch(gx, gy, gz);

                l.ResourceBarrier(&[
                    transition(&legacy.points, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    transition(&tiled.points, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                ]);
                l.CopyBufferRegion(&rb_legacy, 0, &legacy.points, 0, POINT_BYTES);
                l.CopyBufferRegion(&rb_tiled, 0, &tiled.points, 0, POINT_BYTES_GUARDED);
                harness.submit_and_wait();

                let mut p_leg = std::ptr::null_mut();
                let mut p_til = std::ptr::null_mut();
                rb_legacy.Map(0, None, Some(&mut p_leg)).unwrap();
                rb_tiled.Map(0, None, Some(&mut p_til)).unwrap();
                let n_floats = (POINT_BYTES / 4) as usize;
                let a = std::slice::from_raw_parts(p_leg.cast::<f32>(), n_floats);
                let b = std::slice::from_raw_parts(p_til.cast::<f32>(), n_floats + 4);
                let mut max_err = 0.0f32;
                for i in 0..n_floats {
                    assert!(b[i].is_finite(), "{label}: non-finite tiled output at float {i}");
                    let err = (a[i] - b[i]).abs();
                    if err > max_err {
                        max_err = err;
                    }
                    assert!(err < 2e-4, "{label}: float {i} mismatch: legacy={} tiled={} err={err}", a[i], b[i]);
                }
                assert_eq!(b[n_floats], 1.0, "{label}: tiled gather did not set POINTS_READY");
                assert!(max_err < 2e-4);
                rb_legacy.Unmap(0, None);
                rb_tiled.Unmap(0, None);

                if let Ok(queue) = harness.device.cast::<ID3D12InfoQueue>() {
                    let mut severities = [D3D12_MESSAGE_SEVERITY_CORRUPTION, D3D12_MESSAGE_SEVERITY_ERROR];
                    let filter = D3D12_INFO_QUEUE_FILTER {
                        AllowList: D3D12_INFO_QUEUE_FILTER_DESC {
                            NumSeverities: severities.len() as u32,
                            pSeverityList: severities.as_mut_ptr(),
                            ..Default::default()
                        },
                        ..Default::default()
                    };
                    queue.PushRetrievalFilter(&filter).unwrap();
                    assert_eq!(
                        queue.GetNumStoredMessagesAllowedByRetrievalFilter(),
                        0,
                        "{label}: D3D12 debug layer errors"
                    );
                    queue.PopRetrievalFilter();
                } else {
                    assert!(!debug, "{label}: expected D3D12 info queue under VICTORY_D3D12_DEBUG=1");
                }
            }
            ran += 1;
        }
        assert!(ran > 0, "no D3D12 device available for tiled gather test");
    }

    #[test]
    fn reflect_v2_reflect_seed_and_sky_cap_on_hardware_and_warp() {
        use crate::host::transition;
        use crate::indirect::tests::WarpHarness;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_SAMPLE_DESC,
        };
        use windows::core::Interface;

        let debug = cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DEBUG");
        if debug {
            let _ = host();
        }

        let mut ran = 0;
        for (label, software) in [("hardware", false), ("warp", true)] {
            let Some(mut harness) = WarpHarness::on(software) else {
                eprintln!("no {label} D3D12 device; skipped");
                continue;
            };
            let pass = make_with(
                &harness.device,
                |b| Some(harness.default_uav(b)),
                ShaderOpts {
                    fast: true,
                    guard: true,
                    air_room: false,
                    hold: 0.0,
                    sky_cap: true,
                    indoor_cap: false,
                    clamp_reflect: false,
                },
            )
            .expect("fast guarded sky-cap pass builds");

            // SAFETY: plain D3D12 resource/descriptor creation and mapped buffers.
            unsafe {
                if let Ok(queue) = harness.device.cast::<ID3D12InfoQueue>() {
                    queue.ClearStoredMessages();
                }
                let make_buf = |heap_type, width, state| -> ID3D12Resource {
                    let mut res: Option<ID3D12Resource> = None;
                    harness
                        .device
                        .CreateCommittedResource(
                            &D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() },
                            D3D12_HEAP_FLAG_NONE,
                            &D3D12_RESOURCE_DESC {
                                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                                Width: width,
                                Height: 1,
                                DepthOrArraySize: 1,
                                MipLevels: 1,
                                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                                ..Default::default()
                            },
                            state,
                            None,
                            &mut res,
                        )
                        .unwrap();
                    res.unwrap()
                };
                let make_tex = |w, h, format, flags| -> ID3D12Resource {
                    let mut res: Option<ID3D12Resource> = None;
                    harness
                        .device
                        .CreateCommittedResource(
                            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                            D3D12_HEAP_FLAG_NONE,
                            &D3D12_RESOURCE_DESC {
                                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                                Width: w,
                                Height: h,
                                DepthOrArraySize: 1,
                                MipLevels: 1,
                                Format: format,
                                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                                Flags: flags,
                                ..Default::default()
                            },
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut res,
                        )
                        .unwrap();
                    res.unwrap()
                };

                let depth = make_tex(16, 2, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE);
                let refl = make_tex(8, 1, DXGI_FORMAT_R11G11B10_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
                let up_depth = make_buf(D3D12_HEAP_TYPE_UPLOAD, 512, D3D12_RESOURCE_STATE_GENERIC_READ);
                let up_refl = make_buf(D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_STATE_GENERIC_READ);
                let up_cells = make_buf(D3D12_HEAP_TYPE_UPLOAD, CELL_BYTES, D3D12_RESOURCE_STATE_GENERIC_READ);
                let up_points = make_buf(
                    D3D12_HEAP_TYPE_UPLOAD,
                    POINT_BYTES_GUARDED,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                let readback = make_buf(D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_STATE_COPY_DEST);

                let mut ptr = std::ptr::null_mut();
                up_depth.Map(0, None, Some(&mut ptr)).unwrap();
                for row in 0..2usize {
                    let r = ptr.cast::<u8>().add(row * 256).cast::<f32>();
                    for col in 0..16usize {
                        r.add(col).write(0.1);
                    }
                }
                up_depth.Unmap(0, None);

                // Room estimate `found` = uniform (0.4, 0.4, 0.4).
                let want_room = [0.4f32, 0.4, 0.4];
                up_cells.Map(0, None, Some(&mut ptr)).unwrap();
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, CELL_BYTES as usize);
                std::ptr::copy_nonoverlapping(
                    [want_room[0], want_room[1], want_room[2], 1.0].as_ptr(),
                    ptr.cast::<f32>().add((CELLS as usize) * 4),
                    4,
                );
                up_cells.Unmap(0, None);

                up_points.Map(0, None, Some(&mut ptr)).unwrap();
                let pf = ptr.cast::<f32>();
                let n_pts = (POINT_BYTES / 16) as usize;
                for i in 0..n_pts {
                    std::ptr::copy_nonoverlapping([0.0f32, 0.0, 0.0, want_room[i % 3]].as_ptr(), pf.add(i * 4), 4);
                }
                // Ready = 1.0
                std::ptr::copy_nonoverlapping([1.0f32, 0.0, 0.0, 0.0].as_ptr(), pf.add(n_pts * 4), 4);
                up_points.Unmap(0, None);

                // Stale/sky inputs across 8 pixels:
                // 0: black, 1: indoor blowout sky (20.0), 2: outdoor moderate sky (0.48 = 1.2x room),
                // 3: purple, 4: NaN, 5: +Inf, 6: bright blue sky (10,14,25), 7: dim (0.1).
                let init_words: [u32; 8] = [
                    pack_r11g11b10_bits([0.0, 0.0, 0.0]),
                    pack_r11g11b10_bits([20.0, 20.0, 20.0]),
                    pack_r11g11b10_bits([0.48, 0.48, 0.48]),
                    pack_r11g11b10_bits([3.0, 0.05, 3.0]),
                    pack_r11g11b10_bits([f32::NAN, 1.0, 1.0]),
                    pack_r11g11b10_bits([f32::INFINITY, 0.0, 0.0]),
                    pack_r11g11b10_bits([10.0, 14.0, 25.0]),
                    pack_r11g11b10_bits([0.1, 0.1, 0.1]),
                ];
                up_refl.Map(0, None, Some(&mut ptr)).unwrap();
                std::ptr::copy_nonoverlapping(init_words.as_ptr(), ptr.cast::<u32>(), 8);
                up_refl.Unmap(0, None);

                let heap: ID3D12DescriptorHeap = harness
                    .device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 2,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .unwrap();
                let step = harness
                    .device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                let cpu0 = heap.GetCPUDescriptorHandleForHeapStart();
                let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + step as usize };
                harness.device.CreateShaderResourceView(
                    &depth,
                    Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_FLOAT,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                        },
                    }),
                    cpu0,
                );
                harness.device.CreateUnorderedAccessView(&refl, None::<&ID3D12Resource>, None, cpu1);
                let gpu0 = heap.GetGPUDescriptorHandleForHeapStart();
                let gpu1 = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + u64::from(step) };

                let placed = |resource: &ID3D12Resource, format, width, height| D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(resource),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: format,
                                Width: width,
                                Height: height,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let sub = |resource: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(resource),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };

                let l = &harness.list;
                l.CopyBufferRegion(&pass.cells, 0, &up_cells, 0, CELL_BYTES);
                l.CopyBufferRegion(&pass.points, 0, &up_points, 0, POINT_BYTES_GUARDED);
                l.CopyTextureRegion(&sub(&depth), 0, 0, 0, &placed(&up_depth, DXGI_FORMAT_R32_FLOAT, 16, 2), None);
                l.ResourceBarrier(&[
                    transition(&pass.cells, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    transition(&pass.points, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    transition(&depth, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                ]);
                harness.submit_and_wait();

                // Case A: fast seed mode (`constant = 0.0`) on both `reflect` and `bound`.
                for (mode, pso) in [("reflect", &pass.reflect), ("bound", pass.bound.as_ref().unwrap())] {
                    let l = &harness.list;
                    l.CopyTextureRegion(&sub(&refl), 0, 0, 0, &placed(&up_refl, DXGI_FORMAT_R11G11B10_FLOAT, 8, 1), None);
                    l.ResourceBarrier(&[transition(
                        &refl,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )]);
                    l.SetDescriptorHeaps(&[Some(heap.clone())]);
                    l.SetComputeRootSignature(&pass.root);
                    let mut words = [0u32; 13];
                    for (to, v) in words.iter_mut().zip([1.0f32, 0.0, 1.0, 0.6, 0.1, 0.45]) {
                        *to = v.to_bits();
                    }
                    words[6] = 16;
                    words[7] = 2;
                    words[9] = 1.5f32.to_bits();
                    l.SetComputeRoot32BitConstants(0, 13, words.as_ptr().cast(), 0);
                    l.SetComputeRootDescriptorTable(1, if mode == "reflect" { gpu0 } else { gpu1 });
                    l.SetComputeRootDescriptorTable(2, gpu1);
                    l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
                    l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
                    l.SetPipelineState(pso);
                    l.Dispatch(1, 1, 1);
                    l.ResourceBarrier(&[transition(
                        &refl,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    l.CopyTextureRegion(&placed(&readback, DXGI_FORMAT_R11G11B10_FLOAT, 8, 1), 0, 0, 0, &sub(&refl), None);
                    l.ResourceBarrier(&[transition(
                        &refl,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                    harness.submit_and_wait();

                    readback.Map(0, None, Some(&mut ptr)).unwrap();
                    let got = std::slice::from_raw_parts(ptr.cast::<u32>(), 8);
                    for (i, &word) in got.iter().enumerate() {
                        let out = unpack_r11g11b10_bits(word);
                        for ch in 0..3 {
                            assert!(
                                out[ch].is_finite() && (out[ch] - want_room[ch]).abs() < 0.02,
                                "{label} seed {mode} px {i} ch {ch}: got {out:?}, want {want_room:?}"
                            );
                        }
                    }
                    readback.Unmap(0, None);
                }

                // Case B: sky-capped mode (`constant = 0.6`, `cap = 1.5`) on `reflect`.
                let l = &harness.list;
                l.CopyTextureRegion(&sub(&refl), 0, 0, 0, &placed(&up_refl, DXGI_FORMAT_R11G11B10_FLOAT, 8, 1), None);
                l.ResourceBarrier(&[transition(
                    &refl,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                l.SetDescriptorHeaps(&[Some(heap.clone())]);
                l.SetComputeRootSignature(&pass.root);
                let mut words = [0u32; 13];
                for (to, v) in words.iter_mut().zip([1.0f32, 0.6, 1.0, 0.6, 0.1, 0.45]) {
                    *to = v.to_bits();
                }
                words[6] = 16;
                words[7] = 2;
                words[9] = 1.5f32.to_bits();
                l.SetComputeRoot32BitConstants(0, 13, words.as_ptr().cast(), 0);
                l.SetComputeRootDescriptorTable(1, gpu0);
                l.SetComputeRootDescriptorTable(2, gpu1);
                l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
                l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
                l.SetPipelineState(&pass.reflect);
                l.Dispatch(1, 1, 1);
                l.ResourceBarrier(&[transition(
                    &refl,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                l.CopyTextureRegion(&placed(&readback, DXGI_FORMAT_R11G11B10_FLOAT, 8, 1), 0, 0, 0, &sub(&refl), None);
                harness.submit_and_wait();

                readback.Map(0, None, Some(&mut ptr)).unwrap();
                let got = std::slice::from_raw_parts(ptr.cast::<u32>(), 8);
                // Pixel 1: 20.0 indoor sky blowout capped to 1.5 * 0.4 = 0.60, blended 0.4*0.4 + 0.6*0.6 = 0.52.
                let px1 = unpack_r11g11b10_bits(got[1]);
                for ch in 0..3 {
                    assert!((px1[ch] - 0.52).abs() < 0.025, "{label} sky-cap blowout px1: {px1:?}");
                }
                // Pixel 2: 0.48 outdoor sky (<= 0.60 cap) preserved uncrushed: 0.4*0.4 + 0.6*0.48 = 0.448.
                let px2 = unpack_r11g11b10_bits(got[2]);
                for ch in 0..3 {
                    assert!((px2[ch] - 0.448).abs() < 0.025, "{label} sky-cap outdoor px2: {px2:?}");
                }
                // Pixel 4 & 5 (NaN / Inf) scrubbed to 0 -> 0.4*0.4 + 0.6*0.0 = 0.16.
                for idx in [4usize, 5] {
                    let px = unpack_r11g11b10_bits(got[idx]);
                    for ch in 0..3 {
                        assert!(px[ch].is_finite() && (px[ch] - 0.16).abs() < 0.025, "{label} sky-cap px{idx}: {px:?}");
                    }
                }
                readback.Unmap(0, None);

                if let Ok(queue) = harness.device.cast::<ID3D12InfoQueue>() {
                    let mut severities = [D3D12_MESSAGE_SEVERITY_CORRUPTION, D3D12_MESSAGE_SEVERITY_ERROR];
                    let filter = D3D12_INFO_QUEUE_FILTER {
                        AllowList: D3D12_INFO_QUEUE_FILTER_DESC {
                            NumSeverities: severities.len() as u32,
                            pSeverityList: severities.as_mut_ptr(),
                            ..Default::default()
                        },
                        ..Default::default()
                    };
                    queue.PushRetrievalFilter(&filter).unwrap();
                    assert_eq!(
                        queue.GetNumStoredMessagesAllowedByRetrievalFilter(),
                        0,
                        "{label}: D3D12 debug layer errors"
                    );
                    queue.PopRetrievalFilter();
                } else {
                    assert!(!debug, "{label}: expected D3D12 info queue under VICTORY_D3D12_DEBUG=1");
                }
            }
            ran += 1;
        }
        assert!(ran > 0, "no D3D12 device available for reflect seed/sky-cap test");
    }

    #[test]
    fn rt_off_v2_ambient_air_room_compiles_and_defaults_off() {
        assert!(!air_room_for(None));
        assert!(!air_room_for(Some(std::ffi::OsStr::new("0"))));
        assert!(air_room_for(Some(std::ffi::OsStr::new("1"))));
        // Default (air_room=false) is byte-for-byte identical to shader_source.
        let default_opts = ShaderOpts {
            fast: false,
            guard: false,
            air_room: false,
            hold: 0.0,
            sky_cap: false,
            indoor_cap: false,
            clamp_reflect: false,
        };
        assert_eq!(
            shader_source_for("AIR", default_opts),
            shader_source("AIR", false, 0.0, false, false)
        );
        // Both guarded and unguarded clear_air compile cleanly with AMBIENT_AIR_ROOM=1.
        for guarded in [false, true] {
            let src = shader_source_for(
                "AIR",
                ShaderOpts {
                    fast: true,
                    guard: guarded,
                    air_room: true,
                    hold: 0.5,
                    sky_cap: false,
                    indoor_cap: false,
                    clamp_reflect: false,
                },
            );
            assert!(
                crate::host::compile(&src, s!("clear_air"), s!("cs_5_1")).is_ok(),
                "clear_air failed to compile with AMBIENT_AIR_ROOM=1 guarded={guarded}"
            );
        }
    }

    /// Live D3D12 WARP GPU test for `VICTORY_AMBIENT_FILTER=2` specular car-paint
    /// neon-green protection across `reflect_light`, `bound_light`, `clamp_reflect`
    /// (`R9G9B9E5`), and `clamp_reflect_f32` (`R11G11B10_FLOAT`).
    #[test]
    fn ambient_filter_2_scrubs_neon_green_in_specular_and_clamp_reflect_passes() {
        use crate::host::transition;
        use crate::indirect::tests::WarpHarness;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT, DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT,
            DXGI_SAMPLE_DESC,
        };

        let mut gpu = WarpHarness::new().expect("a D3D12 WARP adapter");
        let pass = make_with(
            &gpu.device,
            |b| Some(gpu.default_uav(b)),
            ShaderOpts {
                fast: true,
                guard: true,
                air_room: true,
                hold: 0.5,
                sky_cap: true,
                indoor_cap: true,
                clamp_reflect: true,
            },
        )
        .expect("ambient pass with reflect + clamp_reflect");

        // SAFETY: plain D3D12 WARP resource setup and synchronous submit_and_wait.
        unsafe {
            let make_buf = |heap_type, width, state| -> ID3D12Resource {
                let mut res: Option<ID3D12Resource> = None;
                gpu.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: width,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut res,
                    )
                    .unwrap();
                res.unwrap()
            };
            let make_tex = |w, h, fmt: DXGI_FORMAT, flags| -> ID3D12Resource {
                let mut res: Option<ID3D12Resource> = None;
                gpu.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: w,
                            Height: h,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: fmt,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Flags: flags,
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut res,
                    )
                    .unwrap();
                res.unwrap()
            };

            let depth = make_tex(16, 2, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE);
            let f11 = make_tex(8, 1, DXGI_FORMAT_R11G11B10_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            let u32_tex = make_tex(8, 1, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

            let up_depth = make_buf(D3D12_HEAP_TYPE_UPLOAD, 512, D3D12_RESOURCE_STATE_GENERIC_READ);
            let up_f11 = make_buf(D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_STATE_GENERIC_READ);
            let up_u32 = make_buf(D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_STATE_GENERIC_READ);
            let up_cells = make_buf(D3D12_HEAP_TYPE_UPLOAD, CELL_BYTES, D3D12_RESOURCE_STATE_GENERIC_READ);
            let up_points = make_buf(D3D12_HEAP_TYPE_UPLOAD, POINT_BYTES_GUARDED, D3D12_RESOURCE_STATE_GENERIC_READ);
            let rb_f11 = make_buf(D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_STATE_COPY_DEST);
            let rb_u32 = make_buf(D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_STATE_COPY_DEST);

            let heap: ID3D12DescriptorHeap = gpu
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 3,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .unwrap();
            let step = gpu.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + i * step,
            };
            let gpu_h = |i: usize| D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: heap.GetGPUDescriptorHandleForHeapStart().ptr + (i * step) as u64,
            };
            gpu.device.CreateShaderResourceView(&depth, None, cpu(0));
            gpu.device.CreateUnorderedAccessView(&f11, None::<&ID3D12Resource>, None, cpu(1));
            gpu.device.CreateUnorderedAccessView(&u32_tex, None::<&ID3D12Resource>, None, cpu(2));

            let placed = |r: &ID3D12Resource, fmt, w, h| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(r),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: fmt, Width: w, Height: h, Depth: 1, RowPitch: 256 },
                    },
                },
            };
            let sub = |r: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(r),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };

            let mut ptr = std::ptr::null_mut();
            up_depth.Map(0, None, Some(&mut ptr)).unwrap();
            for row in 0..2usize {
                let r = ptr.cast::<u8>().add(row * 256).cast::<f32>();
                for col in 0..16usize {
                    r.add(col).write(0.1);
                }
            }
            up_depth.Unmap(0, None);

            // Uniform neutral room environment (0.4, 0.4, 0.4).
            let room = [0.4f32, 0.4, 0.4];
            up_cells.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::write_bytes(ptr.cast::<u8>(), 0, CELL_BYTES as usize);
            std::ptr::copy_nonoverlapping([room[0], room[1], room[2], 1.0].as_ptr(), ptr.cast::<f32>().add((CELLS as usize) * 4), 4);
            up_cells.Unmap(0, None);

            up_points.Map(0, None, Some(&mut ptr)).unwrap();
            let pf = ptr.cast::<f32>();
            let n_pts = (POINT_BYTES / 16) as usize;
            for i in 0..n_pts {
                std::ptr::copy_nonoverlapping([0.0f32, 0.0, 0.0, room[i % 3]].as_ptr(), pf.add(i * 4), 4);
            }
            std::ptr::copy_nonoverlapping([1.0f32, 0.0, 0.0, 0.0].as_ptr(), pf.add(n_pts * 4), 4);
            up_points.Unmap(0, None);

            // 6 test pixels:
            // 0: flat neon-green car-paint garbage [0.05, 0.70, 0.05] -> scrubbed when filter=2
            // 1: pure green probe garbage [0.00, 1.00, 0.00] -> scrubbed when filter=2
            // 2: neutral reflection [0.48, 0.48, 0.48] -> always preserved
            // 3: blue sky reflection [0.25, 0.42, 0.75] -> always preserved
            // 4: warm reflection [0.75, 0.45, 0.22] -> always preserved
            // 5: natural foliage reflection [0.30, 0.50, 0.25] (g/max(r,b)=1.67 <= 1.8) -> always preserved
            let pixels: [[f32; 3]; 6] = [
                [0.05, 0.70, 0.05],
                [0.00, 1.00, 0.00],
                [0.48, 0.48, 0.48],
                [0.25, 0.42, 0.75],
                [0.75, 0.45, 0.22],
                [0.30, 0.50, 0.25],
            ];
            up_f11.Map(0, None, Some(&mut ptr)).unwrap();
            for (i, &rgb) in pixels.iter().enumerate() {
                ptr.cast::<u32>().add(i).write(pack_r11g11b10_bits(rgb));
            }
            up_f11.Unmap(0, None);

            up_u32.Map(0, None, Some(&mut ptr)).unwrap();
            for (i, &rgb) in pixels.iter().enumerate() {
                ptr.cast::<u32>().add(i).write(pack_rgb9e5(rgb));
            }
            up_u32.Unmap(0, None);

            gpu.list.CopyBufferRegion(&pass.cells, 0, &up_cells, 0, CELL_BYTES);
            gpu.list.CopyBufferRegion(&pass.points, 0, &up_points, 0, POINT_BYTES_GUARDED);
            gpu.list.CopyTextureRegion(&sub(&depth), 0, 0, 0, &placed(&up_depth, DXGI_FORMAT_R32_FLOAT, 16, 2), None);
            gpu.list.ResourceBarrier(&[
                transition(&pass.cells, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                transition(&pass.points, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                transition(&depth, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
            ]);
            gpu.submit_and_wait();

            let flags_filter2 = probe_filter_flags(false, 2);
            assert_eq!(flags_filter2, 2);

            // 1. `reflect_light` & `bound_light` with filter=2 replace neon-green garbage with `found` (0.4).
            for (label, pso, t_slot) in [
                ("reflect_light", &pass.reflect, 0usize),
                ("bound_light", pass.bound.as_ref().expect("bound PSO"), 1usize),
            ] {
                gpu.list.CopyTextureRegion(&sub(&f11), 0, 0, 0, &placed(&up_f11, DXGI_FORMAT_R11G11B10_FLOAT, 8, 1), None);
                gpu.list.ResourceBarrier(&[transition(&f11, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                let mut w = [0u32; 13];
                for (to, v) in w.iter_mut().zip([1.0f32, 0.6, 1.0, 0.6, 0.1, 0.45]) {
                    *to = v.to_bits();
                }
                w[6] = 16;
                w[7] = 2;
                w[9] = 1.5f32.to_bits();
                w[12] = flags_filter2;
                gpu.list.SetDescriptorHeaps(&[Some(heap.clone())]);
                gpu.list.SetComputeRootSignature(&pass.root);
                gpu.list.SetPipelineState(pso);
                gpu.list.SetComputeRoot32BitConstants(0, 13, w.as_ptr().cast(), 0);
                gpu.list.SetComputeRootDescriptorTable(1, gpu_h(t_slot));
                gpu.list.SetComputeRootDescriptorTable(2, gpu_h(1));
                gpu.list.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
                gpu.list.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
                gpu.list.Dispatch(1, 1, 1);
                gpu.list.ResourceBarrier(&[transition(&f11, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                gpu.list.CopyTextureRegion(&placed(&rb_f11, DXGI_FORMAT_R11G11B10_FLOAT, 8, 1), 0, 0, 0, &sub(&f11), None);
                gpu.list.ResourceBarrier(&[transition(&f11, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
                gpu.submit_and_wait();

                rb_f11.Map(0, None, Some(&mut ptr)).unwrap();
                let got = std::slice::from_raw_parts(ptr.cast::<u32>(), 6);
                for idx in [0usize, 1] {
                    let out = unpack_r11g11b10_bits(got[idx]);
                    for ch in 0..3 {
                        assert!(
                            (out[ch] - 0.4).abs() < 0.025,
                            "{label} px{idx} neon green must fall back to neutral found 0.4, got {out:?}"
                        );
                    }
                }
                // px2 [0.48,0.48,0.48] preserved (0.4*0.4 + 0.6*0.48 = 0.448).
                let out2 = unpack_r11g11b10_bits(got[2]);
                assert!((out2[1] - 0.448).abs() < 0.025, "{label} neutral px2 distorted: {out2:?}");
                // px5 natural foliage [0.30,0.50,0.25] preserved (not scrubbed to uniform 0.4).
                let out5 = unpack_r11g11b10_bits(got[5]);
                assert!(out5[1] > out5[0] + 0.08, "{label} natural foliage px5 wrongly scrubbed: {out5:?}");
                rb_f11.Unmap(0, None);
            }

            // 2. `clamp_reflect` (R9G9B9E5) & `clamp_reflect_f32` (R11G11B10_FLOAT) with filter=2.
            gpu.list.CopyTextureRegion(&sub(&u32_tex), 0, 0, 0, &placed(&up_u32, DXGI_FORMAT_R32_UINT, 8, 1), None);
            gpu.list.CopyTextureRegion(&sub(&f11), 0, 0, 0, &placed(&up_f11, DXGI_FORMAT_R11G11B10_FLOAT, 8, 1), None);
            gpu.list.ResourceBarrier(&[
                transition(&u32_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                transition(&f11, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ]);
            let mut rw = [0u32; 13];
            rw[0] = 0.8f32.to_bits();
            rw[10] = 3.0f32.to_bits();
            rw[12] = flags_filter2;
            gpu.list.SetDescriptorHeaps(&[Some(heap.clone())]);
            gpu.list.SetComputeRootSignature(&pass.root);
            gpu.list.SetComputeRoot32BitConstants(0, 13, rw.as_ptr().cast(), 0);
            gpu.list.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
            gpu.list.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());

            gpu.list.SetPipelineState(pass.clamp_reflect.as_ref().expect("clamp_reflect PSO"));
            gpu.list.SetComputeRootDescriptorTable(1, gpu_h(2));
            gpu.list.SetComputeRootDescriptorTable(2, gpu_h(2));
            gpu.list.Dispatch(1, 1, 1);

            gpu.list.SetPipelineState(pass.clamp_reflect_f32.as_ref().expect("clamp_reflect_f32 PSO"));
            gpu.list.SetComputeRootDescriptorTable(1, gpu_h(1));
            gpu.list.SetComputeRootDescriptorTable(2, gpu_h(1));
            gpu.list.Dispatch(1, 1, 1);

            gpu.list.ResourceBarrier(&[
                transition(&u32_tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&f11, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            gpu.list.CopyTextureRegion(&placed(&rb_u32, DXGI_FORMAT_R32_UINT, 8, 1), 0, 0, 0, &sub(&u32_tex), None);
            gpu.list.CopyTextureRegion(&placed(&rb_f11, DXGI_FORMAT_R11G11B10_FLOAT, 8, 1), 0, 0, 0, &sub(&f11), None);
            gpu.submit_and_wait();

            rb_u32.Map(0, None, Some(&mut ptr)).unwrap();
            let got_u = std::slice::from_raw_parts(ptr.cast::<u32>(), 6);
            assert_eq!(got_u[0], 0u32, "clamp_reflect must zero neon-green car garbage px0");
            assert_eq!(got_u[1], 0u32, "clamp_reflect must zero pure-green garbage px1");
            for idx in 2..6 {
                let out = unpack_rgb9e5(got_u[idx]);
                for ch in 0..3 {
                    assert!((out[ch] - pixels[idx][ch]).abs() < 0.02, "clamp_reflect px{idx} distorted: {out:?}");
                }
            }
            rb_u32.Unmap(0, None);

            rb_f11.Map(0, None, Some(&mut ptr)).unwrap();
            let got_f = std::slice::from_raw_parts(ptr.cast::<u32>(), 6);
            assert_eq!(unpack_r11g11b10_bits(got_f[0]), [0.0, 0.0, 0.0], "clamp_reflect_f32 must zero px0");
            assert_eq!(unpack_r11g11b10_bits(got_f[1]), [0.0, 0.0, 0.0], "clamp_reflect_f32 must zero px1");
            for idx in 2..6 {
                let out = unpack_r11g11b10_bits(got_f[idx]);
                for ch in 0..3 {
                    assert!((out[ch] - pixels[idx][ch]).abs() < 0.03, "clamp_reflect_f32 px{idx} distorted: {out:?}");
                }
            }
            rb_f11.Unmap(0, None);
        }
    }
}
