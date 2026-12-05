//! Reflection shader quality & correctness passes (`VICTORY_REFLECT_SHADERS`,
//! `VICTORY_EXACT64`), all opt-in and off by default so unset translations and
//! shader cache keys stay byte-identical to `rel/v2.2-tester`.
//!
//! Donor credits (all `GPL-3.0-or-later`):
//! - Darner (Darner contributors `02c8969`/`c897396`, `cafe` `ca229e8`,
//!   `UncommonDLL` `dc332e0`): `EXACT64` ordered-LDS wave64 fold and RT-aware
//!   `34992f2b65a789a5` policy.
//! - Upstream `033c372cb` (`Saul5662`): routing bit-assembled 4-channel packed
//!   texel stores (`v_or3_b32`, `v_lshl_or_b32`, ...) to `textureStore.i32`.

use super::super::bitcode::{Bin, V, pred};
use super::{Lower, PROGRAM, Why};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Reg, Value};

/// The three reflection compute programs controlled by `VICTORY_EXACT64`
/// (Darner `c897396` / `ca229e8`):
/// - `71883e40620a567a` (`CS_TemporalResolve2_Opaque_FrameStatistics`)
/// - `7168dd781ca7efb9` (`CS_RayPrePass_Opaque_SSR`)
/// - `34992f2b65a789a5` (`CS_TemporalResolve1_Alpha`)
pub(in crate::emit) const EXACT64_PROGRAMS: [&str; 3] = [
    "71883e40620a567a",
    "7168dd781ca7efb9",
    "34992f2b65a789a5",
];

/// Extended RT-ON `VICTORY_EXACT64=rt` shader set: all 3 core Darner reflection
/// computes plus the 4 additional active opaque reflection temporal-resolve &
/// irradiance SH-integrate shaders that otherwise fall back to `APPROXIMATE`
/// 32-lane wave splitting under `VICTORY_HW_RT=1`.
pub(in crate::emit) const EXACT64_RT_PROGRAMS: [&str; 7] = [
    "71883e40620a567a", // CS_TemporalResolve2_Opaque_FrameStatistics
    "7168dd781ca7efb9", // CS_RayPrePass_Opaque_SSR
    "34992f2b65a789a5", // CS_TemporalResolve1_Alpha (glass/window RT reflections)
    "0ffd3b911e35e7d0", // CS_TemporalResolve1_Opaque_FrameStatistics
    "4031c6c05fa7ec48", // CS_TemporalResolveOpaque_FrameStatistics
    "3c9d23fa83d63d43", // CS_TemporalResolveOpaque2
    "0a5d4f9047b3dce4", // CS_IrradianceCache_IntegrateIrradianceSH
];

/// Default `VICTORY_EXACT64` hash prefixes when ray tracing is off: folds the
/// two opaque temporal/SSR programs while leaving `34992f2b65a789a5` off
/// (without ray tracing it washes out phone screens and glass, Darner #267).
pub(in crate::emit) const EXACT64_NO_RT: [&str; 2] = [
    "71883e40620a567a",
    "7168dd781ca7efb9",
];

/// Active and variant reflection / water / spatial-filter compute programs
/// whose float `textureStore.f32` UAV writes feed `R11G11B10_FLOAT` (`u31`,
/// max blue = `64512.0`) or reflection history targets. Clamping finite
/// magnitudes to `[-64512.0, +64512.0]` only on these shaders prevents bright
/// specular glints from overflowing `R11G11B10_FLOAT` blue to `+Inf` without
/// touching unrelated non-reflection shaders.
const REFLECTION_UAV_PROGRAMS: [&str; 25] = [
    // Raw SSR hit / miss / radiance cache writers to `u31` (`R11G11B10_FLOAT`)
    "130d3d04172e5456", // CS_ResolveScreenSpace
    "4be59685cba35bdf", // CS_ResolveScreenSpace_GBufferSSR
    "06bb6e728c7c99bf", // CS_RayMiss
    "e6d8226a6870f577", // CS_CacheScreenSpaceRadiance
    // Opaque & alpha temporal resolves
    "71883e40620a567a", // CS_TemporalResolve2_Opaque_FrameStatistics
    "0ffd3b911e35e7d0", // CS_TemporalResolve1_Opaque_FrameStatistics
    "6547aeeef562cc81", // CS_TemporalResolve1_Opaque
    "3c9d23fa83d63d43", // CS_TemporalResolveOpaque2
    "4031c6c05fa7ec48", // CS_TemporalResolveOpaque_FrameStatistics
    "81c535cf85fd9fd5", // CS_TemporalResolveOpaque
    "34992f2b65a789a5", // CS_TemporalResolve1_Alpha
    "1069ceb574bc92ca", // CS_TemporalResolveAlpha
    "068786c4b7e04851", // CS_TemporalResolveAlpha (alt)
    // Spatial bilateral reflection denoisers
    "ff6fdf23ce0b9048", // CS_SpatialFilter
    "63381c3250b287fa", // CS_SpatialFilter_Std
    "0b922bb75dab88ed", // CS_SpatialFilterAlpha
    // Sky-probe deferred fallbacks
    "b7953a05b189dfc1", // CS_DeferredFallbacksAlpha_SkyProbe
    "8673201660135e58", // CS_DeferredFallbacksWater_SkyProbe
    // Water temporal resolves & upscalers
    "9a33a94e28209a2f", // CS_TemporalResolve2_Water
    "cdaa46da629ca631", // CS_TemporalResolve1_Water
    "441c0b3940ddfa2d", // CS_TemporalResolveWater
    "780546beec578f2c", // CS_TemporalResolveWater (alt)
    "3b91b8b7fbd36f87", // CS_ResolveGBuffer_Water
    "efa08e9c39dd660b", // CS_UpscaleWater
    "a1e398046e064c21", // CS_UpscaleWater_Blur
];

/// What `VICTORY_EXACT64` asks [`crate::emit`] to do for the current program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::emit) enum Exact64Action {
    /// Leave the program on the `rel/v2.2-tester` path.
    None,
    /// Fold with ordered (read-coalesced) LDS (`with_exact_lds`) and no approximate fallback.
    Fold,
    /// Keep off (refuse wave32 lowering) without ray tracing (`34992f2b65a789a5`).
    Refuse,
}

#[cfg(test)]
thread_local! {
    pub(in crate::emit) static EXACT64_FOR_TESTS: std::cell::RefCell<Option<Option<Vec<String>>>> =
        const { std::cell::RefCell::new(None) };
    pub(in crate::emit) static REFLECT_SHADERS_FOR_TESTS: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

fn ray_tracing_on() -> bool {
    std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1")
        || std::env::var_os("VICTORY_HW_RT").is_some_and(|v| v == "1")
}

/// Opt-in reflection shader quality & correctness bundle (`VICTORY_REFLECT_SHADERS=1`,
/// strictly `"1"`, off by default):
/// - Routes packed 4-channel integer (`R9G9B9E5` vector/scalar, ray flags, `-1`
///   sentinels, and mixed-Phi `R9G9B9E5`/`R11G11B10`) `image_store`s to
///   `textureStore.i32` so `VICTORY_NAN_SCRUB=1` never zeroes bright blue/white
///   reflection texels or `-1` no-ray sentinels.
/// - Uses non-foldable integer bit tests in `scrub_nan`, maps NaN to `0.0` in
///   `clamp_hdr` (eliminating `+65024` white flashes), and clamps finite float
///   reflection UAV writes to `[-64512.0, +64512.0]` for `R11G11B10_FLOAT` blue
///   channel safety.
/// - Activates `VICTORY_EXACT64=auto` unless `VICTORY_EXACT64` is explicitly set.
pub fn reflect_shaders() -> bool {
    #[cfg(test)]
    if let Some(v) = REFLECT_SHADERS_FOR_TESTS.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let Some(raw) = std::env::var("VICTORY_REFLECT_SHADERS").ok() else {
            return false;
        };
        let s = raw.trim();
        s == "1" || (s.eq_ignore_ascii_case("rt") && ray_tracing_on())
    })
}

/// Parses `VICTORY_EXACT64`: `None` (off: unset, empty, `0`, or `rt` while RT is off);
/// `Some(empty)` (all three [`EXACT64_PROGRAMS`]: `1`, or `auto` with RT on);
/// `Some(prefixes)` (explicit `+`/`,`-separated prefixes, `rt` with RT on -> 7 RT
/// reflection+irradiance shaders, or `auto` without RT).
/// When `v` is `None` (unset) and `reflect_on` is `true`, defaults to `auto`.
pub(in crate::emit) fn exact64_list_for(
    v: Option<&str>,
    rt_on: bool,
    reflect_on: bool,
) -> Option<Vec<String>> {
    let raw = match v {
        Some(s) => s.trim(),
        None if reflect_on => "auto",
        None => return None,
    };
    match raw {
        "" | "0" => None,
        "1" => Some(Vec::new()),
        s if s.eq_ignore_ascii_case("rt") => {
            if rt_on {
                Some(EXACT64_RT_PROGRAMS.iter().map(|&h| h.to_owned()).collect())
            } else {
                None
            }
        }
        s if s.eq_ignore_ascii_case("auto") => {
            if rt_on {
                Some(Vec::new())
            } else {
                Some(EXACT64_NO_RT.iter().map(|&h| h.to_owned()).collect())
            }
        }
        _ => {
            let list: Vec<String> = raw
                .split([',', '+'])
                .map(|h| h.trim().to_ascii_lowercase())
                .filter(|h| !h.is_empty())
                .collect();
            (!list.is_empty()).then_some(list)
        }
    }
}

fn exact64_configured() -> Option<Vec<String>> {
    #[cfg(test)]
    if let Some(overridden) = EXACT64_FOR_TESTS.with(|c| c.borrow().clone()) {
        return overridden;
    }
    static LIST: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        exact64_list_for(
            std::env::var("VICTORY_EXACT64").ok().as_deref(),
            ray_tracing_on(),
            reflect_shaders(),
        )
    })
    .clone()
}

/// Canonical shader-cache key fragment for `VICTORY_EXACT64`, or `None` when
/// inactive (so unset shares the `rel/v2.2-tester` cache key).
pub fn exact64_key() -> Option<String> {
    let list = exact64_configured()?;
    if list.is_empty() {
        Some("1".to_owned())
    } else {
        Some(list.join(","))
    }
}

pub(in crate::emit) fn exact64_action_for(program: &str, list: Option<&[String]>) -> Exact64Action {
    let Some(list) = list else {
        return Exact64Action::None;
    };
    if program.is_empty() {
        return Exact64Action::None;
    }
    if list.is_empty() {
        if EXACT64_PROGRAMS.iter().any(|h| program.starts_with(h)) {
            Exact64Action::Fold
        } else {
            Exact64Action::None
        }
    } else if list.iter().any(|h| program.starts_with(h.as_str())) {
        Exact64Action::Fold
    } else if program.starts_with("34992f2b65a789a5") {
        Exact64Action::Refuse
    } else {
        Exact64Action::None
    }
}

/// What `VICTORY_EXACT64` asks for the program currently named by [`super::with_program`].
pub(in crate::emit) fn exact64_action() -> Exact64Action {
    let list = exact64_configured();
    PROGRAM.with(|p| exact64_action_for(&p.borrow(), list.as_deref()))
}

/// Whether the currently translated program is a reflection/water float-UAV writer
/// that should receive `R11G11B10_FLOAT`-safe finite clamping under
/// `VICTORY_REFLECT_SHADERS=1`.
pub(super) fn is_reflection_uav_program() -> bool {
    PROGRAM.with(|p| {
        let p = p.borrow();
        !p.is_empty() && REFLECTION_UAV_PROGRAMS.iter().any(|h| p.starts_with(h))
    })
}

/// Result of tracing one channel value of a 4-channel `image_store`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ChannelOrigin {
    /// Traced through plain `v_mov_b32` / `s_mov_b32` copies to a defining SSA value.
    Value(Value),
    /// Traced to a plain `v_mov_b32` of constant `-1` (`0xFFFF_FFFF` integer sentinel).
    ConstNegOne,
}

impl Lower<'_> {
    /// Clamps finite float values with `|f| > 64512.0` to `±64512.0` in integer
    /// arithmetic (`0x477C_0000`), keeping reflection UAV writes strictly finite
    /// in both `R16G16B16A16_FLOAT` and `R11G11B10_FLOAT`'s 10-bit blue channel
    /// while leaving `0.0`, subnormals, and in-range floats bit-exact.
    pub(super) fn clamp_uav_hdr(&mut self, f: V) -> V {
        const UAV_HDR_MAX_BITS: u32 = 64512.0f32.to_bits(); // 0x477C_0000
        let c = self.cur;
        let bits = self.as_int(f);
        let mag_mask = self.s.m.i32(0x7FFF_FFFF);
        let abs = self.s.m.bin(c, Bin::And, bits, mag_mask);
        let max_bits = self.s.m.i32(UAV_HDR_MAX_BITS);
        let over = self.s.m.cmp(c, pred::IUGT, abs, max_bits);
        let inf_bits = self.s.m.i32(0x7F80_0000);
        let finite = self.s.m.cmp(c, pred::IULT, abs, inf_bits);
        let clamp = self.s.m.bin(c, Bin::And, over, finite);
        let sign_mask = self.s.m.i32(0x8000_0000);
        let sign = self.s.m.bin(c, Bin::And, bits, sign_mask);
        let limit_bits = self.s.m.bin(c, Bin::Or, sign, max_bits);
        let limit = self.as_float(limit_bits);
        self.s.m.select(c, clamp, limit, f)
    }

    fn inst_writing(&self, v: Value) -> Option<&Inst> {
        self.x
            .p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| i.writes.iter().any(|w| w.1 == v))
    }

    /// Traces `v` through up to 8 plain `v_mov_b32` / `s_mov_b32` copies.
    fn trace_packed_origin(&self, mut v: Value) -> ChannelOrigin {
        for _ in 0..8 {
            let Some(w) = self.inst_writing(v) else {
                return ChannelOrigin::Value(v);
            };
            match &w.fields {
                Fields::Valu(f)
                    if w.name() == "v_mov_b32"
                        && f.sdwa.is_none()
                        && f.dpp.is_none()
                        && f.neg == 0
                        && f.abs == 0
                        && f.omod == 0
                        && !f.clamp =>
                {
                    match f.src.first() {
                        Some(&Operand::Vector { reg, .. }) => match w.read(Reg::V(reg)) {
                            Some(from) => v = from,
                            None => return ChannelOrigin::Value(v),
                        },
                        Some(&Operand::Scalar { code, .. }) => match w.read(Reg::S(code)) {
                            Some(from) => v = from,
                            None => return ChannelOrigin::Value(v),
                        },
                        Some(&Operand::Const(193)) | Some(&Operand::Literal(0xFFFF_FFFF)) => {
                            return ChannelOrigin::ConstNegOne;
                        }
                        _ => return ChannelOrigin::Value(v),
                    }
                }
                Fields::Sop { src, .. } if w.name() == "s_mov_b32" => match src.first() {
                    Some(&Operand::Scalar { code, .. }) => match w.read(Reg::S(code)) {
                        Some(from) => v = from,
                        None => return ChannelOrigin::Value(v),
                    },
                    Some(&Operand::Const(193)) | Some(&Operand::Literal(0xFFFF_FFFF)) => {
                        return ChannelOrigin::ConstNegOne;
                    }
                    _ => return ChannelOrigin::Value(v),
                },
                _ => return ChannelOrigin::Value(v),
            }
        }
        ChannelOrigin::Value(v)
    }

    /// Whether the 4 channel values `ch` represent a single 32-bit packed integer
    /// word (replicated across all 4 VGPRs for a 1-channel `R32_UINT` UAV):
    /// 1. Vector bit-assembly (`v_or_b32`, `v_or3_b32`, `v_lshl_or_b32`,
    ///    `v_and_or_b32`, `v_bfi_b32`, `v_perm_b32`, `v_alignbit_b32`; after
    ///    upstream `033c372cb` by Saul5662).
    /// 2. Scalar bit-assembly (`s_or_b32`, `s_and_b32`, `s_lshl_b32`,
    ///    `s_bfe_u32`, `s_bfe_i32`, `s_bfm_b32`) copied via `v_mov_b32`.
    /// 3. Replicated `-1` (`0xFFFF_FFFF`) integer no-ray sentinel.
    pub(super) fn is_packed_image_data(&self, ch: [Value; 4]) -> bool {
        let first = self.trace_packed_origin(ch[0]);
        for &v in &ch[1..] {
            if self.trace_packed_origin(v) != first {
                return false;
            }
        }
        match first {
            ChannelOrigin::ConstNegOne => true,
            ChannelOrigin::Value(val) => {
                const ASSEMBLY: [&str; 13] = [
                    "v_or_b32",
                    "v_or3_b32",
                    "v_lshl_or_b32",
                    "v_and_or_b32",
                    "v_bfi_b32",
                    "v_perm_b32",
                    "v_alignbit_b32",
                    "s_or_b32",
                    "s_and_b32",
                    "s_lshl_b32",
                    "s_bfe_u32",
                    "s_bfe_i32",
                    "s_bfm_b32",
                ];
                self.inst_writing(val)
                    .is_some_and(|w| ASSEMBLY.contains(&w.name()))
            }
        }
    }

    /// Detects a mixed-Phi 4-channel `image_store` where all 4 channels come
    /// from `Phi`s at the same already-lowered non-loop join block `jb`, with at
    /// least one predecessor arm storing a packed `R9G9B9E5`/integer word and at
    /// least one other arm storing float RGB (as in
    /// `CS_TemporalResolve2_Opaque_FrameStatistics` `71883e40620a567a` and
    /// `CS_TemporalResolve2_Water` `9a33a94e28209a2f`).
    ///
    /// Returns a 1-bit `i1` PHI materialized at `self.block[jb]` (`true` on
    /// packed arms, `false` on float arms), or `None` if not a mixed packed/float
    /// join.
    pub(super) fn packed_phi_predicate(&mut self, ch: [Value; 4]) -> Result<Option<V>, Why> {
        let p = self.x.p;
        // Resolve each channel through plain copies to a Phi, requiring all 4
        // to live in the exact same join block `jb`.
        let mut jb_opt: Option<usize> = None;
        let mut phis: [Option<&crate::ir::Phi>; 4] = [None; 4];
        for (k, &v) in ch.iter().enumerate() {
            let ChannelOrigin::Value(root) = self.trace_packed_origin(v) else {
                return Ok(None);
            };
            let found = p.blocks.iter().enumerate().find_map(|(b, blk)| {
                blk.phis.iter().find(|phi| phi.value == root).map(|phi| (b, phi))
            });
            let Some((b, phi)) = found else {
                return Ok(None);
            };
            match jb_opt {
                None => jb_opt = Some(b),
                Some(prev) if prev != b => return Ok(None),
                Some(_) => {}
            }
            phis[k] = Some(phi);
        }
        let Some(jb) = jb_opt else {
            return Ok(None);
        };
        let Some(join_ll) = self.block[jb] else {
            return Ok(None);
        };
        // Require every reachable predecessor of `jb` to be already lowered (not a loop header).
        let preds = &p.blocks[jb].preds;
        let mut incoming: Vec<(bool, usize)> = Vec::with_capacity(preds.len());
        let mut any_packed = false;
        let mut any_float = false;
        for (idx, &q) in preds.iter().enumerate() {
            if self.block[q].is_none() {
                continue;
            }
            let Some(tail) = self.tail[q] else {
                return Ok(None);
            };
            let arm = [
                phis[0].unwrap().args[idx],
                phis[1].unwrap().args[idx],
                phis[2].unwrap().args[idx],
                phis[3].unwrap().args[idx],
            ];
            let packed = self.is_packed_image_data(arm);
            any_packed |= packed;
            any_float |= !packed;
            let at = self.edges.get(&(q, jb)).copied().unwrap_or(tail);
            incoming.push((packed, at));
        }
        if !(any_packed && any_float) {
            return Ok(None);
        }
        let phi = self.s.m.phi(join_ll, self.s.t.i1);
        let pairs: Vec<(V, usize)> = incoming
            .into_iter()
            .map(|(packed, at)| (self.s.m.bool(packed), at))
            .collect();
        self.s.m.set_phi(phi, pairs);
        Ok(Some(phi))
    }
}
