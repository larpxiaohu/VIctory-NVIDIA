//! Hardware ray-tracing support (DXR 1.1: native BLAS/TLAS builds via
//! `ID3D12Device5` / `ID3D12GraphicsCommandList4` and SM 6.6 `RayQuery`
//! execution on the host GPU's RT cores).
//!
//! Gated behind `VICTORY_HW_RT=1`. When enabled and the host GPU supports
//! `D3D12_RAYTRACING_TIER_1_1`, Victory intercepts `XboxBvhBuilder.dll` via
//! HLE, builds native host BLASes and TLASes keyed by console GPU VA, remaps
//! TLAS `D3D12_RAYTRACING_INSTANCE_DESC::AccelerationStructure` addresses on
//! the GPU with a tiny compute shader, and hands host TLAS GPU VAs to lifted
//! `RayQuery` trace shaders.
//!
//! Ported from Leslie-d-a/VIctory-NVIDIA-HWRT 61e389e0 + 5f55bca8 (hwrt branch
//! 7fdb87fa); original by dakisback2/VIctory-Nvidia-Linux ecc49d5b and 72f8316a
//! (GPL-3.0). Adapted to this tree: its descriptor views, residency books and
//! counters.
//!
//! What the card is given is made safe at each build (#3706, a device removal
//! after minutes with no command of the title's among those it stopped):
//! - indices are copied on the card and a triangle naming a vertex at or past
//!   `VertexCount` becomes `0,0,0` (`clamp_ib`), at every build and refit,
//!   whatever the CPU could read of the title's buffer, and a geometry that
//!   cannot be given keeps its place as an inactive one, so `GeometryIndex`
//!   stays the title's (idea from mrvdkpro/VIctory-NativeRT);
//! - positions that are not finite or farther than 1e10 become NaN, which DXR
//!   takes for an inactive triangle (`copy_vb`, and [`sane_position`] for the
//!   vertices decoded here) (idea from mrvdkpro/VIctory-NativeRT);
//! - every build has scratch and instance memory of its own, used again only
//!   once the list that used it has run its last time ([`LeasePool`]), and a
//!   TLAS keeps the BLASes it may name until it is built again or let go
//!   (idea from akimfomin/VIctory-NVIDIA-Lab issue #8 (TuxBox #455)).

// The `XboxBvhBuilder` entry points take the title's pointers as the DLL's do
// (`victory-hle`'s `xboxbvh` calls them from its exports), as `descriptor.rs`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

use crate::host::{HostList, host, retire, retire_resource};
use crate::object::{E_INVALIDARG, HRESULT, S_OK, This};

/// `VICTORY_HW_RT=1` (off by default; being measured): hardware ray tracing.
/// The title's `XboxBvhBuilder` calls (`victory-hle`'s `xboxbvh` module, in
/// place of the title's DLL) become DXR 1.1 structures built by the host, and
/// the translator lifts the console's traversal loops to `RayQuery`
/// (`victory_shader::emit::hw_rt`, the same variable). Not with
/// `VICTORY_BVH_BUILDER=1`: the DLL is replaced, so its builder never runs;
/// with both set hardware ray tracing is kept and `VICTORY_BVH_BUILDER` is
/// made `0` here, at load, before anything reads it.
pub fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_HW_RT").is_some_and(|v| v == "1");
        if on && std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1") {
            tracing::warn!(
                "VICTORY_HW_RT=1 with VICTORY_BVH_BUILDER=1: hardware ray tracing kept, the title's structure builder off"
            );
            // SAFETY: read once at load (the HLE module list), before the
            // threads that read the builder's switch run.
            unsafe { std::env::set_var("VICTORY_BVH_BUILDER", "0") };
        }
        if on && std::env::var_os("VICTORY_BVH_MISS").is_some_and(|v| v != "1") {
            tracing::warn!(
                "VICTORY_BVH_MISS=0 overridden: with VICTORY_HW_RT=1 the console structures are never written, so loops left on the software walk miss every node"
            );
        }
        if on && !victory_shader::emit::hw_rt_lift() {
            tracing::warn!(
                "VICTORY_HW_RT_LIFT=0 (diagnostic): structures built as usual, no traversal loop lifted, every ray misses"
            );
        }
        on
    })
}

/// Whether per-frame dynamic BLAS `PERFORM_UPDATE` refits are enabled
/// (on by default when `VICTORY_HW_RT=1`; set `VICTORY_HW_RT_REFIT=0` to
/// force full BLAS rebuilds).
fn blas_refit_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HW_RT_REFIT").is_none_or(|v| v != "0"))
}

/// Pure parser for `VICTORY_RT_SHADOW_FIX` (strictly `"1"`, off by default).
pub(crate) fn rt_shadow_fix_for(env: Option<&std::ffi::OsStr>) -> bool {
    env.and_then(|s| s.to_str()).is_some_and(|s| s.trim() == "1")
}

/// `VICTORY_RT_SHADOW_FIX=1` (off by default): fixes RT shadow and lighting
/// descriptor/accumulator hazards under `VICTORY_HW_RT=1`:
/// - excludes TLAS SRVs from per-list `ListViews` caching and clears `tlas_slots`
///   when a heap slot is cleared or overwritten (Darner `f3840d7` parity);
/// - invalidates per-list `fresh_tables` across hardware RT ops in `State::replay`
///   so dynamic tables do not hold stale/empty TLAS descriptors;
/// - enables `min_t` clamping against `CommittedRayT` for running-minimum hit
///   distance accumulators (Darner `33ceb0a`, fixes `f22a76fcb967ee59` GI flicker);
/// - records `hwrt::note_dispatch` telemetry for indirect compute RT dispatches.
pub(crate) fn rt_shadow_fix() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| rt_shadow_fix_for(std::env::var_os("VICTORY_RT_SHADOW_FIX").as_deref()))
}

/// Pure parser for `VICTORY_HW_RT_PERF` (strictly `"1"` and requires
/// `VICTORY_HW_RT=1`; strictly off by default).
pub(crate) fn perf_on_for(hw_rt: bool, env: Option<&std::ffi::OsStr>) -> bool {
    hw_rt && env.and_then(|s| s.to_str()).is_some_and(|s| s.trim() == "1")
}

/// `VICTORY_HW_RT_PERF=1` (opt-in; always false when `VICTORY_HW_RT` is unset
/// or `0`): enables zero-quality-loss DXR 1.1 CPU, GPU-barrier, frame-pacing,
/// and VRAM sub-allocation optimizations.
pub(crate) fn perf_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = perf_on_for(requested(), std::env::var_os("VICTORY_HW_RT_PERF").as_deref());
        if on {
            tracing::info!(
                "hardware RT perf & VRAM optimizations enabled (VICTORY_HW_RT_PERF=1)"
            );
        }
        on
    })
}

/// `VICTORY_HW_RT_PERF=1` counters since start:
/// 0 BLAS suballoc hits, 1 BLAS suballoc 16 MiB blocks made, 2 BLAS suballoc
/// 2 KiB units in use now, 3 GPU barriers elided, 4 sanitize RS/PSO rebinds
/// skipped, 5 quant24 vertices decoded via AVX2+FMA, 6 spurious `as_map_version`
/// rebuilds skipped, 7 dynamic `BlasLru` recipe clones skipped, 8 `LeasePool`
/// 2x bucket reuse hits, 9 idle VRAM lease bytes trimmed.
static PERF_STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Cached DXGI local VRAM budget and usage (updated by `blas_budget_now` with
/// zero per-frame syscalls) for VRAM-aware scratch/lease budgeting.
static LOCAL_VRAM_BUDGET: AtomicU64 = AtomicU64::new(0);
static LOCAL_VRAM_USAGE: AtomicU64 = AtomicU64::new(0);

/// Sequential write-only copy into write-combined (`D3D12_HEAP_TYPE_UPLOAD`)
/// memory: under `VICTORY_HW_RT_PERF=1` uses AVX2 non-temporal streaming stores
/// (`vmovntdq` + `sfence`) for buffers >= 4 KiB to avoid CPU cache pollution.
///
/// # Safety
/// `src` and `dst` are valid, non-overlapping ranges of `len` bytes.
#[inline]
unsafe fn copy_upload(dst: *mut u8, src: *const u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    if perf_on() && len >= 4096 && std::is_x86_feature_detected!("avx2") {
        // SAFETY: caller guarantees valid non-overlapping ranges; AVX2 checked above.
        unsafe {
            crate::safecopy::copy_to_wc_stream(dst, src, len);
        }
        crate::safecopy::stream_fence();
        return;
    }
    // SAFETY: caller guarantees valid non-overlapping ranges.
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst, len);
    }
}

/// Queries the host D3D12 device's DXR raytracing tier.
pub(crate) fn raytracing_tier(device: &ID3D12Device) -> D3D12_RAYTRACING_TIER {
    let mut opts5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: plain CheckFeatureSupport query for OPTIONS5.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut opts5).cast(),
            size_of_val(&opts5) as u32,
        )
    }
    .is_ok();
    if ok {
        opts5.RaytracingTier
    } else {
        D3D12_RAYTRACING_TIER_NOT_SUPPORTED
    }
}

/// Whether the host GPU supports DXR 1.1 (`RayQuery` + `ID3D12Device5` +
/// `ID3D12GraphicsCommandList4`).
pub(crate) fn supported(device: &ID3D12Device) -> bool {
    raytracing_tier(device).0 >= D3D12_RAYTRACING_TIER_1_1.0
        && device.cast::<ID3D12Device5>().is_ok()
}

/// Whether hardware RT is both requested and active on the host GPU.
pub(crate) fn active() -> bool {
    requested() && manager().is_some()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Software,
    Hardware,
}

impl Mode {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Off => "OFF",
            Self::Software => "SOFTWARE",
            Self::Hardware => "HARDWARE",
        }
    }
}

/// The running mode for the F1 and F3 overlays, once the host device exists.
pub(crate) fn active_mode() -> Mode {
    if active() {
        Mode::Hardware
    } else if std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1") {
        Mode::Software
    } else {
        Mode::Off
    }
}

// ---------------------------------------------------------------------------
// Xbox GDK / D3D12 DXR ABI structs (verified against XboxBvhBuilder.dll)
// ---------------------------------------------------------------------------

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildInputs {
    /// 0 = TOP_LEVEL, 1 = BOTTOM_LEVEL.
    pub kind: u32,
    pub flags: u32,
    pub num_descs: u32,
    /// 0 = ARRAY, 1 = ARRAY_OF_POINTERS.
    pub descs_layout: u32,
    /// `InstanceDescs` (GPU VA) for TLAS, or `pGeometryDescs` / `ppGeometryDescs` for BLAS.
    pub descs: u64,
}
const _: () = assert!(size_of::<XboxBuildInputs>() == 0x18);

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxGeometryDesc {
    /// 0 = TRIANGLES, 1 = PROCEDURAL_PRIMITIVE_AABBS.
    pub kind: u32,
    pub flags: u32,
    /// Triangles or AABBs payload (48 bytes).
    pub data: [u64; 6],
}
const _: () = assert!(size_of::<XboxGeometryDesc>() == 0x38);

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildDesc {
    pub dest_va: u64,
    pub inputs: XboxBuildInputs,
    pub source_va: u64,
    pub scratch_va: u64,
}
const _: () = assert!(size_of::<XboxBuildDesc>() == 0x30);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxPostbuildDesc {
    pub dest_buffer: u64,
    pub info_type: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<XboxPostbuildDesc>() == 0x10);

/// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBatchedBuildDesc2 {
    pub desc: XboxBuildDesc,
    pub num_postbuild_info_descs: u32,
    pub _pad: u32,
    pub postbuild_info_descs: *const XboxPostbuildDesc,
    pub stream_desc: [u64; 2],
}
const _: () = assert!(size_of::<XboxBatchedBuildDesc2>() == 0x50);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct XboxPrebuildInfo {
    pub result_data_max_size: u64,
    pub scratch_data_size: u64,
    pub update_scratch_data_size: u64,
}
const _: () = assert!(size_of::<XboxPrebuildInfo>() == 0x18);

// ---------------------------------------------------------------------------
// Owned recording ops (safe across `VICTORY_THIN=1` worker threads)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) enum OwnedGeometry {
    Triangles {
        flags: u32,
        transform3x4: u64,
        index_format: u32,
        vertex_format: u32,
        index_count: u32,
        vertex_count: u32,
        index_buffer: u64,
        vertex_buffer: u64,
        vertex_stride: u64,
        /// The transform's 12 floats as the title left them when it recorded
        /// the build, and the frame it did: a build deferred to a later frame
        /// (the budget) takes these, the title having used that memory for
        /// something else since (63 of 690 deferred builds read garbage there,
        /// 2e18 and up: kilometre-wide triangles that shadowed and mirrored
        /// what is not there; none of 217 built at once).
        tx_copy: Option<[u32; 12]>,
        asked: u64,
    },
    Aabbs {
        flags: u32,
        count: u64,
        start_address: u64,
        stride: u64,
    },
}

#[derive(Clone)]
pub(crate) struct OwnedBuild {
    pub dest_va: u64,
    pub source_va: u64,
    pub is_tlas: bool,
    pub is_rehydrate: bool,
    pub flags: u32,
    pub num_descs: u32,
    pub instance_descs_va: u64,
    pub geometries: Vec<OwnedGeometry>,
    pub postbuild: Vec<(u64, u32)>,
}

pub(crate) enum HwRtOp {
    Build(Vec<OwnedBuild>),
    Copy { dest: u64, src: u64, mode: u32 },
}

/// `VICTORY_HW_RT_TX_COPY` (on unless `0`): deferred builds take the
/// transforms recorded with them ([`OwnedGeometry::Triangles::tx_copy`]).
fn tx_copy_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_HW_RT_TX_COPY").is_some_and(|v| v == "0"))
}

/// `VICTORY_HW_RT_BLAS=0` (a test, #31): no BLAS is built or refitted on the
/// card. The inputs are still sanitised and size answers still written, so
/// every TLAS is built with all its instances masked (a BLAS never shown).
/// Tells the BLAS builds apart from the TLAS builds in a device loss.
fn blas_builds_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_HW_RT_BLAS").is_none_or(|v| v != "0");
        if !on {
            tracing::warn!("hardware RT: no BLAS is built on the card (VICTORY_HW_RT_BLAS=0); every instance is masked, RT shows nothing");
        }
        on
    })
}

/// `VICTORY_HW_RT_TLAS_FRESH=1` (a test, #343; off): every TLAS build gets a buffer of its
/// own instead of rebuilding the last one in place. A TLAS copy makes its destination name
/// the source's buffer at record time, and lists are recorded on several threads in another
/// order than they run: a build recorded before the copy rebuilds in place the buffer that
/// the copy's readers (a frame's tracing, perhaps on another queue) still read. The old
/// buffers go when no list keeps them.
fn tlas_fresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_HW_RT_TLAS_FRESH").is_some_and(|v| v == "1");
        if on {
            tracing::info!("hardware RT: every TLAS build gets a buffer of its own (VICTORY_HW_RT_TLAS_FRESH=1)");
        }
        on
    })
}

/// `VICTORY_HW_RT_TLAS_INSTANCES=0` (a test, #31): every TLAS is built empty,
/// with no instance remap before it; BLASes are built as usual.
fn tlas_instances_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_HW_RT_TLAS_INSTANCES").is_none_or(|v| v != "0");
        if !on {
            tracing::warn!("hardware RT: every TLAS is built with no instances (VICTORY_HW_RT_TLAS_INSTANCES=0); RT shows nothing");
        }
        on
    })
}

/// Converts a slice of `XboxGeometryDesc` (array or array-of-pointers) into
/// owned geometry descriptions.
///
/// # Safety
/// `inputs` must point to valid geometry descriptors for `inputs.num_descs`.
unsafe fn read_geometries(inputs: &XboxBuildInputs) -> Vec<OwnedGeometry> {
    if inputs.kind != 1 || inputs.num_descs == 0 || inputs.descs == 0 {
        return Vec::new();
    }
    let n = inputs.num_descs as usize;
    let mut out = Vec::with_capacity(n);
    // A null pointer keeps its place (`GeometryIndex`): it becomes an
    // inactive geometry of the kind of the others, given at the end.
    let mut nulls = Vec::new();
    for i in 0..n {
        let g = if inputs.descs_layout == 1 {
            // SAFETY: ARRAY_OF_POINTERS layout.
            let ptr = unsafe { *(inputs.descs as *const *const XboxGeometryDesc).add(i) };
            if ptr.is_null() {
                nulls.push(out.len());
                out.push(OwnedGeometry::Triangles {
                    flags: 0,
                    transform3x4: 0,
                    index_format: 0,
                    vertex_format: 0,
                    index_count: 0,
                    vertex_count: 0,
                    index_buffer: 0,
                    vertex_buffer: 0,
                    vertex_stride: 0,
                    tx_copy: None,
                    asked: 0,
                });
                continue;
            }
            // SAFETY: non-null geometry descriptor pointer.
            unsafe { ptr.read_unaligned() }
        } else {
            // SAFETY: contiguous ARRAY layout.
            unsafe { (inputs.descs as *const XboxGeometryDesc).add(i).read_unaligned() }
        };
        if g.kind == 0 {
            let transform3x4 = g.data[0];
            let index_format = g.data[1] as u32;
            let vertex_format = (g.data[1] >> 32) as u32;
            let index_count = g.data[2] as u32;
            let vertex_count = (g.data[2] >> 32) as u32;
            let index_buffer = g.data[3];
            let vertex_buffer = g.data[4];
            let vertex_stride = g.data[5];
            let tx_copy = transform_words(transform3x4);
            out.push(OwnedGeometry::Triangles {
                flags: g.flags & 0x3,
                transform3x4,
                index_format,
                vertex_format,
                index_count,
                vertex_count,
                index_buffer,
                vertex_buffer,
                vertex_stride,
                tx_copy,
                asked: crate::frame::current(),
            });
        } else {
            out.push(OwnedGeometry::Aabbs {
                flags: g.flags & 0x3,
                count: g.data[0],
                start_address: g.data[1],
                stride: g.data[2],
            });
        }
    }
    if out.iter().any(|g| matches!(g, OwnedGeometry::Aabbs { .. })) {
        for i in nulls {
            out[i] = OwnedGeometry::Aabbs { flags: 0, count: 0, start_address: 0, stride: 0 };
        }
    }
    out
}

/// Masks console build flags to PC-valid `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`.
fn pc_build_flags(flags: u32, want_compaction: bool) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
    // PC bits: ALLOW_UPDATE(0x1) | ALLOW_COMPACTION(0x2) | PREFER_FAST_TRACE(0x4)
    //        | PREFER_FAST_BUILD(0x8) | MINIMIZE_MEMORY(0x10) | PERFORM_UPDATE(0x20)
    let mut f = flags & 0x3F;
    if want_compaction {
        f |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32;
    }
    // D3D12 forbids both PREFER_FAST_TRACE and PREFER_FAST_BUILD together.
    if (f & 0x4) != 0 && (f & 0x8) != 0 {
        f &= !0x8;
    }
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(f as i32)
}

/// The title builder's own geometry formats (worked out from
/// `XboxBvhBuilder.dll::LoadTriangles`):
/// - `IndexFormat == 53` (`DXGI_FORMAT_R16_TYPELESS`): meshlet-compressed index buffer.
/// - `VertexFormat == 16` (`DXGI_FORMAT_R32G32_FLOAT`): 24-24-16 quantized 3D
///   positions (8 bytes/vertex) with a 32-byte `(bias.xyz, swizzle, scale.xyz)`
///   header at `VertexBuffer.StartAddress - 0x20`.
const TITLE_MESHLET_IFMT: u32 = 53;
const TITLE_QUANT24_VFMT: u32 = 16;

fn pc_vertex_format(console_fmt: u32) -> DXGI_FORMAT {
    match crate::resource::pc_format(console_fmt) {
        // D3D12 DXR forbids 4-component float32 and typeless vertex formats;
        // XYZ layout is identical to R32G32B32_FLOAT (and XY to R32G32_FLOAT)
        // with the original stride. the title's quant24 (16) is decoded to float3.
        1 | 2 | 5 | TITLE_QUANT24_VFMT => DXGI_FORMAT_R32G32B32_FLOAT,
        15 => DXGI_FORMAT_R32G32_FLOAT,
        f => DXGI_FORMAT(f as i32),
    }
}

/// Returns the required byte alignment for a DXR 1.1 supported `VertexFormat`,
/// or `None` if `fmt` is not a valid DXR triangle vertex format.
fn dxr_vertex_align(fmt: DXGI_FORMAT) -> Option<u64> {
    match fmt {
        DXGI_FORMAT_R32G32B32_FLOAT
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R10G10B10A2_UNORM => Some(4),
        DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_SNORM
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16B16A16_UNORM
        | DXGI_FORMAT_R16G16_UNORM => Some(2),
        DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R8G8B8A8_SNORM
        | DXGI_FORMAT_R8G8_SNORM => Some(1),
        _ => None,
    }
}

fn pc_index_format(console_fmt: u32) -> DXGI_FORMAT {
    match crate::resource::pc_format(console_fmt) {
        0 => DXGI_FORMAT_UNKNOWN,
        39 | 42 => DXGI_FORMAT_R32_UINT,
        TITLE_MESHLET_IFMT | 57 => DXGI_FORMAT_R16_UINT,
        other => DXGI_FORMAT(other as i32),
    }
}

fn format_bytes(fmt: DXGI_FORMAT) -> u64 {
    crate::resource::element(fmt.0 as u32).map_or(12, |(b, _)| b)
}

/// Returns how many contiguous CPU-readable bytes exist starting at `addr`
/// (capped at `max_bytes`), to the start of the first page that cannot be read.
///
/// Each page of 4 KiB is read one byte of, with a copy that fails instead of
/// faulting ([`crate::safecopy`]; the kernel's read with `VICTORY_SAFE_COPY=0`).
/// It asked `VirtualQuery`, which walks the page tables to the end of the
/// region under the process's address-space lock: in the title's big pools,
/// structure rehydrates kept two title threads in it for whole seconds, and the
/// submitting thread's write-watch asking waited for that lock behind them
/// (`WrPushLock`, readied from `MiUnlockVadShared`; xperf, RTX 4080, 3 Dec 2026).
fn readable_len(addr: u64, max_bytes: u64) -> u64 {
    fn page_readable(at: u64) -> bool {
        let mut byte = 0u8;
        if crate::safecopy::on() {
            // SAFETY: the destination is our byte; an unreadable source page
            // fails the copy.
            return unsafe { crate::safecopy::copy(&mut byte, at as *const u8, 1) };
        }
        use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: the kernel checks the source and writes only our byte.
        unsafe {
            ReadProcessMemory(GetCurrentProcess(), at as _, (&raw mut byte).cast(), 1, std::ptr::null_mut()) != 0
        }
    }

    if addr == 0 || max_bytes == 0 {
        return 0;
    }
    // Views the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`) are
    // placeholders to Windows until something touches them: make them
    // mappings of the host's before asking about the pages, as every touch
    // the fault handler does not see must (`watch::materialize`). Without
    // this nearly every the title's quant24 VB and meshlet IB read as not there
    // and the ray-tracing scene had 7 meshes instead of ~950 (nvrt-1).
    // A range past the end of all addresses (the title's garbage, such as all ones) is not there.
    let Some(end) = addr.checked_add(max_bytes) else { return 0 };
    crate::watch::materialize(addr as usize, max_bytes as usize);
    let mut page = addr;
    while page < end {
        if !page_readable(page) {
            return page - addr;
        }
        page = (page | 0xFFF).saturating_add(1);
    }
    max_bytes
}

fn title_readable(addr: u64, len: u64) -> bool {
    len > 0 && readable_len(addr, len) >= len
}

/// `VICTORY_HW_RT_SOFT_READS` (on unless `0`): the title memory the BLAS
/// inputs are read from (transforms, quant24 vertices, meshlet and plain
/// indices) is read as the GPU side reads it ([`read_title`]), not through
/// [`title_readable`], which made every view the runtime keeps in its books
/// alone (`VICTORY_SOFT_VIEWS`) a mapping of the host's first: driving with
/// hardware RT (RTX 5090, 2026-12-03) made 1,400-2,400 such mappings every
/// 10 s ("asked for by the GPU side"; none with RT off), and a meshlet index
/// decode took ~240 us, quant24 vertices ~10 times what decoding costs.
fn soft_reads() -> bool {
    crate::toggled!("VICTORY_HW_RT_SOFT_READS")
}

/// `len` bytes of title memory at `addr`, read as the GPU side reads it
/// ([`crate::host::read_into`]: views in the runtime's books alone from
/// their pages, no view of the host's made); `None` if a page is not there.
fn read_title(addr: u64, len: usize) -> Option<Vec<u8>> {
    if addr == 0 || len == 0 {
        return None;
    }
    let mut bytes = vec![0u8; len];
    crate::host::read_into(addr as *const u8, &mut bytes).then_some(bytes)
}

/// Reusable thread-local scratch buffers for `VICTORY_HW_RT_PERF=1` CPU decode
/// and staging paths, eliminating per-geometry heap alloc/free churn across
/// `victory-list-*` threads.
#[derive(Default)]
struct HwRtScratch {
    read_buf: Vec<u8>,
    vi_buf: Vec<u8>,
    meshlet_bases: Vec<u32>,
    stage: Vec<u8>,
}

thread_local! {
    static HW_RT_SCRATCH: std::cell::RefCell<HwRtScratch> =
        std::cell::RefCell::new(HwRtScratch::default());
}

const SCRATCH_RETAIN_MAX: usize = 4 << 20;
const STAGE_RETAIN_MAX: usize = 8 << 20;

#[inline]
fn trim_scratch_vec<T>(v: &mut Vec<T>, max_bytes: usize) {
    v.clear();
    if v.capacity().saturating_mul(size_of::<T>()) > max_bytes {
        *v = Vec::new();
    }
}

/// Takes the thread-local reusable `stage` `Vec<u8>` out for the duration of a
/// BLAS batch and returns it (capped at [`STAGE_RETAIN_MAX`]) on drop, keeping
/// `HW_RT_SCRATCH` unborrowed while inner decoders run.
struct StageReuse {
    buf: Vec<u8>,
    return_to_tls: bool,
}

impl StageReuse {
    fn take(perf: bool) -> Self {
        if !perf {
            return Self { buf: Vec::new(), return_to_tls: false };
        }
        let mut buf = HW_RT_SCRATCH.with(|cell| std::mem::take(&mut cell.borrow_mut().stage));
        buf.clear();
        Self { buf, return_to_tls: true }
    }
}

impl Drop for StageReuse {
    fn drop(&mut self) {
        if !self.return_to_tls {
            return;
        }
        let mut buf = std::mem::take(&mut self.buf);
        trim_scratch_vec(&mut buf, STAGE_RETAIN_MAX);
        let _ = HW_RT_SCRATCH.try_with(|cell| {
            if let Ok(mut s) = cell.try_borrow_mut() {
                s.stage = buf;
            }
        });
    }
}

/// Reads `len` bytes from title memory at `addr` into reusable `buf`.
#[inline]
fn read_title_into(addr: u64, len: usize, buf: &mut Vec<u8>) -> bool {
    if addr == 0 || len == 0 {
        return false;
    }
    buf.resize(len, 0);
    crate::host::read_into(addr as *const u8, buf)
}

/// The little-endian `u32` at byte `at` of `b`.
#[inline]
fn word_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// A transform's 12 words, read as [`read_title`] does (or, with the switch
/// off, as before). Uses a stack buffer to avoid per-geometry heap allocations
/// on title threads during `read_geometries`.
fn transform_words(addr: u64) -> Option<[u32; 12]> {
    if addr == 0 {
        return None;
    }
    if soft_reads() {
        let mut b = [0u8; 48];
        if !crate::host::read_into(addr as *const u8, &mut b) {
            return None;
        }
        return Some(std::array::from_fn(|i| word_at(&b, i * 4)));
    }
    // SAFETY: `title_readable(addr, 48)` verified.
    title_readable(addr, 48).then(|| unsafe { (addr as *const [u32; 12]).read_unaligned() })
}

#[inline]
fn align_stage(stage: &mut Vec<u8>) -> u64 {
    let rem = stage.len() & 15;
    if rem != 0 {
        stage.resize(stage.len() + (16 - rem), 0);
    }
    stage.len() as u64
}

/// Decodes the title's meshlet-compressed index buffer (`IndexFormat == 53`,
/// `DXGI_FORMAT_R16_TYPELESS`) into standard `DXGI_FORMAT_R16_UINT` indices
/// appended into `stage`.
///
/// Format (verified against `XboxBvhBuilder.dll::LoadTriangles`):
/// - `[0..4]`: `num_meshlets = w0 & 0x1FFFF`
/// - `[4..8]`: `num_packed_tris = w1`
/// - `[12 .. 12 + num_meshlets*16]`: 16-byte meshlet headers;
///   `base_vi = ((m0 << 2) & 0x10000) | (m1 & 0xFFFF)`
/// - `[packed_tris_off .. packed_tris_off + num_packed_tris*4]`: 4-byte packed
///   triangles `(i0_loc:7, i1_loc:7, i2_loc:7, meshlet_id:11)`
/// - `[vertex_indices_off ..]`: `u16` vertex indices referenced by `base_vi + i_loc`
///
/// [`decode_title_meshlet_ib_mapped`]'s result from bytes read as
/// [`read_title`] reads them; that one where they cannot all be read so.
fn decode_title_meshlet_ib(
    ib_va: u64,
    icount: u32,
    vertex_count: u32,
    flip_winding: bool,
    stage: &mut Vec<u8>,
) -> Option<(u64, u32)> {
    if soft_reads() {
        let done = if perf_on() {
            decode_title_meshlet_ib_perf(ib_va, icount, vertex_count, flip_winding, stage)
        } else {
            decode_title_meshlet_ib_read(ib_va, icount, vertex_count, flip_winding, stage)
        };
        if let Some(done) = done {
            return done;
        }
    }
    decode_title_meshlet_ib_mapped(ib_va, icount, vertex_count, flip_winding, stage)
}

/// Zero-alloc fast meshlet IB decoder (`VICTORY_HW_RT_PERF=1`): reuses TLS
/// scratch buffers, precomputes per-meshlet `base_vi` once, writes directly
/// into a pre-sized output slice, and guards against corrupt triangle counts.
/// Bit-exact with [`decode_title_meshlet_ib_read`].
fn decode_title_meshlet_ib_perf(
    ib_va: u64,
    icount: u32,
    vertex_count: u32,
    flip_winding: bool,
    stage: &mut Vec<u8>,
) -> Option<Option<(u64, u32)>> {
    let ib = ib_va & !3;
    let req_tris = icount / 3;
    if ib == 0 || req_tris == 0 || vertex_count == 0 {
        return Some(None);
    }
    let mut head = [0u8; 12];
    if !crate::host::read_into(ib as *const u8, &mut head) {
        return None;
    }
    let num_meshlets = word_at(&head, 0) & 0x1_FFFF;
    let num_packed_tris = word_at(&head, 4);
    let tris = req_tris.min(num_packed_tris);
    if num_meshlets == 0 || tris == 0 || tris > SANITIZE_MOST {
        return Some(None);
    }
    let packed_tris_off = 12usize.checked_add((num_meshlets as usize).checked_mul(16)?)?;
    let used_end = packed_tris_off.checked_add((tris as usize).checked_mul(4)?)?;
    let vertex_indices_off = (packed_tris_off as u64).checked_add(u64::from(num_packed_tris) * 4)?;
    let vi_addr = ib.checked_add(vertex_indices_off)?;

    HW_RT_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        if !read_title_into(ib, used_end, &mut s.read_buf) {
            trim_scratch_vec(&mut s.read_buf, SCRATCH_RETAIN_MAX);
            return None;
        }
        let m_count = num_meshlets as usize;
        s.meshlet_bases.clear();
        s.meshlet_bases.reserve(m_count);
        for m in 0..m_count {
            let m_off = 12 + m * 16;
            let m0 = word_at(&s.read_buf, m_off);
            let m1 = word_at(&s.read_buf, m_off + 4);
            s.meshlet_bases.push(((m0 << 2) & 0x1_0000) | (m1 & 0xFFFF));
        }

        let mut reach = 0u32;
        {
            let packed_bytes = &s.read_buf[packed_tris_off..used_end];
            let bases = &s.meshlet_bases;
            for chunk in packed_bytes.chunks_exact(4) {
                let packed = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let meshlet_id = ((packed >> 21) & 0x7FF) as usize;
                if meshlet_id < bases.len() {
                    let max_loc = (packed & 0x7F).max((packed >> 7) & 0x7F).max((packed >> 14) & 0x7F);
                    reach = reach.max(bases[meshlet_id] + max_loc + 1);
                }
            }
        }
        if reach > 0 {
            if !read_title_into(vi_addr, reach as usize * 2, &mut s.vi_buf) {
                trim_scratch_vec(&mut s.read_buf, SCRATCH_RETAIN_MAX);
                trim_scratch_vec(&mut s.vi_buf, SCRATCH_RETAIN_MAX);
                return None;
            }
        } else {
            s.vi_buf.clear();
        }

        let stage_off = align_stage(stage);
        let start = stage.len();
        stage.resize(start + (tris as usize) * 6, 0);
        let out = &mut stage[start..];
        let packed_bytes = &s.read_buf[packed_tris_off..used_end];
        let bases = &s.meshlet_bases;
        let vi = &s.vi_buf;
        let mut bad_tris = 0u32;

        for (t, chunk) in packed_bytes.chunks_exact(4).enumerate() {
            let packed = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let meshlet_id = ((packed >> 21) & 0x7FF) as usize;
            if meshlet_id >= bases.len() {
                bad_tris += 1;
                continue;
            }
            let base_vi = bases[meshlet_id];
            let i0 = (base_vi + (packed & 0x7F)) as usize * 2;
            let i1 = (base_vi + ((packed >> 7) & 0x7F)) as usize * 2;
            let i2 = (base_vi + ((packed >> 14) & 0x7F)) as usize * 2;
            let mut v0 = u16::from_le_bytes([vi[i0], vi[i0 + 1]]);
            let v1 = u16::from_le_bytes([vi[i1], vi[i1 + 1]]);
            let mut v2 = u16::from_le_bytes([vi[i2], vi[i2 + 1]]);
            if flip_winding {
                std::mem::swap(&mut v0, &mut v2);
            }
            if u32::from(v0) >= vertex_count
                || u32::from(v1) >= vertex_count
                || u32::from(v2) >= vertex_count
            {
                bad_tris += 1;
                continue;
            }
            let dst = &mut out[t * 6..t * 6 + 6];
            dst[0..2].copy_from_slice(&v0.to_le_bytes());
            dst[2..4].copy_from_slice(&v1.to_le_bytes());
            dst[4..6].copy_from_slice(&v2.to_le_bytes());
        }

        trim_scratch_vec(&mut s.read_buf, SCRATCH_RETAIN_MAX);
        trim_scratch_vec(&mut s.vi_buf, SCRATCH_RETAIN_MAX);

        if bad_tris > 0 {
            static BAD_MESHLET: AtomicU64 = AtomicU64::new(0);
            if BAD_MESHLET.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    ib = format_args!("{ib_va:#x}"),
                    tris,
                    bad_tris,
                    num_meshlets,
                    vertex_count,
                    "hwrt: meshlet IB had out-of-range triangles (degenerated)"
                );
            }
        }
        Some(Some((stage_off, tris * 3)))
    })
}

/// The decode from copies ([`read_title`]): `None` if a part could not be
/// read (the caller then reads as before), else the decode's answer.
fn decode_title_meshlet_ib_read(
    ib_va: u64,
    icount: u32,
    vertex_count: u32,
    flip_winding: bool,
    stage: &mut Vec<u8>,
) -> Option<Option<(u64, u32)>> {
    let ib = ib_va & !3;
    let req_tris = icount / 3;
    if ib == 0 || req_tris == 0 || vertex_count == 0 {
        return Some(None);
    }
    let mut head = [0u8; 12];
    if !crate::host::read_into(ib as *const u8, &mut head) {
        return None;
    }
    let num_meshlets = word_at(&head, 0) & 0x1_FFFF;
    let num_packed_tris = word_at(&head, 4);
    let tris = req_tris.min(num_packed_tris);
    if num_meshlets == 0 || tris == 0 {
        return Some(None);
    }
    let packed_tris_off = 12usize + num_meshlets as usize * 16;
    let used_end = packed_tris_off + tris as usize * 4;
    let vertex_indices_off = (packed_tris_off as u64).checked_add(u64::from(num_packed_tris) * 4)?;
    let body = read_title(ib, used_end)?;
    let base_of = |meshlet_id: u32| {
        let m_off = 12 + meshlet_id as usize * 16;
        let (m0, m1) = (word_at(&body, m_off), word_at(&body, m_off + 4));
        ((m0 << 2) & 0x1_0000) | (m1 & 0xFFFF)
    };
    // The vertex indices the triangles reach (each at most `base_vi` (17
    // bits) + a 7-bit local index): read just those.
    let mut reach = 0u32;
    for t in 0..tris as usize {
        let packed = word_at(&body, packed_tris_off + t * 4);
        let meshlet_id = (packed >> 21) & 0x7FF;
        if meshlet_id < num_meshlets {
            let max_loc = (packed & 0x7F).max((packed >> 7) & 0x7F).max((packed >> 14) & 0x7F);
            reach = reach.max(base_of(meshlet_id) + max_loc + 1);
        }
    }
    let vi_addr = ib.checked_add(vertex_indices_off)?;
    let vi = if reach == 0 { Vec::new() } else { read_title(vi_addr, reach as usize * 2)? };
    let vi_at = |i: u32| u16::from_le_bytes([vi[i as usize * 2], vi[i as usize * 2 + 1]]);

    let stage_off = align_stage(stage);
    stage.reserve((tris as usize) * 6);
    let mut bad_tris = 0u32;
    for t in 0..tris as usize {
        let packed = word_at(&body, packed_tris_off + t * 4);
        let (i0_loc, i1_loc, i2_loc) = (packed & 0x7F, (packed >> 7) & 0x7F, (packed >> 14) & 0x7F);
        let meshlet_id = (packed >> 21) & 0x7FF;
        if meshlet_id >= num_meshlets {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        let base_vi = base_of(meshlet_id);
        let (mut v0, v1, mut v2) = (vi_at(base_vi + i0_loc), vi_at(base_vi + i1_loc), vi_at(base_vi + i2_loc));
        if flip_winding {
            std::mem::swap(&mut v0, &mut v2);
        }
        let tri = [u32::from(v0), u32::from(v1), u32::from(v2)];
        if sane_triangle(tri, vertex_count) != tri {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        stage.extend_from_slice(&v0.to_le_bytes());
        stage.extend_from_slice(&v1.to_le_bytes());
        stage.extend_from_slice(&v2.to_le_bytes());
    }
    if bad_tris > 0 {
        static BAD_MESHLET: AtomicU64 = AtomicU64::new(0);
        if BAD_MESHLET.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                ib = format_args!("{ib_va:#x}"),
                tris,
                bad_tris,
                num_meshlets,
                vertex_count,
                "hwrt: meshlet IB had out-of-range triangles (degenerated)"
            );
        }
    }
    Some(Some((stage_off, tris * 3)))
}

fn decode_title_meshlet_ib_mapped(
    ib_va: u64,
    icount: u32,
    vertex_count: u32,
    flip_winding: bool,
    stage: &mut Vec<u8>,
) -> Option<(u64, u32)> {
    let ib = ib_va & !3;
    let req_tris = icount / 3;
    if ib == 0 || req_tris == 0 || vertex_count == 0 || !title_readable(ib, 12) {
        return None;
    }
    // SAFETY: `title_readable(ib, 12)` verified.
    let (w0, w1) = unsafe {
        let p = ib as *const u32;
        (p.read_unaligned(), p.add(1).read_unaligned())
    };
    let num_meshlets = w0 & 0x1_FFFF;
    let num_packed_tris = w1;
    let tris = req_tris.min(num_packed_tris);
    if num_meshlets == 0 || tris == 0 {
        return None;
    }
    let packed_tris_off = 12u64.checked_add(u64::from(num_meshlets) * 16)?;
    let vertex_indices_off = packed_tris_off.checked_add(u64::from(num_packed_tris) * 4)?;
    if !title_readable(ib, vertex_indices_off) {
        return None;
    }
    let vi_addr = ib.checked_add(vertex_indices_off)?;
    // A triangle reaches at most `base_vi` (17 bits) + a 7-bit local index:
    // no further than that is asked about (and made a mapping of the host's).
    let max_vi_u16s = readable_len(vi_addr, (0x1_FFFF + 0x7F + 1) * 2) / 2;
    if max_vi_u16s == 0 {
        return None;
    }

    let stage_off = align_stage(stage);
    stage.reserve((tris as usize) * 6);
    let base_ptr = ib as *const u8;
    let packed_ptr = (ib + packed_tris_off) as *const u32;
    let vi_ptr = vi_addr as *const u16;
    let mut bad_tris = 0u32;

    for t in 0..tris as usize {
        // SAFETY: `title_readable(ib, vertex_indices_off)` covers all packed tris.
        let packed = unsafe { packed_ptr.add(t).read_unaligned() };
        let i0_loc = packed & 0x7F;
        let i1_loc = (packed >> 7) & 0x7F;
        let i2_loc = (packed >> 14) & 0x7F;
        let meshlet_id = (packed >> 21) & 0x7FF;
        if meshlet_id >= num_meshlets {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        let m_off = 12usize + (meshlet_id as usize) * 16;
        // SAFETY: `meshlet_id < num_meshlets` is inside `[12, packed_tris_off)`.
        let (m0, m1) = unsafe {
            let mp = base_ptr.add(m_off).cast::<u32>();
            (mp.read_unaligned(), mp.add(1).read_unaligned())
        };
        let base_vi = ((m0 << 2) & 0x1_0000) | (m1 & 0xFFFF);
        let max_loc = i0_loc.max(i1_loc).max(i2_loc);
        if u64::from(base_vi + max_loc) >= max_vi_u16s {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        // SAFETY: `base_vi + max_loc < max_vi_u16s` verified by `readable_len`.
        let (mut v0, v1, mut v2) = unsafe {
            (
                vi_ptr.add((base_vi + i0_loc) as usize).read_unaligned(),
                vi_ptr.add((base_vi + i1_loc) as usize).read_unaligned(),
                vi_ptr.add((base_vi + i2_loc) as usize).read_unaligned(),
            )
        };
        if flip_winding {
            std::mem::swap(&mut v0, &mut v2);
        }
        let tri = [u32::from(v0), u32::from(v1), u32::from(v2)];
        if sane_triangle(tri, vertex_count) != tri {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        stage.extend_from_slice(&v0.to_le_bytes());
        stage.extend_from_slice(&v1.to_le_bytes());
        stage.extend_from_slice(&v2.to_le_bytes());
    }
    if bad_tris > 0 {
        static BAD_MESHLET: AtomicU64 = AtomicU64::new(0);
        if BAD_MESHLET.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                ib = format_args!("{ib_va:#x}"),
                tris,
                bad_tris,
                num_meshlets,
                vertex_count,
                "hwrt: meshlet IB had out-of-range triangles (degenerated)"
            );
        }
    }
    Some((stage_off, tris * 3))
}

/// Decodes the title's 24-24-16 quantized 3D vertex buffer (`VertexFormat == 16`,
/// `DXGI_FORMAT_R32G32_FLOAT`, 8 bytes/vertex) into standard
/// `DXGI_FORMAT_R32G32B32_FLOAT` (`stride = 12`) appended into `stage`.
///
/// Quantization header lives at `vb_va - 0x20` (`XboxBvhBuilder.dll` binds
/// `vb_va - 0x80` and reads `+0x60` and `+0x70`):
/// - `vb - 0x20`: `bias: [f32; 3]`, `swizzle: u32` (`0`, `1`, `2`)
/// - `vb - 0x10`: `scale: [f32; 3]`
fn decode_title_quant24_vb(
    vb_va: u64,
    vcount: u32,
    stride: u64,
    stage: &mut Vec<u8>,
) -> Option<(u64, [f32; 3], [f32; 3], u32, [f32; 3])> {
    if soft_reads() {
        let done = if perf_on() {
            decode_title_quant24_vb_perf(vb_va, vcount, stride, stage)
        } else {
            decode_title_quant24_vb_read(vb_va, vcount, stride, stage)
        };
        if let Some(done) = done {
            return done;
        }
    }
    decode_title_quant24_vb_mapped(vb_va, vcount, stride, stage)
}

/// Scalar pre-sized slice quant24 decoder (fallback when CPU lacks AVX2+FMA).
fn decode_quant24_scalar(
    verts: &[u8],
    vcount: usize,
    stride: usize,
    bias: [f32; 3],
    scale: [f32; 3],
    swizzle: u32,
    out: &mut [u8],
) {
    for i in 0..vcount {
        let at = i * stride;
        let (w0, w1) = (word_at(verts, at), word_at(verts, at + 4));
        let q0 = w0 >> 8;
        let q1 = ((w1 & 0xFFFF) << 8) | (w0 & 0xFF);
        let q2 = w1 >> 16;
        let a = scale[0].mul_add(q0 as f32, bias[0]);
        let bb = scale[1].mul_add(q1 as f32, bias[1]);
        let c = scale[2].mul_add(q2 as f32, bias[2]);
        let pos = sane_position(match swizzle {
            0 => [c, bb, a],
            1 => [bb, c, a],
            _ => [a, bb, c],
        });
        let dst = &mut out[i * 12..i * 12 + 12];
        dst[0..4].copy_from_slice(&pos[0].to_le_bytes());
        dst[4..8].copy_from_slice(&pos[1].to_le_bytes());
        dst[8..12].copy_from_slice(&pos[2].to_le_bytes());
    }
}

/// 8-wide AVX2 + FMA quant24 vertex decoder: uses hardware `vfmadd213ps`
/// (100% IEEE-754 single-rounding bit-exact with `f32::mul_add`, avoiding
/// baseline x86-64 `call fmaf` 3x per vertex).
///
/// # Safety
/// Caller verified `avx2` and `fma`, `verts.len() >= (vcount - 1) * stride + 8`
/// (when `vcount > 0`), `stride >= 8`, and `out.len() == vcount * 12`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_quant24_avx2_fma(
    verts: &[u8],
    vcount: usize,
    stride: usize,
    bias: [f32; 3],
    scale: [f32; 3],
    swizzle: u32,
    out: &mut [u8],
) {
    use std::arch::x86_64::*;

    let s0 = _mm256_set1_ps(scale[0]);
    let s1 = _mm256_set1_ps(scale[1]);
    let s2 = _mm256_set1_ps(scale[2]);
    let b0 = _mm256_set1_ps(bias[0]);
    let b1 = _mm256_set1_ps(bias[1]);
    let b2 = _mm256_set1_ps(bias[2]);
    let mask_ffff = _mm256_set1_epi32(0xFFFF);
    let mask_ff = _mm256_set1_epi32(0xFF);
    let abs_mask = _mm256_set1_epi32(0x7FFF_FFFF_u32 as i32);
    let far_v = _mm256_set1_epi32(FAR_BITS as i32);
    let nan_v = _mm256_set1_epi32(NAN_BITS as i32);

    let mut i = 0usize;
    while i + 8 <= vcount {
        let (w0, w1) = if stride == 8 {
            // SAFETY: `i + 8 <= vcount` and `verts.len() >= vcount * 8`.
            let (v_lo, v_hi) = unsafe {
                let p = verts.as_ptr().add(i * 8);
                (
                    _mm256_loadu_si256(p.cast::<__m256i>()),
                    _mm256_loadu_si256(p.add(32).cast::<__m256i>()),
                )
            };
            let a_ps = _mm256_castsi256_ps(v_lo);
            let b_ps = _mm256_castsi256_ps(v_hi);
            let evens = _mm256_castps_si256(_mm256_shuffle_ps(a_ps, b_ps, 0x88));
            let odds = _mm256_castps_si256(_mm256_shuffle_ps(a_ps, b_ps, 0xDD));
            (
                _mm256_permute4x64_epi64(evens, 0xD8),
                _mm256_permute4x64_epi64(odds, 0xD8),
            )
        } else {
            let mut w0_arr = [0u32; 8];
            let mut w1_arr = [0u32; 8];
            for k in 0..8 {
                let at = (i + k) * stride;
                w0_arr[k] = word_at(verts, at);
                w1_arr[k] = word_at(verts, at + 4);
            }
            // SAFETY: 32-byte stack arrays.
            unsafe {
                (
                    _mm256_loadu_si256(w0_arr.as_ptr().cast::<__m256i>()),
                    _mm256_loadu_si256(w1_arr.as_ptr().cast::<__m256i>()),
                )
            }
        };

        let q0 = _mm256_srli_epi32(w0, 8);
        let q1 = _mm256_or_si256(
            _mm256_slli_epi32(_mm256_and_si256(w1, mask_ffff), 8),
            _mm256_and_si256(w0, mask_ff),
        );
        let q2 = _mm256_srli_epi32(w1, 16);

        let a = _mm256_fmadd_ps(s0, _mm256_cvtepi32_ps(q0), b0);
        let bb = _mm256_fmadd_ps(s1, _mm256_cvtepi32_ps(q1), b1);
        let c = _mm256_fmadd_ps(s2, _mm256_cvtepi32_ps(q2), b2);

        let mut ai = _mm256_castps_si256(a);
        let mut bi = _mm256_castps_si256(bb);
        let mut ci = _mm256_castps_si256(c);

        // Signed 32-bit `>` matches unsigned `>` for all 31-bit magnitudes in [0, 0x7FFF_FFFF].
        let bad_a = _mm256_cmpgt_epi32(_mm256_and_si256(ai, abs_mask), far_v);
        let bad_b = _mm256_cmpgt_epi32(_mm256_and_si256(bi, abs_mask), far_v);
        let bad_c = _mm256_cmpgt_epi32(_mm256_and_si256(ci, abs_mask), far_v);
        let bad = _mm256_or_si256(bad_a, _mm256_or_si256(bad_b, bad_c));
        ai = _mm256_blendv_epi8(ai, nan_v, bad);
        bi = _mm256_blendv_epi8(bi, nan_v, bad);
        ci = _mm256_blendv_epi8(ci, nan_v, bad);

        let (xi, yi, zi) = match swizzle {
            0 => (ci, bi, ai),
            1 => (bi, ci, ai),
            _ => (ai, bi, ci),
        };
        let mut xs = [0u32; 8];
        let mut ys = [0u32; 8];
        let mut zs = [0u32; 8];
        // SAFETY: 32-byte stack arrays.
        unsafe {
            _mm256_storeu_si256(xs.as_mut_ptr().cast::<__m256i>(), xi);
            _mm256_storeu_si256(ys.as_mut_ptr().cast::<__m256i>(), yi);
            _mm256_storeu_si256(zs.as_mut_ptr().cast::<__m256i>(), zi);
        }
        for k in 0..8 {
            let dst = &mut out[(i + k) * 12..(i + k) * 12 + 12];
            dst[0..4].copy_from_slice(&xs[k].to_le_bytes());
            dst[4..8].copy_from_slice(&ys[k].to_le_bytes());
            dst[8..12].copy_from_slice(&zs[k].to_le_bytes());
        }
        i += 8;
    }

    // Tail < 8 vertices also runs with hardware `vfmadd213ss` under `fma`.
    while i < vcount {
        let at = i * stride;
        let (w0, w1) = (word_at(verts, at), word_at(verts, at + 4));
        let q0 = w0 >> 8;
        let q1 = ((w1 & 0xFFFF) << 8) | (w0 & 0xFF);
        let q2 = w1 >> 16;
        let a = scale[0].mul_add(q0 as f32, bias[0]);
        let bb = scale[1].mul_add(q1 as f32, bias[1]);
        let c = scale[2].mul_add(q2 as f32, bias[2]);
        let pos = sane_position(match swizzle {
            0 => [c, bb, a],
            1 => [bb, c, a],
            _ => [a, bb, c],
        });
        let dst = &mut out[i * 12..i * 12 + 12];
        dst[0..4].copy_from_slice(&pos[0].to_le_bytes());
        dst[4..8].copy_from_slice(&pos[1].to_le_bytes());
        dst[8..12].copy_from_slice(&pos[2].to_le_bytes());
        i += 1;
    }
}

/// Zero-alloc AVX2+FMA quant24 VB decoder (`VICTORY_HW_RT_PERF=1`), bit-exact
/// with [`decode_title_quant24_vb_read`].
#[allow(clippy::type_complexity)]
fn decode_title_quant24_vb_perf(
    vb_va: u64,
    vcount: u32,
    stride: u64,
    stage: &mut Vec<u8>,
) -> Option<Option<(u64, [f32; 3], [f32; 3], u32, [f32; 3])>> {
    let actual_stride = (stride & 0x7FFF).max(8) as usize;
    if vb_va < 0x20 || vcount == 0 || vcount > SANITIZE_MOST {
        return Some(None);
    }
    let vbytes = (vcount as usize - 1).checked_mul(actual_stride)?.checked_add(8)?;
    let total = 0x20usize.checked_add(vbytes)?;

    HW_RT_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        if !read_title_into(vb_va - 0x20, total, &mut s.read_buf) {
            trim_scratch_vec(&mut s.read_buf, SCRATCH_RETAIN_MAX);
            return None;
        }
        let b = &s.read_buf;
        let f = |i: usize| f32::from_bits(word_at(b, i * 4));
        let (bias, swizzle, scale) = ([f(0), f(1), f(2)], word_at(b, 12), [f(4), f(5), f(6)]);
        if !bias.iter().all(|f| f.is_finite()) || !scale.iter().all(|f| f.is_finite()) {
            trim_scratch_vec(&mut s.read_buf, SCRATCH_RETAIN_MAX);
            return Some(None);
        }
        let stage_off = align_stage(stage);
        let start = stage.len();
        stage.resize(start + (vcount as usize) * 12, 0);
        let out = &mut stage[start..];
        let verts = &b[0x20..total];

        #[cfg(target_arch = "x86_64")]
        let used_simd = if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2+FMA checked above; `verts.len() == vbytes >= (vcount - 1) * actual_stride + 8`
            // and `out.len() == vcount * 12`.
            unsafe {
                decode_quant24_avx2_fma(verts, vcount as usize, actual_stride, bias, scale, swizzle, out);
            }
            PERF_STATS[5].fetch_add(u64::from(vcount), Ordering::Relaxed);
            true
        } else {
            false
        };
        #[cfg(not(target_arch = "x86_64"))]
        let used_simd = false;

        if !used_simd {
            decode_quant24_scalar(verts, vcount as usize, actual_stride, bias, scale, swizzle, out);
        }

        let first_pos = [
            f32::from_bits(word_at(out, 0)),
            f32::from_bits(word_at(out, 4)),
            f32::from_bits(word_at(out, 8)),
        ];
        trim_scratch_vec(&mut s.read_buf, SCRATCH_RETAIN_MAX);
        Some(Some((stage_off, bias, scale, swizzle, first_pos)))
    })
}

/// The decode from one copy of the header and vertices ([`read_title`]):
/// `None` if it could not be read (the caller then reads as before).
#[allow(clippy::type_complexity)]
fn decode_title_quant24_vb_read(
    vb_va: u64,
    vcount: u32,
    stride: u64,
    stage: &mut Vec<u8>,
) -> Option<Option<(u64, [f32; 3], [f32; 3], u32, [f32; 3])>> {
    let actual_stride = (stride & 0x7FFF).max(8) as usize;
    if vb_va < 0x20 || vcount == 0 {
        return Some(None);
    }
    let vbytes = (vcount as usize - 1).checked_mul(actual_stride)?.checked_add(8)?;
    let b = read_title(vb_va - 0x20, 0x20 + vbytes)?;
    let f = |i: usize| f32::from_bits(word_at(&b, i * 4));
    let (bias, swizzle, scale) = ([f(0), f(1), f(2)], word_at(&b, 12), [f(4), f(5), f(6)]);
    if !bias.iter().all(|f| f.is_finite()) || !scale.iter().all(|f| f.is_finite()) {
        return Some(None);
    }
    let stage_off = align_stage(stage);
    stage.reserve((vcount as usize) * 12);
    let mut first_pos = [0.0f32; 3];
    for i in 0..vcount as usize {
        let at = 0x20 + i * actual_stride;
        let (w0, w1) = (word_at(&b, at), word_at(&b, at + 4));
        let q0 = w0 >> 8;
        let q1 = ((w1 & 0xFFFF) << 8) | (w0 & 0xFF);
        let q2 = w1 >> 16;
        let a = scale[0].mul_add(q0 as f32, bias[0]);
        let bb = scale[1].mul_add(q1 as f32, bias[1]);
        let c = scale[2].mul_add(q2 as f32, bias[2]);
        let pos = sane_position(match swizzle {
            0 => [c, bb, a],
            1 => [bb, c, a],
            _ => [a, bb, c],
        });
        if i == 0 {
            first_pos = pos;
        }
        stage.extend_from_slice(&pos[0].to_le_bytes());
        stage.extend_from_slice(&pos[1].to_le_bytes());
        stage.extend_from_slice(&pos[2].to_le_bytes());
    }
    Some(Some((stage_off, bias, scale, swizzle, first_pos)))
}

fn decode_title_quant24_vb_mapped(
    vb_va: u64,
    vcount: u32,
    stride: u64,
    stage: &mut Vec<u8>,
) -> Option<(u64, [f32; 3], [f32; 3], u32, [f32; 3])> {
    let actual_stride = (stride & 0x7FFF).max(8);
    if vb_va < 0x20 || vcount == 0 || !title_readable(vb_va - 0x20, 0x20) {
        return None;
    }
    let vbytes = u64::from(vcount.saturating_sub(1))
        .checked_mul(actual_stride)?
        .checked_add(8)?;
    if !title_readable(vb_va, vbytes) {
        return None;
    }
    // SAFETY: `title_readable(vb_va - 0x20, 0x20)` verified.
    let (bias, swizzle, scale) = unsafe {
        let h = (vb_va - 0x20) as *const u32;
        (
            [
                f32::from_bits(h.read_unaligned()),
                f32::from_bits(h.add(1).read_unaligned()),
                f32::from_bits(h.add(2).read_unaligned()),
            ],
            h.add(3).read_unaligned(),
            [
                f32::from_bits(h.add(4).read_unaligned()),
                f32::from_bits(h.add(5).read_unaligned()),
                f32::from_bits(h.add(6).read_unaligned()),
            ],
        )
    };
    if !bias.iter().all(|f| f.is_finite()) || !scale.iter().all(|f| f.is_finite()) {
        return None;
    }

    let stage_off = align_stage(stage);
    stage.reserve((vcount as usize) * 12);
    let mut first_pos = [0.0f32; 3];
    for i in 0..vcount as usize {
        // SAFETY: `title_readable(vb_va, vbytes)` verified.
        let (w0, w1) = unsafe {
            let p = (vb_va + (i as u64) * actual_stride) as *const u32;
            (p.read_unaligned(), p.add(1).read_unaligned())
        };
        let q0 = w0 >> 8;
        let q1 = ((w1 & 0xFFFF) << 8) | (w0 & 0xFF);
        let q2 = w1 >> 16;
        let a = scale[0].mul_add(q0 as f32, bias[0]);
        let b = scale[1].mul_add(q1 as f32, bias[1]);
        let c = scale[2].mul_add(q2 as f32, bias[2]);
        let pos = sane_position(match swizzle {
            0 => [c, b, a],
            1 => [b, c, a],
            _ => [a, b, c],
        });
        if i == 0 {
            first_pos = pos;
        }
        stage.extend_from_slice(&pos[0].to_le_bytes());
        stage.extend_from_slice(&pos[1].to_le_bytes());
        stage.extend_from_slice(&pos[2].to_le_bytes());
    }
    Some((stage_off, bias, scale, swizzle, first_pos))
}

// ---------------------------------------------------------------------------
// What the builds are given: indices in range, sane positions, a place for
// every geometry (#3706)
// ---------------------------------------------------------------------------

/// The bits of 1e10 as an `f32`: a position component whose magnitude's bits
/// are above these is farther than 1e10, infinite or NaN (`copy_vb` compares
/// the same bits).
const FAR_BITS: u32 = 0x5015_02F9;
/// A quiet NaN: a vertex DXR is given with it makes its triangle inactive.
const NAN_BITS: u32 = 0x7FC0_0000;

/// A vertex position as the builds are given it: with a component not finite
/// or farther than 1e10, NaN (an inactive triangle, which a build must take;
/// infinities and huge values it need not). The rule of `copy_vb`, for the
/// vertices decoded on the CPU. (Idea from mrvdkpro/VIctory-NativeRT.)
fn sane_position(p: [f32; 3]) -> [f32; 3] {
    if p.iter().any(|c| c.to_bits() & 0x7FFF_FFFF > FAR_BITS) {
        [f32::from_bits(NAN_BITS); 3]
    } else {
        p
    }
}

/// A triangle's indices as the builds are given them: one naming a vertex at
/// or past `vertex_count` becomes `0,0,0` (degenerate: it keeps its place, so
/// `PrimitiveIndex` stays the title's). The rule of `clamp_ib`, for the
/// indices decoded on the CPU. (Idea from mrvdkpro/VIctory-NativeRT.)
fn sane_triangle(t: [u32; 3], vertex_count: u32) -> [u32; 3] {
    if t.iter().any(|&i| i >= vertex_count) { [0; 3] } else { t }
}

/// The copies made on the card before a BLAS build: `clamp_ib` (title
/// indices, 16 or 32 bits, to 32-bit ones in range) and `copy_vb` (float
/// positions to float3 with [`sane_position`]'s rule). Integer work on the
/// bits only, so no compiler folds a NaN test away. Sources are read through
/// a root view 16-byte aligned, `src_bias` bytes in.
const SANITIZE_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0)"

cbuffer Params : register(b0) {
    uint count;     // triangles (clamp_ib) or vertices (copy_vb)
    uint limit;     // vertex count (clamp_ib) or source stride in bytes (copy_vb)
    uint src_bias;
    uint mode;      // clamp_ib: 1 for 32-bit indices; copy_vb: components (2 or 3)
};
ByteAddressBuffer g_src : register(t0);
RWByteAddressBuffer g_dst : register(u0);

uint index_at(uint i) {
    if (mode == 1) {
        return g_src.Load(src_bias + i * 4);
    }
    uint at = src_bias + i * 2;
    uint w = g_src.Load(at & ~3u);
    return (at & 2u) != 0 ? (w >> 16) : (w & 0xFFFFu);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void clamp_ib(uint3 tid : SV_DispatchThreadID) {
    uint t = tid.x;
    if (t >= count) {
        return;
    }
    uint3 tri = uint3(index_at(t * 3), index_at(t * 3 + 1), index_at(t * 3 + 2));
    if (tri.x >= limit || tri.y >= limit || tri.z >= limit) {
        tri = uint3(0, 0, 0);
    }
    g_dst.Store3(t * 12, tri);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void copy_vb(uint3 tid : SV_DispatchThreadID) {
    uint v = tid.x;
    if (v >= count) {
        return;
    }
    uint at = src_bias + v * limit;
    uint3 p = uint3(g_src.Load(at), g_src.Load(at + 4), mode >= 3 ? g_src.Load(at + 8) : 0u);
    uint3 m = p & 0x7FFFFFFFu;
    if (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u) {
        p = uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
    }
    g_dst.Store3(v * 12, p);
}
"#;

/// UAV-source variant of [`SANITIZE_HLSL`] (`VICTORY_SKIN_ORDER=1`): reads
/// GPU-written skinned VBs / IBs through `RWByteAddressBuffer` (`u1`) so the
/// existing legacy `D3D12_RESOURCE_BARRIER_TYPE_UAV(NULL)` barrier provides
/// D3D12-spec-valid `UAV -> UAV` visibility on NVIDIA Blackwell/Ada without
/// mixing Enhanced and Legacy barriers on the same command list.
const SANITIZE_UAV_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), UAV(u1), UAV(u0)"

cbuffer Params : register(b0) {
    uint count;     // triangles (clamp_ib) or vertices (copy_vb)
    uint limit;     // vertex count (clamp_ib) or source stride in bytes (copy_vb)
    uint src_bias;
    uint mode;      // clamp_ib: 1 for 32-bit indices; copy_vb: components (2 or 3)
};
RWByteAddressBuffer g_src : register(u1);
RWByteAddressBuffer g_dst : register(u0);

uint index_at(uint i) {
    if (mode == 1) {
        return g_src.Load(src_bias + i * 4);
    }
    uint at = src_bias + i * 2;
    uint w = g_src.Load(at & ~3u);
    return (at & 2u) != 0 ? (w >> 16) : (w & 0xFFFFu);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void clamp_ib(uint3 tid : SV_DispatchThreadID) {
    uint t = tid.x;
    if (t >= count) {
        return;
    }
    uint3 tri = uint3(index_at(t * 3), index_at(t * 3 + 1), index_at(t * 3 + 2));
    if (tri.x >= limit || tri.y >= limit || tri.z >= limit) {
        tri = uint3(0, 0, 0);
    }
    g_dst.Store3(t * 12, tri);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void copy_vb(uint3 tid : SV_DispatchThreadID) {
    uint v = tid.x;
    if (v >= count) {
        return;
    }
    uint at = src_bias + v * limit;
    uint3 p = uint3(g_src.Load(at), g_src.Load(at + 4), mode >= 3 ? g_src.Load(at + 8) : 0u);
    uint3 m = p & 0x7FFFFFFFu;
    if (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u) {
        p = uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
    }
    g_dst.Store3(v * 12, p);
}
"#;

/// The most threads one of the sanitising copies is given (one dimension of
/// 64-thread groups).
const SANITIZE_MOST: u32 = 65_535 * 64;

/// The smallest piece of scratch or instance memory handed out.
const LEASE_MIN: u64 = 64 << 10;
/// The most bytes of pieces given back kept for the next builds; past it a
/// piece given back is let go.
const LEASE_SPARE: u64 = 256 << 20;
/// The most bytes of persistently mapped upload pieces kept for BLAS staging
/// and TLAS remap tables (`VICTORY_HW_RT_UPLOAD_POOL`).
const UPLOAD_LEASE_SPARE: u64 = 64 << 20;

/// Whether hardware RT BLAS staging and TLAS remap tables use a dedicated
/// power-of-2 bucketed upload lease pool (`VICTORY_HW_RT_UPLOAD_POOL`, on by
/// default unless `0`) instead of `HostList::plane_upload`.
///
/// `HostList::plane_upload` calls `take_chunk`, whose `SPARE` pool requires
/// exact byte equality and falls back to `writeback_upload_buffer` (committed
/// `CUSTOM/WRITE_BACK/L0` with `CREATE_NOT_RESIDENT` + synchronous
/// `MakeResident`). Arbitrary-length BLAS staging chunks missed `SPARE` on
/// every batch and polluted `SPARE` with unreusable odd sizes until regular
/// command-list scratch chunks were evicted, triggering cyclic 1-3 s freezes.
fn upload_pool_on() -> bool {
    crate::toggled!("VICTORY_HW_RT_UPLOAD_POOL")
}

/// Upload lease pool counts since the start: 0 hits, 1 misses (created),
/// 2 bytes created.
static UPLOAD_LEASE_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Card-VRAM-aware spare ceiling for `HwRtManager::leases` under
/// `VICTORY_HW_RT_PERF=1` so 8/12 GB cards do not hoard 256 MiB of idle
/// scratch buffers while 24/32 GB cards retain full headroom.
fn lease_spare_cap(local_vram_budget: u64) -> u64 {
    if local_vram_budget == 0 {
        128 << 20
    } else if local_vram_budget <= (9 << 30) {
        64 << 20
    } else if local_vram_budget <= (13 << 30) {
        96 << 20
    } else if local_vram_budget <= (18 << 30) {
        160 << 20
    } else {
        LEASE_SPARE
    }
}

/// Upload-lease spare ceiling under `VICTORY_HW_RT_PERF=1`.
fn upload_spare_cap(local_vram_budget: u64, limited_ram: bool) -> u64 {
    if limited_ram || (local_vram_budget > 0 && local_vram_budget <= (13 << 30)) {
        48 << 20
    } else {
        UPLOAD_LEASE_SPARE
    }
}

/// Per-wave BLAS scratch ceiling under `VICTORY_HW_RT_PERF=1`: 16 MiB on
/// <=12 GB cards (keeps scratch spikes tight), 32 MiB on >=16 GB cards.
fn wave_scratch_cap(local_vram_budget: u64) -> u64 {
    if local_vram_budget > 0 && local_vram_budget <= (13 << 30) {
        16 << 20
    } else {
        32 << 20
    }
}

/// Pieces of card memory for the structure builds' scratch, instances and
/// sanitised copies, by size (powers of two from [`LEASE_MIN`]). A piece
/// taken is the taker's alone until it is given back, which happens when the
/// list that used it is reset after its last execution ([`HostList::hold`]):
/// two lists, or two executions in flight, never share one. Before, one
/// scratch buffer and one instance buffer served every list. (Idea from
/// akimfomin/VIctory-NVIDIA-Lab issue #8 (TuxBox #455).)
struct LeasePool<T> {
    free: Vec<(u64, u64, T)>,
    free_bytes: u64,
}

impl<T> LeasePool<T> {
    const fn new() -> Self {
        Self { free: Vec::new(), free_bytes: 0 }
    }

    /// The size of the piece that holds `bytes`.
    fn bucket(bytes: u64) -> u64 {
        bytes.max(LEASE_MIN).next_power_of_two()
    }

    /// A free piece of size `bucket`, if one was given back.
    fn take(&mut self, bucket: u64) -> Option<T> {
        let i = self.free.iter().rposition(|(b, _, _)| *b == bucket)?;
        let (b, _, piece) = self.free.swap_remove(i);
        self.free_bytes -= b;
        Some(piece)
    }

    /// Under `VICTORY_HW_RT_PERF=1`: takes an exact `bucket` match first, or
    /// falls back to an idle piece up to `2 * bucket` to avoid synchronous
    /// `CreateCommittedResource` spikes on minor size fluctuations. Returns
    /// `(actual_bucket, piece)`.
    fn take_perf(&mut self, bucket: u64) -> Option<(u64, T)> {
        if let Some(i) = self.free.iter().rposition(|(b, _, _)| *b == bucket) {
            let (b, _, piece) = self.free.swap_remove(i);
            self.free_bytes -= b;
            return Some((b, piece));
        }
        let max_bucket = bucket.saturating_mul(2);
        let best = self
            .free
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, (b, _, _))| *b > bucket && *b <= max_bucket)
            .min_by_key(|(_, (b, _, _))| *b)
            .map(|(i, _)| i)?;
        let (b, _, piece) = self.free.swap_remove(best);
        self.free_bytes -= b;
        PERF_STATS[8].fetch_add(1, Ordering::Relaxed);
        Some((b, piece))
    }

    /// `piece` (of size `bucket`) given back; returned when the spare
    /// pieces are at their most, to be let go.
    fn give(&mut self, bucket: u64, piece: T) -> Option<T> {
        self.give_with(bucket, piece, LEASE_SPARE)
    }

    /// [`Self::give`] with an explicit byte ceiling `cap`.
    fn give_with(&mut self, bucket: u64, piece: T, cap: u64) -> Option<T> {
        if self.free_bytes + bucket > cap {
            return Some(piece);
        }
        self.free_bytes += bucket;
        self.free.push((bucket, 0, piece));
        None
    }

    /// Under `VICTORY_HW_RT_PERF=1`: keeps hot returning pieces by evicting
    /// the oldest (coldest) idle pieces when `free_bytes + bucket > cap`
    /// instead of dropping the hot returning piece behind dead startup spikes.
    fn give_perf(&mut self, bucket: u64, piece: T, frame: u64, cap: u64) -> Vec<T> {
        if bucket > cap {
            return vec![piece];
        }
        let mut evicted = Vec::new();
        while self.free_bytes + bucket > cap && !self.free.is_empty() {
            let Some((oldest, _)) = self.free.iter().enumerate().min_by_key(|(_, (_, f, _))| *f) else {
                break;
            };
            let (b, _, old) = self.free.swap_remove(oldest);
            self.free_bytes -= b;
            evicted.push(old);
        }
        self.free_bytes += bucket;
        self.free.push((bucket, frame, piece));
        evicted
    }

    /// Drops idle pieces untouched for more than `max_idle` frames (oldest
    /// first) down to `floor_bytes`, returning dropped pieces and bytes freed.
    fn trim_idle(&mut self, now_frame: u64, max_idle: u64, floor_bytes: u64) -> (Vec<T>, u64) {
        let mut evicted = Vec::new();
        let mut freed = 0u64;
        while self.free_bytes > floor_bytes {
            let oldest = self
                .free
                .iter()
                .enumerate()
                .filter(|(_, (_, f, _))| now_frame.saturating_sub(*f) > max_idle)
                .min_by_key(|(_, (_, f, _))| *f)
                .map(|(i, _)| i);
            let Some(i) = oldest else { break };
            let (b, _, old) = self.free.swap_remove(i);
            self.free_bytes -= b;
            freed += b;
            evicted.push(old);
        }
        (evicted, freed)
    }
}

/// Persistently mapped `D3D12_HEAP_TYPE_UPLOAD` buffer pooled for hardware RT
/// BLAS staging and TLAS remap tables (`VICTORY_HW_RT_UPLOAD_POOL`).
struct UploadPiece {
    buffer: ID3D12Resource,
    gpu_va: u64,
    ptr: *mut u8,
}

// SAFETY: D3D12 upload resources and their persistent mappings are
// free-threaded; each leased piece is owned exclusively by one list until
// reset after its last GPU execution.
unsafe impl Send for UploadPiece {}

/// A piece of `HwRtManager::upload_leases` that a list holds until it is reset.
struct UploadLease {
    piece: Option<UploadPiece>,
    bucket: u64,
}

// SAFETY: `UploadPiece` is `Send`.
unsafe impl Send for UploadLease {}

impl Drop for UploadLease {
    fn drop(&mut self) {
        let Some(piece) = self.piece.take() else { return };
        if perf_on() {
            let cap = upload_spare_cap(
                LOCAL_VRAM_BUDGET.load(Ordering::Relaxed),
                crate::residency::limited_host_ram(),
            );
            let frame = crate::frame::current();
            let over = match manager() {
                Some(mgr) => mgr
                    .upload_leases
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .give_perf(self.bucket, piece, frame, cap),
                None => vec![piece],
            };
            if !over.is_empty() {
                retire(over);
            }
            return;
        }
        let over = match manager() {
            Some(mgr) => mgr
                .upload_leases
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .give_with(self.bucket, piece, UPLOAD_LEASE_SPARE),
            None => Some(piece),
        };
        if let Some(piece) = over {
            retire(piece);
        }
    }
}

/// A piece of [`LeasePool`] that a list holds until it is reset.
struct Lease {
    buffer: Option<ID3D12Resource>,
    bucket: u64,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Lease {}

impl Drop for Lease {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else { return };
        if perf_on() {
            let cap = lease_spare_cap(LOCAL_VRAM_BUDGET.load(Ordering::Relaxed));
            let frame = crate::frame::current();
            let over = match manager() {
                Some(mgr) => mgr
                    .leases
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .give_perf(self.bucket, buffer, frame, cap),
                None => vec![buffer],
            };
            for buf in over {
                retire_resource(buf);
            }
            return;
        }
        let over = match manager() {
            Some(mgr) => mgr.leases.lock().unwrap_or_else(|e| e.into_inner()).give(self.bucket, buffer),
            None => Some(buffer),
        };
        if let Some(buffer) = over {
            retire_resource(buffer);
        }
    }
}

/// The BLAS buffers a TLAS may name (those of the remap table it was built
/// from): kept with it until it is built again or let go, then retired, so
/// that a BLAS built anew elsewhere or evicted is never freed under a TLAS
/// still used. (Idea from akimfomin/VIctory-NVIDIA-Lab issue #8 (TuxBox
/// #455).)
#[derive(Default)]
struct BlasRefs {
    #[allow(dead_code)]
    held: Vec<ID3D12Resource>,
    /// Their memory ([`BlasMemory`]): counted pinned while a TLAS or a
    /// table in flight holds it.
    #[allow(dead_code)]
    memory: Vec<Arc<BlasMemory>>,
    /// Under `VICTORY_HW_RT_PERF=1`, keeps named BLAS buffers & `BlasMemory`
    /// alive via a single `Arc<Shown>` clone per entry (zero per-rebuild COM
    /// `AddRef`/`Release` on `victory-submit` and `victory-bury`).
    #[allow(dead_code)]
    held_shown: Vec<Arc<Shown>>,
    /// The console BLAS of each slot of the table (0: empty): what the
    /// card's marks of use ([`Feedback`]) name.
    slots: Vec<u64>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for BlasRefs {}
// SAFETY: as above.
unsafe impl Sync for BlasRefs {}

// ---------------------------------------------------------------------------
// BLAS memory budget, least recently used out (#3706)
// ---------------------------------------------------------------------------

// #3706: BLASes went only when the title freed their memory. RTX 4090: AS
// memory 370 MB at 3 min, 1,583 MB at 20 min (10.2k BLAS live); RTX 5070 Ti
// 16 GB: the card's memory grew 1.1-1.2 GB per 3 min, past the budget within
// 4 min, then a device loss. Past a budget, the BLASes no TLAS instance named
// for longest go; one named again is built again from the title's last
// request (through the per-frame budget, its instances masked meanwhile).
// Which BLASes the instances name is known only on the card: the remap marks
// the table slots it finds ([`REMAP_HLSL`], `g_used`), copied back and read
// once the list is reset after its last execution ([`Feedback`]). (Point of
// akimfomin on #3706: never free under a TLAS still in flight.)

/// The BLAS budget: this share (percent) of the card's local budget (DXGI)...
const BLAS_BUDGET_SHARE: u64 = 10;
/// ...at most...
const BLAS_BUDGET_MOST: u64 = 1536 << 20;
/// ...and at least (before the budget is known too).
const BLAS_BUDGET_LEAST: u64 = 256 << 20;
/// Past the budget, BLASes go until live is this share (percent) of it.
const BLAS_EVICT_DOWN_TO: u64 = 90;
/// A BLAS named by an instance (or asked for by the title) in the last this
/// many frames whose TLASes all came back stays.
const BLAS_KEEP_FRAMES: u64 = 120;
/// BLASes evicted per frame, at most.
const BLAS_EVICT_PER_FRAME: usize = 512;
/// A TLAS whose marks have not come back after this many frames (a list
/// never reset) no longer holds the judgement back.
const FEEDBACK_LOST_FRAMES: u64 = 600;
/// Frames between two looks at the card's budget.
const BUDGET_LOOK_FRAMES: u64 = 300;

/// ...or, on a card with at least [`BLAS_BUDGET_BIG_CARD`] of its own
/// (an RTX 5090: some 30 GB local budget), at most this. Driving there kept
/// the 1.5 GB cap full (1,522 MB live, 6,064 BLASes evicted in 8 minutes,
/// each named again built again on the frame thread) with 20 GB free.
const BLAS_BUDGET_MOST_BIG: u64 = 4096 << 20;
/// See [`BLAS_BUDGET_MOST_BIG`].
const BLAS_BUDGET_BIG_CARD: u64 = 28 << 30;

/// The BLAS budget for a card's local budget of `local` bytes (0: unknown).
/// `VICTORY_HW_RT_BLAS_BUDGET_MB` sets it outright.
fn blas_budget(local: u64) -> u64 {
    static ASKED: OnceLock<Option<u64>> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        std::env::var("VICTORY_HW_RT_BLAS_BUDGET_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map(|mb| mb << 20)
    });
    asked.unwrap_or_else(|| blas_budget_for(local))
}

fn blas_budget_for(local: u64) -> u64 {
    let most = if local >= BLAS_BUDGET_BIG_CARD { BLAS_BUDGET_MOST_BIG } else { BLAS_BUDGET_MOST };
    (local / 100 * BLAS_BUDGET_SHARE).clamp(BLAS_BUDGET_LEAST, most)
}

/// BLAS memory since the start: made, and let go after the last fence that
/// could see it (all, and of those evicted).
#[derive(Default)]
struct Ledger {
    alive: AtomicU64,
    freed: AtomicU64,
    freed_evicted: AtomicU64,
}

static LEDGER: Ledger = Ledger {
    alive: AtomicU64::new(0),
    freed: AtomicU64::new(0),
    freed_evicted: AtomicU64::new(0),
};

/// The bytes of one BLAS, from its making until no holder is left: the
/// lookup table ([`HostAs`], retired past the fences at its drop) and every
/// TLAS or table in flight that may name it ([`BlasRefs`], retired likewise).
/// Counted freed at its drop, never before.
struct BlasMemory {
    bytes: u64,
    evicted: AtomicBool,
    ledger: &'static Ledger,
    /// When sub-allocated inside a shared 16 MiB BLAS pool buffer
    /// (`VICTORY_HW_RT_PERF=1`), returns its 2 KiB units only after the last
    /// `HostAs` / `Shown` / `BlasRefs` / in-flight `HostList` holding this
    /// `Arc<BlasMemory>` drops past its GPU fences.
    #[allow(dead_code)]
    slot: Option<BlasPoolSlot>,
}

impl BlasMemory {
    fn new(bytes: u64, ledger: &'static Ledger) -> Self {
        ledger.alive.fetch_add(bytes, Ordering::Relaxed);
        BlasMemory { bytes, evicted: AtomicBool::new(false), ledger, slot: None }
    }

    fn with_slot(bytes: u64, ledger: &'static Ledger, slot: BlasPoolSlot) -> Self {
        ledger.alive.fetch_add(bytes, Ordering::Relaxed);
        BlasMemory { bytes, evicted: AtomicBool::new(false), ledger, slot: Some(slot) }
    }
}

impl Drop for BlasMemory {
    fn drop(&mut self) {
        self.ledger.alive.fetch_sub(self.bytes, Ordering::Relaxed);
        self.ledger.freed.fetch_add(self.bytes, Ordering::Relaxed);
        if self.evicted.load(Ordering::Relaxed) {
            self.ledger.freed_evicted.fetch_add(self.bytes, Ordering::Relaxed);
        }
    }
}

/// A BLAS of the lookup table as the eviction sees it: its console keys
/// (copies share one structure) and bytes.
struct LiveBlas {
    keys: Vec<u64>,
    bytes: u64,
}

/// When each BLAS was last named or asked for, the title's last request for
/// each (what it is built again from), and those evicted.
struct BlasLru {
    keep: u64,
    last: HashMap<u64, u64>,
    recipes: HashMap<u64, OwnedBuild>,
    evicted: HashMap<u64, OwnedBuild>,
    /// TLAS builds whose marks have not come back: stamp, frame.
    in_flight: std::collections::BTreeMap<u32, u64>,
    stamp: u32,
    /// Evicted BLASes an instance named: to build again.
    wanted: Vec<u64>,
    /// Queued to be built again; counted when given.
    rebuilding: std::collections::HashSet<u64>,
}

impl BlasLru {
    fn new(keep: u64) -> Self {
        BlasLru {
            keep,
            last: HashMap::new(),
            recipes: HashMap::new(),
            evicted: HashMap::new(),
            in_flight: std::collections::BTreeMap::new(),
            stamp: 0,
            wanted: Vec::new(),
            rebuilding: std::collections::HashSet::new(),
        }
    }

    /// The title asked for `b` at `frame`: in use, and its request is what
    /// it is built again from (a full build: no update, no postbuild).
    fn asked(&mut self, b: &OwnedBuild, frame: u64) {
        let key = b.dest_va;
        self.last.insert(key, frame);
        self.evicted.remove(&key);
        let mut recipe = b.clone();
        recipe.flags &= !(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32);
        recipe.source_va = 0;
        recipe.postbuild = Vec::new();
        self.recipes.insert(key, recipe);
    }

    /// Under `VICTORY_HW_RT_PERF=1`: skips cloning `OwnedBuild` +
    /// `Vec<OwnedGeometry>` recipes every frame for dynamic/skinned
    /// (`ALLOW_UPDATE` / `PERFORM_UPDATE`) BLASes when `evict_safe` is active
    /// (since `evict_over_budget` never evicts dynamic BLASes), and avoids
    /// cloning `b.postbuild` for static builds.
    fn asked_perf(&mut self, b: &OwnedBuild, frame: u64, evict_safe: bool) {
        let key = b.dest_va;
        self.last.insert(key, frame);
        self.evicted.remove(&key);
        const DYN_MASK: u32 =
            (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 as u32)
                | (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32);
        if evict_safe && (b.flags & DYN_MASK) != 0 {
            self.recipes.remove(&key);
            PERF_STATS[7].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let recipe = OwnedBuild {
            dest_va: b.dest_va,
            source_va: 0,
            is_tlas: b.is_tlas,
            is_rehydrate: b.is_rehydrate,
            flags: b.flags
                & !(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32),
            num_descs: b.num_descs,
            instance_descs_va: b.instance_descs_va,
            geometries: b.geometries.clone(),
            postbuild: Vec::new(),
        };
        self.recipes.insert(key, recipe);
    }

    /// `dest` is a copy of `src` at `frame`.
    fn copied(&mut self, dest: u64, src: u64, frame: u64) {
        let recipe = self.recipes.get(&src).or_else(|| self.evicted.get(&src)).cloned();
        self.evicted.remove(&dest);
        match recipe {
            Some(mut r) => {
                r.dest_va = dest;
                self.recipes.insert(dest, r);
            }
            None => {
                self.recipes.remove(&dest);
            }
        }
        self.last.insert(dest, frame);
    }

    /// Forgets the BLASes `gone` names (the title freed their memory).
    fn forget(&mut self, gone: impl Fn(u64) -> bool) {
        self.last.retain(|&k, _| !gone(k));
        self.recipes.retain(|&k, _| !gone(k));
        self.evicted.retain(|&k, _| !gone(k));
        self.rebuilding.retain(|&k| !gone(k));
        self.wanted.retain(|&k| !gone(k));
    }

    /// A TLAS built at `frame` whose marks will come back: its stamp
    /// (never 0, never one in flight).
    fn submit(&mut self, frame: u64) -> u32 {
        loop {
            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp != 0 && !self.in_flight.contains_key(&self.stamp) {
                break;
            }
        }
        self.in_flight.insert(self.stamp, frame);
        self.stamp
    }

    /// The marks of TLAS `stamp` came back: the instances named `used`.
    fn complete(&mut self, stamp: u32, used: impl IntoIterator<Item = u64>) {
        let Some(frame) = self.in_flight.remove(&stamp) else { return };
        let has_evicted = !self.evicted.is_empty();
        for key in used {
            if key == 0 {
                continue;
            }
            let last = self.last.entry(key).or_insert(frame);
            *last = (*last).max(frame);
            if has_evicted
                && self.evicted.contains_key(&key)
                && !self.rebuilding.contains(&key)
                && !self.wanted.contains(&key)
            {
                self.wanted.push(key);
            }
        }
    }

    /// The newest frame up to which every TLAS's marks are known: nothing
    /// is judged on a frame whose TLASes are still in flight.
    fn horizon(&mut self, now: u64) -> u64 {
        self.in_flight.retain(|_, &mut f| f.saturating_add(FEEDBACK_LOST_FRAMES) > now);
        self.in_flight.values().copied().min().map_or(now, |f| f.min(now))
    }

    /// The BLASes of `live` to evict to free `excess` bytes, least recently
    /// used first: only those with a recipe, not `skip`ped, and named by no
    /// TLAS for [`Self::keep`] frames before the horizon.
    fn victims(&mut self, now: u64, live: &[LiveBlas], excess: u64, most: usize, skip: impl Fn(u64) -> bool) -> Vec<usize> {
        let horizon = self.horizon(now);
        let mut old: Vec<(u64, usize)> = live
            .iter()
            .enumerate()
            .filter(|(_, b)| !b.keys.is_empty())
            .filter(|(_, b)| b.keys.iter().all(|k| self.recipes.contains_key(k) && !skip(*k)))
            .filter_map(|(i, b)| {
                let last = b.keys.iter().map(|k| self.last.get(k).copied().unwrap_or(0)).max().unwrap_or(0);
                (last.saturating_add(self.keep) <= horizon).then_some((last, i))
            })
            .collect();
        old.sort_unstable();
        let mut out = Vec::new();
        let mut freed = 0u64;
        for (_, i) in old {
            if freed >= excess || out.len() >= most {
                break;
            }
            freed = freed.saturating_add(live[i].bytes);
            out.push(i);
        }
        out
    }

    /// `key` was evicted: kept to be built again when named.
    fn evict(&mut self, key: u64) {
        if let Some(recipe) = self.recipes.remove(&key) {
            self.evicted.insert(key, recipe);
        }
    }

    /// The evicted BLASes named since, with what to build them from.
    fn take_wanted(&mut self) -> Vec<(u64, OwnedBuild)> {
        let wanted = std::mem::take(&mut self.wanted);
        let mut out = Vec::with_capacity(wanted.len());
        for key in wanted {
            if let Some(recipe) = self.evicted.remove(&key) {
                self.rebuilding.insert(key);
                self.recipes.insert(key, recipe.clone());
                out.push((key, recipe));
            }
        }
        out
    }
}

/// The eviction, since the start: 0 BLASes evicted, 1 their bytes, 2 built
/// again after eviction, 3 named again after eviction, 4 the budget (bytes),
/// 5 TLAS marks read, 6 lost (a list dropped unread).
static LRU: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The card's marks of the BLASes a TLAS's instances named
/// ([`REMAP_HLSL`]'s `g_used`, a `u32` per table slot equal to `stamp`
/// where found), copied into `readback`. Held by the list
/// ([`HostList::hold`]): read when it is reset after its last execution.
struct Feedback {
    stamp: u32,
    cap: u32,
    readback: Option<ID3D12Resource>,
    bucket: u64,
    /// The table the list was given at submission ([`BlasRefs::slots`]).
    table: Arc<Mutex<Option<Arc<BlasRefs>>>>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Feedback {}

/// The slots of `marks` equal to `stamp`, as the keys `slots` names.
fn marked(marks: &[u32], stamp: u32, slots: &[u64]) -> Vec<u64> {
    marks
        .iter()
        .zip(slots)
        .filter(|&(&m, &k)| m == stamp && k != 0)
        .map(|(_, &k)| k)
        .collect()
}

impl Drop for Feedback {
    fn drop(&mut self) {
        let Some(mgr) = manager() else { return };
        let table = self.table.lock().unwrap_or_else(|e| e.into_inner()).take();
        let mut used = Vec::new();
        if let (Some(rb), Some(table)) = (&self.readback, &table) {
            let n = (self.cap as usize).min(table.slots.len());
            let mut ptr = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: n * 4 };
            // SAFETY: a readback buffer of at least `cap` words, the list
            // that copied into it reset after its last execution.
            if unsafe { rb.Map(0, Some(&range), Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
                // SAFETY: mapped above, `n` words.
                let marks = unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), n) };
                used = marked(marks, self.stamp, &table.slots);
                // SAFETY: mapped above; nothing written.
                unsafe { rb.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
                LRU[5].fetch_add(1, Ordering::Relaxed);
            }
        } else {
            LRU[6].fetch_add(1, Ordering::Relaxed);
        }
        mgr.lru.lock().unwrap_or_else(|e| e.into_inner()).complete(self.stamp, used);
        drop(table);
        if let Some(rb) = self.readback.take() {
            if perf_on() {
                let over = mgr
                    .readbacks
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .give_perf(self.bucket, rb, crate::frame::current(), 16 << 20);
                for buf in over {
                    retire_resource(buf);
                }
            } else if let Some(over) = mgr.readbacks.lock().unwrap_or_else(|e| e.into_inner()).give(self.bucket, rb) {
                retire_resource(over);
            }
        }
    }
}

/// Barrier and compute-state synchronization tracker across BLAS sanitize and
/// build waves (`VICTORY_HW_RT_PERF=1`). Prevents duplicate full-GPU drains
/// while guaranteeing zero missing barriers before sanitize, BLAS build, or
/// subsequent TLAS/trace work.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
struct BlasBarrierState {
    /// Prior title UAV writes on this command list have been synchronized via
    /// `emit_uav_to_srv_or_build_barrier` with no intervening title commands.
    title_uav_synced: bool,
    /// Legacy per-batch pre-sanitize flag (preserved verbatim when `!perf`).
    pre_barrier_emitted: bool,
    /// Currently bound sanitize root signature (`0 = none, 1 = SRV, 2 = UAV`).
    sanitize_rs_id: u8,
    /// Currently bound sanitize PSO (`0 = none, 1 = clamp_ib_srv, 2 = copy_vb_srv, 3 = clamp_ib_uav, 4 = copy_vb_uav`).
    sanitize_pso: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SanitizeAction {
    emit_global_barrier: bool,
    bind_root_sig: bool,
    bind_pso: bool,
}

impl BlasBarrierState {
    fn on_sanitize(&mut self, perf: bool, sanitize_barrier: bool, pso_id: u8) -> SanitizeAction {
        if !perf {
            let emit_global_barrier = sanitize_barrier && !self.pre_barrier_emitted;
            if emit_global_barrier {
                self.pre_barrier_emitted = true;
            }
            return SanitizeAction { emit_global_barrier, bind_root_sig: true, bind_pso: true };
        }
        let emit_global_barrier = sanitize_barrier && !self.title_uav_synced;
        if emit_global_barrier {
            self.title_uav_synced = true;
            self.pre_barrier_emitted = true;
        }
        let rs_id = if pso_id >= 3 { 2 } else { 1 };
        let bind_root_sig = self.sanitize_rs_id != rs_id;
        self.sanitize_rs_id = rs_id;
        let bind_pso = self.sanitize_pso != pso_id;
        self.sanitize_pso = pso_id;
        SanitizeAction { emit_global_barrier, bind_root_sig, bind_pso }
    }

    /// Returns whether `flush_blas_waves` must emit `emit_uav_to_srv_or_build_barrier`
    /// before launching `BuildRaytracingAccelerationStructure` waves.
    fn on_begin_waves(&mut self, perf: bool) -> bool {
        // D3D12 allows `BuildRaytracingAccelerationStructure` to clobber compute RS/PSO.
        self.sanitize_rs_id = 0;
        self.sanitize_pso = 0;
        self.pre_barrier_emitted = false;
        if !perf {
            return true;
        }
        if self.title_uav_synced {
            false
        } else {
            self.title_uav_synced = true;
            true
        }
    }
}

/// Barrier and readback-copy plan for one TLAS build (`execute_build`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TlasBarrierPlan {
    /// Emit Enhanced `UAV -> SRV|UAV` global barrier before `remap` so GPU-written
    /// `InstanceDescs` invalidate SRV/TEX L1 caches on NVIDIA GPUs.
    enhanced_pre_remap: bool,
    /// Copy `pool.stats` (32 bytes) to `stats_rb` on this TLAS build.
    copy_stats: bool,
    /// Emit `used_buf: COPY_SOURCE -> UAV` before `BuildAS` (legacy) vs folding
    /// it into the post-TLAS barrier (`perf`, avoiding stalling TLAS build on PCIe copy).
    used_to_uav_before_build: bool,
    /// Fold `stats` transitions into post-remap + post-TLAS barriers (`perf`)
    /// instead of emitting two standalone post-TLAS barriers (legacy).
    fold_stats_barriers: bool,
}

impl TlasBarrierPlan {
    fn for_build(
        perf: bool,
        skin_sync: bool,
        has_instances: bool,
        has_stats_rb: bool,
        next_tlas_n: u64,
    ) -> Self {
        if !perf {
            return Self {
                enhanced_pre_remap: false,
                copy_stats: has_stats_rb,
                used_to_uav_before_build: has_instances,
                fold_stats_barriers: false,
            };
        }
        let copy_stats =
            has_instances && has_stats_rb && (next_tlas_n <= 5 || next_tlas_n.is_multiple_of(60));
        // Keep `enhanced_pre_remap` off because `execute_build` unconditionally
        // emits legacy `ResourceBarrier` calls right after remap and TLAS build
        // on the same command list (mixing Enhanced and Legacy barriers on one
        // command list causes unsynchronized BVH builds / Blackwell TDRs).
        let _ = skin_sync;
        Self {
            enhanced_pre_remap: false,
            copy_stats,
            used_to_uav_before_build: false,
            fold_stats_barriers: copy_stats,
        }
    }
}

/// Validates procedural AABB geometry `(count, stride)` and returns total byte
/// span. Under `VICTORY_HW_RT_PERF=1`, enforces D3D12 DXR's 8-byte stride
/// alignment requirement and checked multiplication to prevent GPU faults.
fn aabb_valid_bytes(count: u64, stride: u64, perf: bool) -> Option<u64> {
    if count == 0 || stride < 24 {
        return None;
    }
    if perf {
        if !stride.is_multiple_of(8) {
            return None;
        }
        count.checked_mul(stride)
    } else {
        Some(count.saturating_mul(stride))
    }
}

/// Validates TLAS instance count before `remap` compute dispatch (`n.div_ceil(64)`
/// must not exceed D3D12's 65,535 thread-group limit under `VICTORY_HW_RT_PERF=1`).
fn tlas_instances_allowed(num_descs: u32, perf: bool) -> bool {
    num_descs > 0 && (!perf || num_descs <= SANITIZE_MOST)
}

/// The sanitised copies of one BLAS batch (or one `blas_work` call under
/// `VICTORY_HW_RT_PERF=1`): pieces of [`LeasePool`] filled in turn, 16-byte aligned.
#[derive(Default)]
struct Work {
    /// The piece being filled: its buffer, GPU address and size.
    piece: Option<(ID3D12Resource, u64, u64)>,
    used: u64,
    /// The pieces written since the last flush: made readable by the builds
    /// (`NON_PIXEL_SHADER_RESOURCE`) before them, unordered access again
    /// after.
    touched: Vec<ID3D12Resource>,
    /// Barrier & compute-pipeline state tracker for this batch / `blas_work`.
    barriers: BlasBarrierState,
    /// Raw COM pointers already passed to `list.keep()` during this `blas_work`
    /// (`VICTORY_HW_RT_PERF=1`), avoiding hundreds of duplicate `QueryInterface`
    /// + `AddRef` + `Release` calls per batch.
    kept_ptrs: Vec<usize>,
}

impl Work {
    #[inline]
    fn keep_once(&mut self, list: &HostList, obj: &impl Interface) {
        if perf_on() {
            let raw = obj.as_raw() as usize;
            if self.kept_ptrs.contains(&raw) {
                return;
            }
            self.kept_ptrs.push(raw);
        }
        list.keep(obj);
    }
}

// ---------------------------------------------------------------------------
// Per-frame budget of BLAS work (#3706)
// ---------------------------------------------------------------------------

// #3706 (RTX 5070 Ti, 235 s): hitches of 0.46-3.7 s walking into newly
// streamed areas, with 14,763 builds and 2,319 rehydrates (11.3 s of CPU
// preparation); a 4070 Ti SUPER lost the device within 120 s. Thousands of
// builds in one submission can pass Windows' 2 s TDR. What a frame gives the
// card is bounded; the rest waits, in order of first request, for the next
// frames, and instances naming a structure that waits are masked (0) in the
// TLAS meanwhile.

/// Legacy builds and rehydrates per frame (`VICTORY_HW_RT_BUDGET_SMOOTH=0`).
const BUILDS_PER_FRAME: u32 = 256;
/// Legacy bytes of inputs per frame (`VICTORY_HW_RT_BUDGET_SMOOTH=0`).
const BUILD_BYTES_PER_FRAME: u64 = 64 << 20;
/// Legacy refits per frame (`VICTORY_HW_RT_BUDGET_SMOOTH=0`).
const REFITS_PER_FRAME: u32 = 2048;
/// Legacy chunk limits (`VICTORY_HW_RT_BUDGET_SMOOTH=0`).
const CHUNK_BUILDS: usize = 64;
const CHUNK_BYTES: u64 = 16 << 20;

/// Smooth city-streaming defaults (`VICTORY_HW_RT_BUDGET_SMOOTH`, on unless `0`):
/// spreads large city-block rehydrate bursts across several frames (still ~1,440
/// BLASes/s at 30 fps) instead of triggering 200-1500 ms single-frame CPU+GPU
/// build hitches when driving into new blocks.
const SMOOTH_BUILDS_PER_FRAME: u32 = 48;
const SMOOTH_BUILD_BYTES_PER_FRAME: u64 = 12 << 20;
const SMOOTH_REFITS_PER_FRAME: u32 = 512;
const SMOOTH_CHUNK_BUILDS: usize = 24;
const SMOOTH_CHUNK_BYTES: u64 = 4 << 20;

fn budget_smooth_on() -> bool {
    crate::toggled!("VICTORY_HW_RT_BUDGET_SMOOTH")
}

/// `VICTORY_HW_RT_HEAP_UNLOCK` (on unless `0`): allocates new 64 MiB BLAS
/// heaps and 32 MiB meshlet arena blocks outside their global mutexes and
/// reclaims completely empty heaps/blocks (keeping 1 spare each).
fn heap_unlock_on() -> bool {
    crate::toggled!("VICTORY_HW_RT_HEAP_UNLOCK")
}

/// `VICTORY_HW_RT_EVICT_FAST` (on unless `0`): skips per-frame `as_map` walks
/// when live AS memory is below budget and runs `evict_over_budget` outside
/// `queue.lock()` so `victory-submit`'s `fill_blas_table` never blocks on it.
fn evict_fast_on() -> bool {
    crate::toggled!("VICTORY_HW_RT_EVICT_FAST")
}

/// `VICTORY_HW_RT_SANITIZE_BARRIER` (on unless `0`): emits a UAV barrier
/// before the first `clamp_ib`/`copy_vb` dispatch in each BLAS batch so
/// GPU-written skinned vertex buffers (e.g. `CSComputeSkinning`) are visible
/// before sanitization copies read them.
fn sanitize_barrier_on() -> bool {
    crate::toggled!("VICTORY_HW_RT_SANITIZE_BARRIER")
}

/// `VICTORY_HW_RT_EVICT_SAFE` (on unless `0` under `VICTORY_HW_RT=1`): prevents
/// mid-run black-flicker eviction storms on skinned meshes & nearby objects by:
/// - never evicting dynamic/skinned (`allow_update`) BLASes,
/// - raising the LRU keep window from 120 to 300 frames (~5-10 s) and capping
///   evictions to 64/frame (instead of 512/frame), and
/// - gating eviction scans on live BLAS bytes (`LEDGER.alive`) instead of the
///   monotonically-increasing lifetime allocation counter (`STATS[14]`).
const EVICT_SAFE_KEEP_FRAMES: u64 = 300;
const EVICT_SAFE_PER_FRAME: usize = 64;

fn evict_safe_on() -> bool {
    crate::toggled!("VICTORY_HW_RT_EVICT_SAFE")
}

/// Whether the host D3D12 device supports Enhanced Barriers (`OPTIONS12`).
fn enhanced_barriers_supported() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let Some(h) = host() else { return false };
        let mut opts12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: plain CheckFeatureSupport query for OPTIONS12.
        let ok = unsafe {
            h.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut opts12).cast(),
                size_of_val(&opts12) as u32,
            )
        }
        .is_ok();
        ok && opts12.EnhancedBarriersSupported.as_bool()
    })
}

/// Pure parser for `VICTORY_HW_RT_ENHANCED_BARRIER` (strictly opt-in `"1"`, off by default).
fn enhanced_barrier_opt_in_for(env: Option<&std::ffi::OsStr>) -> bool {
    env.and_then(|s| s.to_str()).is_some_and(|s| s.trim() == "1")
}

/// `VICTORY_HW_RT_ENHANCED_BARRIER=1` (opt-in, off by default): uses a
/// spec-complete `D3D12_GLOBAL_BARRIER` in `emit_uav_to_srv_or_build_barrier`.
/// Off by default to guarantee zero Enhanced-vs-Legacy barrier mixing on the
/// same command list (NVIDIA Blackwell `617.42` TDR hazard).
fn enhanced_barrier_opt_in() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        enhanced_barrier_opt_in_for(std::env::var_os("VICTORY_HW_RT_ENHANCED_BARRIER").as_deref())
    })
}

/// Spec-valid D3D12 Enhanced Global Barrier covering prior compute UAV writes,
/// `CopyBufferRegion` shadow refreshes (`COPY_DEST`), and prior BLAS/TLAS builds
/// (`RAYTRACING_ACCELERATION_STRUCTURE_WRITE`) before subsequent sanitize SRV
/// reads, compute UAVs, and `BuildRaytracingAccelerationStructure` AS reads/writes.
fn hwrt_global_enhanced_barrier() -> D3D12_GLOBAL_BARRIER {
    let sync = D3D12_BARRIER_SYNC_COPY
        | D3D12_BARRIER_SYNC_COMPUTE_SHADING
        | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE;
    D3D12_GLOBAL_BARRIER {
        SyncBefore: sync,
        SyncAfter: sync,
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE
            | D3D12_BARRIER_ACCESS_COPY_DEST,
        AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE
            | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
    }
}

/// Ensures prior GPU skinning/compute UAV writes, shadow copies, and prior AS
/// builds are visible to both sanitize SRV reads (`copy_vb` / `clamp_ib`) and
/// `BuildRaytracingAccelerationStructure`.
///
/// Emits standard legacy `D3D12_RESOURCE_BARRIER_TYPE_UAV(NULL)` by default so
/// command lists never mix Enhanced (`list7.Barrier`) and Legacy
/// (`list4.ResourceBarrier`) barriers on the same list (avoiding NVIDIA
/// Blackwell `DXGI_ERROR_DEVICE_HUNG` hazards). Explicit opt-in via
/// `VICTORY_HW_RT_ENHANCED_BARRIER=1` uses [`hwrt_global_enhanced_barrier`].
fn emit_uav_to_srv_or_build_barrier(list4: &ID3D12GraphicsCommandList4) {
    if enhanced_barrier_opt_in()
        && skin_sync_on()
        && enhanced_barriers_supported()
        && let Ok(list7) = list4.cast::<ID3D12GraphicsCommandList7>()
    {
        let global = hwrt_global_enhanced_barrier();
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &global },
        };
        // SAFETY: open command list on a device reporting EnhancedBarriersSupported.
        unsafe { list7.Barrier(&[group]) };
        return;
    }
    let uav_barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    // SAFETY: open list.
    unsafe { list4.ResourceBarrier(&[uav_barrier]) };
}

/// `VICTORY_HW_RT_SKIN_SYNC` (on unless `0` under `VICTORY_HW_RT=1`): prevents
/// skinned/dynamic character BLASes from vanishing/flickering under static
/// streaming pressure by:
/// - admitting live dynamic builds & refits ahead of static rehydrate backlogs,
/// - respecting smooth per-frame refit pacing (`SMOOTH_REFITS_PER_FRAME`), and
/// - never masking a live refit-pending BLAS to host VA 0 in `fill_blas_table`.
fn skin_sync_on() -> bool {
    crate::toggled!("VICTORY_HW_RT_SKIN_SYNC")
}

/// `VICTORY_HW_RT_FAST_LOAD` (on unless `0` under `VICTORY_HW_RT=1`; always
/// false when `VICTORY_HW_RT` is off): avoids multi-minute post-loading freezes
/// on cold RT launches via an RT-isolated stamp-checked pipeline library,
/// command-list pipeline prefetching, early compilation of core RT trace PSOs,
/// and non-blocking frame-budgeted compilation of `CS_RaytracingResolve`.
pub(crate) fn fast_load_on() -> bool {
    requested() && crate::toggled!("VICTORY_HW_RT_FAST_LOAD")
}

/// Resolves per-frame BLAS build caps from smooth toggle + optional env overrides.
fn caps_from_env(
    smooth: bool,
    builds_env: Option<&str>,
    bytes_mb_env: Option<&str>,
    refits_env: Option<&str>,
) -> Caps {
    let base = if smooth {
        Caps {
            builds: SMOOTH_BUILDS_PER_FRAME,
            bytes: SMOOTH_BUILD_BYTES_PER_FRAME,
            refits: SMOOTH_REFITS_PER_FRAME,
        }
    } else {
        CAPS
    };
    let builds = builds_env
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(base.builds);
    let bytes = bytes_mb_env
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .map(|mb| mb << 20)
        .unwrap_or(base.bytes);
    let refits = refits_env
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(base.refits);
    Caps { builds, bytes, refits }
}

fn active_caps() -> Caps {
    static ACTIVE: OnceLock<Caps> = OnceLock::new();
    *ACTIVE.get_or_init(|| {
        caps_from_env(
            budget_smooth_on(),
            std::env::var("VICTORY_HW_RT_BUILDS_PER_FRAME").ok().as_deref(),
            std::env::var("VICTORY_HW_RT_BUILD_BYTES_MB").ok().as_deref(),
            std::env::var("VICTORY_HW_RT_REFITS_PER_FRAME").ok().as_deref(),
        )
    })
}

/// Balanced `(max_builds, max_refits, max_bytes)` for `perf_chunks` under
/// `VICTORY_HW_RT_PERF=1`: keeps smooth frame pacing (avoiding 4x 64-build /
/// 16 MiB frame-spike waves) while batching lightweight refits cleanly.
fn perf_chunk_limits(smooth: bool, local_vram_budget: u64) -> (usize, usize, u64) {
    if smooth {
        let max_bytes = if local_vram_budget > 0 && local_vram_budget <= (13 << 30) {
            SMOOTH_CHUNK_BYTES
        } else {
            8 << 20
        };
        (SMOOTH_CHUNK_BUILDS, 128, max_bytes)
    } else {
        let max_bytes = if local_vram_budget > 0 && local_vram_budget <= (13 << 30) {
            8 << 20
        } else {
            CHUNK_BYTES
        };
        (CHUNK_BUILDS, 256, max_bytes)
    }
}

fn active_chunk_limits() -> (usize, u64) {
    if budget_smooth_on() {
        (SMOOTH_CHUNK_BUILDS, SMOOTH_CHUNK_BYTES)
    } else {
        (CHUNK_BUILDS, CHUNK_BYTES)
    }
}

/// What a BLAS request costs: builds and rehydrates share one budget.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BlasJob {
    Build,
    Rehydrate,
    Refit,
}

#[derive(Clone, Copy, Debug)]
struct Caps {
    builds: u32,
    bytes: u64,
    refits: u32,
}

const CAPS: Caps = Caps { builds: BUILDS_PER_FRAME, bytes: BUILD_BYTES_PER_FRAME, refits: REFITS_PER_FRAME };

/// What the current frame has given so far.
#[derive(Debug)]
struct Budget {
    caps: Caps,
    frame: u64,
    builds: u32,
    bytes: u64,
    refits: u32,
    deferred: u32,
}

impl Budget {
    fn new(caps: Caps) -> Self {
        Budget { caps, frame: u64::MAX, builds: 0, bytes: 0, refits: 0, deferred: 0 }
    }

    /// At `frame`: a new one starts afresh. The builds and deferrals of the
    /// frame that ended.
    fn roll(&mut self, frame: u64) -> Option<(u32, u32)> {
        if frame == self.frame {
            return None;
        }
        let ended = (self.frame != u64::MAX).then_some((self.builds, self.deferred));
        *self = Budget { frame, ..Budget::new(self.caps) };
        ended
    }

    /// Whether `job` of `bytes` of inputs fits, counted if so.
    fn admit(&mut self, job: BlasJob, bytes: u64) -> bool {
        let fits = match job {
            BlasJob::Refit => self.refits < self.caps.refits,
            _ => {
                self.builds == 0
                    || (self.builds < self.caps.builds && self.bytes.saturating_add(bytes) <= self.caps.bytes)
            }
        };
        if fits {
            self.force(job, bytes);
        }
        fits
    }

    /// Counted whether it fits or not.
    fn force(&mut self, job: BlasJob, bytes: u64) {
        if job == BlasJob::Refit {
            self.refits += 1;
        } else {
            self.builds += 1;
            self.bytes = self.bytes.saturating_add(bytes);
        }
    }
}

struct Waiting<T> {
    item: T,
    job: BlasJob,
    bytes: u64,
}

/// Requests waiting for a later frame, by destination, in order of first
/// request.
struct Backlog<T> {
    order: std::collections::VecDeque<u64>,
    items: HashMap<u64, Waiting<T>>,
}

impl<T> Backlog<T> {
    fn new() -> Self {
        Backlog { order: std::collections::VecDeque::new(), items: HashMap::new() }
    }

    fn len(&self) -> usize {
        self.items.len()
    }

    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    fn contains(&self, key: u64) -> bool {
        self.items.contains_key(&key)
    }

    fn keys(&self) -> impl Iterator<Item = u64> + '_ {
        self.order.iter().copied()
    }

    /// Keys of waiting entries that have no valid built BLAS yet and must be
    /// masked to host VA 0 in the TLAS table. Excludes `BlasJob::Refit`
    /// because a refit-pending BLAS already has a valid built BLAS in `shown`.
    fn masked_keys(&self) -> impl Iterator<Item = u64> + '_ {
        self.order
            .iter()
            .copied()
            .filter(|k| self.items.get(k).is_some_and(|w| w.job != BlasJob::Refit))
    }

    /// Like [`masked_keys`], plus under `VICTORY_SKIN_ORDER=1` excludes any
    /// waiting entry where `keep_shown(item)` is true (e.g. a dynamic/skinned
    /// BLAS that already has a live structure in `shown` so it keeps tracing
    /// its previous pose instead of vanishing to host VA 0 for a frame).
    fn masked_keys_where<'a>(
        &'a self,
        keep_shown: impl Fn(&T) -> bool + 'a,
    ) -> impl Iterator<Item = u64> + 'a {
        self.order
            .iter()
            .copied()
            .filter(move |k| {
                self.items
                    .get(k)
                    .is_some_and(|w| w.job != BlasJob::Refit && !keep_shown(&w.item))
            })
    }

    /// `item` waits; a newer request for the same destination replaces what
    /// waits there, at its first place. Whether it is new.
    fn push(&mut self, key: u64, item: T, job: BlasJob, bytes: u64) -> bool {
        if let Some(w) = self.items.get_mut(&key) {
            *w = Waiting { item, job, bytes };
            return false;
        }
        self.order.push_back(key);
        self.items.insert(key, Waiting { item, job, bytes });
        true
    }

    fn remove(&mut self, key: u64) -> Option<(T, BlasJob, u64)> {
        let w = self.items.remove(&key)?;
        self.order.retain(|&k| k != key);
        Some((w.item, w.job, w.bytes))
    }

    /// Those that `budget` admits, oldest first. Builds (with rehydrates) and
    /// refits each stop at their first refused: none passes one older.
    fn take(&mut self, budget: &mut Budget) -> Vec<(u64, T, BlasJob)> {
        let mut out = Vec::new();
        let (mut builds_stopped, mut refits_stopped) = (false, false);
        let mut kept = std::collections::VecDeque::with_capacity(self.order.len());
        while let Some(key) = self.order.pop_front() {
            if builds_stopped && refits_stopped {
                kept.push_back(key);
                continue;
            }
            let (job, bytes) = match self.items.get(&key) {
                Some(w) => (w.job, w.bytes),
                None => continue,
            };
            let stopped = if job == BlasJob::Refit { &mut refits_stopped } else { &mut builds_stopped };
            if !*stopped && budget.admit(job, bytes) {
                if let Some(w) = self.items.remove(&key) {
                    out.push((key, w.item, job));
                }
            } else {
                *stopped = true;
                kept.push_back(key);
            }
        }
        self.order = kept;
        out
    }

    /// Keeps those whose destination `keep` says; how many went.
    fn retain(&mut self, keep: impl Fn(u64) -> bool) -> usize {
        let before = self.items.len();
        self.items.retain(|&k, _| keep(k));
        let items = &self.items;
        self.order.retain(|k| items.contains_key(k));
        before - self.items.len()
    }
}

/// `items` (their input bytes, in order) cut into chunks of at most `most`
/// and `most_bytes` (one alone may pass `most_bytes`).
fn chunks(bytes: &[u64], most: usize, most_bytes: u64) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let (mut start, mut sum) = (0usize, 0u64);
    for (i, &b) in bytes.iter().enumerate() {
        if i > start && (i - start >= most || sum.saturating_add(b) > most_bytes) {
            out.push(start..i);
            start = i;
            sum = 0;
        }
        sum = sum.saturating_add(b);
    }
    if start < bytes.len() {
        out.push(start..bytes.len());
    }
    out
}

/// Under `VICTORY_HW_RT_PERF=1`: keeps per-frame admission caps unchanged while
/// batching lightweight dynamic refits cleanly into larger GPU waves (up to
/// `max_refits` / `max_bytes`) instead of chopping 150-300 refits into 10-15
/// serial 24-BLAS pipeline-draining chunks. Preserves exact input ordering.
fn perf_chunks(
    jobs: &[(BlasJob, u64)],
    max_builds: usize,
    max_refits: usize,
    max_bytes: u64,
) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let (mut start, mut builds, mut refits, mut sum) = (0usize, 0usize, 0usize, 0u64);
    for (i, &(job, b)) in jobs.iter().enumerate() {
        let next_builds = builds + usize::from(job != BlasJob::Refit);
        let next_refits = refits + usize::from(job == BlasJob::Refit);
        let next_sum = sum.saturating_add(b);
        if i > start && (next_builds > max_builds || next_refits > max_refits || next_sum > max_bytes) {
            out.push(start..i);
            start = i;
            builds = usize::from(job != BlasJob::Refit);
            refits = usize::from(job == BlasJob::Refit);
            sum = b;
        } else {
            builds = next_builds;
            refits = next_refits;
            sum = next_sum;
        }
    }
    if start < jobs.len() {
        out.push(start..jobs.len());
    }
    out
}

/// Bytes a BLAS request reads: its indices, vertices and boxes.
fn input_bytes(b: &OwnedBuild) -> u64 {
    b.geometries
        .iter()
        .map(|g| match *g {
            OwnedGeometry::Triangles { index_format, index_count, vertex_format, vertex_count, vertex_stride, .. } => {
                let index = match pc_index_format(index_format) {
                    DXGI_FORMAT_R16_UINT => 2,
                    _ => 4,
                };
                let stride = if vertex_format == TITLE_QUANT24_VFMT { 12 } else { (vertex_stride & 0x7FFF).max(12) };
                u64::from(index_count)
                    .saturating_mul(index)
                    .saturating_add(u64::from(vertex_count).saturating_mul(stride))
            }
            OwnedGeometry::Aabbs { count, stride, .. } => count.saturating_mul(stride.max(24)),
        })
        .fold(0u64, u64::saturating_add)
}

/// The waiting requests and the frame's budget.
struct BlasQueue {
    budget: Budget,
    waiting: Backlog<OwnedBuild>,
}

/// The budget, since the start: 0 builds deferred, 1 rehydrates deferred,
/// 2 refits deferred, 3 frames that began with requests waiting, 4 chunks,
/// 5 given past the budget (with postbuild info, or a copy's source); since
/// the last line: 6 the most builds and rehydrates a frame gave, 7 the most
/// a frame deferred, 8 the most waiting at once; 9 instances masked for a
/// BLAS not built yet at the last line (the card's count).
static BUDGET: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// The remap table ([`REMAP_HLSL`]) of `cap` (a power of two) slots: `live`
/// (console BLAS, host BLAS) by linear probing, those in `waiting` with host
/// address 0 (the shader masks their instances: a brief miss, never a stale
/// structure). The places in `live` of the BLASes the table names.
fn table_entries(cap: u32, live: &[(u64, u64)], waiting: &std::collections::HashSet<u64>) -> (Vec<[u64; 2]>, Vec<usize>) {
    let mut entries = vec![[0u64, 0u64]; cap as usize];
    let mask = (cap - 1) as usize;
    let limit = (cap as usize * 3) / 4;
    let mut inserted = 0usize;
    let mut named = Vec::new();
    let mut put = |entries: &mut Vec<[u64; 2]>, key: u64, host: u64| -> bool {
        if inserted >= limit {
            return false;
        }
        let mut slot = (hash_u64(key) as usize) & mask;
        for _ in 0..64 {
            if entries[slot][0] == 0 {
                entries[slot] = [key, host];
                inserted += 1;
                return true;
            }
            slot = (slot + 1) & mask;
        }
        false
    };
    for (i, &(key, host)) in live.iter().enumerate() {
        if key == 0 {
            continue;
        }
        if waiting.contains(&key) {
            put(&mut entries, key, 0);
        } else if put(&mut entries, key, host) {
            named.push(i);
        }
    }
    if !waiting.is_empty() {
        let known: std::collections::HashSet<u64> = live.iter().map(|&(k, _)| k).collect();
        for &key in waiting {
            if key != 0 && !known.contains(&key) {
                put(&mut entries, key, 0);
            }
        }
    }
    (entries, named)
}

/// Inserts `(key, host)` into linear-probing `entries` (skipping duplicates if
/// `dedup` is true, which eliminates the 10k-entry `known: HashSet<u64>` build
/// for `waiting` keys while producing the exact same table as [`table_entries`]).
#[inline]
fn probe_insert(
    entries: &mut [[u64; 2]],
    mask: usize,
    limit: usize,
    inserted: &mut usize,
    key: u64,
    host: u64,
    dedup: bool,
) -> bool {
    if *inserted >= limit {
        return false;
    }
    let mut slot = (hash_u64(key) as usize) & mask;
    for _ in 0..64 {
        let cur = entries[slot][0];
        if dedup && cur == key {
            return false;
        }
        if cur == 0 {
            entries[slot] = [key, host];
            *inserted += 1;
            return true;
        }
        slot = (slot + 1) & mask;
    }
    false
}

/// Direct reusable-buffer remap table builder (`VICTORY_HW_RT_PERF=1`):
/// reuses `entries_out` in-place and deduplicates `waiting` keys directly in
/// `entries_out` without allocating `known: HashSet<u64>`. Bit-exact with
/// [`table_entries`].
#[cfg(test)]
fn table_entries_direct(
    cap: u32,
    live: &[(u64, u64)],
    waiting: &std::collections::HashSet<u64>,
    entries_out: &mut Vec<[u64; 2]>,
) -> Vec<usize> {
    entries_out.resize(cap as usize, [0u64, 0u64]);
    entries_out.fill([0u64, 0u64]);
    let mask = (cap - 1) as usize;
    let limit = (cap as usize * 3) / 4;
    let mut inserted = 0usize;
    let mut named = Vec::with_capacity(live.len());
    for (i, &(key, host)) in live.iter().enumerate() {
        if key == 0 {
            continue;
        }
        if waiting.contains(&key) {
            probe_insert(entries_out, mask, limit, &mut inserted, key, 0, false);
        } else if probe_insert(entries_out, mask, limit, &mut inserted, key, host, false) {
            named.push(i);
        }
    }
    for &key in waiting {
        if key != 0 {
            probe_insert(entries_out, mask, limit, &mut inserted, key, 0, true);
        }
    }
    named
}

/// What [`REMAP_HLSL`] finds for console BLAS `key` in `entries`.
#[cfg(test)]
#[derive(PartialEq, Eq, Debug)]
enum Remap {
    Host(u64),
    NotReady,
    Missing,
}

#[cfg(test)]
fn remap_lookup(entries: &[[u64; 2]], key: u64) -> Remap {
    let mask = entries.len() - 1;
    let slot = (hash_u64(key) as usize) & mask;
    for step in 0..64 {
        let e = entries[(slot + step) & mask];
        if e[0] == 0 {
            break;
        }
        if e[0] == key {
            return if e[1] != 0 { Remap::Host(e[1]) } else { Remap::NotReady };
        }
    }
    Remap::Missing
}

// ---------------------------------------------------------------------------
// GPU instance-VA remap compute shader (`console_blas_va -> host_blas_va`)
// ---------------------------------------------------------------------------

/// Remaps `D3D12_RAYTRACING_INSTANCE_DESC::AccelerationStructure` (+0x38)
/// from console BLAS GPU VA to host DXR BLAS GPU VA via a power-of-2 linear
/// probing hash table. Missing/zero BLASes get `InstanceMask = 0` and VA = 0
/// so hardware traversal cleanly skips them without page faulting.
const REMAP_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1), UAV(u2)"

cbuffer Params : register(b0) {
    uint num_instances;
    uint table_mask;
    uint src_bias;
    // This build's mark (never 0) in `g_used`, a word per table slot.
    uint stamp;
};
ByteAddressBuffer g_src : register(t0);
ByteAddressBuffer g_table : register(t1);
RWByteAddressBuffer g_dst : register(u0);
RWByteAddressBuffer g_stats : register(u1);
RWByteAddressBuffer g_used : register(u2);

uint hash_u64(uint lo, uint hi) {
    uint h = lo ^ (hi * 0x9e3779b9u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

groupshared uint gs_matched;

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void remap(uint3 tid : SV_DispatchThreadID, uint gtid : SV_GroupIndex) {
    if (gtid == 0) {
        gs_matched = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    uint idx = tid.x;
    if (idx < num_instances) {
        uint src_off = src_bias + idx * 64;
        uint dst_off = idx * 64;

        uint4 d0 = g_src.Load4(src_off + 0);
        uint4 d1 = g_src.Load4(src_off + 16);
        uint4 d2 = g_src.Load4(src_off + 32);
        uint4 d3 = g_src.Load4(src_off + 48);

        uint c_lo = d3.z;
        uint c_hi = d3.w;
        uint h_lo = 0;
        uint h_hi = 0;
        bool found = false;
        bool not_ready = false;

        if ((c_lo | c_hi) != 0) {
            uint slot = hash_u64(c_lo, c_hi) & table_mask;
            // Probe up to 64 slots (table load factor <= 0.5).
            [loop]
            for (uint step = 0; step < 64; ++step) {
                uint at = (slot + step) & table_mask;
                uint4 entry = g_table.Load4(at * 16);
                if ((entry.x | entry.y) == 0) {
                    break;
                }
                if (entry.x == c_lo && entry.y == c_hi) {
                    // Named by an instance (built, waiting or evicted): the
                    // LRU's mark, read back once the list has run.
                    g_used.Store(at * 4, stamp);
                    h_lo = entry.z;
                    h_hi = entry.w;
                    // Host address 0: its build waits for a later frame
                    // (the per-frame budget): masked meanwhile.
                    found = (h_lo | h_hi) != 0;
                    not_ready = !found;
                    break;
                }
            }
        }

        if (found) {
            // Strip console-only high bits (`0xC0`) from D3D12_RAYTRACING_INSTANCE_DESC::Flags
            // (top byte of dword 13 = d3.y); D3D12 only defines low 4 flag bits (0x0F).
            d3.y &= 0x0FFFFFFFu;
            d3.z = h_lo;
            d3.w = h_hi;
            uint dummy;
            InterlockedAdd(gs_matched, 1, dummy);
        } else {
            // Mask off InstanceMask (high 8 bits of dword 12 = d3.x) and clear VA.
            d3.x &= 0x00FFFFFFu;
            d3.z = 0;
            d3.w = 0;
            if (not_ready) {
                uint seen;
                g_stats.InterlockedAdd(16, 1, seen);
            } else if ((c_lo | c_hi) != 0) {
                uint prev;
                g_stats.InterlockedAdd(4, 1, prev);
                if (prev == 0) {
                    g_stats.Store2(8, uint2(c_lo, c_hi));
                }
            }
        }

        g_dst.Store4(dst_off + 0, d0);
        g_dst.Store4(dst_off + 16, d1);
        g_dst.Store4(dst_off + 32, d2);
        g_dst.Store4(dst_off + 48, d3);
    }

    GroupMemoryBarrierWithGroupSync();
    if (gtid == 0 && gs_matched != 0) {
        uint dummy;
        g_stats.InterlockedAdd(0, gs_matched, dummy);
    }
}
"#;

/// UAV-source variant of [`REMAP_HLSL`] (`VICTORY_SKIN_ORDER=1`): reads
/// GPU-written `InstanceDescs` via `RWByteAddressBuffer` (`u3`) so the legacy
/// `UAV(NULL)` barrier before remap guarantees L1/L2 visibility on Blackwell/Ada.
const REMAP_UAV_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), UAV(u3), SRV(t1), UAV(u0), UAV(u1), UAV(u2)"

cbuffer Params : register(b0) {
    uint num_instances;
    uint table_mask;
    uint src_bias;
    uint stamp;
};
RWByteAddressBuffer g_src : register(u3);
ByteAddressBuffer g_table : register(t1);
RWByteAddressBuffer g_dst : register(u0);
RWByteAddressBuffer g_stats : register(u1);
RWByteAddressBuffer g_used : register(u2);

uint hash_u64(uint lo, uint hi) {
    uint h = lo ^ (hi * 0x9e3779b9u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

groupshared uint gs_matched;

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void remap(uint3 tid : SV_DispatchThreadID, uint gtid : SV_GroupIndex) {
    if (gtid == 0) {
        gs_matched = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    uint idx = tid.x;
    if (idx < num_instances) {
        uint src_off = src_bias + idx * 64;
        uint dst_off = idx * 64;

        uint4 d0 = g_src.Load4(src_off + 0);
        uint4 d1 = g_src.Load4(src_off + 16);
        uint4 d2 = g_src.Load4(src_off + 32);
        uint4 d3 = g_src.Load4(src_off + 48);

        uint c_lo = d3.z;
        uint c_hi = d3.w;
        uint h_lo = 0;
        uint h_hi = 0;
        bool found = false;
        bool not_ready = false;

        if ((c_lo | c_hi) != 0) {
            uint slot = hash_u64(c_lo, c_hi) & table_mask;
            [loop]
            for (uint step = 0; step < 64; ++step) {
                uint at = (slot + step) & table_mask;
                uint4 entry = g_table.Load4(at * 16);
                if ((entry.x | entry.y) == 0) {
                    break;
                }
                if (entry.x == c_lo && entry.y == c_hi) {
                    g_used.Store(at * 4, stamp);
                    h_lo = entry.z;
                    h_hi = entry.w;
                    found = (h_lo | h_hi) != 0;
                    not_ready = !found;
                    break;
                }
            }
        }

        if (found) {
            d3.y &= 0x0FFFFFFFu;
            d3.z = h_lo;
            d3.w = h_hi;
            uint dummy;
            InterlockedAdd(gs_matched, 1, dummy);
        } else {
            d3.x &= 0x00FFFFFFu;
            d3.z = 0;
            d3.w = 0;
            if (not_ready) {
                uint seen;
                g_stats.InterlockedAdd(16, 1, seen);
            } else if ((c_lo | c_hi) != 0) {
                uint prev;
                g_stats.InterlockedAdd(4, 1, prev);
                if (prev == 0) {
                    g_stats.Store2(8, uint2(c_lo, c_hi));
                }
            }
        }

        g_dst.Store4(dst_off + 0, d0);
        g_dst.Store4(dst_off + 16, d1);
        g_dst.Store4(dst_off + 32, d2);
        g_dst.Store4(dst_off + 48, d3);
    }

    GroupMemoryBarrierWithGroupSync();
    if (gtid == 0 && gs_matched != 0) {
        uint dummy;
        g_stats.InterlockedAdd(0, gs_matched, dummy);
    }
}
"#;

#[inline]
fn hash_u64(va: u64) -> u32 {
    let lo = va as u32;
    let hi = (va >> 32) as u32;
    let mut h = lo ^ hi.wrapping_mul(0x9e37_79b9);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

// ---------------------------------------------------------------------------
// Host DXR Acceleration Structure Manager
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AsKind {
    Blas,
    Tlas,
}

#[derive(Clone, PartialEq, Eq, Debug)]
enum GeomKey {
    Triangles {
        flags: i32,
        has_transform: bool,
        index_format: i32,
        vertex_format: i32,
        index_count: u32,
        vertex_count: u32,
        /// The title's index buffer (0 without one): the topology must be
        /// the same under a DXR 1.1 `PERFORM_UPDATE` refit. The host's copy
        /// moves at every build (`clamp_ib`), the title's buffer does not.
        index_buffer: u64,
    },
    Aabbs {
        flags: i32,
        count: u64,
    },
}

/// `topology`: the title's index buffer of each geometry ([`GeomKey`]).
fn geom_keys_from_descs(geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC], topology: &[u64]) -> Vec<GeomKey> {
    geoms
        .iter()
        .zip(topology)
        .map(|(g, &index_buffer)| {
            if g.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                // SAFETY: `Type == TRIANGLES`.
                let tri = unsafe { &g.Anonymous.Triangles };
                GeomKey::Triangles {
                    flags: g.Flags.0,
                    has_transform: tri.Transform3x4 != 0,
                    index_format: tri.IndexFormat.0,
                    vertex_format: tri.VertexFormat.0,
                    index_count: tri.IndexCount,
                    vertex_count: tri.VertexCount,
                    index_buffer,
                }
            } else {
                // SAFETY: `Type == PROCEDURAL_PRIMITIVE_AABBS`.
                let aabb = unsafe { &g.Anonymous.AABBs };
                GeomKey::Aabbs {
                    flags: g.Flags.0,
                    count: aabb.AABBCount,
                }
            }
        })
        .collect()
}

struct PreparedBlas<'a> {
    dest_va: u64,
    source_va: u64,
    was_update_req: bool,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    /// The title's index buffer of each geometry ([`GeomKey`]).
    topology: Vec<u64>,
    patches: Vec<(usize, u8)>,
    postbuild: &'a [(u64, u32)],
}

struct ReadyBlas<'a> {
    dest_va: u64,
    was_update_req: bool,
    is_refit: bool,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    dest_as: Arc<HostAs>,
    src_as: Option<Arc<HostAs>>,
    source_gpu_va: u64,
    scratch_off: u64,
    postbuild: &'a [(u64, u32)],
}

impl HostAs {
    fn shown(&self) -> Arc<Shown> {
        Arc::new(Shown { gpu_va: self.gpu_va, buffer: self.buffer.clone(), memory: self.memory.clone() })
    }

    /// Actual VRAM bytes charged for this structure (matches `LEDGER` for
    /// sub-allocated BLASes, or `self.size` otherwise).
    #[inline]
    fn vram_bytes(&self) -> u64 {
        self.memory.as_ref().map_or(self.size, |m| m.bytes)
    }
}

struct HostAs {
    kind: AsKind,
    buffer: ID3D12Resource,
    gpu_va: u64,
    size: u64,
    allow_update: bool,
    base_flags: i32,
    update_scratch: u64,
    geom_keys: Vec<GeomKey>,
    num_descs: u32,
    /// A TLAS: the BLASes its last build may name ([`BlasRefs`]).
    refs: Mutex<Option<Arc<BlasRefs>>>,
    /// A BLAS: its bytes in the budget's ledger ([`BlasMemory`]).
    memory: Option<Arc<BlasMemory>>,
    /// Set to `true` at submission time (`list.at_submit`) so out-of-order
    /// `VICTORY_THIN=1` list workers never refit from an unsubmitted future AS.
    submitted: AtomicBool,
    /// Raw `HostList` pointer of the list that recorded this AS build (0 if none).
    recorded_on: AtomicUsize,
    /// Monotonic submission generation stamped at `list.at_submit` for TLASes
    /// so post-GPU descriptor updates (`RefreshTlasAfterGpu`) never regress.
    submit_gen: AtomicU64,
}

/// Under `VICTORY_SKIN_ORDER=1`, held on the TLAS build `HostList` and dropped
/// only after the GPU completes `BuildRaytracingAccelerationStructure`, then
/// updates `descriptor_tlas` and shader-visible TLAS descriptor slots so live
/// descriptors never point to an unbuilt or recycled-pool TLAS mid-frame.
struct RefreshTlasAfterGpu {
    console_va: u64,
    tlas: Arc<HostAs>,
}

impl Drop for RefreshTlasAfterGpu {
    fn drop(&mut self) {
        if !self.tlas.submitted.load(Ordering::Acquire) {
            return;
        }
        let my_gen = self.tlas.submit_gen.load(Ordering::Acquire);
        if my_gen == 0 {
            return;
        }
        let Some(mgr) = manager() else { return };
        let (should_refresh, old) = {
            let mut map = mgr.descriptor_tlas.write().unwrap_or_else(|e| e.into_inner());
            let cur_gen = map
                .get(&self.console_va)
                .map_or(0, |e| e.submit_gen.load(Ordering::Acquire));
            if my_gen < cur_gen {
                (false, None)
            } else {
                let old = map.insert(self.console_va, self.tlas.clone());
                (true, old)
            }
        };
        if should_refresh {
            crate::descriptor::refresh_tlas_views(self.console_va, self.tlas.gpu_va, &self.tlas.buffer);
        }
        if let Some(old) = old {
            retire(old);
        }
    }
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HostAs {}
// SAFETY: as above.
unsafe impl Sync for HostAs {}

/// Spare VRAM ceiling for fence-retired TLAS buffers recycled by `tlas_pool`
/// so in-flight TLAS builds/traces never overwrite buffers in place without
/// incurring per-frame `CreateCommittedResource` / `MakeResident` churn.
const TLAS_POOL_SPARE: u64 = 32 << 20;

/// A retired TLAS buffer held inside [`retire`] until every running and queued
/// GPU submission finishes, then returned to `HwRtManager::tlas_pool`.
struct RetiredTlas {
    size: u64,
    buffer: Option<ID3D12Resource>,
    gpu_va: u64,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for RetiredTlas {}

impl Drop for RetiredTlas {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else { return };
        let Some(mgr) = manager() else { return };
        let overflow = mgr
            .tlas_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .give_perf(self.size, (buffer, self.gpu_va), crate::frame::current(), TLAS_POOL_SPARE);
        // `RetiredTlas::drop` runs only after all GPU submissions at retirement
        // time have completed, so excess buffers can drop directly.
        drop(overflow);
    }
}

impl Drop for HostAs {
    fn drop(&mut self) {
        STATS[14].fetch_sub(self.vram_bytes(), Ordering::Relaxed);
        // Defer GPU resource release past in-flight submissions; a BLAS's
        // bytes are counted freed then too, and a TLAS buffer returns to
        // `tlas_pool` once every in-flight submission completes.
        match self.memory.take() {
            Some(memory) => retire((self.buffer.clone(), memory)),
            None if self.kind == AsKind::Tlas => retire(RetiredTlas {
                size: self.size,
                buffer: Some(self.buffer.clone()),
                gpu_va: self.gpu_va,
            }),
            None => retire_resource(self.buffer.clone()),
        }
        if let Some(refs) = self.refs.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            retire(refs);
        }
    }
}

struct ScratchPool {
    postbuild: ID3D12Resource,
    stats: ID3D12Resource,
    stats_rb: Option<(ID3D12Resource, *const u32)>,
}

// SAFETY: D3D12 resources and persistently mapped readback pointer are
// free-threaded; accessed under `Mutex`.
unsafe impl Send for ScratchPool {}

/// CPU-cached linear-probing BLAS remap hash table (`console_va -> host_va`).
/// Rebuilt in cached RAM only when `as_map_version` changes, then copied
/// sequentially (write-only) into each TLAS upload buffer with zero WC reads.
#[derive(Default)]
struct CachedBlasTable {
    version: u64,
    cap: u32,
    entries: Vec<[u64; 2]>,
    /// The buffers of the BLASes in `entries`.
    refs: Option<Arc<BlasRefs>>,
}

struct DecodedIb {
    buffer: ID3D12Resource,
    gpu_va: u64,
    icount: u32,
    /// Written into a shared block ([`arena_write`]): its units there.
    slot: Option<ArenaSlot>,
}

type MeshletKey = (u64, u32, u32, bool);

/// A separate budget for cached committed upload buffers. The scratch leases
/// and BLAS ledger account for different resources.
const MESHLET_CACHE_BYTES: u64 = 256 << 20;

/// The cache's misses since the start: 0 count, 1 microseconds (decode, its
/// buffer made and filled, those it pushed out let go).
static MESHLET_MISSES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Where BLAS prep's time goes, microseconds since the start: 0 geometries
/// prepared (`prepare_triangles`, all of it), 1 of that the title's quant24
/// vertices decoded, 2 its meshlet indices decoded (rehydrates), 3 batches
/// flushed (`flush_blas_batch`: sizes, buffers, builds recorded).
static PREP_US: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn prep_add(i: usize, since: std::time::Instant) {
    PREP_US[i].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

struct MeshletCacheEntry<T> {
    value: T,
    bytes: u64,
    used_at: AtomicU64,
}

struct MeshletCache<T> {
    entries: HashMap<MeshletKey, MeshletCacheEntry<T>>,
    bytes: u64,
    limit: u64,
    /// Frees may happen while a cache miss is being decoded outside the lock.
    generation: u64,
}

impl<T> MeshletCache<T> {
    fn new(limit: u64) -> Self {
        Self { entries: HashMap::new(), bytes: 0, limit, generation: 0 }
    }

    fn get(&self, key: &MeshletKey, frame: u64) -> Option<&T> {
        let entry = self.entries.get(key)?;
        entry.used_at.fetch_max(frame, Ordering::Relaxed);
        Some(&entry.value)
    }

    /// Keep a new entry and give back anything to release outside the lock.
    /// At the limit, leave room for more misses before another walk.
    fn insert(&mut self, key: MeshletKey, value: T, bytes: u64, frame: u64, generation: u64) -> Vec<T> {
        debug_assert!(!self.entries.contains_key(&key));
        if bytes > self.limit || generation != self.generation {
            return vec![value];
        }
        let mut retired = Vec::new();
        if self.bytes > self.limit - bytes {
            let target = (self.limit - self.limit / 4).min(self.limit - bytes);
            let mut oldest: Vec<_> = self.entries.iter()
                .filter_map(|(&key, entry)| {
                    let used_at = entry.used_at.load(Ordering::Relaxed);
                    (used_at < frame).then_some((used_at, key))
                })
                .collect();
            oldest.sort_unstable();
            for (_, key) in oldest {
                if self.bytes <= target {
                    break;
                }
                if let Some(entry) = self.entries.remove(&key) {
                    self.bytes -= entry.bytes;
                    retired.push(entry.value);
                }
            }
            // A frame whose working set fills the cache uses this buffer
            // for its recording without displacing buffers it already used.
            if self.bytes > self.limit - bytes {
                retired.push(value);
                return retired;
            }
        }
        self.bytes += bytes;
        self.entries.insert(key, MeshletCacheEntry { value, bytes, used_at: AtomicU64::new(frame) });
        retired
    }

    fn forget(&mut self, gone: impl Fn(u64) -> bool) -> Vec<T> {
        self.generation = self.generation.wrapping_add(1);
        self.entries.extract_if(|&(va, ..), _| gone(va))
            .map(|(_, entry)| {
                self.bytes -= entry.bytes;
                entry.value
            })
            .collect()
    }
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for DecodedIb {}
// SAFETY: as above.
unsafe impl Sync for DecodedIb {}

impl Drop for DecodedIb {
    fn drop(&mut self) {
        retire_resource(self.buffer.clone());
        if let Some(slot) = self.slot.take() {
            retire(slot);
        }
    }
}

/// A bottom structure as the instances of a top level may name it ([`HwRtManager::shown`]).
#[derive(Clone)]
struct Shown {
    gpu_va: u64,
    buffer: ID3D12Resource,
    memory: Option<Arc<BlasMemory>>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Shown {}
// SAFETY: as above.
unsafe impl Sync for Shown {}

struct HwRtManager {
    device: ID3D12Device,
    device5: ID3D12Device5,
    remap_root: ID3D12RootSignature,
    remap_pso: ID3D12PipelineState,
    /// `SANITIZE_HLSL`: its root signature, `clamp_ib`, `copy_vb`.
    sanitize_root: ID3D12RootSignature,
    clamp_ib_pso: ID3D12PipelineState,
    copy_vb_pso: ID3D12PipelineState,
    /// `VICTORY_SKIN_ORDER=1` UAV-source variants (`REMAP_UAV_HLSL`, `SANITIZE_UAV_HLSL`).
    remap_uav: Option<(ID3D12RootSignature, ID3D12PipelineState)>,
    sanitize_uav: Option<(ID3D12RootSignature, ID3D12PipelineState, ID3D12PipelineState)>,
    /// Three NaN vertices (at 0) and a NaN box (at 64): what a geometry that
    /// cannot be given is built from, inactive, in its place.
    inactive: ID3D12Resource,
    leases: Mutex<LeasePool<ID3D12Resource>>,
    upload_leases: Mutex<LeasePool<UploadPiece>>,
    /// GPU-fence-retired `RAYTRACING_ACCELERATION_STRUCTURE` buffers reused by
    /// TLAS builds whenever the previous TLAS is still held by an in-flight
    /// builder or tracer `HostList`.
    tlas_pool: Mutex<LeasePool<(ID3D12Resource, u64)>>,
    empty_tlas: Arc<HostAs>,
    as_map: RwLock<HashMap<u64, Arc<HostAs>>>,
    /// Monotonically incremented whenever a BLAS `console_va -> host_va`
    /// mapping is inserted, replaced with a new GPU VA, copied, or evicted.
    as_map_version: AtomicU64,
    blas_table: Mutex<CachedBlasTable>,
    /// Per console address, the bottom structure whose build or copy lies in lists submitted so
    /// far: what a top level's instances are given. `as_map` is written as lists are recorded,
    /// up to a frame ahead of the submitting thread, and a top level's table is filled as its
    /// list is submitted: filled from `as_map` it named structures the card had not built yet,
    /// whose memory rays then walked (a lost card with no list of ours stopped; RTX 4080, 30 Nov 2026).
    /// Lock order: after `as_map`.
    shown: RwLock<HashMap<u64, Arc<Shown>>>,
    /// Monotonic counter stamped onto submitted TLASes (`VICTORY_SKIN_ORDER=1`).
    tlas_submit_gen: AtomicU64,
    /// Per console address, the newest submitted TLAS (`VICTORY_SKIN_ORDER=1`):
    /// fallback for `tlas_gpu_va` when `as_map` holds an unsubmitted future TLAS
    /// recorded ahead of submission by a `VICTORY_THIN=1` worker.
    shown_tlas: RwLock<HashMap<u64, Arc<HostAs>>>,
    /// Per console address, the newest GPU-build-completed TLAS (`VICTORY_SKIN_ORDER=1`):
    /// served to `tlas_for_descriptor` and updated by `RefreshTlasAfterGpu` so
    /// shader-visible descriptor slots never point to an unbuilt or recycled TLAS.
    descriptor_tlas: RwLock<HashMap<u64, Arc<HostAs>>>,
    /// Cache of decoded title meshlet index buffers, bounded in committed upload bytes.
    /// Skinned dynamic BLAS updates reuse the same immutable meshlet IB every frame.
    decoded_ibs: RwLock<MeshletCache<Arc<DecodedIb>>>,
    /// Cache of scanned `max_idx` for standard (non-meshlet) index buffers so
    /// per-frame dynamic BLAS updates skip `VirtualQuery` + linear CPU scans.
    /// Only a hint for widening `VertexCount`: every build's indices are
    /// clamped on the card against the count given (`clamp_ib`).
    validated_ibs: RwLock<HashMap<(u64, u32, i32), u32>>,
    pool: Mutex<ScratchPool>,
    /// BLAS requests past the frame's budget (#3706). Lock order:
    /// `blas_table`, this, `as_map`.
    queue: Mutex<BlasQueue>,
    /// The BLAS budget's LRU (#3706). Lock order: `blas_table`, `queue`,
    /// this, `as_map`.
    lru: Mutex<BlasLru>,
    /// Readback buffers for the TLASes' marks ([`Feedback`]).
    readbacks: Mutex<LeasePool<ID3D12Resource>>,
    /// The BLAS budget in bytes and the frame it was looked at.
    blas_budget: Mutex<(u64, u64)>,
}

// SAFETY: D3D12 devices, roots, PSOs and synchronized maps are free-threaded.
unsafe impl Send for HwRtManager {}
// SAFETY: as above.
unsafe impl Sync for HwRtManager {}

static STATS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
// 0: blas_builds, 1: blas_refits, 2: tlas_builds, 3: rehydrates, 4: copies,
// 5: evictions, 6: tlas_hits, 7: tlas_misses, 8: decoded_quant24_vbs,
// 9: decoded_meshlet_ibs, 10: blas_update_fallbacks, 11: blas_waves,
// 12: blas_prep_us, 13: tlas_prep_us,
// (ours) 14: bytes of host structures alive, 15: bytes decoded (quant24
// vertices, meshlet indices)

/// What the builds were given since the start (#3706): 0 index buffers
/// clamped on the card, 1 vertex buffers sanitised on the card, 2 geometries
/// given inactive in their place, 3 geometries whose `VertexCount` stays
/// below an index the CPU saw (those triangles degenerate), 4 pieces of
/// scratch/instance/copy memory made, 5 their bytes.
static SANITY: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Compute programs with traversal loops, as their translations come (from
/// the translator or the shader cache): all lifted, some, none.
static PROGRAMS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Their dispatches since the last report line: all lifted, some, none.
static DISPATCHES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// 0: every loop lifted, 1: some, 2: none; `None` without loops.
fn lift_class(q: &victory_shader::emit::RayQueries) -> Option<usize> {
    let (found, lifted) = (q.found(), q.lifted());
    (found > 0).then_some(if lifted == found { 0 } else if lifted > 0 { 1 } else { 2 })
}

/// A compute program's translation is there (`crate::pipeline`): one line
/// for one with traversal loops, how many of them run on the card's ray
/// tracing hardware and why the first that does not.
pub(crate) fn note_program(container: &[u8], q: &victory_shader::emit::RayQueries) {
    if !requested() {
        return;
    }
    let Some(class) = lift_class(q) else { return };
    PROGRAMS[class].fetch_add(1, Ordering::Relaxed);
    let digest = blake3::hash(container);
    let key = u32::from_le_bytes(digest.as_bytes()[..4].try_into().unwrap_or([0; 4]));
    tracing::info!(
        program = format_args!("{key:08x}"),
        "ray queries lifted {} of {} (bvh64 {}/{}, bvh32 {}/{}), fell back: {}",
        q.lifted(),
        q.found(),
        q.lifted[0],
        q.found[0],
        q.lifted[1],
        q.found[1],
        q.why.as_deref().unwrap_or("none")
    );
}

/// A dispatch of a compute program ([`note_program`]).
pub(crate) fn note_dispatch(q: &victory_shader::emit::RayQueries) {
    if let Some(class) = lift_class(q) {
        DISPATCHES[class].fetch_add(1, Ordering::Relaxed);
    }
}

/// The lines of the log every five seconds, over `frames` frames.
pub(crate) fn report_line(frames: f64) {
    if !requested() {
        return;
    }
    let [whole, partly, none] = PROGRAMS.each_ref().map(|c| c.load(Ordering::Relaxed));
    let [dw, dp, dn] = DISPATCHES.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    tracing::info!(
        "ray queries: lifted shaders {whole}, partly {partly}, fell back {none} (software); per frame \
         {dw:.1} dispatches all lifted, {dp:.1} partly, {dn:.1} none"
    );
    let Some(mgr) = manager() else {
        tracing::info!("hardware RT: no DXR 1.1 manager (the card lacks tier 1.1, or it failed to start)");
        return;
    };
    let (blas, tlas) = {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        map.values().fold((0u32, 0u32), |(b, t), e| if e.kind == AsKind::Blas { (b + 1, t) } else { (b, t + 1) })
    };
    let s = |i: usize| STATS[i].load(Ordering::Relaxed);
    tracing::info!(
        "hardware RT: BLAS live {blas} (built {}, refit {}, refit->rebuild {}, rehydrated {}), TLAS live {tlas} \
         (builds {}), TLAS asked {} found / {} misses (console TLAS with no host one), copies {}, evicted {}, \
         quant24 VB {} / meshlet IB {} decoded ({} MB), BLAS prep {} ms, TLAS prep {} ms, AS memory {} MB",
        s(0),
        s(1),
        s(10),
        s(3),
        s(2),
        s(6),
        s(7),
        s(4),
        s(5),
        s(8),
        s(9),
        s(15) >> 20,
        s(12) / 1000,
        s(13) / 1000,
        s(14) >> 20,
    );
    let z = |i: usize| SANITY[i].load(Ordering::Relaxed);
    let spare = mgr.leases.lock().unwrap_or_else(|e| e.into_inner()).free_bytes;
    let upload_spare = mgr.upload_leases.lock().unwrap_or_else(|e| e.into_inner()).free_bytes;
    tracing::info!(
        "hardware RT inputs: index buffers clamped on the card {}, vertex buffers sanitised {}, geometries \
         given inactive in their place {}, with indices past their vertex count {}; build memory pieces made {} \
         ({} MB), spare {} MB; upload leases {} hits / {} made ({} MB), spare {} MB",
        z(0),
        z(1),
        z(2),
        z(3),
        z(4),
        z(5) >> 20,
        spare >> 20,
        UPLOAD_LEASE_STATS[0].load(Ordering::Relaxed),
        UPLOAD_LEASE_STATS[1].load(Ordering::Relaxed),
        UPLOAD_LEASE_STATS[2].load(Ordering::Relaxed) >> 20,
        upload_spare >> 20,
    );
    let (meshlets, meshlet_bytes) = {
        let cache = mgr.decoded_ibs.read().unwrap_or_else(|e| e.into_inner());
        (cache.entries.len(), cache.bytes)
    };
    tracing::info!(
        "hardware RT meshlet index cache: {meshlets} buffers, {} MB kept of {} MB; {} misses since the start, {} ms on them",
        meshlet_bytes >> 20,
        MESHLET_CACHE_BYTES >> 20,
        MESHLET_MISSES[0].load(Ordering::Relaxed),
        MESHLET_MISSES[1].load(Ordering::Relaxed) / 1000,
    );
    blas_heap_line();
    tracing::info!(
        "hardware RT decoded meshlet index blocks: {} entries written, {} blocks of {} MB ({} MB in use)",
        ARENA_STATS[0].load(Ordering::Relaxed),
        ARENA_STATS[1].load(Ordering::Relaxed),
        ARENA_BLOCK_BYTES >> 20,
        (ARENA_STATS[2].load(Ordering::Relaxed) * ARENA_UNIT) >> 20,
    );
    let p = |i: usize| PREP_US[i].load(Ordering::Relaxed) / 1000;
    tracing::info!(
        "hardware RT BLAS prep split (ms since the start): geometries prepared {} (of it quant24 vertices decoded {},          rehydrate meshlet indices decoded {}), batches flushed {}",
        p(0),
        p(1),
        p(2),
        p(3),
    );
    let waiting = mgr.queue.lock().unwrap_or_else(|e| e.into_inner()).waiting.len();
    // The card's count of instances masked for a BLAS not built yet, as of
    // its last copy back (every TLAS build).
    let masked_total = {
        let pool = mgr.pool.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: persistently mapped 256-byte readback buffer.
        pool.stats_rb.as_ref().map_or(0, |&(_, ptr)| u64::from(unsafe { ptr.add(4).read_volatile() }))
    };
    let masked = masked_total.saturating_sub(BUDGET[9].swap(masked_total, Ordering::Relaxed));
    let b = |i: usize| BUDGET[i].load(Ordering::Relaxed);
    let most = |i: usize| BUDGET[i].swap(0, Ordering::Relaxed);
    let caps = active_caps();
    tracing::info!(
        "hardware RT budget (per frame {} builds+rehydrates / {} MB inputs, {} refits): \
         deferred builds {}, rehydrates {}, refits {}; per frame at most {} given, {} deferred; at most {} waiting, \
         {waiting} now; frames with a backlog {}; chunks {}; past the budget (postbuild/copy) {}; instances masked \
         for a BLAS not built yet {masked}",
        caps.builds,
        caps.bytes >> 20,
        caps.refits,
        b(0),
        b(1),
        b(2),
        most(6),
        most(7),
        most(8),
        b(3),
        b(4),
        b(5),
    );
    // The BLAS budget (#3706): live in the lookup table (each structure
    // once), pinned (out of it, still held by a TLAS or a list in flight),
    // freed only past the last fence that could see them.
    let (live_n, live_bytes) = {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        let mut seen = std::collections::HashSet::new();
        map.values()
            .filter(|e| e.kind == AsKind::Blas && seen.insert(Arc::as_ptr(e) as usize))
            .fold((0u64, 0u64), |(n, b), e| (n + 1, b + e.vram_bytes()))
    };
    let alive = LEDGER.alive.load(Ordering::Relaxed);
    let (evicted_now, kept) = {
        let lru = mgr.lru.lock().unwrap_or_else(|e| e.into_inner());
        (lru.evicted.len(), lru.recipes.len())
    };
    let l = |i: usize| LRU[i].load(Ordering::Relaxed);
    tracing::info!(
        "hardware RT BLAS memory: budget {} MB, live {} MB ({live_n} BLAS), pinned {} MB; evicted {} ({} MB), {evicted_now}          evicted now, named again {}, rebuilt after eviction {}; bytes freed past their fence {} MB (of them evicted {} MB);          requests kept {kept}; TLAS marks read {}, lost {}",
        l(4) >> 20,
        live_bytes >> 20,
        alive.saturating_sub(live_bytes) >> 20,
        l(0),
        l(1) >> 20,
        l(3),
        l(2),
        LEDGER.freed.load(Ordering::Relaxed) >> 20,
        LEDGER.freed_evicted.load(Ordering::Relaxed) >> 20,
        l(5),
        l(6),
    );
    if perf_on() {
        let pf = |i: usize| PERF_STATS[i].load(Ordering::Relaxed);
        tracing::info!(
            "hardware RT perf (VICTORY_HW_RT_PERF=1): BLAS suballoc {} hits, {} blocks of {} MB ({} MB in use); \
             barriers elided {}, sanitize RS/PSO binds skipped {}, quant24 SIMD verts {}, \
             spurious table bumps skipped {}, dyn LRU clones skipped {}, lease 2x hits {}, idle lease trimmed {} MB",
            pf(0),
            pf(1),
            BLAS_POOL_BLOCK_BYTES >> 20,
            (pf(2) * BLAS_POOL_UNIT) >> 20,
            pf(3),
            pf(4),
            pf(5),
            pf(6),
            pf(7),
            pf(8),
            pf(9) >> 20,
        );
    }
}

fn create_default_buffer(
    device: &ID3D12Device,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let mut res: Option<ID3D12Resource> = None;
    let width = bytes.max(256).next_multiple_of(256);
    // SAFETY: plain committed default buffer creation.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            },
            state,
            None,
            &mut res,
        )?;
    }
    let res = res.ok_or_else(windows::core::Error::empty)?;
    Ok(res)
}

// ---------------------------------------------------------------------------
// BLAS buffers placed in shared heaps (VICTORY_HW_RT_BLAS_HEAPS)
// ---------------------------------------------------------------------------
//
// Every BLAS had a committed buffer of its own. On an RTX 5090 (driver
// 621.14, 2026-12-03) `CreateCommittedResource` of a 64 KB-4 MB default
// buffer took 225-310 us and its release 135-160 us; a placed buffer in a
// heap made beforehand 2.6 us and 0.6 us. Driving in hardware RT makes
// BLASes all the time (an 8-minute run: 39,686 built, 13,747 rehydrated,
// some 8 GB of structures made and let go), each made on the thread that
// records the list: the frames fell to 12-15 fps while driving, 124 standing.
//
// A BLAS up to [`BLAS_HEAP_LARGEST`] now takes a run of 64 KiB units in one
// of these heaps. Its units are given back when the D3D12 object itself goes
// (the [`SlotReturn`] object kept as its private data is released by the
// runtime then), so every holder a committed buffer had (lists keeping it,
// retirements past their fences, TLASes naming it) holds the memory just as
// long. Heaps are kept for the rest of the run. `VICTORY_HW_RT_BLAS_HEAPS=0`:
// committed buffers, as before.

/// One shared heap's size.
const BLAS_HEAP_BYTES: u64 = 64 << 20;
/// Its unit: a placed buffer's alignment.
const BLAS_HEAP_UNIT: u64 = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;
/// Units in one heap.
const BLAS_HEAP_UNITS: usize = (BLAS_HEAP_BYTES / BLAS_HEAP_UNIT) as usize;
/// A BLAS larger than this keeps a committed buffer.
const BLAS_HEAP_LARGEST: u64 = 16 << 20;

/// Placed BLAS buffers since the start: 0 placed, 1 committed (too large, or
/// the switch off, or a heap could not be made), 2 heaps made, 3 microseconds
/// spent making BLAS buffers (both kinds), 4 units in use now.
static BLAS_HEAP_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The first free run of `units` in a heap's bitmap (bit set: in use).
fn first_free_run(used: &[u64], units: usize) -> Option<usize> {
    if units == 0 {
        return Some(0);
    }
    if units == 1 {
        for (wi, &word) in used.iter().enumerate() {
            if word != u64::MAX {
                return Some(wi * 64 + (!word).trailing_zeros() as usize);
            }
        }
        return None;
    }
    let total = used.len() * 64;
    let mut run = 0usize;
    let mut i = 0usize;
    while i < total {
        let word = used[i / 64];
        if i.is_multiple_of(64) && word == u64::MAX {
            run = 0;
            i += 64;
            continue;
        }
        if i.is_multiple_of(64) && word == 0 {
            // The whole word is free: the run that began `run` units back
            // completes inside it if it needs 64 more or fewer.
            if run + 64 >= units {
                return Some(i - run);
            }
            run += 64;
            i += 64;
            continue;
        }
        if word & (1 << (i % 64)) == 0 {
            run += 1;
            if run == units {
                return Some(i + 1 - units);
            }
        } else {
            run = 0;
        }
        i += 1;
    }
    None
}

fn mark_units(used: &mut [u64], start: usize, units: usize, on: bool) {
    for u in start..start + units {
        let bit = 1u64 << (u % 64);
        if on {
            used[u / 64] |= bit;
        } else {
            used[u / 64] &= !bit;
        }
    }
}

struct BlasHeap {
    heap: ID3D12Heap,
    /// Bit set: the unit is in use. With the free units' count.
    used: Mutex<([u64; BLAS_HEAP_UNITS / 64], usize)>,
}

// SAFETY: D3D12 heaps are free-threaded; the bitmap is under its mutex.
unsafe impl Send for BlasHeap {}
// SAFETY: as above.
unsafe impl Sync for BlasHeap {}

fn blas_heaps() -> &'static Mutex<Vec<Arc<BlasHeap>>> {
    static HEAPS: OnceLock<Mutex<Vec<Arc<BlasHeap>>>> = OnceLock::new();
    HEAPS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Gives a placed BLAS buffer's units back when the runtime releases it
/// (kept as the buffer's private data: released when the object goes).
struct SlotReturn {
    heap: Arc<BlasHeap>,
    start: usize,
    units: usize,
}

static BLAS_HEAPS_EMPTY_DIRTY: AtomicBool = AtomicBool::new(false);

impl Drop for SlotReturn {
    fn drop(&mut self) {
        let mut used = self.heap.used.lock().unwrap_or_else(|e| e.into_inner());
        mark_units(&mut used.0, self.start, self.units, false);
        used.1 += self.units;
        if used.1 == BLAS_HEAP_UNITS {
            BLAS_HEAPS_EMPTY_DIRTY.store(true, Ordering::Release);
        }
        BLAS_HEAP_STATS[4].fetch_sub(self.units as u64, Ordering::Relaxed);
    }
}

/// A [`SlotReturn`] as a plain COM object (`IUnknown` only, written out so
/// that this crate needs no `windows-core` of its own: a new dependency
/// would change `Cargo.lock`, which is hashed into every shader cache).
#[repr(C)]
struct SlotReturnCom {
    vtable: *const windows::core::IUnknown_Vtbl,
    refs: std::sync::atomic::AtomicU32,
    slot: SlotReturn,
}

static SLOT_RETURN_VTABLE: windows::core::IUnknown_Vtbl = windows::core::IUnknown_Vtbl {
    QueryInterface: slot_return_query,
    AddRef: slot_return_add_ref,
    Release: slot_return_release,
};

unsafe extern "system" fn slot_return_query(
    this: *mut std::ffi::c_void,
    iid: *const windows::core::GUID,
    out: *mut *mut std::ffi::c_void,
) -> windows::core::HRESULT {
    if out.is_null() {
        return windows::core::HRESULT(0x8000_4003_u32 as i32); // E_POINTER
    }
    // SAFETY: the runtime passes a valid IID and out pointer.
    unsafe {
        if !iid.is_null() && *iid == <windows::core::IUnknown as Interface>::IID {
            slot_return_add_ref(this);
            *out = this;
            windows::core::HRESULT(0)
        } else {
            *out = std::ptr::null_mut();
            windows::core::HRESULT(0x8000_4002_u32 as i32) // E_NOINTERFACE
        }
    }
}

unsafe extern "system" fn slot_return_add_ref(this: *mut std::ffi::c_void) -> u32 {
    // SAFETY: `this` is a live `SlotReturnCom` (one of ours).
    let com = unsafe { &*this.cast::<SlotReturnCom>() };
    com.refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn slot_return_release(this: *mut std::ffi::c_void) -> u32 {
    // SAFETY: `this` is a live `SlotReturnCom` (one of ours).
    let left = unsafe { &*this.cast::<SlotReturnCom>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference: made by `Box::into_raw` in `slot_return`.
        drop(unsafe { Box::from_raw(this.cast::<SlotReturnCom>()) });
    }
    left
}

/// `slot` as an `IUnknown` holding the only reference.
fn slot_return(slot: SlotReturn) -> windows::core::IUnknown {
    let com = Box::into_raw(Box::new(SlotReturnCom {
        vtable: &SLOT_RETURN_VTABLE,
        refs: std::sync::atomic::AtomicU32::new(1),
        slot,
    }));
    // SAFETY: a COM object with one reference, which the `IUnknown` takes.
    unsafe { windows::core::IUnknown::from_raw(com.cast()) }
}

/// The private data GUID under which a placed BLAS buffer keeps its
/// [`SlotReturn`].
const SLOT_RETURN_GUID: windows::core::GUID = windows::core::GUID::from_u128(0x6d61_7262_4c41_5348_6561_7053_6c6f_7431);

/// A run of `units` in one of the heaps, a new heap made if none has one.
fn take_units(device: &ID3D12Device, units: usize) -> Option<(Arc<BlasHeap>, usize)> {
    let unlocked = heap_unlock_on();
    let mut heaps_guard = Some(blas_heaps().lock().unwrap_or_else(|e| e.into_inner()));
    if let Some(heaps) = heaps_guard.as_ref() {
        // The newest first: the older ones are the more crowded.
        for heap in heaps.iter().rev() {
            let mut used = heap.used.lock().unwrap_or_else(|e| e.into_inner());
            if used.1 < units {
                continue;
            }
            if let Some(start) = first_free_run(&used.0, units) {
                mark_units(&mut used.0, start, units, true);
                used.1 -= units;
                return Some((heap.clone(), start));
            }
        }
    }
    if unlocked {
        // Release `blas_heaps()` before synchronous 64 MiB `CreateHeap` so
        // other `victory-list-*` threads do not stall behind WDDM paging.
        heaps_guard.take();
    }
    let mut made: Option<ID3D12Heap> = None;
    // SAFETY: plain heap creation.
    unsafe {
        device.CreateHeap(
            &D3D12_HEAP_DESC {
                SizeInBytes: BLAS_HEAP_BYTES,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            },
            &mut made,
        )
    }
    .ok()?;
    let heap = made?;
    BLAS_HEAP_STATS[2].fetch_add(1, Ordering::Relaxed);
    let mut used = ([0u64; BLAS_HEAP_UNITS / 64], BLAS_HEAP_UNITS - units);
    mark_units(&mut used.0, 0, units, true);
    let heap = Arc::new(BlasHeap { heap, used: Mutex::new(used) });
    if let Some(mut heaps) = heaps_guard {
        heaps.push(heap.clone());
    } else {
        blas_heaps().lock().unwrap_or_else(|e| e.into_inner()).push(heap.clone());
    }
    Some((heap, 0))
}

/// Reclaims completely empty 64 MiB BLAS heaps (keeping at most 1 spare empty
/// heap to avoid steady-state churn) and retires them asynchronously via
/// `victory-bury` so empty heaps do not pin VRAM across city drives.
fn reclaim_empty_blas_heaps() {
    if !heap_unlock_on() {
        return;
    }
    let mut retired: Vec<Arc<BlasHeap>> = Vec::new();
    {
        let mut heaps = blas_heaps().lock().unwrap_or_else(|e| e.into_inner());
        let mut kept_empty = false;
        heaps.retain(|h| {
            let used = h.used.lock().unwrap_or_else(|e| e.into_inner());
            if used.1 == BLAS_HEAP_UNITS {
                if !kept_empty {
                    kept_empty = true;
                    true
                } else {
                    retired.push(h.clone());
                    false
                }
            } else {
                true
            }
        });
    }
    if !retired.is_empty() {
        retire(retired);
    }
}

/// A BLAS buffer of `bytes`: placed in a shared heap when it fits one and
/// the switch is on, else committed ([`create_default_buffer`]).
fn create_blas_buffer(device: &ID3D12Device, bytes: u64) -> windows::core::Result<ID3D12Resource> {
    let started = std::time::Instant::now();
    let width = bytes.max(256).next_multiple_of(256);
    let placed = if width <= BLAS_HEAP_LARGEST && crate::toggled!("VICTORY_HW_RT_BLAS_HEAPS") {
        place_blas_buffer(device, width)
    } else {
        None
    };
    let res = match placed {
        Some(res) => {
            BLAS_HEAP_STATS[0].fetch_add(1, Ordering::Relaxed);
            Ok(res)
        }
        None => {
            BLAS_HEAP_STATS[1].fetch_add(1, Ordering::Relaxed);
            create_default_buffer(
                device,
                width,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            )
        }
    };
    BLAS_HEAP_STATS[3].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    res
}

fn place_blas_buffer(device: &ID3D12Device, width: u64) -> Option<ID3D12Resource> {
    let units = width.div_ceil(BLAS_HEAP_UNIT) as usize;
    let (heap, start) = take_units(device, units)?;
    // From here on the units go back when `ret` (or the buffer holding it) goes.
    BLAS_HEAP_STATS[4].fetch_add(units as u64, Ordering::Relaxed);
    let ret = slot_return(SlotReturn { heap: heap.clone(), start, units });
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: a buffer placed at a 64 KiB-aligned offset inside the heap
    // (`start + units <= BLAS_HEAP_UNITS`), in units no other live buffer has.
    unsafe {
        device.CreatePlacedResource(
            &heap.heap,
            start as u64 * BLAS_HEAP_UNIT,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            None,
            &mut res,
        )
    }
    .ok()?;
    let res = res?;
    // SAFETY: a plain call on a live object; the runtime holds `ret` until
    // the buffer goes, then releases it (its units go back).
    unsafe { res.SetPrivateDataInterface(&SLOT_RETURN_GUID, &ret) }.ok()?;
    Some(res)
}

// ---------------------------------------------------------------------------
// Sub-allocated BLAS pool buffers (VICTORY_HW_RT_PERF=1)
// ---------------------------------------------------------------------------
//
// Placed BLAS buffers in 64 MiB heaps still require 64 KiB placement alignment
// (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`), wasting 50-95% of VRAM for
// typical 2-32 KiB BLASes (~350-650 MiB across 10k-15k live BLASes) and
// creating one COM `ID3D12Resource` per BLAS. D3D12 DXR 1.1 permits multiple
// BLASes at 256-byte alignment (`D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT`)
// inside a shared `RAYTRACING_ACCELERATION_STRUCTURE` buffer. Under
// `VICTORY_HW_RT_PERF=1`, BLASes <= 2 MiB sub-allocate in 2 KiB units inside
// 16 MiB shared buffers; units return only when the last `Arc<BlasMemory>`
// holder drops past all GPU fences, and empty blocks reclaim automatically.

const BLAS_POOL_BLOCK_BYTES: u64 = 16 << 20;
const BLAS_POOL_UNIT: u64 = 2 << 10;
const _: () = assert!(BLAS_POOL_UNIT.is_multiple_of(256));
const BLAS_POOL_UNITS: usize = (BLAS_POOL_BLOCK_BYTES / BLAS_POOL_UNIT) as usize;
const BLAS_POOL_LARGEST: u64 = 2 << 20;

static BLAS_POOLS_EMPTY_DIRTY: AtomicBool = AtomicBool::new(false);

struct BlasPoolBlock {
    buffer: ID3D12Resource,
    gpu_va: u64,
    /// Bit set: 2 KiB unit is in use. With the free units' count.
    used: Mutex<([u64; BLAS_POOL_UNITS / 64], usize)>,
}

// SAFETY: D3D12 resources are free-threaded; each sub-allocated 2 KiB unit range
// is owned exclusively by one `BlasPoolSlot` until retired past all GPU fences.
unsafe impl Send for BlasPoolBlock {}
// SAFETY: as above.
unsafe impl Sync for BlasPoolBlock {}

struct BlasPoolSlot {
    block: Arc<BlasPoolBlock>,
    start: usize,
    units: usize,
}

impl Drop for BlasPoolSlot {
    fn drop(&mut self) {
        let mut used = self.block.used.lock().unwrap_or_else(|e| e.into_inner());
        mark_units(&mut used.0, self.start, self.units, false);
        used.1 += self.units;
        if used.1 == BLAS_POOL_UNITS {
            BLAS_POOLS_EMPTY_DIRTY.store(true, Ordering::Release);
        }
        PERF_STATS[2].fetch_sub(self.units as u64, Ordering::Relaxed);
    }
}

fn blas_pool_blocks() -> &'static Mutex<Vec<Arc<BlasPoolBlock>>> {
    static BLOCKS: OnceLock<Mutex<Vec<Arc<BlasPoolBlock>>>> = OnceLock::new();
    BLOCKS.get_or_init(|| Mutex::new(Vec::new()))
}

fn make_blas_pool_block(device: &ID3D12Device) -> Option<BlasPoolBlock> {
    let buffer = create_default_buffer(
        device,
        BLAS_POOL_BLOCK_BYTES,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
    )
    .ok()?;
    name(&buffer, || "hwrt suballocated BLAS pool block".to_owned());
    // SAFETY: live resource.
    let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
    Some(BlasPoolBlock {
        buffer,
        gpu_va,
        used: Mutex::new(([0u64; BLAS_POOL_UNITS / 64], BLAS_POOL_UNITS)),
    })
}

/// Sub-allocates `width` bytes (<= `BLAS_POOL_LARGEST`) at 2 KiB granularity
/// inside a shared 16 MiB `RAYTRACING_ACCELERATION_STRUCTURE` buffer.
/// Returns `(buffer, gpu_va, charged_bytes, slot)`.
fn alloc_blas_suballoc(
    device: &ID3D12Device,
    width: u64,
) -> Option<(ID3D12Resource, u64, u64, BlasPoolSlot)> {
    let units = width.max(256).div_ceil(BLAS_POOL_UNIT) as usize;
    if units == 0 || units > BLAS_POOL_UNITS {
        return None;
    }
    let started = std::time::Instant::now();
    let mut blocks_guard = Some(blas_pool_blocks().lock().unwrap_or_else(|e| e.into_inner()));
    let mut found = None;
    if let Some(blocks) = blocks_guard.as_ref() {
        // Pack oldest-first so temporary burst blocks drain completely and reclaim.
        for block in blocks.iter() {
            let mut used = block.used.lock().unwrap_or_else(|e| e.into_inner());
            if used.1 < units {
                continue;
            }
            if let Some(start) = first_free_run(&used.0, units) {
                mark_units(&mut used.0, start, units, true);
                used.1 -= units;
                found = Some((block.clone(), start));
                break;
            }
        }
    }
    let (block, start) = match found {
        Some(f) => f,
        None => {
            // Create the new 16 MiB DEFAULT buffer outside the global mutex.
            blocks_guard.take();
            let block = Arc::new(make_blas_pool_block(device)?);
            {
                let mut used = block.used.lock().unwrap_or_else(|e| e.into_inner());
                mark_units(&mut used.0, 0, units, true);
                used.1 -= units;
            }
            blas_pool_blocks().lock().unwrap_or_else(|e| e.into_inner()).push(block.clone());
            PERF_STATS[1].fetch_add(1, Ordering::Relaxed);
            (block, 0)
        }
    };
    drop(blocks_guard);
    PERF_STATS[0].fetch_add(1, Ordering::Relaxed);
    PERF_STATS[2].fetch_add(units as u64, Ordering::Relaxed);
    BLAS_HEAP_STATS[3].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    let offset = start as u64 * BLAS_POOL_UNIT;
    let charged = units as u64 * BLAS_POOL_UNIT;
    let buffer = block.buffer.clone();
    let gpu_va = block.gpu_va + offset;
    Some((buffer, gpu_va, charged, BlasPoolSlot { block, start, units }))
}

/// Reclaims completely empty 16 MiB BLAS sub-allocation blocks (keeping at most
/// 1 spare empty block) asynchronously via `retire`.
fn reclaim_empty_blas_pool_blocks() {
    let mut retired: Vec<Arc<BlasPoolBlock>> = Vec::new();
    {
        let mut blocks = blas_pool_blocks().lock().unwrap_or_else(|e| e.into_inner());
        let mut kept_empty = false;
        blocks.retain(|b| {
            let used = b.used.lock().unwrap_or_else(|e| e.into_inner());
            if used.1 == BLAS_POOL_UNITS {
                if !kept_empty {
                    kept_empty = true;
                    true
                } else {
                    retired.push(b.clone());
                    false
                }
            } else {
                true
            }
        });
    }
    if !retired.is_empty() {
        retire(retired);
    }
}

/// Checks post-retirement empty-block dirty flags (set asynchronously when
/// `victory-bury` drops retired BLAS/arena slots) and reclaims excess empty
/// VRAM/upload blocks without blocking hot allocations.
fn reclaim_empty_if_dirty() {
    if BLAS_POOLS_EMPTY_DIRTY.swap(false, Ordering::AcqRel) {
        reclaim_empty_blas_pool_blocks();
    }
    if BLAS_HEAPS_EMPTY_DIRTY.swap(false, Ordering::AcqRel) {
        reclaim_empty_blas_heaps();
    }
    if ARENA_EMPTY_DIRTY.swap(false, Ordering::AcqRel) {
        reclaim_empty_arena_blocks();
    }
}

// ---------------------------------------------------------------------------
// Decoded meshlet indices in shared upload blocks (VICTORY_HW_RT_MESHLET_ARENA)
// ---------------------------------------------------------------------------
//
// The meshlet index cache gave each decoded index buffer (the cars' and
// people's BLASes, rebuilt every frame) a committed UPLOAD buffer of its own,
// charged a whole 64 KiB placement unit however small: its 256 MB held some
// 4,000, and driving through traffic missed 13,586 times in 42 s at ~350 us
// each (RTX 5090, 2026-12-03: 4.7 s of 7.9 s of BLAS prep). They are now
// written into 32 MB persistently mapped upload blocks in 4 KiB units,
// charged what they take; a unit is reused only after the entry's retirement
// (past the submissions that may read it, as the committed buffers were).
// `VICTORY_HW_RT_MESHLET_ARENA=0`: committed buffers, as before.

const ARENA_BLOCK_BYTES: u64 = 32 << 20;
const ARENA_UNIT: u64 = 4 << 10;
const ARENA_UNITS: usize = (ARENA_BLOCK_BYTES / ARENA_UNIT) as usize;
/// A decoded buffer larger than this keeps a committed buffer.
const ARENA_LARGEST: u64 = 2 << 20;

/// 0 entries written into blocks, 1 blocks made, 2 units in use now.
static ARENA_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

struct ArenaBlock {
    buffer: ID3D12Resource,
    gpu_va: u64,
    cpu: *mut u8,
    /// Bit set: the unit is in use. With the free units' count.
    used: Mutex<([u64; ARENA_UNITS / 64], usize)>,
}

// SAFETY: a D3D12 resource and its persistent mapping; the units written
// through `cpu` are each one entry's alone ([`ArenaSlot`]).
unsafe impl Send for ArenaBlock {}
// SAFETY: as above.
unsafe impl Sync for ArenaBlock {}

/// An entry's units in a block: given back when it is dropped (by the
/// retirement of the entry that held it, past the submissions that may read it).
struct ArenaSlot {
    block: Arc<ArenaBlock>,
    start: usize,
    units: usize,
}

static ARENA_EMPTY_DIRTY: AtomicBool = AtomicBool::new(false);

impl Drop for ArenaSlot {
    fn drop(&mut self) {
        let mut used = self.block.used.lock().unwrap_or_else(|e| e.into_inner());
        mark_units(&mut used.0, self.start, self.units, false);
        used.1 += self.units;
        if used.1 == ARENA_UNITS {
            ARENA_EMPTY_DIRTY.store(true, Ordering::Release);
        }
        ARENA_STATS[2].fetch_sub(self.units as u64, Ordering::Relaxed);
    }
}

fn arena_blocks() -> &'static Mutex<Vec<Arc<ArenaBlock>>> {
    static BLOCKS: OnceLock<Mutex<Vec<Arc<ArenaBlock>>>> = OnceLock::new();
    BLOCKS.get_or_init(|| Mutex::new(Vec::new()))
}

/// `bytes` written into a block: the slot, and the GPU address written.
fn arena_write(device: &ID3D12Device, bytes: &[u8]) -> Option<(ArenaSlot, u64)> {
    let units = (bytes.len() as u64).max(1).div_ceil(ARENA_UNIT) as usize;
    let unlocked = heap_unlock_on();
    let slot = {
        let mut blocks_guard = arena_blocks().lock().unwrap_or_else(|e| e.into_inner());
        let mut found = None;
        for block in blocks_guard.iter().rev() {
            let mut used = block.used.lock().unwrap_or_else(|e| e.into_inner());
            if used.1 < units {
                continue;
            }
            if let Some(start) = first_free_run(&used.0, units) {
                mark_units(&mut used.0, start, units, true);
                used.1 -= units;
                found = Some((block.clone(), start));
                break;
            }
        }
        let (block, start) = match found {
            Some(f) => f,
            None => {
                if unlocked {
                    drop(blocks_guard);
                    let block = Arc::new(make_arena_block(device)?);
                    {
                        let mut used = block.used.lock().unwrap_or_else(|e| e.into_inner());
                        mark_units(&mut used.0, 0, units, true);
                        used.1 -= units;
                    }
                    arena_blocks().lock().unwrap_or_else(|e| e.into_inner()).push(block.clone());
                    ARENA_STATS[1].fetch_add(1, Ordering::Relaxed);
                    (block, 0)
                } else {
                    let block = Arc::new(make_arena_block(device)?);
                    {
                        let mut used = block.used.lock().unwrap_or_else(|e| e.into_inner());
                        mark_units(&mut used.0, 0, units, true);
                        used.1 -= units;
                    }
                    blocks_guard.push(block.clone());
                    ARENA_STATS[1].fetch_add(1, Ordering::Relaxed);
                    (block, 0)
                }
            }
        };
        ARENA_STATS[2].fetch_add(units as u64, Ordering::Relaxed);
        ArenaSlot { block, start, units }
    };
    let offset = slot.start as u64 * ARENA_UNIT;
    // SAFETY: `offset + bytes.len()` lies inside the block's mapping, in
    // units this slot alone holds.
    unsafe { copy_upload(slot.block.cpu.add(offset as usize), bytes.as_ptr(), bytes.len()) };
    ARENA_STATS[0].fetch_add(1, Ordering::Relaxed);
    let gpu_va = slot.block.gpu_va + offset;
    Some((slot, gpu_va))
}

/// Reclaims completely empty 32 MiB meshlet arena blocks (keeping at most 1
/// spare block) and retires them asynchronously so host commit does not stay
/// pinned after driving through dense traffic.
fn reclaim_empty_arena_blocks() {
    if !heap_unlock_on() {
        return;
    }
    let mut retired: Vec<Arc<ArenaBlock>> = Vec::new();
    {
        let mut blocks = arena_blocks().lock().unwrap_or_else(|e| e.into_inner());
        let mut kept_empty = false;
        blocks.retain(|b| {
            let used = b.used.lock().unwrap_or_else(|e| e.into_inner());
            if used.1 == ARENA_UNITS {
                if !kept_empty {
                    kept_empty = true;
                    true
                } else {
                    retired.push(b.clone());
                    false
                }
            } else {
                true
            }
        });
    }
    if !retired.is_empty() {
        retire(retired);
    }
}

fn make_arena_block(device: &ID3D12Device) -> Option<ArenaBlock> {
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: plain committed UPLOAD buffer creation, mapped for good.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: ARENA_BLOCK_BYTES,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut res,
            )
            .ok()?;
        let buffer = res?;
        name(&buffer, || "hwrt decoded meshlet index block".to_owned());
        let mut ptr = std::ptr::null_mut();
        buffer.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut ptr)).ok()?;
        let gpu_va = buffer.GetGPUVirtualAddress();
        Some(ArenaBlock {
            buffer,
            gpu_va,
            cpu: ptr.cast(),
            used: Mutex::new(([0u64; ARENA_UNITS / 64], ARENA_UNITS)),
        })
    }
}

/// The line about placed BLAS buffers, with the report.
fn blas_heap_line() {
    let s = |i: usize| BLAS_HEAP_STATS[i].load(Ordering::Relaxed);
    let made = s(0) + s(1);
    tracing::info!(
        "hardware RT BLAS buffers: {} placed in shared heaps, {} committed; {} heaps of {} MB ({} MB in use); \
         making them {} ms in all ({:.1} us each)",
        s(0),
        s(1),
        s(2),
        BLAS_HEAP_BYTES >> 20,
        (s(4) * BLAS_HEAP_UNIT) >> 20,
        s(3) / 1000,
        if made == 0 { 0.0 } else { s(3) as f64 / made as f64 },
    );
}

/// Names one of our structures or their scratch, so that a device-removed
/// page fault (`crate::host::log_removal_context`) says it was inside one.
/// Only with the faulting address kept ([`crate::host::dred_kept`]).
fn name(buffer: &ID3D12Resource, text: impl FnOnce() -> String) {
    if crate::host::dred_kept().0 {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { buffer.SetName(&windows::core::HSTRING::from(text())) };
    }
}

impl HwRtManager {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let device5: ID3D12Device5 = device.cast()?;
        let code = crate::host::compile(REMAP_HLSL, s!("remap"), s!("cs_5_1"))?;
        // SAFETY: compiled shader carries its own root signature.
        let (remap_root, remap_pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
            let pso: ID3D12PipelineState =
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })?;
            (root, pso)
        };
        let clamp_code = crate::host::compile(SANITIZE_HLSL, s!("clamp_ib"), s!("cs_5_1"))?;
        let copy_code = crate::host::compile(SANITIZE_HLSL, s!("copy_vb"), s!("cs_5_1"))?;
        // SAFETY: compiled shaders carrying the same root signature.
        let (sanitize_root, clamp_ib_pso, copy_vb_pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &clamp_code)?;
            let pso = |code: &[u8]| -> windows::core::Result<ID3D12PipelineState> {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
            };
            let clamp = pso(&clamp_code)?;
            let copy = pso(&copy_code)?;
            (root, clamp, copy)
        };
        let (remap_uav, sanitize_uav) = if crate::shadow::skin_order_on() {
            let r_code = crate::host::compile(REMAP_UAV_HLSL, s!("remap"), s!("cs_5_1"))?;
            // SAFETY: compiled shader carries its own root signature.
            let remap_pair = unsafe {
                let root: ID3D12RootSignature = device.CreateRootSignature(0, &r_code)?;
                let pso: ID3D12PipelineState =
                    device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: r_code.as_ptr().cast(),
                            BytecodeLength: r_code.len(),
                        },
                        ..Default::default()
                    })?;
                (root, pso)
            };
            let sc_code = crate::host::compile(SANITIZE_UAV_HLSL, s!("clamp_ib"), s!("cs_5_1"))?;
            let sv_code = crate::host::compile(SANITIZE_UAV_HLSL, s!("copy_vb"), s!("cs_5_1"))?;
            // SAFETY: compiled shaders carrying the same root signature.
            let san_triple = unsafe {
                let root: ID3D12RootSignature = device.CreateRootSignature(0, &sc_code)?;
                let pso = |code: &[u8]| -> windows::core::Result<ID3D12PipelineState> {
                    device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })
                };
                let clamp = pso(&sc_code)?;
                let copy = pso(&sv_code)?;
                (root, clamp, copy)
            };
            (Some(remap_pair), Some(san_triple))
        } else {
            (None, None)
        };
        let inactive = {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain upload buffer creation, filled once through a map.
            unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut res,
                )?;
                let buffer = res.ok_or_else(windows::core::Error::empty)?;
                let mut ptr = std::ptr::null_mut();
                buffer.Map(0, None, Some(&mut ptr))?;
                // NaN everywhere: nine vertex components, then the box.
                std::slice::from_raw_parts_mut(ptr.cast::<u32>(), 64).fill(NAN_BITS);
                buffer.Unmap(0, None);
                buffer
            }
        };

        // Build one valid 0-instance empty TLAS so unbound/missing TLAS slots
        // cleanly miss every ray without page faulting.
        let empty_tlas = Self::build_empty_tlas(device, &device5)?;
        let postbuild = create_default_buffer(
            device,
            4096,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let stats = create_default_buffer(
            device,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let stats_rb = {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain readback buffer creation + persistent map.
            let ok = unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_READBACK,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut res,
                )
            }
            .is_ok();
            if ok && let Some(rb) = res {
                let mut ptr = std::ptr::null_mut();
                // SAFETY: valid readback buffer mapping.
                if unsafe { rb.Map(0, None, Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
                    Some((rb, ptr.cast::<u32>() as *const u32))
                } else {
                    None
                }
            } else {
                None
            }
        };

        tracing::info!(
            tier = raytracing_tier(device).0,
            empty_tlas = format_args!("{:#x}", empty_tlas.gpu_va),
            "hardware DXR 1.1 RT manager initialized (VICTORY_HW_RT=1)"
        );

        Ok(HwRtManager {
            device: device.clone(),
            device5,
            remap_root,
            remap_pso,
            sanitize_root,
            clamp_ib_pso,
            copy_vb_pso,
            remap_uav,
            sanitize_uav,
            inactive,
            leases: Mutex::new(LeasePool::new()),
            upload_leases: Mutex::new(LeasePool::new()),
            tlas_pool: Mutex::new(LeasePool::new()),
            empty_tlas,
            as_map: RwLock::new(HashMap::new()),
            as_map_version: AtomicU64::new(1),
            shown: RwLock::new(HashMap::new()),
            tlas_submit_gen: AtomicU64::new(0),
            shown_tlas: RwLock::new(HashMap::new()),
            descriptor_tlas: RwLock::new(HashMap::new()),
            blas_table: Mutex::new(CachedBlasTable::default()),
            decoded_ibs: RwLock::new(MeshletCache::new(MESHLET_CACHE_BYTES)),
            validated_ibs: RwLock::new(HashMap::new()),
            pool: Mutex::new(ScratchPool {
                postbuild,
                stats,
                stats_rb,
            }),
            queue: Mutex::new(BlasQueue { budget: Budget::new(active_caps()), waiting: Backlog::new() }),
            lru: Mutex::new(BlasLru::new(if evict_safe_on() {
                EVICT_SAFE_KEEP_FRAMES
            } else {
                BLAS_KEEP_FRAMES
            })),
            readbacks: Mutex::new(LeasePool::new()),
            blas_budget: Mutex::new((BLAS_BUDGET_LEAST, u64::MAX)),
        })
    }

    fn build_empty_tlas(
        device: &ID3D12Device,
        device5: &ID3D12Device5,
    ) -> windows::core::Result<Arc<HostAs>> {
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 0,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid inputs and out pointer.
        unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let size = info.ResultDataMaxSizeInBytes.max(256);
        let buffer = create_default_buffer(
            device,
            size,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )?;
        name(&buffer, || "hwrt empty TLAS".to_owned());
        let scratch = create_default_buffer(
            device,
            info.ScratchDataSizeInBytes.max(256),
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        // SAFETY: one-shot build of empty TLAS on a temporary direct queue.
        let gpu_va = unsafe {
            let gpu_va = buffer.GetGPUVirtualAddress();
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList4 =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
            list.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: gpu_va,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            list.Close()?;
            let cl: ID3D12CommandList = list.cast()?;
            queue.ExecuteCommandLists(&[Some(cl)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            queue.Signal(&fence, 1)?;
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
            gpu_va
        };
        STATS[14].fetch_add(size, Ordering::Relaxed);
        Ok(Arc::new(HostAs {
            kind: AsKind::Tlas,
            buffer,
            gpu_va,
            size,
            allow_update: false,
            base_flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0,
            update_scratch: 0,
            geom_keys: Vec::new(),
            num_descs: 0,
            refs: Mutex::new(None),
            memory: None,
            submitted: AtomicBool::new(true),
            recorded_on: AtomicUsize::new(0),
            submit_gen: AtomicU64::new(0),
        }))
    }

    /// A piece of card memory of at least `bytes` (unordered access, as a
    /// build's scratch and the instance remap's output need) that only
    /// `list` uses until it is reset after its last execution
    /// ([`LeasePool`]): its buffer, GPU address, and actual bucket capacity.
    fn lease_with_cap(&self, list: &HostList, bytes: u64) -> Option<(ID3D12Resource, u64, u64)> {
        let bucket = LeasePool::<ID3D12Resource>::bucket(bytes);
        let (actual_bucket, spare) = if perf_on() {
            match self.leases.lock().unwrap_or_else(|e| e.into_inner()).take_perf(bucket) {
                Some((b, buf)) => (b, Some(buf)),
                None => (bucket, None),
            }
        } else {
            (bucket, self.leases.lock().unwrap_or_else(|e| e.into_inner()).take(bucket))
        };
        let buffer = match spare {
            Some(buffer) => buffer,
            None => {
                let made = create_default_buffer(
                    &self.device,
                    actual_bucket,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )
                .ok()?;
                SANITY[4].fetch_add(1, Ordering::Relaxed);
                SANITY[5].fetch_add(actual_bucket, Ordering::Relaxed);
                name(&made, || format!("hwrt scratch/work lease {actual_bucket} bytes"));
                made
            }
        };
        // SAFETY: live resource.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        list.hold(Box::new(Lease { buffer: Some(buffer.clone()), bucket: actual_bucket }));
        Some((buffer, gpu_va, actual_bucket))
    }

    fn lease(&self, list: &HostList, bytes: u64) -> Option<(ID3D12Resource, u64)> {
        self.lease_with_cap(list, bytes).map(|(b, va, _)| (b, va))
    }

    /// A persistently mapped `D3D12_HEAP_TYPE_UPLOAD` buffer of at least `bytes`
    /// (power-of-2 bucketed from [`LEASE_MIN`]) owned exclusively by `list` until
    /// reset after its last execution (`VICTORY_HW_RT_UPLOAD_POOL`). Avoids
    /// `HostList::plane_upload` -> `take_chunk` -> `SPARE` exact-size poisoning
    /// and `writeback_upload_buffer` synchronous `MakeResident` waits.
    fn upload_lease(&self, list: &HostList, bytes: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let bucket = LeasePool::<UploadPiece>::bucket(bytes);
        let (actual_bucket, spare) = if perf_on() {
            match self.upload_leases.lock().unwrap_or_else(|e| e.into_inner()).take_perf(bucket) {
                Some((b, p)) => (b, Some(p)),
                None => (bucket, None),
            }
        } else {
            (bucket, self.upload_leases.lock().unwrap_or_else(|e| e.into_inner()).take(bucket))
        };
        let piece = match spare {
            Some(piece) => {
                UPLOAD_LEASE_STATS[0].fetch_add(1, Ordering::Relaxed);
                piece
            }
            None => {
                let mut res: Option<ID3D12Resource> = None;
                // SAFETY: plain committed UPLOAD buffer creation + persistent map;
                // `D3D12_HEAP_FLAG_NONE` avoids synchronous `MakeResident` waits.
                let piece = unsafe {
                    self.device
                        .CreateCommittedResource(
                            &D3D12_HEAP_PROPERTIES {
                                Type: D3D12_HEAP_TYPE_UPLOAD,
                                ..Default::default()
                            },
                            D3D12_HEAP_FLAG_NONE,
                            &D3D12_RESOURCE_DESC {
                                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                                Width: actual_bucket,
                                Height: 1,
                                DepthOrArraySize: 1,
                                MipLevels: 1,
                                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                                ..Default::default()
                            },
                            D3D12_RESOURCE_STATE_GENERIC_READ,
                            None,
                            &mut res,
                        )
                        .ok()?;
                    let buffer = res?;
                    name(&buffer, || format!("hwrt upload lease {actual_bucket} bytes"));
                    let mut ptr = std::ptr::null_mut();
                    buffer.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut ptr)).ok()?;
                    let gpu_va = buffer.GetGPUVirtualAddress();
                    UploadPiece { buffer, gpu_va, ptr: ptr.cast() }
                };
                UPLOAD_LEASE_STATS[1].fetch_add(1, Ordering::Relaxed);
                UPLOAD_LEASE_STATS[2].fetch_add(actual_bucket, Ordering::Relaxed);
                piece
            }
        };
        let (buffer, gpu_va, ptr) = (piece.buffer.clone(), piece.gpu_va, piece.ptr);
        list.keep(&buffer);
        list.hold(Box::new(UploadLease { piece: Some(piece), bucket: actual_bucket }));
        Some((buffer, gpu_va, ptr))
    }

    /// A readback buffer of at least `bytes` (copy destination) for one
    /// [`Feedback`], which gives it back: its buffer and size.
    fn readback(&self, bytes: u64) -> Option<(ID3D12Resource, u64)> {
        let bucket = LeasePool::<ID3D12Resource>::bucket(bytes);
        if perf_on() {
            if let Some((actual_bucket, buffer)) =
                self.readbacks.lock().unwrap_or_else(|e| e.into_inner()).take_perf(bucket)
            {
                return Some((buffer, actual_bucket));
            }
        } else if let Some(buffer) = self.readbacks.lock().unwrap_or_else(|e| e.into_inner()).take(bucket) {
            return Some((buffer, bucket));
        }
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain readback buffer creation.
        unsafe {
            self.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: bucket,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut res,
            )
        }
        .ok()?;
        res.map(|r| (r, bucket))
    }

    /// The BLAS budget (#3706): [`blas_budget`] of the card's local budget,
    /// looked at every [`BUDGET_LOOK_FRAMES`] frames (120 under `VICTORY_HW_RT_PERF=1`).
    fn blas_budget_now(&self, frame: u64) -> u64 {
        let look = if perf_on() { 120 } else { BUDGET_LOOK_FRAMES };
        let mut b = self.blas_budget.lock().unwrap_or_else(|e| e.into_inner());
        if b.1 == u64::MAX || frame.saturating_sub(b.1) >= look {
            if let Some([local, usage, ..]) = host().and_then(|h| h.video_memory()) {
                LOCAL_VRAM_BUDGET.store(local, Ordering::Relaxed);
                LOCAL_VRAM_USAGE.store(usage, Ordering::Relaxed);
                b.0 = blas_budget(local);
            }
            b.1 = frame;
            LRU[4].store(b.0, Ordering::Relaxed);
        }
        b.0
    }

    /// Per-frame low-overhead VRAM maintenance under `VICTORY_HW_RT_PERF=1`
    /// (called outside `queue.lock()` on frame roll): reclaims post-retirement
    /// empty BLAS/heap/arena blocks and trims cold idle scratch/upload leases
    /// under VRAM pressure without ever evicting active dynamic BLASes.
    fn maintenance_on_frame_roll(&self, frame: u64) {
        reclaim_empty_if_dirty();
        if !frame.is_multiple_of(120) {
            return;
        }
        let _ = self.blas_budget_now(frame);
        let budget = LOCAL_VRAM_BUDGET.load(Ordering::Relaxed);
        let usage = LOCAL_VRAM_USAGE.load(Ordering::Relaxed);
        let pressured = budget > 0 && usage.saturating_mul(100) >= budget.saturating_mul(85);
        let max_idle = if pressured { 120 } else { 600 };
        let (dropped_vram, freed_vram) = self
            .leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .trim_idle(frame, max_idle, 16 << 20);
        if freed_vram > 0 {
            PERF_STATS[9].fetch_add(freed_vram, Ordering::Relaxed);
        }
        for buf in dropped_vram {
            retire_resource(buf);
        }
        let (dropped_up, _) = self
            .upload_leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .trim_idle(frame, max_idle, 16 << 20);
        if !dropped_up.is_empty() {
            retire(dropped_up);
        }
        let (dropped_tlas, freed_tlas) = self
            .tlas_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .trim_idle(frame, max_idle, 8 << 20);
        if freed_tlas > 0 {
            PERF_STATS[9].fetch_add(freed_tlas, Ordering::Relaxed);
        }
        // `tlas_pool` holds only buffers already retired past GPU fences.
        drop(dropped_tlas);
    }

    /// Past the BLAS budget, the least recently named BLASes go from the
    /// lookup table, down to [`BLAS_EVICT_DOWN_TO`] percent of it (#3706).
    /// Their memory stays while a TLAS or a list in flight holds it
    /// ([`BlasMemory`]); named again, they are built again (`blas_work`).
    /// Never one waiting, nor one without a request to build it from.
    fn evict_over_budget(&self, frame: u64, waiting: &std::collections::HashSet<u64>) {
        let budget = self.blas_budget_now(frame);
        let evict_safe = evict_safe_on();
        let tracked_bytes = if evict_safe {
            LEDGER.alive.load(Ordering::Relaxed)
        } else {
            STATS[14].load(Ordering::Relaxed)
        };
        if evict_fast_on() && tracked_bytes <= budget {
            return;
        }
        let (total, live): (u64, Vec<LiveBlas>) = {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let mut by_buffer: HashMap<usize, (bool, LiveBlas)> = HashMap::new();
            for (&key, entry) in map.iter() {
                if entry.kind != AsKind::Blas || key == 0 {
                    continue;
                }
                let slot = by_buffer
                    .entry(Arc::as_ptr(entry) as usize)
                    .or_insert_with(|| (entry.allow_update, LiveBlas { keys: Vec::new(), bytes: entry.vram_bytes() }));
                slot.0 |= entry.allow_update;
                slot.1.keys.push(key);
            }
            let total: u64 = by_buffer.values().map(|(_, b)| b.bytes).sum();
            let evictable: Vec<LiveBlas> = by_buffer
                .into_values()
                .filter(|(is_dynamic, _)| !(evict_safe && *is_dynamic))
                .map(|(_, b)| b)
                .collect();
            (total, evictable)
        };
        if total <= budget {
            return;
        }
        let excess = total - budget / 100 * BLAS_EVICT_DOWN_TO;
        let max_per_frame = if evict_safe { EVICT_SAFE_PER_FRAME } else { BLAS_EVICT_PER_FRAME };
        let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
        let victims = lru.victims(frame, &live, excess, max_per_frame, |k| waiting.contains(&k));
        if victims.is_empty() {
            return;
        }
        let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
        let mut gone = Vec::new();
        let mut victim_keys = Vec::new();
        for i in victims {
            let b = &live[i];
            victim_keys.extend(b.keys.iter().copied());
            let mut bytes = 0;
            for &key in &b.keys {
                if let Some(entry) = map.get(&key)
                    && entry.kind == AsKind::Blas
                {
                    if let Some(m) = &entry.memory {
                        m.evicted.store(true, Ordering::Relaxed);
                    }
                    bytes = entry.vram_bytes();
                    gone.push(map.remove(&key));
                    lru.evict(key);
                    LRU[0].fetch_add(1, Ordering::Relaxed);
                }
            }
            LRU[1].fetch_add(bytes, Ordering::Relaxed);
        }
        drop(map);
        let keys: std::collections::HashSet<u64> = victim_keys.into_iter().collect();
        self.hide(|k| keys.contains(&k));
        drop(lru);
        self.as_map_version.fetch_add(1, Ordering::Release);
        // (Dropped out of the locks: each structure retires past the fences.)
        drop(gone);
        if perf_on() {
            reclaim_empty_blas_pool_blocks();
        }
        reclaim_empty_blas_heaps();
        reclaim_empty_arena_blocks();
    }

    /// `bytes` of [`Work`] (16-byte aligned): a new piece when the one being
    /// filled is full. Its GPU address.
    fn work(&self, list: &HostList, work: &mut Work, bytes: u64) -> Option<u64> {
        let bytes = bytes.next_multiple_of(16);
        if let Some((buffer, va, cap)) = &work.piece
            && work.used + bytes <= *cap
        {
            let (buffer, at) = (buffer.clone(), va + work.used);
            work.used += bytes;
            if !work.touched.iter().any(|b| b.as_raw() == buffer.as_raw()) {
                work.touched.push(buffer);
            }
            return Some(at);
        }
        let size = bytes.max(4 << 20);
        let (buffer, va, cap) = self.lease_with_cap(list, size)?;
        work.piece = Some((buffer.clone(), va, cap));
        work.used = bytes;
        work.touched.push(buffer);
        Some(va)
    }
    /// One of `SANITIZE_HLSL`'s copies: `count` threads from `src` (any
    /// 4-byte aligned card address) to `dst` (16-byte aligned).
    /// When `use_uav` is true and `VICTORY_SKIN_ORDER=1` compiled `sanitize_uav`,
    /// reads `src` via `RWByteAddressBuffer` (`SetComputeRootUnorderedAccessView`)
    /// so the legacy `UAV(NULL)` barrier gives D3D12-spec-valid `UAV -> UAV` sync.
    #[allow(clippy::too_many_arguments)]
    fn sanitize(
        &self,
        list4: &ID3D12GraphicsCommandList4,
        work: &mut Work,
        pso_id: u8,
        use_uav: bool,
        src: u64,
        dst: u64,
        count: u32,
        limit: u32,
        mode: u32,
    ) {
        let uav_pair = use_uav.then(|| self.sanitize_uav.as_ref()).flatten();
        let (effective_pso_id, root, pso, bind_as_uav) = match uav_pair {
            Some((uav_root, clamp_uav, copy_uav)) => {
                if pso_id == 1 {
                    (3u8, uav_root, clamp_uav, true)
                } else {
                    (4u8, uav_root, copy_uav, true)
                }
            }
            None => {
                let pso = if pso_id == 1 { &self.clamp_ib_pso } else { &self.copy_vb_pso };
                (pso_id, &self.sanitize_root, pso, false)
            }
        };
        let perf = perf_on();
        let action = work.barriers.on_sanitize(perf, sanitize_barrier_on(), effective_pso_id);
        if action.emit_global_barrier {
            emit_uav_to_srv_or_build_barrier(list4);
        }
        let params: [u32; 4] = [count, limit, (src & 15) as u32, mode];
        // SAFETY: open list; the source is a shadow kept on the list, the
        // destination a lease it holds; the title's binding is set again
        // after it (`bound`).
        unsafe {
            if action.bind_root_sig {
                list4.SetComputeRootSignature(root);
            } else {
                PERF_STATS[4].fetch_add(1, Ordering::Relaxed);
            }
            if action.bind_pso {
                list4.SetPipelineState(pso);
            } else {
                PERF_STATS[4].fetch_add(1, Ordering::Relaxed);
            }
            list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
            if bind_as_uav {
                list4.SetComputeRootUnorderedAccessView(1, src & !15);
            } else {
                list4.SetComputeRootShaderResourceView(1, src & !15);
            }
            list4.SetComputeRootUnorderedAccessView(2, dst);
            list4.Dispatch(count.div_ceil(64), 1, 1);
        }
    }

    /// A geometry that cannot be given, inactive in its place (NaN vertices
    /// or box), so the geometries after it keep their `GeometryIndex`.
    fn inactive_geometry(&self, triangles: bool, flags: u32) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        SANITY[2].fetch_add(1, Ordering::Relaxed);
        // SAFETY: live resource.
        let at = unsafe { self.inactive.GetGPUVirtualAddress() };
        if triangles {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: 0,
                        IndexFormat: DXGI_FORMAT_UNKNOWN,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        IndexCount: 0,
                        VertexCount: 3,
                        IndexBuffer: 0,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: at, StrideInBytes: 12 },
                    },
                },
            }
        } else {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                        AABBCount: 1,
                        AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: at + 64, StrideInBytes: 24 },
                    },
                },
            }
        }
    }

    /// Whether an existing `HostAs` entry in `as_map` may be overwritten in place:
    /// requires `strong_count == 1` so any copy alias OR in-flight builder/tracer
    /// `HostList` holding `Arc<HostAs>` forces a separate (pooled) buffer.
    #[inline]
    fn can_reuse_as_in_place(kind: AsKind, force_new: bool, fresh_tlas: bool, strong_count: usize) -> bool {
        !force_new && !(kind == AsKind::Tlas && fresh_tlas) && strong_count == 1
    }

    /// Whether `src_entry` is safe to use as `SourceAccelerationStructureData`
    /// for a DXR `PERFORM_UPDATE` BLAS refit on `cur_list`: under
    /// `VICTORY_SKIN_ORDER=1`, rejects unsubmitted `HostAs` entries created by
    /// another `victory-list` worker replaying out of order under `VICTORY_THIN=1`
    /// so refit never reads uninitialized future-frame VRAM.
    #[inline]
    fn can_refit_source(skin_order: bool, submitted: bool, recorded_on: usize, cur_list: usize) -> bool {
        !skin_order || submitted || (recorded_on != 0 && recorded_on == cur_list)
    }

    /// Whether `existing` (a BLAS in `as_map`) may be overwritten in place:
    /// under `VICTORY_SKIN_ORDER=1`, also requires `memory_strong_count == 1`
    /// because `Shown` / `BlasRefs` hold `Arc<BlasMemory>` (not `Arc<HostAs>`),
    /// preventing in-place overwrite while an in-flight TLAS or `RayQuery` pass
    /// is still traversing the BLAS on the GPU.
    #[inline]
    fn can_reuse_blas_in_place(skin_order: bool, host_strong_count: usize, mem_strong_count: Option<usize>) -> bool {
        host_strong_count == 1 && (!skin_order || mem_strong_count.is_none_or(|c| c == 1))
    }

    /// True for dynamic/skinned BLAS builds (`ALLOW_UPDATE` or `PERFORM_UPDATE`)
    /// as distinct from static streaming geometry builds/rehydrates.
    #[inline]
    fn is_dynamic_blas(b: &OwnedBuild) -> bool {
        const DYN: u32 = (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 as u32)
            | (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32);
        !b.is_rehydrate && !b.is_tlas && (b.flags & DYN) != 0
    }

    /// Allocates (or pops from `tlas_pool`) or reuses a `HostAs` buffer for `console_va`.
    /// Never overwrites a buffer shared with a compacted/cloned copy or held by
    /// an in-flight builder/tracer `HostList` (`Arc::strong_count > 1`).
    /// Returns `(entry, allocated_new)` where `allocated_new` is `true` when a
    /// distinct buffer/GPU VA was bound (not reused in place).
    #[allow(clippy::too_many_arguments)]
    fn alloc_or_reuse_as(
        &self,
        console_va: u64,
        kind: AsKind,
        size: u64,
        allow_update: bool,
        base_flags: i32,
        update_scratch: u64,
        geom_keys: Vec<GeomKey>,
        num_descs: u32,
        force_new: bool,
    ) -> Option<(Arc<HostAs>, bool)> {
        let need = size.max(256).next_multiple_of(256);
        let fresh_tlas = kind == AsKind::Tlas && tlas_fresh();
        let skin_order = crate::shadow::skin_order_on();
        if !force_new && !fresh_tlas {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&console_va)
                && existing.kind == kind
                && existing.size >= need
                && (kind == AsKind::Tlas
                    || (existing.allow_update == allow_update
                        && existing.base_flags == base_flags
                        && existing.update_scratch == update_scratch
                        && existing.num_descs == num_descs
                        && existing.geom_keys == geom_keys))
                && Self::can_reuse_as_in_place(kind, force_new, fresh_tlas, Arc::strong_count(existing))
                && (kind != AsKind::Blas
                    || Self::can_reuse_blas_in_place(
                        skin_order,
                        Arc::strong_count(existing),
                        existing.memory.as_ref().map(Arc::strong_count),
                    ))
            {
                return Some((existing.clone(), false));
            }
        }
        // Round TLAS capacity up to a power of two so per-frame instance count
        // fluctuations reuse fixed-size pooled VRAM buffers cleanly.
        let alloc_size = if kind == AsKind::Tlas {
            need.next_power_of_two().max(4 << 20)
        } else {
            need
        };
        let perf = perf_on();
        let (buffer, gpu_va, memory, stat_bytes) = if kind == AsKind::Blas {
            if perf
                && alloc_size <= BLAS_POOL_LARGEST
                && let Some((buffer, gpu_va, charged, slot)) = alloc_blas_suballoc(&self.device, alloc_size)
            {
                (buffer, gpu_va, Some(Arc::new(BlasMemory::with_slot(charged, &LEDGER, slot))), charged)
            } else {
                let buffer = create_blas_buffer(&self.device, alloc_size).ok()?;
                name(&buffer, || format!("hwrt {kind:?} for console {console_va:#x}"));
                // SAFETY: live resource.
                let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
                (buffer, gpu_va, Some(Arc::new(BlasMemory::new(alloc_size, &LEDGER))), alloc_size)
            }
        } else if let Some((buffer, gpu_va)) = self
            .tlas_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take(alloc_size)
        {
            (buffer, gpu_va, None, alloc_size)
        } else {
            let buffer = create_default_buffer(
                &self.device,
                alloc_size,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            )
            .ok()?;
            name(&buffer, || format!("hwrt {kind:?} for console {console_va:#x}"));
            // SAFETY: live resource.
            let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
            (buffer, gpu_va, None, alloc_size)
        };
        STATS[14].fetch_add(stat_bytes, Ordering::Relaxed);
        let entry = Arc::new(HostAs {
            kind,
            buffer,
            gpu_va,
            size: alloc_size,
            allow_update,
            base_flags,
            update_scratch,
            geom_keys,
            num_descs,
            refs: Mutex::new(None),
            memory,
            submitted: AtomicBool::new(false),
            recorded_on: AtomicUsize::new(0),
            submit_gen: AtomicU64::new(0),
        });
        let replaced = {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            map.insert(console_va, entry.clone())
        };
        drop(replaced);
        if kind == AsKind::Blas {
            if perf {
                // `fill_blas_table` reads `mgr.shown` (updated at submit time by
                // `show()`), not `as_map`; skipping the record-time bump avoids
                // wasted 10k-BLAS table rebuilds on `victory-submit`.
                PERF_STATS[6].fetch_add(1, Ordering::Relaxed);
            } else {
                self.as_map_version.fetch_add(1, Ordering::Release);
            }
        }
        Some((entry, true))
    }

    /// Populates `dst_ptr` (write-combined `UPLOAD` buffer of `cap` `[u64; 2]`
    /// slots) with a linear-probing `console_blas_va -> host_blas_va` hash
    /// table. Rebuilds the table in cached CPU RAM only when `as_map_version`
    /// changes, then issues one sequential write-only `memcpy` into WC memory.
    /// The BLASes the table names ([`BlasRefs`]).
    fn fill_blas_table(&self, cap: u32, dst_ptr: *mut [u64; 2]) -> Arc<BlasRefs> {
        let perf = perf_on();
        let ver = self.as_map_version.load(Ordering::Acquire);
        let mut cached = self.blas_table.lock().unwrap_or_else(|e| e.into_inner());
        if cached.version != ver
            || cached.cap != cap
            || cached.entries.len() != cap as usize
            || cached.refs.is_none()
        {
            // Those waiting for their build, and those evicted (#3706):
            // host address 0, masked; an evicted one named is marked, and
            // built again. Under `VICTORY_HW_RT_SKIN_SYNC`, refit-pending
            // entries keep their existing live BLAS instead of vanishing for a frame.
            let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let mut waiting: std::collections::HashSet<u64> = if skin_sync_on() {
                if crate::shadow::skin_order_on() {
                    queue.waiting.masked_keys_where(Self::is_dynamic_blas).collect()
                } else {
                    queue.waiting.masked_keys().collect()
                }
            } else {
                queue.waiting.keys().collect()
            };
            waiting.extend(self.lru.lock().unwrap_or_else(|e| e.into_inner()).evicted.keys().copied());
            drop(queue);
            if perf {
                cached.entries.resize(cap as usize, [0u64, 0u64]);
                cached.entries.fill([0u64, 0u64]);
                let mask = (cap - 1) as usize;
                let limit = (cap as usize * 3) / 4;
                let mut inserted = 0usize;
                let map = self.shown.read().unwrap_or_else(|e| e.into_inner());
                let mut held_shown = Vec::with_capacity(map.len());
                for (&c_va, entry) in map.iter() {
                    if c_va == 0 {
                        continue;
                    }
                    if waiting.contains(&c_va) {
                        probe_insert(&mut cached.entries, mask, limit, &mut inserted, c_va, 0, false);
                    } else if probe_insert(
                        &mut cached.entries,
                        mask,
                        limit,
                        &mut inserted,
                        c_va,
                        entry.gpu_va,
                        false,
                    ) {
                        held_shown.push(entry.clone());
                    }
                }
                drop(map);
                for &key in &waiting {
                    if key != 0 {
                        probe_insert(&mut cached.entries, mask, limit, &mut inserted, key, 0, true);
                    }
                }
                let slots = cached.entries.iter().map(|e| e[0]).collect();
                cached.version = ver;
                cached.cap = cap;
                if let Some(old) = cached.refs.replace(Arc::new(BlasRefs {
                    held: Vec::new(),
                    memory: Vec::new(),
                    held_shown,
                    slots,
                })) {
                    retire(old);
                }
            } else {
                let map = self.shown.read().unwrap_or_else(|e| e.into_inner());
                let mut live = Vec::new();
                let mut entries_of = Vec::new();
                for (&c_va, entry) in map.iter() {
                    if c_va != 0 {
                        live.push((c_va, entry.gpu_va));
                        entries_of.push(entry);
                    }
                }
                let (entries, named) = table_entries(cap, &live, &waiting);
                let mut held = Vec::with_capacity(named.len());
                let mut memory = Vec::with_capacity(named.len());
                for i in named {
                    held.push(entries_of[i].buffer.clone());
                    if let Some(m) = &entries_of[i].memory {
                        memory.push(m.clone());
                    }
                }
                drop(entries_of);
                drop(map);
                let slots = entries.iter().map(|e| e[0]).collect();
                cached.entries = entries;
                cached.version = ver;
                cached.cap = cap;
                // The snapshot it replaces may still be held by TLASes: retired
                // with them.
                if let Some(old) = cached.refs.replace(Arc::new(BlasRefs {
                    held,
                    memory,
                    held_shown: Vec::new(),
                    slots,
                })) {
                    retire(old);
                }
            }
        }
        // SAFETY: `dst_ptr` points to `cap` writable `[u64; 2]` slots from `upload_lease` / `plane_upload`.
        unsafe {
            copy_upload(
                dst_ptr.cast::<u8>(),
                cached.entries.as_ptr().cast::<u8>(),
                cap as usize * size_of::<[u64; 2]>(),
            );
        }
        cached.refs.clone().unwrap_or_default()
    }

    /// What top levels submitted from `list` on may name at these console addresses: from when
    /// `list` is submitted, behind what is recorded in it so far.
    fn show(&self, list: &HostList, items: Vec<(u64, Arc<Shown>)>) {
        if items.is_empty() {
            return;
        }
        list.at_submit(move || {
            let Some(mgr) = manager() else { return };
            let mut old = Vec::new();
            let mut changed = false;
            {
                let mut shown = mgr.shown.write().unwrap_or_else(|e| e.into_inner());
                for (va, new) in &items {
                    if shown.get(va).is_some_and(|s| s.gpu_va == new.gpu_va) {
                        continue;
                    }
                    changed = true;
                    old.extend(shown.insert(*va, new.clone()));
                }
            }
            if changed {
                mgr.as_map_version.fetch_add(1, Ordering::Release);
            }
            if !old.is_empty() {
                retire(old);
            }
        });
    }

    /// From when `list` is submitted, top levels are given for `dest` what they are for `src`
    /// then.
    fn show_copy(&self, list: &HostList, dest: u64, src: u64) {
        list.at_submit(move || {
            let Some(mgr) = manager() else { return };
            let mut shown = mgr.shown.write().unwrap_or_else(|e| e.into_inner());
            let Some(new) = shown.get(&src).cloned() else { return };
            if shown.get(&dest).is_some_and(|s| s.gpu_va == new.gpu_va) {
                return;
            }
            let old = shown.insert(dest, new);
            drop(shown);
            mgr.as_map_version.fetch_add(1, Ordering::Release);
            if let Some(old) = old {
                retire(old);
            }
        });
    }

    /// No top level names these addresses any more.
    fn hide(&self, gone: impl Fn(u64) -> bool) {
        let old: Vec<Arc<Shown>> = {
            let mut shown = self.shown.write().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<u64> = shown.keys().copied().filter(|&k| gone(k)).collect();
            keys.iter().filter_map(|k| shown.remove(k)).collect()
        };
        if !old.is_empty() {
            retire(old);
        }
        let old_tlas: Vec<Arc<HostAs>> = {
            let mut map = self.shown_tlas.write().unwrap_or_else(|e| e.into_inner());
            map.extract_if(|&va, _| gone(va)).map(|(_, v)| v).collect()
        };
        if !old_tlas.is_empty() {
            retire(old_tlas);
        }
        let old_desc_tlas: Vec<Arc<HostAs>> = {
            let mut map = self.descriptor_tlas.write().unwrap_or_else(|e| e.into_inner());
            map.extract_if(|&va, _| gone(va)).map(|(_, v)| v).collect()
        };
        if !old_desc_tlas.is_empty() {
            retire(old_desc_tlas);
        }
    }

    /// Looks up or decodes a title meshlet index buffer (`IndexFormat == 53`)
    /// into a cached host `UPLOAD` buffer (in system RAM under `no_upload_hvv`),
    /// avoiding repeated CPU decodes on per-frame skinned BLAS updates.
    fn cached_meshlet_ib(
        &self,
        list: &HostList,
        work: &mut Work,
        ib_va: u64,
        icount: u32,
        vertex_count: u32,
        flip_winding: bool,
    ) -> Option<(u64, u32)> {
        let key = (ib_va & !3, icount, vertex_count, flip_winding);
        let frame = crate::frame::current();
        let generation = {
            let cache = self.decoded_ibs.read().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = cache.get(&key, frame) {
                work.keep_once(list, &entry.buffer);
                return Some((entry.gpu_va, entry.icount));
            }
            cache.generation
        };
        let miss_started = std::time::Instant::now();
        let mut bytes = Vec::new();
        let (_, decoded_icount) =
            decode_title_meshlet_ib(ib_va, icount, vertex_count, flip_winding, &mut bytes)?;
        STATS[15].fetch_add(bytes.len() as u64, Ordering::Relaxed);
        let width = (bytes.len() as u64).max(256).next_multiple_of(256);
        let in_arena = (width <= ARENA_LARGEST && crate::toggled!("VICTORY_HW_RT_MESHLET_ARENA"))
            .then(|| arena_write(&self.device, &bytes))
            .flatten();
        let (entry, charge) = if let Some((slot, gpu_va)) = in_arena {
            let charge = slot.units as u64 * ARENA_UNIT;
            let buffer = slot.block.buffer.clone();
            (Arc::new(DecodedIb { buffer, gpu_va, icount: decoded_icount, slot: Some(slot) }), charge)
        } else {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain committed UPLOAD buffer creation + one-shot fill + Unmap.
            let entry = unsafe {
                self.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_UPLOAD,
                            ..Default::default()
                        },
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
                        D3D12_RESOURCE_STATE_GENERIC_READ,
                        None,
                        &mut res,
                    )
                    .ok()?;
                let buffer = res?;
                let mut ptr = std::ptr::null_mut();
                buffer.Map(0, None, Some(&mut ptr)).ok()?;
                copy_upload(ptr.cast::<u8>(), bytes.as_ptr(), bytes.len());
                buffer.Unmap(0, None);
                let gpu_va = buffer.GetGPUVirtualAddress();
                Arc::new(DecodedIb {
                    buffer,
                    gpu_va,
                    icount: decoded_icount,
                    slot: None,
                })
            };
            // A committed buffer uses a whole D3D12 placement unit even when
            // its useful data is only a few hundred bytes.
            let charge = width.next_multiple_of(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64);
            (entry, charge)
        };
        let (entry, retired) = {
            let mut cache = self.decoded_ibs.write().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = cache.get(&key, frame) {
                (existing.clone(), vec![entry])
            } else {
                let retired = cache.insert(key, entry.clone(), charge, frame, generation);
                (entry, retired)
            }
        };
        work.keep_once(list, &entry.buffer);
        drop(retired);
        STATS[9].fetch_add(1, Ordering::Relaxed);
        MESHLET_MISSES[0].fetch_add(1, Ordering::Relaxed);
        MESHLET_MISSES[1].fetch_add(miss_started.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some((entry.gpu_va, entry.icount))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_blas_wave(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        wave: &mut Vec<ReadyBlas<'_>>,
        wave_scratch: u64,
        work: &mut Work,
        touched_for_to_uav: &[ID3D12Resource],
        to_uav_emitted: Option<&mut bool>,
        pending_shown: Option<&mut Vec<(u64, Arc<Shown>)>>,
    ) {
        if wave.is_empty() {
            return;
        }
        // The wave's own scratch: no other list, nor another execution of
        // this one in flight, builds in it.
        let Some((_, scratch_base)) = self.lease(list, wave_scratch) else {
            wave.clear();
            return;
        };
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        if !blas_builds_on() {
            // Not built, not shown: only the size answers the title waits for.
            for r in wave.drain(..) {
                let sizes: Vec<(u64, u32)> = r.postbuild.iter().copied().filter(|&(_, t)| t == 0 || t == 3).collect();
                if !sizes.is_empty() {
                    self.emit_postbuild(list, list4, r.dest_as.gpu_va, r.dest_as.size, &sizes);
                }
            }
            return;
        }

        let perf = perf_on();
        let skin_order = crate::shadow::skin_order_on();
        let list_ptr = std::ptr::from_ref(list) as usize;
        let mut held_slots: Vec<Arc<BlasMemory>> = Vec::new();
        let mut held_as: Vec<Arc<HostAs>> = Vec::with_capacity(wave.len());
        let mut built_as: Vec<Arc<HostAs>> = if skin_order { Vec::with_capacity(wave.len()) } else { Vec::new() };
        for r in wave.iter() {
            work.keep_once(list, &r.dest_as.buffer);
            held_as.push(r.dest_as.clone());
            if skin_order {
                r.dest_as.recorded_on.store(list_ptr, Ordering::Relaxed);
                if !r.dest_as.submitted.load(Ordering::Relaxed) {
                    built_as.push(r.dest_as.clone());
                }
            }
            if perf && let Some(ref m) = r.dest_as.memory && m.slot.is_some() {
                held_slots.push(m.clone());
            }
            if let Some(ref src) = r.src_as {
                work.keep_once(list, &src.buffer);
                held_as.push(src.clone());
                if perf && let Some(ref m) = src.memory && m.slot.is_some() {
                    held_slots.push(m.clone());
                }
            }
            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: r.flags,
                NumDescs: r.geoms.len() as u32,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: r.geoms.as_ptr(),
                },
            };

            // SAFETY: open list, live resources kept on `list`, disjoint scratch slices.
            unsafe {
                list4.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: r.dest_as.gpu_va,
                        Inputs: inputs,
                        SourceAccelerationStructureData: r.source_gpu_va,
                        ScratchAccelerationStructureData: scratch_base + r.scratch_off,
                    },
                    None,
                );
            }
        }
        if !held_as.is_empty() {
            // Pin `Arc<HostAs>` until `list` finishes GPU execution so
            // `alloc_or_reuse_as` sees `Arc::strong_count > 1` and never
            // overwrites an in-flight skinned/dynamic BLAS in place under LATE_WAIT=3.
            list.hold(Box::new(held_as));
        }
        if !built_as.is_empty() {
            // Mark newly allocated BLASes submitted in exact submission order so
            // out-of-order `VICTORY_THIN=1` workers never refit from unsubmitted VRAM.
            list.at_submit(move || {
                for entry in &built_as {
                    entry.submitted.store(true, Ordering::Release);
                }
            });
        }
        if !held_slots.is_empty() {
            // Keep sub-allocated BLAS slots alive until `list` finishes its last
            // GPU execution (even if `as_map` evicts the BLAS before submission).
            list.hold(Box::new(held_slots));
        }
        // One UAV barrier completes all concurrent BLAS builds/refits in this wave;
        // on the final wave under `VICTORY_HW_RT_PERF=1`, batch `touched` SRV->UAV
        // transitions into the exact same `ResourceBarrier` call.
        if perf && !touched_for_to_uav.is_empty() {
            let mut barriers = Vec::with_capacity(1 + touched_for_to_uav.len());
            barriers.push(uav_barrier);
            for b in touched_for_to_uav {
                barriers.push(crate::host::transition(
                    b,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
            }
            // SAFETY: open list, live resources held by `list`.
            unsafe { list4.ResourceBarrier(&barriers) };
            if let Some(emitted) = to_uav_emitted {
                *emitted = true;
            }
            PERF_STATS[3].fetch_add(1, Ordering::Relaxed);
        } else {
            // SAFETY: open list.
            unsafe { list4.ResourceBarrier(&[uav_barrier]) };
        }
        STATS[11].fetch_add(1, Ordering::Relaxed);

        if let Some(out) = pending_shown {
            out.extend(wave.iter().map(|r| (r.dest_va, r.dest_as.shown())));
        } else {
            self.show(list, wave.iter().map(|r| (r.dest_va, r.dest_as.shown())).collect());
        }
        let mut builds = 0u64;
        let mut refits = 0u64;
        let mut fallbacks = 0u64;
        for r in wave.drain(..) {
            if !r.postbuild.is_empty() {
                self.emit_postbuild(list, list4, r.dest_as.gpu_va, r.dest_as.size, r.postbuild);
            }
            if r.is_refit {
                refits += 1;
            } else if r.was_update_req {
                fallbacks += 1;
            } else {
                builds += 1;
            }
        }
        if builds > 0 {
            STATS[0].fetch_add(builds, Ordering::Relaxed);
        }
        if refits > 0 {
            STATS[1].fetch_add(refits, Ordering::Relaxed);
        }
        if fallbacks > 0 {
            STATS[10].fetch_add(fallbacks, Ordering::Relaxed);
        }
    }

    fn flush_blas_batch(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        stage: &mut Vec<u8>,
        prepared: &mut Vec<PreparedBlas<'_>>,
        work: &mut Work,
        pending_shown: Option<&mut Vec<(u64, Arc<Shown>)>>,
    ) {
        if prepared.is_empty() {
            stage.clear();
            work.barriers.pre_barrier_emitted = false;
            return;
        }
        // The sanitised copies, written by `SANITIZE_HLSL` in unordered
        // access, are read by the builds as their inputs: readable for them
        // (the transition waits for the writes), unordered access again after.
        let touched = std::mem::take(&mut work.touched);
        let to_read: Vec<D3D12_RESOURCE_BARRIER> = touched
            .iter()
            .map(|b| {
                crate::host::transition(
                    b,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )
            })
            .collect();
        if !to_read.is_empty() {
            // SAFETY: open list, pieces the list holds.
            unsafe { list4.ResourceBarrier(&to_read) };
        }
        let mut to_uav_emitted = false;
        self.flush_blas_waves(
            list,
            list4,
            stage,
            prepared,
            work,
            &touched,
            &mut to_uav_emitted,
            pending_shown,
        );
        if !touched.is_empty() && !to_uav_emitted {
            let to_uav: Vec<D3D12_RESOURCE_BARRIER> = touched
                .iter()
                .map(|b| {
                    crate::host::transition(
                        b,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )
                })
                .collect();
            // SAFETY: as above.
            unsafe { list4.ResourceBarrier(&to_uav) };
            to_uav_emitted = true;
        }
        if perf_on() && to_uav_emitted && !touched.is_empty() {
            // `to_uav` synchronized all prior SRV reads of `work.piece`; reset
            // offset to 0 so the next chunk reuses the same VRAM buffer.
            work.used = 0;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn flush_blas_waves(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        stage: &mut Vec<u8>,
        prepared: &mut Vec<PreparedBlas<'_>>,
        work: &mut Work,
        touched: &[ID3D12Resource],
        to_uav_emitted: &mut bool,
        mut pending_shown: Option<&mut Vec<(u64, Arc<Shown>)>>,
    ) {
        let perf = perf_on();
        let stage_base = if !stage.is_empty() {
            let len = stage.len() as u64;
            if upload_pool_on() {
                let Some((_, gpu_va, dst)) = self.upload_lease(list, len) else {
                    stage.clear();
                    prepared.clear();
                    return;
                };
                // SAFETY: `upload_lease` returned a persistently mapped upload buffer
                // of at least `len` bytes, owned exclusively by `list` until reset.
                unsafe {
                    copy_upload(dst, stage.as_ptr(), stage.len());
                }
                if perf {
                    stage.clear();
                } else {
                    let _ = std::mem::take(stage);
                }
                gpu_va
            } else {
                let bytes = std::mem::take(stage);
                let Some(buf) = list.plane_upload(len, (0, 0), move |dst| {
                    // SAFETY: `plane_upload` allocated `len` writable bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, bytes.len());
                    }
                }) else {
                    prepared.clear();
                    return;
                };
                list.keep(&buf);
                // SAFETY: live upload buffer kept on `list`.
                unsafe { buf.GetGPUVirtualAddress() }
            }
        } else {
            0
        };

        // Ensure prior skinning/compute writes to VBs/IBs and prior BLAS builds
        // are visible to this batch (including SRV L1 cache invalidation).
        // Under `VICTORY_HW_RT_PERF=1`, skips this duplicate full-GPU barrier
        // when `sanitize()` already emitted it in this `blas_work` with zero
        // intervening title commands (`to_read` already synchronized `touched`).
        if work.barriers.on_begin_waves(perf) {
            emit_uav_to_srv_or_build_barrier(list4);
        } else {
            PERF_STATS[3].fetch_add(1, Ordering::Relaxed);
        }

        const ALLOW_UPDATE: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0;
        const ALLOW_COMPACT: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0;
        const PERFORM_UPDATE: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
        // Cap per-wave scratch at 32 MiB (16 MiB on <=12 GB cards under perf)
        // so huge static rehydrate bursts stay VRAM-friendly while per-frame
        // dynamic refit batches run in 1 wave.
        let max_wave_scratch = if perf {
            wave_scratch_cap(LOCAL_VRAM_BUDGET.load(Ordering::Relaxed))
        } else {
            32 << 20
        };

        let refit_on = blas_refit_enabled();
        let mut wave: Vec<ReadyBlas<'_>> = Vec::with_capacity(prepared.len());
        let mut wave_scratch = 0u64;

        for pb in prepared.drain(..) {
            let mut host_geoms = pb.geoms;
            if stage_base != 0 {
                for (gi, kind) in pb.patches {
                    // SAFETY: patched entries are always `TRIANGLES` descriptors.
                    let tri = unsafe { &mut host_geoms[gi].Anonymous.Triangles };
                    match kind {
                        1 => tri.VertexBuffer.StartAddress += stage_base,
                        2 => tri.IndexBuffer += stage_base,
                        3 => tri.Transform3x4 += stage_base,
                        _ => {}
                    }
                }
            }
            let geom_keys = geom_keys_from_descs(&host_geoms, &pb.topology);
            // If the title requested PERFORM_UPDATE, ensure ALLOW_UPDATE is set
            // so even a first-time fallback rebuild is refittable on subsequent frames.
            let mut cur_base_flags = pb.flags.0 & !PERFORM_UPDATE;
            if pb.was_update_req {
                cur_base_flags |= ALLOW_UPDATE;
            }

            // Attempt a spec-compliant DXR 1.1 BLAS PERFORM_UPDATE refit when
            // source exists with ALLOW_UPDATE, identical base flags, and exact
            // geometry topology parity (no PrebuildInfo COM call needed!).
            let refit_match: Option<(Arc<HostAs>, Arc<HostAs>, i32, u64)> = if pb.was_update_req
                && refit_on
                && pb.source_va != 0
            {
                enum RefitPlan {
                    Ready(Arc<HostAs>, Arc<HostAs>, i32, u64),
                    AllocDest(Arc<HostAs>),
                    None,
                }
                let skin_order = crate::shadow::skin_order_on();
                let list_ptr = std::ptr::from_ref(list) as usize;
                let plan = {
                    let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                    if let Some(src_entry) = map.get(&pb.source_va)
                        && src_entry.kind == AsKind::Blas
                        && src_entry.allow_update
                        && src_entry.update_scratch > 0
                        && Self::can_refit_source(
                            skin_order,
                            src_entry.submitted.load(Ordering::Acquire),
                            src_entry.recorded_on.load(Ordering::Relaxed),
                            list_ptr,
                        )
                        && (cur_base_flags & !ALLOW_COMPACT)
                            == (src_entry.base_flags & !ALLOW_COMPACT)
                        && src_entry.geom_keys == geom_keys
                    {
                        let uf = src_entry.base_flags | PERFORM_UPDATE;
                        let us = src_entry.update_scratch;
                        if pb.dest_va == pb.source_va
                            && Self::can_reuse_blas_in_place(
                                skin_order,
                                Arc::strong_count(src_entry),
                                src_entry.memory.as_ref().map(Arc::strong_count),
                            )
                        {
                            let a = src_entry.clone();
                            RefitPlan::Ready(a.clone(), a, uf, us)
                        } else if let Some(dst_entry) = map.get(&pb.dest_va)
                            && dst_entry.kind == AsKind::Blas
                            && dst_entry.gpu_va != src_entry.gpu_va
                            && dst_entry.size >= src_entry.size
                            && dst_entry.allow_update == src_entry.allow_update
                            && dst_entry.base_flags == src_entry.base_flags
                            && dst_entry.update_scratch == src_entry.update_scratch
                            && dst_entry.geom_keys == src_entry.geom_keys
                            && Self::can_reuse_blas_in_place(
                                skin_order,
                                Arc::strong_count(dst_entry),
                                dst_entry.memory.as_ref().map(Arc::strong_count),
                            )
                        {
                            RefitPlan::Ready(src_entry.clone(), dst_entry.clone(), uf, us)
                        } else {
                            RefitPlan::AllocDest(src_entry.clone())
                        }
                    } else {
                        RefitPlan::None
                    }
                };
                match plan {
                    RefitPlan::Ready(src_as, dest_as, uf, us) => Some((src_as, dest_as, uf, us)),
                    RefitPlan::AllocDest(src_as) => self
                        .alloc_or_reuse_as(
                            pb.dest_va,
                            AsKind::Blas,
                            src_as.size,
                            src_as.allow_update,
                            src_as.base_flags,
                            src_as.update_scratch,
                            src_as.geom_keys.clone(),
                            src_as.num_descs,
                            true,
                        )
                        .map(|(dest_as, _)| {
                            let uf = src_as.base_flags | PERFORM_UPDATE;
                            let us = src_as.update_scratch;
                            (src_as, dest_as, uf, us)
                        }),
                    RefitPlan::None => None,
                }
            } else {
                None
            };

            let (ready_flags, dest_as, src_as, source_gpu_va, scratch_need, is_refit) =
                if let Some((src_as, dest_as, update_flags, update_scratch)) = refit_match {
                    let src_va = src_as.gpu_va;
                    (
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(update_flags),
                        dest_as,
                        Some(src_as),
                        src_va,
                        update_scratch,
                        true,
                    )
                } else {
                    let build_flags =
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(cur_base_flags);
                    let allow_update = (cur_base_flags & ALLOW_UPDATE) != 0;
                    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                        Flags: build_flags,
                        NumDescs: host_geoms.len() as u32,
                        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                            pGeometryDescs: host_geoms.as_ptr(),
                        },
                    };
                    let mut info =
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
                    // SAFETY: valid inputs and out pointer.
                    unsafe {
                        self.device5
                            .GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info)
                    };
                    let update_scratch = if allow_update {
                        info.UpdateScratchDataSizeInBytes
                    } else {
                        0
                    };
                    let Some((dest_as, _)) = self.alloc_or_reuse_as(
                        pb.dest_va,
                        AsKind::Blas,
                        info.ResultDataMaxSizeInBytes,
                        allow_update,
                        cur_base_flags,
                        update_scratch,
                        geom_keys,
                        host_geoms.len() as u32,
                        false,
                    ) else {
                        continue;
                    };
                    (
                        build_flags,
                        dest_as,
                        None,
                        0,
                        info.ScratchDataSizeInBytes,
                        false,
                    )
                };

            let need_aligned = scratch_need.max(256).next_multiple_of(256);
            let dest_gpu = dest_as.gpu_va;
            let hazard = wave.iter().any(|w| {
                w.dest_as.gpu_va == dest_gpu
                    || (source_gpu_va != 0 && w.dest_as.gpu_va == source_gpu_va)
                    || (w.source_gpu_va != 0 && w.source_gpu_va == dest_gpu)
            });
            if !wave.is_empty() && (hazard || wave_scratch + need_aligned > max_wave_scratch) {
                self.emit_blas_wave(
                    list,
                    list4,
                    &mut wave,
                    wave_scratch,
                    work,
                    &[],
                    None,
                    pending_shown.as_deref_mut(),
                );
                wave_scratch = 0;
            }
            let scratch_off = wave_scratch;
            wave_scratch += need_aligned;
            wave.push(ReadyBlas {
                dest_va: pb.dest_va,
                was_update_req: pb.was_update_req,
                is_refit,
                flags: ready_flags,
                geoms: host_geoms,
                dest_as,
                src_as,
                source_gpu_va,
                scratch_off,
                postbuild: pb.postbuild,
            });
        }
        self.emit_blas_wave(
            list,
            list4,
            &mut wave,
            wave_scratch,
            work,
            if perf { touched } else { &[] },
            if perf { Some(to_uav_emitted) } else { None },
            pending_shown,
        );
    }

    /// What a BLAS request costs ([`Budget`]): a refit only when its source
    /// can be refitted.
    fn job_of_in_map(map: &HashMap<u64, Arc<HostAs>>, b: &OwnedBuild, refit_on: bool) -> BlasJob {
        if b.is_rehydrate {
            return BlasJob::Rehydrate;
        }
        let update = b.flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32 != 0;
        if update
            && b.source_va != 0
            && refit_on
            && map.get(&b.source_va).is_some_and(|e| e.kind == AsKind::Blas && e.allow_update)
        {
            return BlasJob::Refit;
        }
        BlasJob::Build
    }

    fn job_of(&self, b: &OwnedBuild) -> BlasJob {
        if b.is_rehydrate {
            return BlasJob::Rehydrate;
        }
        let update = b.flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32 != 0;
        if update && b.source_va != 0 && blas_refit_enabled() {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            if map.get(&b.source_va).is_some_and(|e| e.kind == AsKind::Blas && e.allow_update) {
                return BlasJob::Refit;
            }
        }
        BlasJob::Build
    }

    /// The BLAS requests `new` (in the title's order) within the frame's
    /// budget, after those waiting from earlier frames (oldest first); the
    /// rest waits ([`Backlog`]), its instances masked in the TLAS meanwhile.
    /// A request with postbuild info is never deferred (the title reads it).
    /// Given in chunks, each behind a DRED marker naming its counts.
    fn blas_work(&self, list: &HostList, bound: &mut bool, new: Vec<OwnedBuild>) {
        let perf = perf_on();
        let mut go: Vec<(OwnedBuild, BlasJob, u64)> = Vec::new();
        let frame = crate::frame::current();
        let evict_fast = evict_fast_on();
        let evict_safe = evict_safe_on();
        let refit_on = blas_refit_enabled();
        let (moved, rolled, pending_evict_held) = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let BlasQueue { budget, waiting } = &mut *q;
            let mut moved = false;
            let mut rolled = false;
            let mut rolled_evict = false;
            if let Some((given, deferred)) = budget.roll(frame) {
                rolled = true;
                BUDGET[6].fetch_max(u64::from(given), Ordering::Relaxed);
                BUDGET[7].fetch_max(u64::from(deferred), Ordering::Relaxed);
                if !waiting.is_empty() {
                    BUDGET[3].fetch_add(1, Ordering::Relaxed);
                }
                // Once a frame (#3706): the evicted BLASes an instance named
                // wait for their build again, behind those waiting; then,
                // past the BLAS budget, the least recently named go.
                let wanted = self.lru.lock().unwrap_or_else(|e| e.into_inner()).take_wanted();
                for (key, recipe) in wanted {
                    LRU[3].fetch_add(1, Ordering::Relaxed);
                    let (job, bytes) = (self.job_of(&recipe), input_bytes(&recipe));
                    moved |= waiting.push(key, recipe, job, bytes);
                }
                if evict_fast {
                    rolled_evict = true;
                } else {
                    let held: std::collections::HashSet<u64> = waiting.keys().collect();
                    self.evict_over_budget(frame, &held);
                }
            }
            {
                let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
                for b in new.iter().filter(|b| b.dest_va != 0 && !b.is_tlas) {
                    if perf {
                        lru.asked_perf(b, frame, evict_safe);
                    } else {
                        lru.asked(b, frame);
                    }
                }
            }
            let skin_sync = skin_sync_on();
            let skin_order = crate::shadow::skin_order_on();
            let mut taken: HashMap<u64, usize> = HashMap::new();
            let mut deferred_new = Vec::new();
            // Acquire `as_map.read()` once for classifying all builds in `new`
            // under `VICTORY_HW_RT_PERF=1` instead of up to 500 per-item locks.
            let as_map_guard = (perf && !new.is_empty())
                .then(|| self.as_map.read().unwrap_or_else(|e| e.into_inner()));
            let classify = |b: &OwnedBuild| match as_map_guard.as_deref() {
                Some(map) => Self::job_of_in_map(map, b, refit_on),
                None => self.job_of(b),
            };
            if skin_sync {
                // Prioritize live dynamic/skinned builds & refits from this frame
                // ahead of static rehydrates sitting in `waiting`, so streaming
                // bursts never starve or mask character geometry.
                // Under `VICTORY_SKIN_ORDER=1`, admit truly dynamic (`ALLOW_UPDATE`
                // / `PERFORM_UPDATE`) skinned meshes first against the generous
                // `Refit` budget so static streaming bursts (`builds deferred`)
                // never stall a skinned character in `waiting` for 16 frames.
                for b in new {
                    if b.dest_va == 0 || b.is_tlas {
                        continue;
                    }
                    let (job, bytes) = (classify(&b), input_bytes(&b));
                    let is_dynamic = if skin_order {
                        job == BlasJob::Refit || Self::is_dynamic_blas(&b)
                    } else {
                        matches!(job, BlasJob::Refit | BlasJob::Build)
                    };
                    if !is_dynamic {
                        deferred_new.push(b);
                        continue;
                    }
                    let key = b.dest_va;
                    if let Some(&at) = taken.get(&key) {
                        go[at] = (b, job, bytes);
                        continue;
                    }
                    if waiting.remove(key).is_some() {
                        moved = true;
                    }
                    let budget_job = if skin_order { BlasJob::Refit } else { job };
                    if !b.postbuild.is_empty() {
                        budget.force(budget_job, bytes);
                        BUDGET[5].fetch_add(1, Ordering::Relaxed);
                        taken.insert(key, go.len());
                        go.push((b, job, bytes));
                    } else if budget.admit(budget_job, bytes) {
                        taken.insert(key, go.len());
                        go.push((b, job, bytes));
                    } else {
                        let i = match job {
                            BlasJob::Build => 0,
                            BlasJob::Rehydrate => 1,
                            BlasJob::Refit => 2,
                        };
                        BUDGET[i].fetch_add(1, Ordering::Relaxed);
                        budget.deferred += 1;
                        moved |= waiting.push(key, b, job, bytes);
                    }
                }
            } else {
                deferred_new = new;
            }
            for (key, b, job) in waiting.take(budget) {
                moved = true;
                taken.insert(key, go.len());
                let bytes = input_bytes(&b);
                go.push((b, job, bytes));
            }
            for b in deferred_new {
                if b.dest_va == 0 || b.is_tlas {
                    continue;
                }
                let (job, bytes) = (classify(&b), input_bytes(&b));
                let key = b.dest_va;
                if let Some(&at) = taken.get(&key) {
                    // Taken from the backlog or admitted earlier in this batch:
                    // the newer request in its place.
                    go[at] = (b, job, bytes);
                    continue;
                }
                if waiting.contains(key) {
                    if b.postbuild.is_empty() {
                        waiting.push(key, b, job, bytes);
                        continue;
                    }
                    waiting.remove(key);
                    moved = true;
                }
                if !b.postbuild.is_empty() {
                    budget.force(job, bytes);
                    BUDGET[5].fetch_add(1, Ordering::Relaxed);
                    go.push((b, job, bytes));
                } else if budget.admit(job, bytes) {
                    go.push((b, job, bytes));
                } else {
                    let i = match job {
                        BlasJob::Build => 0,
                        BlasJob::Rehydrate => 1,
                        BlasJob::Refit => 2,
                    };
                    BUDGET[i].fetch_add(1, Ordering::Relaxed);
                    budget.deferred += 1;
                    moved |= waiting.push(key, b, job, bytes);
                }
            }
            drop(as_map_guard);
            BUDGET[8].fetch_max(waiting.len() as u64, Ordering::Relaxed);
            {
                let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
                if !lru.rebuilding.is_empty() {
                    for (b, ..) in &go {
                        if lru.rebuilding.remove(&b.dest_va) {
                            LRU[2].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
            let tracked_bytes = if evict_safe {
                LEDGER.alive.load(Ordering::Relaxed)
            } else {
                STATS[14].load(Ordering::Relaxed)
            };
            let pending_evict_held = if rolled_evict && tracked_bytes > self.blas_budget_now(frame) {
                let mut held: std::collections::HashSet<u64> = waiting.keys().collect();
                held.extend(go.iter().map(|(b, ..)| b.dest_va));
                Some(held)
            } else {
                None
            };
            (moved, rolled, pending_evict_held)
        };
        if perf && rolled {
            self.maintenance_on_frame_roll(frame);
        }
        if let Some(held) = pending_evict_held {
            // Run eviction outside `queue.lock()` so `victory-submit`'s
            // `fill_blas_table` never blocks behind LRU scans or `as_map.write()`.
            self.evict_over_budget(frame, &held);
        }
        if moved {
            // The remap table masks those waiting, names those built.
            self.as_map_version.fetch_add(1, Ordering::Release);
        }
        if go.is_empty() {
            return;
        }
        let parts = if perf && !cfg!(feature = "diagnostics") {
            let jobs: Vec<(BlasJob, u64)> = go.iter().map(|g| (g.1, g.2)).collect();
            let (max_builds, max_refits, max_bytes) =
                perf_chunk_limits(budget_smooth_on(), LOCAL_VRAM_BUDGET.load(Ordering::Relaxed));
            perf_chunks(&jobs, max_builds, max_refits, max_bytes)
        } else {
            let bytes: Vec<u64> = go.iter().map(|g| g.2).collect();
            let (chunk_builds, chunk_bytes) = active_chunk_limits();
            chunks(&bytes, chunk_builds, chunk_bytes)
        };
        let count = parts.len();
        let mut go = go.into_iter();
        if perf {
            let mut shared_work = Work::default();
            let mut pending_shown: Vec<(u64, Arc<Shown>)> = Vec::with_capacity(count.max(1) * 32);
            for (k, r) in parts.into_iter().enumerate() {
                let chunk: Vec<(OwnedBuild, BlasJob, u64)> = go.by_ref().take(r.len()).collect();
                BUDGET[4].fetch_add(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                {
                    let n = |j: BlasJob| chunk.iter().filter(|c| c.1 == j).count();
                    let (builds, rehydrates, refits) =
                        (n(BlasJob::Build), n(BlasJob::Rehydrate), n(BlasJob::Refit));
                    let mb = chunk.iter().map(|c| c.2).sum::<u64>() as f64 / (1 << 20) as f64;
                    let first = chunk.first().map_or(0, |c| c.0.dest_va);
                    list.note_op(|| {
                        format!(
                            "hardware RT: BLAS chunk {} of {count}: {builds} builds, {rehydrates} rehydrates, {refits} \
                             refits, {mb:.1} MB inputs, first {first:#x}",
                            k + 1
                        )
                    });
                }
                #[cfg(not(feature = "diagnostics"))]
                let _ = (k, count);
                let builds: Vec<OwnedBuild> = chunk.into_iter().map(|c| c.0).collect();
                self.execute_blas_batch_with(
                    list,
                    bound,
                    &builds,
                    &mut shared_work,
                    Some(&mut pending_shown),
                );
            }
            self.show(list, pending_shown);
        } else {
            for (k, r) in parts.into_iter().enumerate() {
                let chunk: Vec<(OwnedBuild, BlasJob, u64)> = go.by_ref().take(r.len()).collect();
                BUDGET[4].fetch_add(1, Ordering::Relaxed);
                // A marker before each chunk (diagnostics, `VICTORY_D3D12_DRED=1`):
                // a device removal among the structure builds names it (#3706).
                #[cfg(feature = "diagnostics")]
                {
                    let n = |j: BlasJob| chunk.iter().filter(|c| c.1 == j).count();
                    let (builds, rehydrates, refits) =
                        (n(BlasJob::Build), n(BlasJob::Rehydrate), n(BlasJob::Refit));
                    let mb = chunk.iter().map(|c| c.2).sum::<u64>() as f64 / (1 << 20) as f64;
                    let first = chunk.first().map_or(0, |c| c.0.dest_va);
                    list.note_op(|| {
                        format!(
                            "hardware RT: BLAS chunk {} of {count}: {builds} builds, {rehydrates} rehydrates, {refits} \
                             refits, {mb:.1} MB inputs, first {first:#x}",
                            k + 1
                        )
                    });
                }
                #[cfg(not(feature = "diagnostics"))]
                let _ = (k, count);
                let builds: Vec<OwnedBuild> = chunk.into_iter().map(|c| c.0).collect();
                self.execute_blas_batch(list, bound, &builds);
            }
        }
    }

    /// A copy (or compaction) from `src` to `dest`: a build of `src` that
    /// waits is given now, before it; one of `dest` is dropped (the copy
    /// replaces it).
    fn copy_waiting(&self, list: &HostList, bound: &mut bool, dest: u64, src: u64) {
        let (from, dropped) = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let from = q.waiting.remove(src);
            if let Some((_, job, bytes)) = &from {
                q.budget.force(*job, *bytes);
                BUDGET[5].fetch_add(1, Ordering::Relaxed);
            }
            (from, q.waiting.remove(dest).is_some())
        };
        if from.is_some() || dropped {
            self.as_map_version.fetch_add(1, Ordering::Release);
        }
        if let Some((b, _, _)) = from {
            BUDGET[4].fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("hardware RT: BLAS chunk for a copy: 1 waiting build {src:#x} (to {dest:#x})"));
            self.execute_blas_batch(list, bound, std::slice::from_ref(&b));
        }
    }

    /// `bound`: set when it bound a pipeline of its own (the sanitising
    /// copies; the title's is set again before its next dispatch).
    fn execute_blas_batch(&self, list: &HostList, bound: &mut bool, builds: &[OwnedBuild]) {
        let mut work = Work::default();
        self.execute_blas_batch_with(list, bound, builds, &mut work, None);
    }

    fn execute_blas_batch_with(
        &self,
        list: &HostList,
        bound: &mut bool,
        builds: &[OwnedBuild],
        work: &mut Work,
        mut pending_shown: Option<&mut Vec<(u64, Arc<Shown>)>>,
    ) {
        let _span = crate::timeline::span("hwrt: BLAS batch");
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        let started = std::time::Instant::now();
        let mut stage_reuse = StageReuse::take(perf_on());
        let stage = &mut stage_reuse.buf;
        let mut prepared: Vec<PreparedBlas<'_>> = Vec::with_capacity(builds.len().min(64));

        for b in builds {
            if b.dest_va == 0 || b.is_tlas {
                continue;
            }
            let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
            let mut flags = pc_build_flags(b.flags, want_compaction);
            let was_update_req = (flags.0 as u32
                & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32)
                != 0;
            // Clear PERFORM_UPDATE during geometry preparation; `flush_blas_batch`
            // re-enables it only when DXR 1.1 flag/topology parity is verified.
            flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;

            let mut host_geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC> =
                Vec::with_capacity(b.geometries.len());
            let mut topology: Vec<u64> = Vec::with_capacity(b.geometries.len());
            let mut patches: Vec<(usize, u8)> = Vec::new();

            // Every geometry of the title's keeps its place (`GeometryIndex`):
            // one that cannot be given is given inactive.
            for g in &b.geometries {
                let gi = host_geoms.len();
                match *g {
                    OwnedGeometry::Triangles { flags: gflags, index_buffer, .. } => {
                        let prep_started = std::time::Instant::now();
                        let prepared_geom =
                            self.prepare_triangles(list, &list4, bound, b, g, stage, work, was_update_req);
                        prep_add(0, prep_started);
                        match prepared_geom {
                            Some((desc, staged)) => {
                                for (bit, kind) in [(1u8, 1u8), (2, 2), (4, 3)] {
                                    if staged & bit != 0 {
                                        patches.push((gi, kind));
                                    }
                                }
                                // SAFETY: a `TRIANGLES` descriptor of ours.
                                let indexed = unsafe { desc.Anonymous.Triangles.IndexCount } != 0;
                                host_geoms.push(desc);
                                topology.push(if indexed { index_buffer } else { 0 });
                            }
                            None => {
                                host_geoms.push(self.inactive_geometry(true, gflags));
                                topology.push(0);
                            }
                        }
                    }
                    OwnedGeometry::Aabbs { flags: gflags, count, start_address, stride } => {
                        let desc = self
                            .prepare_aabbs(list, work, gflags, count, start_address, stride)
                            .unwrap_or_else(|| self.inactive_geometry(false, gflags));
                        host_geoms.push(desc);
                        topology.push(0);
                    }
                }
            }

            if !host_geoms.is_empty() {
                prepared.push(PreparedBlas {
                    dest_va: b.dest_va,
                    source_va: b.source_va,
                    was_update_req,
                    flags,
                    geoms: host_geoms,
                    topology,
                    patches,
                    postbuild: &b.postbuild,
                });
                // Cap per-chunk staging buffer at 16 MiB so large initial rehydrate
                // batches stay friendly to upload-chunk pooling.
                if stage.len() >= (16 << 20) {
                    let flush_started = std::time::Instant::now();
                    self.flush_blas_batch(
                        list,
                        &list4,
                        stage,
                        &mut prepared,
                        work,
                        pending_shown.as_deref_mut(),
                    );
                    prep_add(3, flush_started);
                }
            }
        }
        let flush_started = std::time::Instant::now();
        self.flush_blas_batch(list, &list4, stage, &mut prepared, work, pending_shown);
        prep_add(3, flush_started);
        STATS[12].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// A procedural geometry as the build is given it, `None` if it cannot be.
    fn prepare_aabbs(
        &self,
        list: &HostList,
        work: &mut Work,
        gflags: u32,
        count: u64,
        start_address: u64,
        stride: u64,
    ) -> Option<D3D12_RAYTRACING_GEOMETRY_DESC> {
        if start_address == 0 {
            return None;
        }
        let bytes = aabb_valid_bytes(count, stride, perf_on())?;
        let sh = crate::shadow::find(start_address, bytes)?;
        sh.refresh(list, start_address, bytes);
        work.keep_once(list, &sh.buffer);
        let host_aabb = sh.gpu(start_address);
        if host_aabb == 0 || !host_aabb.is_multiple_of(8) {
            return None;
        }
        Some(D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                    AABBCount: count,
                    AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: host_aabb,
                        StrideInBytes: stride,
                    },
                },
            },
        })
    }

    /// A triangle geometry as the build is given it, and which of its
    /// addresses are offsets into `stage` (bits: 1 vertices, 2 indices, 4
    /// transform); `None` if it cannot be given. Indices are in range of the
    /// vertex count given and positions sane whatever the title's buffers
    /// hold: decoded on the CPU with [`sane_triangle`] / [`sane_position`],
    /// else copied on the card (`clamp_ib`, `copy_vb`) at every build and
    /// refit.
    #[allow(clippy::too_many_arguments)]
    fn prepare_triangles(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        bound: &mut bool,
        b: &OwnedBuild,
        g: &OwnedGeometry,
        stage: &mut Vec<u8>,
        work: &mut Work,
        was_update_req: bool,
    ) -> Option<(D3D12_RAYTRACING_GEOMETRY_DESC, u8)> {
        let OwnedGeometry::Triangles {
            flags: gflags,
            transform3x4,
            index_format,
            vertex_format,
            index_count,
            vertex_count,
            index_buffer,
            vertex_buffer,
            vertex_stride,
            tx_copy,
            asked,
        } = *g
        else {
            return None;
        };
        if vertex_buffer == 0 || vertex_count == 0 {
            return None;
        }
        let mut staged = 0u8;
        // Bit 15 of StrideInBytes is title's winding-flip flag
        // for meshlet index buffers (`LoadTriangles`: `s14 >> 15`).
        let flip_winding = (vertex_stride & 0x8000) != 0;
        let actual_stride = vertex_stride & 0x7FFF;

        // Where the vertices come from: decoded into `stage` (sane already),
        // or the title's buffer on the card.
        let (mut vfmt, mut host_vb, mut vstride, vb_staged, vb_uav) = if vertex_format == TITLE_QUANT24_VFMT {
            let decode_started = std::time::Instant::now();
            let decoded_vb = decode_title_quant24_vb(vertex_buffer, vertex_count, actual_stride, stage);
            prep_add(1, decode_started);
            let Some((vb_off, bias, scale, swizzle, first_pos)) = decoded_vb else {
                static BAD_Q24: AtomicU64 = AtomicU64::new(0);
                if BAD_Q24.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        rehydrate = b.is_rehydrate,
                        dest = format_args!("{:#x}", b.dest_va),
                        vb = format_args!("{vertex_buffer:#x}"),
                        vertex_count,
                        actual_stride,
                        "hwrt: failed to decode the title's quant24 VB; geometry given inactive"
                    );
                }
                return None;
            };
            STATS[15].fetch_add(u64::from(vertex_count) * 12, Ordering::Relaxed);
            let qn = STATS[8].fetch_add(1, Ordering::Relaxed);
            if qn < 6 {
                tracing::debug!(
                    idx = qn,
                    rehydrate = b.is_rehydrate,
                    dest = format_args!("{:#x}", b.dest_va),
                    vcount = vertex_count,
                    swizzle,
                    bias = ?bias,
                    scale = ?scale,
                    v0 = ?first_pos,
                    "hwrt: decoded the title's quant24 3D vertex buffer"
                );
            }
            staged |= 1;
            (DXGI_FORMAT_R32G32B32_FLOAT, vb_off, 12u64, true, false)
        } else {
            let vfmt = pc_vertex_format(vertex_format);
            let Some(valign) = dxr_vertex_align(vfmt) else {
                static BAD_FMT: AtomicU64 = AtomicU64::new(0);
                if BAD_FMT.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        console_fmt = vertex_format,
                        pc_fmt = vfmt.0,
                        rehydrate = b.is_rehydrate,
                        "hwrt: unsupported BLAS vertex format; geometry given inactive"
                    );
                }
                return None;
            };
            let fmt_sz = format_bytes(vfmt);
            let vstride = if actual_stride != 0 { actual_stride } else { fmt_sz };
            let vbytes = u64::from(vertex_count.saturating_sub(1))
                .saturating_mul(vstride)
                .saturating_add(fmt_sz.max(vstride))
                .max(16);
            let sh = crate::shadow::find(vertex_buffer, vbytes)?;
            sh.refresh(list, vertex_buffer, vbytes);
            work.keep_once(list, &sh.buffer);
            let host_vb = sh.gpu(vertex_buffer);
            if host_vb == 0 || !host_vb.is_multiple_of(valign) || !vstride.is_multiple_of(valign) {
                return None;
            }
            let vb_uav = crate::shadow::skin_order_on() && sh.allows_uav();
            (vfmt, host_vb, vstride, false, vb_uav)
        };

        let (host_ib, icount, ifmt_eff, vcount_eff) = if index_format == TITLE_MESHLET_IFMT {
            if index_buffer == 0 || index_count < 3 {
                return None;
            }
            // Decoded on the CPU: triangles out of range are `0,0,0`
            // ([`sane_triangle`]).
            let decoded = if !b.is_rehydrate {
                // Dynamic/skinned BLASes rebuild every frame with the same
                // immutable meshlet IB: cache the decoded buffer once.
                self.cached_meshlet_ib(list, work, index_buffer, index_count, vertex_count, flip_winding)
            } else {
                // Static rehydrated BLASes are built once: pack into the
                // shared batch upload chunk without allocating per-mesh buffers.
                let decode_started = std::time::Instant::now();
                let decoded_ib = decode_title_meshlet_ib(index_buffer, index_count, vertex_count, flip_winding, stage);
                prep_add(2, decode_started);
                decoded_ib.map(
                    |(off, n)| {
                        STATS[9].fetch_add(1, Ordering::Relaxed);
                        STATS[15].fetch_add(u64::from(n) * 2, Ordering::Relaxed);
                        staged |= 2;
                        (off, n)
                    },
                )
            };
            let Some((ib, decoded_icount)) = decoded else {
                static BAD_MIB: AtomicU64 = AtomicU64::new(0);
                if BAD_MIB.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        rehydrate = b.is_rehydrate,
                        dest = format_args!("{:#x}", b.dest_va),
                        ib = format_args!("{index_buffer:#x}"),
                        index_count,
                        vertex_count,
                        "hwrt: failed to decode title meshlet IB; geometry given inactive"
                    );
                }
                return None;
            };
            (ib, decoded_icount, DXGI_FORMAT_R16_UINT, vertex_count)
        } else {
            let ifmt = pc_index_format(index_format);
            if index_count > 0 || (index_buffer != 0 && ifmt != DXGI_FORMAT_UNKNOWN) {
                if index_buffer == 0
                    || index_count < 3
                    || !matches!(ifmt, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT)
                {
                    return None;
                }
                let icount = (index_count / 3) * 3;
                let isize = if ifmt == DXGI_FORMAT_R16_UINT { 2u64 } else { 4u64 };
                let ibytes = u64::from(icount).saturating_mul(isize).max(4);
                let sh = crate::shadow::find(index_buffer, ibytes)?;
                sh.refresh(list, index_buffer, ibytes);
                work.keep_once(list, &sh.buffer);
                let ib_uav = crate::shadow::skin_order_on() && sh.allows_uav();
                let host_ib = sh.gpu(index_buffer);
                if host_ib == 0 || !host_ib.is_multiple_of(isize) {
                    return None;
                }
                let mut eff_vc = vertex_count;
                // Shared terrain/patch pools sometimes pass a sub-patch
                // `vertex_count` smaller than `max_idx + 1`: widen the vertex
                // count when the same shadow buffer covers it. What the CPU
                // reads is a hint only (a buffer it cannot read, or one the
                // card writes, may hold other indices): the indices the build
                // reads are clamped on the card against the count given.
                let perf = perf_on();
                let r16_always_in_bounds =
                    perf && ifmt == DXGI_FORMAT_R16_UINT && vertex_count > u32::from(u16::MAX);
                let ib_key = (index_buffer, icount, ifmt.0);
                let cached_max = if was_update_req && !r16_always_in_bounds {
                    self.validated_ibs.read().unwrap_or_else(|e| e.into_inner()).get(&ib_key).copied()
                } else {
                    None
                };
                let scanned_max = if r16_always_in_bounds {
                    None
                } else if let Some(m) = cached_max {
                    Some(m)
                } else if soft_reads() {
                    let m = if perf {
                        HW_RT_SCRATCH.with(|cell| {
                            let mut s = cell.borrow_mut();
                            let got = read_title_into(index_buffer, ibytes as usize, &mut s.read_buf).then(|| {
                                if ifmt == DXGI_FORMAT_R16_UINT {
                                    s.read_buf[..icount as usize * 2]
                                        .chunks_exact(2)
                                        .map(|c| u32::from(u16::from_le_bytes([c[0], c[1]])))
                                        .max()
                                        .unwrap_or(0)
                                } else {
                                    s.read_buf[..icount as usize * 4]
                                        .chunks_exact(4)
                                        .map(|c| word_at(c, 0))
                                        .max()
                                        .unwrap_or(0)
                                }
                            });
                            trim_scratch_vec(&mut s.read_buf, SCRATCH_RETAIN_MAX);
                            got
                        })
                    } else {
                        read_title(index_buffer, ibytes as usize).map(|b| {
                            if ifmt == DXGI_FORMAT_R16_UINT {
                                b[..icount as usize * 2]
                                    .chunks_exact(2)
                                    .map(|c| u32::from(u16::from_le_bytes([c[0], c[1]])))
                                    .max()
                                    .unwrap_or(0)
                            } else {
                                b[..icount as usize * 4].chunks_exact(4).map(|c| word_at(c, 0)).max().unwrap_or(0)
                            }
                        })
                    };
                    if let Some(m) = m
                        && !b.is_rehydrate
                    {
                        self.validated_ibs.write().unwrap_or_else(|e| e.into_inner()).insert(ib_key, m);
                    }
                    m
                } else if title_readable(index_buffer, ibytes) {
                    let m: u32 = if ifmt == DXGI_FORMAT_R16_UINT {
                        // SAFETY: `title_readable` verified `ibytes`.
                        unsafe { std::slice::from_raw_parts(index_buffer as *const u16, icount as usize) }
                            .iter()
                            .copied()
                            .max()
                            .map_or(0, u32::from)
                    } else {
                        // SAFETY: `title_readable` verified `ibytes`.
                        unsafe { std::slice::from_raw_parts(index_buffer as *const u32, icount as usize) }
                            .iter()
                            .copied()
                            .max()
                            .unwrap_or(0)
                    };
                    if !b.is_rehydrate {
                        self.validated_ibs.write().unwrap_or_else(|e| e.into_inner()).insert(ib_key, m);
                    }
                    Some(m)
                } else {
                    None
                };
                if let Some(max_idx) = scanned_max
                    && max_idx >= vertex_count
                {
                    let exp_vc = max_idx.saturating_add(1);
                    let exp_bytes = u64::from(max_idx)
                        .saturating_mul(vstride)
                        .saturating_add(format_bytes(vfmt).max(vstride));
                    if !vb_staged
                        && let Some(sh_exp) = crate::shadow::find(vertex_buffer, exp_bytes)
                        && sh_exp.gpu(vertex_buffer) == host_vb
                    {
                        sh_exp.refresh(list, vertex_buffer, exp_bytes);
                        work.keep_once(list, &sh_exp.buffer);
                        eff_vc = exp_vc;
                    } else {
                        // Before, the whole geometry was left out (and those
                        // after it took its `GeometryIndex`): now only its
                        // triangles past the vertex count degenerate.
                        SANITY[3].fetch_add(1, Ordering::Relaxed);
                        static OOB_IB: AtomicU64 = AtomicU64::new(0);
                        if OOB_IB.fetch_add(1, Ordering::Relaxed) < 16 {
                            tracing::warn!(
                                rehydrate = b.is_rehydrate,
                                dest = format_args!("{:#x}", b.dest_va),
                                console_ifmt = index_format,
                                vertex_count,
                                icount,
                                max_idx,
                                "hwrt: BLAS index past the vertex count; those triangles degenerate"
                            );
                        }
                    }
                }
                // The build's indices: the title's copied on the card, each
                // triangle naming a vertex at or past `eff_vc` made `0,0,0`.
                let tris = icount / 3;
                if tris > SANITIZE_MOST {
                    return None;
                }
                let dst = self.work(list, work, u64::from(tris) * 12)?;
                #[cfg(feature = "diagnostics")]
                list.note_op(|| format!("hardware RT: index clamp, {tris} triangles, {eff_vc} vertices"));
                self.sanitize(list4, work, 1, ib_uav, host_ib, dst, tris, eff_vc, u32::from(isize == 4));
                *bound = true;
                SANITY[0].fetch_add(1, Ordering::Relaxed);
                (dst, icount, DXGI_FORMAT_R32_UINT, eff_vc)
            } else {
                let vc = (vertex_count / 3) * 3;
                if vc < 3 {
                    return None;
                }
                (0, 0, DXGI_FORMAT_UNKNOWN, vc)
            }
        };

        // Float positions from the title's buffer: copied on the card with
        // those not finite or farther than 1e10 made NaN (an inactive
        // triangle). Packed formats cannot hold such values.
        if !vb_staged && matches!(vfmt, DXGI_FORMAT_R32G32B32_FLOAT | DXGI_FORMAT_R32G32_FLOAT) {
            if vcount_eff > SANITIZE_MOST {
                return None;
            }
            let dst = self.work(list, work, u64::from(vcount_eff) * 12)?;
            let components = if vfmt == DXGI_FORMAT_R32G32B32_FLOAT { 3 } else { 2 };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("hardware RT: vertex copy, {vcount_eff} vertices"));
            self.sanitize(list4, work, 2, vb_uav, host_vb, dst, vcount_eff, vstride as u32, components);
            *bound = true;
            SANITY[1].fetch_add(1, Ordering::Relaxed);
            (vfmt, host_vb, vstride) = (DXGI_FORMAT_R32G32B32_FLOAT, dst, 12);
        }

        // A build deferred past the frame the title recorded it in takes the
        // transform as it was then ([`OwnedGeometry::Triangles::tx_copy`]);
        // `VICTORY_HW_RT_TX_COPY=0`: the title's memory at build time, as before.
        let deferred_tx = (tx_copy_on() && crate::frame::current() != asked).then_some(tx_copy).flatten();
        let host_tx = if let Some(words) = deferred_tx {
            let tx_off = align_stage(stage);
            for w in words {
                stage.extend_from_slice(&w.to_le_bytes());
            }
            staged |= 4;
            tx_off
        } else if transform3x4 != 0 {
            if let Some(sh) = crate::shadow::find(transform3x4, 48) {
                sh.refresh(list, transform3x4, 48);
                work.keep_once(list, &sh.buffer);
                let tx = sh.gpu(transform3x4);
                if tx.is_multiple_of(16) {
                    tx
                } else if let Some(words) = transform_words(transform3x4) {
                    let tx_off = align_stage(stage);
                    for w in words {
                        stage.extend_from_slice(&w.to_le_bytes());
                    }
                    staged |= 4;
                    tx_off
                } else {
                    0
                }
            } else {
                0
            }
        } else {
            0
        };

        Some((
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: host_tx,
                        IndexFormat: ifmt_eff,
                        VertexFormat: vfmt,
                        IndexCount: icount,
                        VertexCount: vcount_eff,
                        IndexBuffer: host_ib,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: host_vb,
                            StrideInBytes: vstride,
                        },
                    },
                },
            },
            staged,
        ))
    }

    /// `bound`: set when it bound a pipeline of its own (the title's are set
    /// again before its next dispatch, `crate::list::external`).
    fn execute_build(&self, list: &HostList, bound: &mut bool, b: &OwnedBuild) {
        if !b.is_tlas {
            self.execute_blas_batch(list, bound, std::slice::from_ref(b));
            return;
        }
        let _span = crate::timeline::span("hwrt: TLAS build");
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        if b.dest_va == 0 {
            return;
        }
        let perf = perf_on();
        let started = std::time::Instant::now();
        let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
        let mut flags = pc_build_flags(b.flags, want_compaction);
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        {
            // --- TLAS BUILD ---
            // Always perform full TLAS rebuild (fast on RT cores, avoids stale
            // instance-count / source-mismatch hazards).
            flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
            let allow_update =
                (flags.0 & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0) != 0;

            let n = b.num_descs;
            let mut host_inst_va = 0u64;
            let mut dst_inst_used: Option<ID3D12Resource> = None;
            let mut used_buf_post: Option<ID3D12Resource> = None;
            let mut stats_buf_post: Option<ID3D12Resource> = None;
            let mut stats_snap_perf: Option<(u32, u32, u64)> = None;
            let mut built_tlas: Option<Arc<Mutex<Option<Weak<HostAs>>>>> = None;
            if tlas_instances_allowed(n, perf) && b.instance_descs_va != 0 && tlas_instances_on() {
                let ibytes = u64::from(n) * 64;
                let Some(src_shadow) = crate::shadow::find(b.instance_descs_va, ibytes) else {
                    tracing::warn!(
                        va = format_args!("{:#x}", b.instance_descs_va),
                        n,
                        "hwrt: TLAS InstanceDescs shadow not found"
                    );
                    return;
                };
                src_shadow.refresh(list, b.instance_descs_va, ibytes);
                list.keep(&src_shadow.buffer);
                let src_gpu = src_shadow.gpu(b.instance_descs_va);
                let src_bias = (src_gpu & 15) as u32;
                let src_aligned = src_gpu & !15;

                // Instances of this build's own: another list's remap, or
                // another execution of this one in flight, never writes them.
                let Some((dst_inst_buf, _)) = self.lease(list, ibytes) else {
                    return;
                };
                // Snapshot-at-submit hash table of all currently live BLAS mappings!
                // Rebuilt in cached CPU RAM only when `as_map_version` changes and
                // sequentially copied into the upload chunk (zero WC memory reads).
                let approx_blas = self.queue.lock().unwrap_or_else(|e| e.into_inner()).waiting.len()
                    + self.lru.lock().unwrap_or_else(|e| e.into_inner()).evicted.len()
                    + self.as_map.read().unwrap_or_else(|e| e.into_inner()).len();
                let cap = ((approx_blas + 1024) * 2).next_power_of_two().max(4096) as u32;
                let table_bytes = u64::from(cap) * 16;
                let tlas_va = b.dest_va;
                // The marks of the BLASes its instances name (#3706): a
                // word per slot, copied back, read when the list is reset.
                let Some((used_buf, used_va)) = self.lease(list, u64::from(cap) * 4) else {
                    return;
                };
                let Some((readback, rb_bucket)) = self.readback(u64::from(cap) * 4) else {
                    return;
                };
                let given: Arc<Mutex<Option<Arc<BlasRefs>>>> = Arc::new(Mutex::new(None));
                let given_fill = given.clone();
                let target_tlas: Arc<Mutex<Option<Weak<HostAs>>>> = Arc::new(Mutex::new(None));
                let target_tlas_fill = target_tlas.clone();
                built_tlas = Some(target_tlas);
                let fill_table = move |dst_ptr: usize| {
                    let Some(mgr) = manager() else { return };
                    let t0 = std::time::Instant::now();
                    let refs = mgr.fill_blas_table(cap, dst_ptr as *mut [u64; 2]);
                    *given_fill.lock().unwrap_or_else(|e| e.into_inner()) = Some(refs.clone());
                    // Attach the BLAS refs to the exact `HostAs` built by this
                    // list (held alive via `list.hold` until GPU completion),
                    // even if a later worker thread already replaced `as_map[tlas_va]`.
                    let target = target_tlas_fill
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                        .and_then(Weak::upgrade);
                    let old = match target {
                        Some(tlas) => tlas.refs.lock().unwrap_or_else(|e| e.into_inner()).replace(refs),
                        None => {
                            let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
                            match map.get(&tlas_va).filter(|e| e.kind == AsKind::Tlas) {
                                Some(tlas) => tlas.refs.lock().unwrap_or_else(|e| e.into_inner()).replace(refs),
                                None => Some(refs),
                            }
                        }
                    };
                    if let Some(old) = old {
                        retire(old);
                    }
                    STATS[13].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                };
                let table_buf = if upload_pool_on() {
                    let Some((buf, _, ptr)) = self.upload_lease(list, table_bytes) else {
                        return;
                    };
                    let dst = ptr as usize;
                    list.at_submit(move || fill_table(dst));
                    buf
                } else {
                    let Some(buf) = list.plane_upload(table_bytes, (0, 0), fill_table) else {
                        return;
                    };
                    list.keep(&buf);
                    buf
                };
                let stamp = self.lru.lock().unwrap_or_else(|e| e.into_inner()).submit(crate::frame::current());
                list.keep(&readback);
                list.hold(Box::new(Feedback { stamp, cap, readback: Some(readback.clone()), bucket: rb_bucket, table: given }));

                let next_tlas_n = STATS[2].load(Ordering::Relaxed) + 1;
                let (stats_buf, stats_rb_copy) = {
                    let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                    list.keep(&pool.stats);
                    let rb_copy = if perf {
                        if let Some((ref rb, ptr)) = pool.stats_rb {
                            let plan_preview = TlasBarrierPlan::for_build(
                                true,
                                skin_sync_on(),
                                true,
                                true,
                                next_tlas_n,
                            );
                            if plan_preview.fold_stats_barriers {
                                // SAFETY: persistently mapped 256-byte readback buffer.
                                let words = unsafe { std::slice::from_raw_parts(ptr, 4) };
                                stats_snap_perf = Some((
                                    words[0],
                                    words[1],
                                    u64::from(words[2]) | (u64::from(words[3]) << 32),
                                ));
                                list.keep(rb);
                                Some(rb.clone())
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    (pool.stats.clone(), rb_copy)
                };
                let plan = TlasBarrierPlan::for_build(
                    perf,
                    skin_sync_on(),
                    true,
                    stats_rb_copy.is_some(),
                    next_tlas_n,
                );

                // Run GPU instance-VA remapping compute shader right before TLAS build.
                let params: [u32; 4] = [n, cap - 1, src_bias, stamp];
                #[cfg(feature = "diagnostics")]
                list.note_op(|| format!("hardware RT: instance remap, {n} instances (table {cap})"));
                let inst_to_read = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: unsafe { std::mem::transmute_copy(&dst_inst_buf) },
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        }),
                    },
                };
                // SAFETY: open list, live buffers kept on list, the title's binding is set again after it (`bound`).
                unsafe {
                    if plan.enhanced_pre_remap {
                        emit_uav_to_srv_or_build_barrier(&list4);
                    } else {
                        list4.ResourceBarrier(std::slice::from_ref(&uav_barrier));
                    }
                    let use_uav_remap = crate::shadow::skin_order_on() && src_shadow.allows_uav();
                    if let Some((uav_root, uav_pso)) = use_uav_remap.then(|| self.remap_uav.as_ref()).flatten() {
                        list4.SetComputeRootSignature(uav_root);
                        list4.SetPipelineState(uav_pso);
                        list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
                        list4.SetComputeRootUnorderedAccessView(1, src_aligned);
                    } else {
                        list4.SetComputeRootSignature(&self.remap_root);
                        list4.SetPipelineState(&self.remap_pso);
                        list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
                        list4.SetComputeRootShaderResourceView(1, src_aligned);
                    }
                    list4.SetComputeRootShaderResourceView(2, table_buf.GetGPUVirtualAddress());
                    list4.SetComputeRootUnorderedAccessView(3, dst_inst_buf.GetGPUVirtualAddress());
                    list4.SetComputeRootUnorderedAccessView(4, stats_buf.GetGPUVirtualAddress());
                    list4.SetComputeRootUnorderedAccessView(5, used_va);
                    list4.Dispatch(n.div_ceil(64), 1, 1);
                    if plan.fold_stats_barriers && let Some(ref rb) = stats_rb_copy {
                        list4.ResourceBarrier(&[
                            inst_to_read,
                            crate::host::transition(
                                &used_buf,
                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                D3D12_RESOURCE_STATE_COPY_SOURCE,
                            ),
                            crate::host::transition(
                                &stats_buf,
                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                D3D12_RESOURCE_STATE_COPY_SOURCE,
                            ),
                        ]);
                        list4.CopyBufferRegion(&readback, 0, &used_buf, 0, u64::from(cap) * 4);
                        list4.CopyBufferRegion(rb, 0, &stats_buf, 0, 32);
                        PERF_STATS[3].fetch_add(2, Ordering::Relaxed);
                        used_buf_post = Some(used_buf);
                        stats_buf_post = Some(stats_buf);
                    } else if !plan.used_to_uav_before_build {
                        list4.ResourceBarrier(&[
                            inst_to_read,
                            crate::host::transition(
                                &used_buf,
                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                D3D12_RESOURCE_STATE_COPY_SOURCE,
                            ),
                        ]);
                        list4.CopyBufferRegion(&readback, 0, &used_buf, 0, u64::from(cap) * 4);
                        PERF_STATS[3].fetch_add(3, Ordering::Relaxed);
                        used_buf_post = Some(used_buf);
                    } else {
                        list4.ResourceBarrier(&[
                            inst_to_read,
                            crate::host::transition(
                                &used_buf,
                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                D3D12_RESOURCE_STATE_COPY_SOURCE,
                            ),
                        ]);
                        list4.CopyBufferRegion(&readback, 0, &used_buf, 0, u64::from(cap) * 4);
                        list4.ResourceBarrier(&[crate::host::transition(
                            &used_buf,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        )]);
                    }
                    host_inst_va = dst_inst_buf.GetGPUVirtualAddress();
                }
                *bound = true;
                dst_inst_used = Some(dst_inst_buf);
            }

            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: flags,
                NumDescs: if host_inst_va != 0 { n } else { 0 },
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    InstanceDescs: host_inst_va,
                },
            };
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            // SAFETY: valid inputs and out pointer.
            unsafe { self.device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
            let restore_post_on_err = || {
                if !perf {
                    return;
                }
                let mut restore = Vec::with_capacity(3);
                if let Some(ref b) = dst_inst_used {
                    restore.push(crate::host::transition(
                        b,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ));
                }
                if let Some(ref b) = used_buf_post {
                    restore.push(crate::host::transition(
                        b,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ));
                }
                if let Some(ref b) = stats_buf_post {
                    restore.push(crate::host::transition(
                        b,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ));
                }
                if !restore.is_empty() {
                    // SAFETY: open list, live resources kept on list.
                    unsafe { list4.ResourceBarrier(&restore) };
                }
            };
            let Some((_, scratch_va)) = self.lease(list, info.ScratchDataSizeInBytes) else {
                restore_post_on_err();
                return;
            };
            let Some((dest_as, fresh)) = self.alloc_or_reuse_as(
                b.dest_va,
                AsKind::Tlas,
                info.ResultDataMaxSizeInBytes,
                allow_update,
                flags.0,
                0,
                Vec::new(),
                inputs.NumDescs,
                false,
            ) else {
                restore_post_on_err();
                return;
            };
            if let Some(ref slot) = built_tlas {
                *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::downgrade(&dest_as));
            }
            list.keep(&dest_as.buffer);
            // Hold `Arc<HostAs>` on this command list until it resets after GPU
            // completion so concurrent worker builds see `strong_count > 1` and
            // never overwrite an in-flight TLAS in place.
            list.hold(Box::new(dest_as.clone()));
            if crate::shadow::skin_order_on() {
                let tlas_va = b.dest_va;
                let list_ptr = std::ptr::from_ref(list) as usize;
                dest_as.recorded_on.store(list_ptr, Ordering::Relaxed);
                let submitted_tlas = dest_as.clone();
                list.at_submit(move || {
                    let Some(mgr) = manager() else { return };
                    let submit_gen = mgr.tlas_submit_gen.fetch_add(1, Ordering::AcqRel) + 1;
                    submitted_tlas.submit_gen.store(submit_gen, Ordering::Release);
                    submitted_tlas.submitted.store(true, Ordering::Release);
                    let old = mgr
                        .shown_tlas
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(tlas_va, submitted_tlas.clone());
                    if let Some(old) = old {
                        retire(old);
                    }
                });
                // Defer shader-visible descriptor heap SRV updates until AFTER
                // `BuildRaytracingAccelerationStructure` completes on the GPU so
                // in-flight previous-frame RayQuery shaders never read an unbuilt
                // or `tlas_pool`-recycled TLAS (`nvlddmkm 153` `DEVICE_HUNG`).
                list.hold(Box::new(RefreshTlasAfterGpu {
                    console_va: tlas_va,
                    tlas: dest_as.clone(),
                }));
            } else if fresh {
                let tlas_va = b.dest_va;
                let tlas_gpu = dest_as.gpu_va;
                let tlas_buf = dest_as.buffer.clone();
                list.at_submit(move || {
                    crate::descriptor::refresh_tlas_views(tlas_va, tlas_gpu, &tlas_buf);
                });
            }

            // SAFETY: open list, live resources kept on list.
            unsafe {
                list4.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: dest_as.gpu_va,
                        Inputs: inputs,
                        SourceAccelerationStructureData: 0,
                        ScratchAccelerationStructureData: scratch_va,
                    },
                    None,
                );
                if perf {
                    let mut post = Vec::with_capacity(4);
                    post.push(uav_barrier);
                    if let Some(ref dst_inst_buf) = dst_inst_used {
                        post.push(crate::host::transition(
                            dst_inst_buf,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        ));
                    }
                    if let Some(ref used_buf) = used_buf_post {
                        post.push(crate::host::transition(
                            used_buf,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        ));
                    }
                    if let Some(ref stats_buf) = stats_buf_post {
                        post.push(crate::host::transition(
                            stats_buf,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        ));
                        PERF_STATS[3].fetch_add(1, Ordering::Relaxed);
                    }
                    list4.ResourceBarrier(&post);
                } else if let Some(ref dst_inst_buf) = dst_inst_used {
                    let inst_to_uav = D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(
                                D3D12_RESOURCE_TRANSITION_BARRIER {
                                    pResource: std::mem::transmute_copy(dst_inst_buf),
                                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                    StateBefore: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                    StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                },
                            ),
                        },
                    };
                    list4.ResourceBarrier(&[uav_barrier, inst_to_uav]);
                } else {
                    list4.ResourceBarrier(&[uav_barrier]);
                }
            }
            self.emit_postbuild(list, &list4, dest_as.gpu_va, info.ResultDataMaxSizeInBytes, &b.postbuild);
            STATS[13].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            let tlas_n = STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
            // The card's counts are copied back at every TLAS build when legacy
            // (!perf) or throttled & barrier-folded every 60th TLAS under perf:
            // the 5 s line reads its instances masked for a BLAS not built yet.
            {
                let (remap_matched, remap_missed, first_missed_blas) = if perf {
                    if !(tlas_n <= 5 || tlas_n.is_multiple_of(600)) {
                        return;
                    }
                    stats_snap_perf.unwrap_or_else(|| {
                        let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some((_, ptr)) = pool.stats_rb {
                            // SAFETY: persistently mapped 256-byte readback buffer.
                            let words = unsafe { std::slice::from_raw_parts(ptr, 4) };
                            (words[0], words[1], u64::from(words[2]) | (u64::from(words[3]) << 32))
                        } else {
                            (0, 0, 0)
                        }
                    })
                } else {
                    let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some((ref rb, ptr)) = pool.stats_rb {
                        // Zero-stall read of the previously completed snapshot,
                        // then queue a fresh GPU copy of `pool.stats` for the next log.
                        // SAFETY: persistently mapped 256-byte readback buffer.
                        let words = unsafe { std::slice::from_raw_parts(ptr, 4) };
                        let matched = words[0];
                        let missed = words[1];
                        let miss_va = u64::from(words[2]) | (u64::from(words[3]) << 32);
                        list.keep(&pool.stats);
                        list.keep(rb);
                        let to_src = D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                Transition: std::mem::ManuallyDrop::new(
                                    D3D12_RESOURCE_TRANSITION_BARRIER {
                                        pResource: unsafe { std::mem::transmute_copy(&pool.stats) },
                                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                    },
                                ),
                            },
                        };
                        let to_uav = D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                Transition: std::mem::ManuallyDrop::new(
                                    D3D12_RESOURCE_TRANSITION_BARRIER {
                                        pResource: unsafe { std::mem::transmute_copy(&pool.stats) },
                                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    },
                                ),
                            },
                        };
                        // SAFETY: open list, buffers kept on list.
                        unsafe {
                            list4.ResourceBarrier(&[to_src]);
                            list4.CopyBufferRegion(rb, 0, &pool.stats, 0, 32);
                            list4.ResourceBarrier(&[to_uav]);
                        }
                        (matched, missed, miss_va)
                    } else {
                        (0, 0, 0)
                    }
                };
                if !(tlas_n <= 5 || tlas_n.is_multiple_of(600)) {
                    return;
                }
                let live = self.as_map.read().unwrap_or_else(|e| e.into_inner()).len();
                tracing::info!(
                    tlas_builds = tlas_n,
                    blas_builds = STATS[0].load(Ordering::Relaxed),
                    blas_refits = STATS[1].load(Ordering::Relaxed),
                    blas_update_fb = STATS[10].load(Ordering::Relaxed),
                    blas_waves = STATS[11].load(Ordering::Relaxed),
                    blas_prep_ms = STATS[12].load(Ordering::Relaxed) / 1000,
                    tlas_prep_ms = STATS[13].load(Ordering::Relaxed) / 1000,
                    rehydrates = STATS[3].load(Ordering::Relaxed),
                    copies = STATS[4].load(Ordering::Relaxed),
                    evictions = STATS[5].load(Ordering::Relaxed),
                    tlas_hits = STATS[6].load(Ordering::Relaxed),
                    tlas_misses = STATS[7].load(Ordering::Relaxed),
                    q24_vbs = STATS[8].load(Ordering::Relaxed),
                    meshlet_ibs = STATS[9].load(Ordering::Relaxed),
                    remap_matched,
                    remap_missed,
                    first_missed_blas = format_args!("{first_missed_blas:#x}"),
                    live_as = live,
                    instances = inputs.NumDescs,
                    dest_va = format_args!("{:#x}", b.dest_va),
                    "hwrt: built native DXR TLAS"
                );
            }
        }
    }

    fn emit_postbuild(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        as_gpu_va: u64,
        told: u64,
        descs: &[(u64, u32)],
    ) {
        if descs.is_empty() {
            return;
        }
        let pb_buf = {
            let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            list.keep(&pool.postbuild);
            pool.postbuild.clone()
        };
        // The title can copy a size answer later in this command list. The
        // write promotes the shadow to COPY_DEST, so it must go back to COMMON
        // before another access can promote it for reading (GTAHub #4).
        let copy_dest_to_common = |buffer: &ID3D12Resource| {
            crate::host::transition(buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)
        };
        for &(dest_va, info_type) in descs {
            if dest_va == 0 {
                continue;
            }
            let (pc_type, bytes) = match postbuild_answer(info_type, told) {
                PostbuildAnswer::Skip => continue,
                PostbuildAnswer::Size(size) => {
                    let Some(sh) = crate::shadow::find(dest_va, 8) else {
                        continue;
                    };
                    sh.refresh(list, dest_va, 8);
                    sh.gpu_writes(list, dest_va, 8);
                    list.note_buffer_write();
                    list.keep(&sh.buffer);
                    // SAFETY: live buffer.
                    let at = unsafe { sh.buffer.GetGPUVirtualAddress() } + sh.offset(dest_va);
                    let words = [(0u64, size as u32), (4, (size >> 32) as u32)].map(|(k, v)| {
                        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: at + k, Value: v }
                    });
                    // SAFETY: open list; the shadow buffer is written by
                    // copies here as below (common state, promoted).
                    unsafe {
                        list4.WriteBufferImmediate(2, words.as_ptr(), None);
                        list4.ResourceBarrier(&[copy_dest_to_common(&sh.buffer)]);
                    }
                    continue;
                }
                PostbuildAnswer::Host(t, bytes) => (t, bytes),
            };
            let Some(sh) = crate::shadow::find(dest_va, bytes) else {
                continue;
            };
            sh.refresh(list, dest_va, bytes);
            sh.gpu_writes(list, dest_va, bytes);
            list.note_buffer_write();
            list.keep(&sh.buffer);
            let pb_desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                // SAFETY: live resource.
                DestBuffer: unsafe { pb_buf.GetGPUVirtualAddress() },
                InfoType: pc_type,
            };
            let to_src = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: unsafe { std::mem::transmute_copy(&pb_buf) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
            };
            let to_uav = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: unsafe { std::mem::transmute_copy(&pb_buf) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    }),
                },
            };
            // SAFETY: open list, live buffers kept on list.
            unsafe {
                list4.EmitRaytracingAccelerationStructurePostbuildInfo(&pb_desc, &[as_gpu_va]);
                list4.ResourceBarrier(&[to_src]);
                list4.CopyBufferRegion(&sh.buffer, sh.offset(dest_va), &pb_buf, 0, bytes);
                list4.ResourceBarrier(&[to_uav, copy_dest_to_common(&sh.buffer)]);
            }
        }
    }

    fn execute_copy(&self, list: &HostList, dest: u64, src: u64, _mode: u32) {
        if dest == 0 || src == 0 || dest == src {
            return;
        }
        let mut is_blas = false;
        let replaced = {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&src).cloned() {
                is_blas = existing.kind == AsKind::Blas;
                // Zero-overhead Arc copy; `alloc_or_reuse_as` checks `Arc::strong_count`
                // so a future build/update at `src` allocates a fresh buffer without
                // mutating `dest`!
                if is_blas {
                    self.show_copy(list, dest, src);
                }
                STATS[4].fetch_add(1, Ordering::Relaxed);
                map.insert(dest, existing)
            } else {
                None
            }
        };
        drop(replaced);
        if is_blas {
            if perf_on() {
                // `show_copy` updates `mgr.shown` and bumps `as_map_version` at submit time.
                PERF_STATS[6].fetch_add(1, Ordering::Relaxed);
            } else {
                self.as_map_version.fetch_add(1, Ordering::Release);
            }
            self.lru.lock().unwrap_or_else(|e| e.into_inner()).copied(dest, src, crate::frame::current());
        }
    }
}

fn manager() -> Option<&'static HwRtManager> {
    static MGR: OnceLock<Option<HwRtManager>> = OnceLock::new();
    MGR.get_or_init(|| {
        let host = host()?;
        if !supported(&host.device) {
            tracing::warn!(
                tier = raytracing_tier(&host.device).0,
                "VICTORY_HW_RT=1 requested, but host GPU lacks DXR 1.1"
            );
            return None;
        }
        HwRtManager::new(&host.device)
            .inspect_err(|e| tracing::warn!(error = %e, "hwrt: failed to initialize DXR 1.1 manager"))
            .ok()
    })
    .as_ref()
}

// ---------------------------------------------------------------------------
// Public API for `victory-hle` (`XboxBvhBuilder.dll`) and `victory-gpu`
// ---------------------------------------------------------------------------

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`.
pub fn prebuild_info(
    inputs: *const XboxBuildInputs,
    _stream_desc: *const u8,
    out: *mut XboxPrebuildInfo,
) {
    if out.is_null() {
        return;
    }
    // SAFETY: checked non-null out pointer.
    let out = unsafe { &mut *out };
    *out = XboxPrebuildInfo {
        result_data_max_size: 256,
        scratch_data_size: 256,
        update_scratch_data_size: 256,
    };
    if inputs.is_null() {
        return;
    }
    let Some(mgr) = manager() else { return };
    // SAFETY: checked non-null inputs.
    let inp = unsafe { inputs.read_unaligned() };
    let mut host_geoms = Vec::new();
    let host_inputs = if inp.kind == 0 {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: pc_build_flags(inp.flags, false),
            NumDescs: inp.num_descs,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        }
    } else if perf_on() {
        // Direct conversion without allocating intermediate `Vec<OwnedGeometry>`
        // or reading 48-byte transforms from title memory (`prebuild_info` only
        // inspects non-zero vs zero `Transform3x4`).
        if inp.kind == 1 && inp.num_descs > 0 && inp.descs != 0 {
            let n = inp.num_descs as usize;
            host_geoms.reserve(n);
            for i in 0..n {
                let g = if inp.descs_layout == 1 {
                    // SAFETY: ARRAY_OF_POINTERS layout.
                    let ptr = unsafe { *(inp.descs as *const *const XboxGeometryDesc).add(i) };
                    if ptr.is_null() {
                        continue;
                    }
                    // SAFETY: non-null geometry descriptor pointer.
                    unsafe { ptr.read_unaligned() }
                } else {
                    // SAFETY: contiguous ARRAY layout.
                    unsafe { (inp.descs as *const XboxGeometryDesc).add(i).read_unaligned() }
                };
                if g.kind == 0 {
                    let transform3x4 = g.data[0];
                    let index_format = g.data[1] as u32;
                    let vertex_format = (g.data[1] >> 32) as u32;
                    let index_count = g.data[2] as u32;
                    let vertex_count = (g.data[2] >> 32) as u32;
                    let vertex_stride = g.data[5];
                    let vfmt = pc_vertex_format(vertex_format);
                    if dxr_vertex_align(vfmt).is_none() || vertex_count == 0 {
                        continue;
                    }
                    let ifmt_raw = pc_index_format(index_format);
                    let (ifmt, icount) = if index_count > 0 {
                        if !matches!(ifmt_raw, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT) {
                            continue;
                        }
                        (ifmt_raw, (index_count / 3) * 3)
                    } else {
                        (DXGI_FORMAT_UNKNOWN, 0)
                    };
                    host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS((g.flags & 0x3) as i32),
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                                Transform3x4: if transform3x4 != 0 { 16 } else { 0 },
                                IndexFormat: ifmt,
                                VertexFormat: vfmt,
                                IndexCount: icount,
                                VertexCount: vertex_count,
                                IndexBuffer: 0,
                                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                    StartAddress: 0,
                                    StrideInBytes: if vertex_format == TITLE_QUANT24_VFMT {
                                        12
                                    } else {
                                        (vertex_stride & 0x7FFF).max(format_bytes(vfmt))
                                    },
                                },
                            },
                        },
                    });
                } else {
                    let count = g.data[0];
                    let stride = g.data[2];
                    if count == 0 || stride < 24 || !stride.is_multiple_of(8) {
                        continue;
                    }
                    host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS((g.flags & 0x3) as i32),
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                                AABBCount: count,
                                AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                    StartAddress: 0,
                                    StrideInBytes: stride,
                                },
                            },
                        },
                    });
                }
            }
        }
        if host_geoms.is_empty() {
            return;
        }
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: pc_build_flags(inp.flags, false),
            NumDescs: host_geoms.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: host_geoms.as_ptr(),
            },
        }
    } else {
        // SAFETY: title passed valid geometry descriptors for `num_descs`.
        let geoms = unsafe { read_geometries(&inp) };
        host_geoms.reserve(geoms.len());
        for g in geoms {
            match g {
                OwnedGeometry::Triangles {
                    flags,
                    transform3x4,
                    index_format,
                    vertex_format,
                    index_count,
                    vertex_count,
                    vertex_stride,
                    ..
                } => {
                    let vfmt = pc_vertex_format(vertex_format);
                    if dxr_vertex_align(vfmt).is_none() || vertex_count == 0 {
                        continue;
                    }
                    let ifmt_raw = pc_index_format(index_format);
                    let (ifmt, icount) = if index_count > 0 {
                        if !matches!(ifmt_raw, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT) {
                            continue;
                        }
                        (ifmt_raw, (index_count / 3) * 3)
                    } else {
                        (DXGI_FORMAT_UNKNOWN, 0)
                    };
                    host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                                // Only non-zero vs zero matters for prebuild sizing.
                                Transform3x4: if transform3x4 != 0 { 16 } else { 0 },
                                IndexFormat: ifmt,
                                VertexFormat: vfmt,
                                IndexCount: icount,
                                VertexCount: vertex_count,
                                IndexBuffer: 0,
                                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                    StartAddress: 0,
                                    StrideInBytes: if vertex_format == TITLE_QUANT24_VFMT {
                                        12
                                    } else {
                                        (vertex_stride & 0x7FFF).max(format_bytes(vfmt))
                                    },
                                },
                            },
                        },
                    });
                }
                OwnedGeometry::Aabbs {
                    flags,
                    count,
                    stride,
                    ..
                } => {
                    if count == 0 || stride < 24 {
                        continue;
                    }
                    host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                                AABBCount: count,
                                AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                    StartAddress: 0,
                                    StrideInBytes: stride,
                                },
                            },
                        },
                    });
                }
            }
        }
        if host_geoms.is_empty() {
            return;
        }
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: pc_build_flags(inp.flags, false),
            NumDescs: host_geoms.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: host_geoms.as_ptr(),
            },
        }
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: valid inputs and out pointer.
    unsafe { mgr.device5.GetRaytracingAccelerationStructurePrebuildInfo(&host_inputs, &mut info) };
    // Return aligned sizes; keep title scratch tiny since host manages its own VRAM scratch.
    out.result_data_max_size = told_size(info.ResultDataMaxSizeInBytes);
    out.scratch_data_size = 256;
    out.update_scratch_data_size = 256;
}

/// The size the title is told a structure takes: the host's, at least
/// 256 bytes and a multiple of 256 (the structures' address alignment), so
/// what the title places after it stays aligned.
fn told_size(host: u64) -> u64 {
    host.max(256).next_multiple_of(256)
}

/// How a postbuild-info request of the title is answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PostbuildAnswer {
    /// Written as a constant (`WriteBufferImmediate`, two dwords): a size.
    Size(u64),
    /// Emitted by the host and copied: this type, this many bytes.
    Host(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE, u64),
    Skip,
}

/// The compacted and current sizes are the size told at prebuild
/// ([`told_size`]), as the title's own builder path answers them
/// (`VICTORY_BVH_SIZE_ANSWER`, on by default): the title copies the
/// structure into memory of that size and places what follows after it.
/// The host's own numbers are another card's layout, with no promise of
/// being a multiple of 256, and nothing of the title's structure memory is
/// read on this path (the host holds the structures), so only the
/// placement they cause matters (#3706: misaligned views on NVIDIA).
fn postbuild_answer(info_type: u32, told: u64) -> PostbuildAnswer {
    match info_type {
        0 | 3 => PostbuildAnswer::Size(told_size(told)),
        2 => PostbuildAnswer::Host(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION, 16),
        _ => PostbuildAnswer::Skip,
    }
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X`.
pub fn build_batched2(list: This, num_descs: u32, descs: *const XboxBatchedBuildDesc2) {
    if list.is_null() || descs.is_null() || num_descs == 0 {
        return;
    }
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        let is_tlas = d.desc.inputs.kind == 0;
        // SAFETY: valid geometry array when BLAS.
        let geometries = unsafe { read_geometries(&d.desc.inputs) };
        let mut postbuild = Vec::new();
        if d.num_postbuild_info_descs > 0 && !d.postbuild_info_descs.is_null() {
            for j in 0..d.num_postbuild_info_descs as usize {
                // SAFETY: title passed `num_postbuild_info_descs` descriptors.
                let p = unsafe { d.postbuild_info_descs.add(j).read_unaligned() };
                postbuild.push((p.dest_buffer, p.info_type));
            }
        }
        builds.push(OwnedBuild {
            dest_va: d.desc.dest_va,
            source_va: d.desc.source_va,
            is_tlas,
            is_rehydrate: false,
            flags: d.desc.inputs.flags,
            num_descs: d.desc.inputs.num_descs,
            instance_descs_va: if is_tlas { d.desc.inputs.descs } else { 0 },
            geometries,
            postbuild,
        });
    }
    crate::list::record_hwrt(list, HwRtOp::Build(builds));
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructure`.
pub fn build_single(
    list: This,
    desc: *const XboxBuildDesc,
    num_postbuild: u32,
    postbuild: *const XboxPostbuildDesc,
) {
    if list.is_null() || desc.is_null() {
        return;
    }
    // SAFETY: checked non-null.
    let d = unsafe { desc.read_unaligned() };
    let batched = XboxBatchedBuildDesc2 {
        desc: d,
        num_postbuild_info_descs: num_postbuild,
        _pad: 0,
        postbuild_info_descs: postbuild,
        stream_desc: [0, 0],
    };
    build_batched2(list, 1, &batched);
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X` (and `BatchedX`).
/// Whether the title's rehydrated (console-built, static) BLASes are built
/// (`VICTORY_HW_RT_REHYDRATE=0`: left out, their instances masked, so static
/// geometry is missing from ray-traced reflections and shadows). A test: a
/// 4090 hung within 1-2 min with hardware RT in four runs, frame generation
/// and BLAS refits off too, each time right after rehydrates and TLAS builds.
fn rehydrate_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_HW_RT_REHYDRATE").is_none_or(|v| v != "0");
        if !on {
            tracing::warn!("hardware RT: the title's rehydrated BLASes are left out (VICTORY_HW_RT_REHYDRATE=0); static geometry is missing from RT");
        }
        on
    })
}

pub fn rehydrate_batched2(
    list: This,
    num_descs: u32,
    descs: *const XboxBuildDesc,
    _src_vas: *const u64,
) -> HRESULT {
    if list.is_null() || (num_descs > 0 && descs.is_null()) {
        return E_INVALIDARG;
    }
    if num_descs == 0 {
        return S_OK;
    }
    if !rehydrate_on() {
        // Never built: the TLAS masks their instances (a BLAS not in the map).
        STATS[3].fetch_add(u64::from(num_descs), Ordering::Relaxed);
        return S_OK;
    }
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        // SAFETY: rehydration descriptors contain full `D3D12_RAYTRACING_GEOMETRY_DESC` buffers!
        let geometries = unsafe { read_geometries(&d.inputs) };
        builds.push(OwnedBuild {
            dest_va: d.dest_va,
            source_va: 0,
            is_tlas: false,
            is_rehydrate: true,
            flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
            num_descs: d.inputs.num_descs,
            instance_descs_va: 0,
            geometries,
            postbuild: Vec::new(),
        });
    }
    STATS[3].fetch_add(u64::from(num_descs), Ordering::Relaxed);
    crate::list::record_hwrt(list, HwRtOp::Build(builds));
    S_OK
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure`.
pub fn copy_as(list: This, dest_va: u64, src_va: u64, mode: u32) {
    if list.is_null() || dest_va == 0 || src_va == 0 {
        return;
    }
    crate::list::record_hwrt(
        list,
        HwRtOp::Copy {
            dest: dest_va,
            src: src_va,
            mode,
        },
    );
}

/// Executes a recorded `HwRtOp` on a real `HostList` (now, or in the title
/// list's order with `VICTORY_THIN=1`: `crate::list::external`). Whether it
/// bound a pipeline of its own.
pub(crate) fn execute_op(list: &HostList, op: HwRtOp) -> bool {
    let Some(mgr) = manager() else { return false };
    let mut bound = false;
    let _span = crate::timeline::span("hwrt: an op");
    // In the trail a device loss prints (`crate::host::log_removal_context`):
    // our own work on the card, beside the title's.
    crate::host::trail(|| match &op {
        HwRtOp::Build(builds) => {
            let tlas = builds.iter().filter(|b| b.is_tlas).count();
            let rehydrates = builds.iter().filter(|b| b.is_rehydrate).count();
            format!(
                "hardware RT: {} structure builds recorded ({tlas} TLAS, {rehydrates} rehydrates), list {:#x}",
                builds.len(),
                std::ptr::from_ref(list) as usize
            )
        }
        HwRtOp::Copy { dest, src, mode } => {
            format!("hardware RT: structure copy recorded {src:#x} to {dest:#x} (mode {mode})")
        }
    });
    match op {
        HwRtOp::Build(builds) => {
            // A marker before each piece of our own work on the card
            // (diagnostics, `VICTORY_D3D12_DRED=1`): a device removal among
            // the structure builds names them (#3706: none of the title's
            // commands was among those a removal stopped). BLAS work goes
            // in chunks with markers of their own (`blas_work`).
            let mut run: Vec<OwnedBuild> = Vec::new();
            for b in builds {
                if !b.is_tlas {
                    run.push(b);
                    continue;
                }
                // The BLAS requests before it, and those waiting from
                // earlier frames within the budget, first.
                mgr.blas_work(list, &mut bound, std::mem::take(&mut run));
                #[cfg(feature = "diagnostics")]
                {
                    let (dest, source) = (b.dest_va, b.source_va);
                    list.note_op(|| format!("hardware RT: TLAS build {dest:#x} (from {source:#x}, instance remap first)"));
                }
                mgr.execute_build(list, &mut bound, &b);
            }
            if !run.is_empty() {
                mgr.blas_work(list, &mut bound, run);
            }
        }
        HwRtOp::Copy { dest, src, mode } => {
            mgr.copy_waiting(list, &mut bound, dest, src);
            mgr.execute_copy(list, dest, src, mode);
        }
    }
    bound
}

#[cfg(test)]
thread_local! {
    static TEST_TLAS_VA: std::cell::RefCell<Option<(u64, Vec<u64>)>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_test_tlas_va<R>(gpu_va: u64, f: impl FnOnce() -> R) -> (R, Vec<u64>) {
    struct Guard(Option<(u64, Vec<u64>)>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_TLAS_VA.with(|c| *c.borrow_mut() = self.0.take());
        }
    }
    let prev = TEST_TLAS_VA.with(|c| c.borrow_mut().replace((gpu_va, Vec::new())));
    let _guard = Guard(prev);
    let out = f();
    let seen = TEST_TLAS_VA.with(|c| {
        c.borrow_mut()
            .as_mut()
            .map(|(_, v)| std::mem::take(v))
            .unwrap_or_default()
    });
    (out, seen)
}

/// Returns the host DXR TLAS GPU VA for `console_tlas_va` (keeping its buffer
/// alive on `list`), or the valid empty dummy TLAS if not built yet.
pub(crate) fn tlas_gpu_va(list: &HostList, console_tlas_va: u64) -> u64 {
    #[cfg(test)]
    if let Some(va) = TEST_TLAS_VA.with(|c| {
        let mut slot = c.borrow_mut();
        slot.as_mut().map(|(va, seen)| {
            seen.push(console_tlas_va);
            *va
        })
    }) {
        return va;
    }
    let Some(mgr) = manager() else { return 0 };
    if console_tlas_va != 0 {
        let skin_order = crate::shadow::skin_order_on();
        let list_ptr = std::ptr::from_ref(list) as usize;
        let entry = {
            let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
            map.get(&console_tlas_va)
                .filter(|e| {
                    e.kind == AsKind::Tlas
                        && HwRtManager::can_refit_source(
                            skin_order,
                            e.submitted.load(Ordering::Acquire),
                            e.recorded_on.load(Ordering::Relaxed),
                            list_ptr,
                        )
                })
                .cloned()
        }
        .or_else(|| {
            skin_order.then(|| {
                mgr.shown_tlas
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&console_tlas_va)
                    .cloned()
            })?
        });
        if let Some(entry) = entry {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            list.keep(&entry.buffer);
            let gpu_va = entry.gpu_va;
            // Pin `Arc<HostAs>` until `list` finishes on the GPU and resets so
            // `alloc_or_reuse_as` sees `Arc::strong_count > 1` and never
            // overwrites an actively traced TLAS in place under `VICTORY_THIN=1`.
            list.hold(Box::new(entry));
            return gpu_va;
        }
        STATS[7].fetch_add(1, Ordering::Relaxed);
    }
    list.keep(&mgr.empty_tlas.buffer);
    mgr.empty_tlas.gpu_va
}

/// Returns `(host_tlas_gpu_va, kept_resource)` for a host descriptor heap SRV.
pub(crate) fn tlas_for_descriptor(console_tlas_va: u64) -> Option<(u64, ID3D12Resource)> {
    let mgr = manager()?;
    if console_tlas_va != 0 {
        if crate::shadow::skin_order_on() {
            let map = mgr.descriptor_tlas.read().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = map.get(&console_tlas_va)
                && entry.kind == AsKind::Tlas
            {
                STATS[6].fetch_add(1, Ordering::Relaxed);
                return Some((entry.gpu_va, entry.buffer.clone()));
            }
            STATS[7].fetch_add(1, Ordering::Relaxed);
        } else {
            let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = map.get(&console_tlas_va)
                && entry.kind == AsKind::Tlas
            {
                STATS[6].fetch_add(1, Ordering::Relaxed);
                return Some((entry.gpu_va, entry.buffer.clone()));
            }
            STATS[7].fetch_add(1, Ordering::Relaxed);
        }
    }
    Some((mgr.empty_tlas.gpu_va, mgr.empty_tlas.buffer.clone()))
}

/// Evicts any host acceleration structures keyed inside `[at, at + len)` when
/// the title frees or unmaps that memory.
pub(crate) fn title_memory_freed(at: usize, len: usize) {
    title_memory_freed_many(&[(at as u64, len as u64)]);
}

/// Whether a page-mapping copy's unmapped ranges reach [`title_memory_freed_many`]
/// once at its end (`VICTORY_HW_RT_FREED_GATHERED`, on unless `0`) rather
/// than a page at a time. Each call walks every table here (11,000-13,000
/// structures and as many decoded index buffers after a few minutes of
/// driving) under their write locks: a page at a time that was 97% of the
/// title's page-mapping copies, about 80 us a page, calls of 400-7,000
/// pages taking 20-105 ms on the title's thread (the frame waits for it),
/// and more the longer the drive, as the tables grow.
pub(crate) fn freed_gathered() -> bool {
    crate::toggled!("VICTORY_HW_RT_FREED_GATHERED")
}

/// `ranges` (`(address, length)`, in any order) joined, in order.
fn joined_spans(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut spans: Vec<(u64, u64)> =
        ranges.iter().filter(|r| r.1 != 0).map(|&(at, len)| (at, at.saturating_add(len))).collect();
    spans.sort_unstable();
    let mut joined: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for (lo, hi) in spans {
        match joined.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => joined.push((lo, hi)),
        }
    }
    joined
}

/// Whether `va` is inside one of `spans` (joined, in order).
fn in_spans(spans: &[(u64, u64)], va: u64) -> bool {
    let i = spans.partition_point(|s| s.1 <= va);
    spans.get(i).is_some_and(|s| s.0 <= va)
}

/// [`title_memory_freed`] of many ranges: each table walked once for all.
pub(crate) fn title_memory_freed_many(ranges: &[(u64, u64)]) {
    if !requested() {
        return;
    }
    let spans = joined_spans(ranges);
    if spans.is_empty() {
        return;
    }
    let Some(mgr) = manager() else { return };
    let gone = |va: u64| in_spans(&spans, va);
    let gone_as: Vec<Arc<HostAs>> = {
        let mut map = mgr.as_map.write().unwrap_or_else(|e| e.into_inner());
        map.extract_if(|&va, _| gone(va)).map(|(_, v)| v).collect()
    };
    let mut removed = gone_as.len();
    // Dropped out of `as_map.write()`: each structure retires past the fences.
    drop(gone_as);
    mgr.hide(gone);
    // Requests waiting for a structure there go with it.
    removed += mgr.queue.lock().unwrap_or_else(|e| e.into_inner()).waiting.retain(|va| !gone(va));
    // Nor are those evicted built again.
    mgr.lru.lock().unwrap_or_else(|e| e.into_inner()).forget(gone);
    let stale = {
        let mut ibs = mgr.decoded_ibs.write().unwrap_or_else(|e| e.into_inner());
        ibs.forget(gone)
    };
    drop(stale);
    {
        let mut vibs = mgr.validated_ibs.write().unwrap_or_else(|e| e.into_inner());
        vibs.retain(|&(ib_va, ..), _| !gone(ib_va));
    }
    if removed > 0 {
        mgr.as_map_version.fetch_add(1, Ordering::Release);
        STATS[5].fetch_add(removed as u64, Ordering::Relaxed);
        if perf_on() {
            reclaim_empty_blas_pool_blocks();
        }
        reclaim_empty_blas_heaps();
        reclaim_empty_arena_blocks();
    }
}


#[cfg(test)]
mod tests {
    use super::{FAR_BITS, LEASE_MIN, LEASE_SPARE, LeasePool, NAN_BITS, SANITIZE_HLSL, lift_class, sane_position, sane_triangle};
    use super::{Backlog, BlasJob, Budget, Caps, Remap, chunks, in_spans, joined_spans, remap_lookup, table_entries};
    use std::collections::HashSet;
    use victory_shader::emit::RayQueries;

    const SMALL: Caps = Caps { builds: 2, bytes: 100, refits: 3 };

    /// #3706: every size the title is told, at prebuild and after a build,
    /// is a multiple of 256, so what the title places after a structure
    /// keeps its alignment, whatever the host's own numbers are.
    #[test]
    fn every_size_told_to_the_title_is_a_multiple_of_256() {
        use super::{PostbuildAnswer, postbuild_answer, told_size};
        for host in [0, 1, 8, 200, 256, 257, 0x1234_5678, 0x1_0000_0008] {
            let told = told_size(host);
            assert!(told >= host.max(256) && told.is_multiple_of(256) && told - host.max(256) < 256, "{host:#x} -> {told:#x}");
            for kind in [0, 3] {
                assert_eq!(postbuild_answer(kind, host), PostbuildAnswer::Size(told), "kind {kind}");
            }
        }
        // A compacted size is never more than the size told at prebuild.
        assert_eq!(postbuild_answer(0, told_size(1000)), PostbuildAnswer::Size(told_size(1000)));
        assert!(matches!(postbuild_answer(2, 0x1234), PostbuildAnswer::Host(_, 16)));
        for kind in [1, 0x10, 7] {
            assert_eq!(postbuild_answer(kind, 0x1234), PostbuildAnswer::Skip);
        }
    }

    /// The ranges a page-mapping copy unmapped, joined once: what is
    /// inside one of them and only that is gone, as a page at a time.
    #[test]
    fn freed_ranges_joined_name_what_each_alone_names() {
        let ranges = [(0x3000, 0x1000), (0x1000, 0x1000), (0x2000, 0x1000), (0x9000, 0x2000), (0x5000, 0), (0x9800, 0x100)];
        let spans = joined_spans(&ranges);
        assert_eq!(spans, vec![(0x1000, 0x4000), (0x9000, 0xb000)]);
        for va in (0..0xc000u64).step_by(0x80) {
            let alone = ranges.iter().any(|&(at, len)| at <= va && va < at + len);
            assert_eq!(in_spans(&spans, va), alone, "{va:#x}");
        }
        assert!(joined_spans(&[(0x1000, 0)]).is_empty());
    }

    fn order(taken: Vec<(u64, u64, BlasJob)>) -> Vec<u64> {
        taken.into_iter().map(|(k, _, _)| k).collect()
    }

    #[test]
    fn waiting_builds_go_oldest_first_and_none_waits_for_ever() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        for k in 1..=5 {
            q.push(k, k, BlasJob::Build, 10);
        }
        budget.roll(1);
        assert_eq!(order(q.take(&mut budget)), [1, 2]);
        // A newer request for one waiting keeps its first place.
        assert!(!q.push(4, 40, BlasJob::Rehydrate, 10));
        q.push(6, 6, BlasJob::Build, 10);
        assert_eq!(order(q.take(&mut budget)), Vec::<u64>::new(), "the frame's budget is spent");
        budget.roll(2);
        let taken = q.take(&mut budget);
        assert_eq!(taken.iter().map(|t| (t.0, t.1)).collect::<Vec<_>>(), [(3, 3), (4, 40)]);
        budget.roll(3);
        assert_eq!(order(q.take(&mut budget)), [5, 6]);
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn one_build_past_the_byte_cap_still_goes_alone_and_none_passes_it() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        q.push(1, 1, BlasJob::Build, 10);
        q.push(2, 2, BlasJob::Build, 1_000);
        q.push(3, 3, BlasJob::Build, 1);
        budget.roll(1);
        // 2 does not fit after 1; 3 would, but does not pass it.
        assert_eq!(order(q.take(&mut budget)), [1]);
        budget.roll(2);
        assert_eq!(order(q.take(&mut budget)), [2], "alone in its frame, whatever its size");
        budget.roll(3);
        assert_eq!(order(q.take(&mut budget)), [3]);
    }

    #[test]
    fn refits_have_their_own_budget_and_order() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        for k in 1..=3 {
            q.push(k, k, BlasJob::Build, 10);
        }
        for k in 10..=14 {
            q.push(k, k, BlasJob::Refit, 0);
        }
        budget.roll(1);
        assert_eq!(order(q.take(&mut budget)), [1, 2, 10, 11, 12]);
        budget.roll(2);
        assert_eq!(order(q.take(&mut budget)), [3, 13, 14]);
        assert_eq!(budget.roll(3), Some((1, 0)));
    }

    #[test]
    fn a_freed_structure_stops_waiting() {
        let mut q: Backlog<u64> = Backlog::new();
        for k in [0x100, 0x200, 0x300] {
            q.push(k, k, BlasJob::Build, 1);
        }
        assert_eq!(q.retain(|k| k != 0x200), 1);
        assert_eq!(q.keys().collect::<Vec<_>>(), [0x100, 0x300]);
        assert!(q.remove(0x100).is_some());
        assert_eq!(q.keys().collect::<Vec<_>>(), [0x300]);
    }

    #[test]
    fn instances_of_a_blas_not_built_yet_are_masked_never_given_its_old_structure() {
        let live = [(0x1000, 0xA000), (0x2000, 0xB000)];
        // 0x2000 has an old structure but its new build waits; 0x3000 has none yet.
        let waiting: HashSet<u64> = [0x2000, 0x3000].into_iter().collect();
        let (table, named) = table_entries(4096, &live, &waiting);
        assert_eq!(remap_lookup(&table, 0x1000), Remap::Host(0xA000));
        assert_eq!(remap_lookup(&table, 0x2000), Remap::NotReady);
        assert_eq!(remap_lookup(&table, 0x3000), Remap::NotReady);
        assert_eq!(remap_lookup(&table, 0x4000), Remap::Missing);
        assert_eq!(named, [0], "the table keeps alive only what it names");
        // Built: named again.
        let (table, _) = table_entries(4096, &live, &HashSet::new());
        assert_eq!(remap_lookup(&table, 0x2000), Remap::Host(0xB000));
    }

    #[test]
    fn the_remap_masks_and_counts_a_blas_not_built_yet_and_compiles() {
        assert!(super::REMAP_HLSL.contains("not_ready = !found;"));
        assert!(super::REMAP_HLSL.contains("g_stats.InterlockedAdd(16, 1, seen)"));
        let code = crate::host::compile(super::REMAP_HLSL, windows::core::s!("remap"), windows::core::s!("cs_5_1"));
        assert!(code.is_ok_and(|c| !c.is_empty()), "REMAP_HLSL compiles");
    }

    #[test]
    fn blas_work_is_cut_into_chunks_by_count_and_bytes_in_order() {
        assert_eq!(chunks(&[], 4, 100), Vec::<std::ops::Range<usize>>::new());
        assert_eq!(chunks(&[1; 10], 4, 100), [0..4, 4..8, 8..10]);
        assert_eq!(chunks(&[60, 60, 30, 10, 500, 1], 4, 100), [0..1, 1..4, 4..5, 5..6]);
    }

    #[test]
    fn positions_not_finite_or_past_1e10_become_nan_and_others_stay() {
        assert_eq!(FAR_BITS, 1e10f32.to_bits(), "the bound is 1e10");
        let kept = [[0.0, -0.0, 1.0], [1e10, -1e10, 5e9], [f32::MIN_POSITIVE, -3.5, 123_456.78]];
        for p in kept {
            assert_eq!(sane_position(p).map(f32::to_bits), p.map(f32::to_bits), "{p:?} kept as is");
        }
        let far = f32::from_bits(FAR_BITS + 1);
        for p in [[f32::INFINITY, 0.0, 0.0], [0.0, f32::NEG_INFINITY, 0.0], [0.0, 0.0, f32::NAN], [far, 0.0, 0.0], [0.0, -far, 0.0], [1.0, 2.0, -3e38]] {
            let s = sane_position(p);
            assert!(s.iter().all(|c| c.to_bits() == NAN_BITS), "{p:?} becomes NaN (an inactive triangle), got {s:?}");
        }
    }

    #[test]
    fn triangles_naming_a_vertex_past_the_count_become_0_0_0_in_their_place() {
        assert_eq!(sane_triangle([0, 1, 2], 3), [0, 1, 2]);
        assert_eq!(sane_triangle([2, 2, 2], 3), [2, 2, 2]);
        assert_eq!(sane_triangle([0, 1, 3], 3), [0, 0, 0], "one index at the count");
        assert_eq!(sane_triangle([u32::MAX, 0, 1], 3), [0, 0, 0]);
        assert_eq!(sane_triangle([0, 0, 0], 0), [0, 0, 0], "no vertex: degenerate");
        // A buffer keeps one triangle per triangle: `PrimitiveIndex` stays.
        let ib = [0u32, 1, 2, 7, 1, 2, 3, 4, 5];
        let out: Vec<[u32; 3]> = ib.chunks(3).map(|t| sane_triangle([t[0], t[1], t[2]], 6)).collect();
        assert_eq!(out, [[0, 1, 2], [0, 0, 0], [3, 4, 5]]);
    }

    #[test]
    fn the_card_copies_follow_the_cpu_rules_and_compile() {
        assert!(SANITIZE_HLSL.contains("0x501502F9u"), "copy_vb compares FAR_BITS");
        assert!(SANITIZE_HLSL.contains("0x7FC00000u"), "copy_vb writes NAN_BITS");
        assert!(SANITIZE_HLSL.contains("tri.x >= limit || tri.y >= limit || tri.z >= limit"));
        for entry in [windows::core::s!("clamp_ib"), windows::core::s!("copy_vb")] {
            let code = crate::host::compile(SANITIZE_HLSL, entry, windows::core::s!("cs_5_1"));
            assert!(code.is_ok_and(|c| !c.is_empty()), "SANITIZE_HLSL compiles");
        }
    }

    #[test]
    fn the_meshlet_cache_releases_cold_buffers_and_keeps_hot_ones() {
        use super::MeshletCache;

        let allocation = 64 << 10;
        let mut cache = MeshletCache::new(4 * allocation);
        let generation = cache.generation;
        let key = |va| (va, 3, 3, false);
        for i in 1..=4 {
            assert!(cache.insert(key(i), i, allocation, i, generation).is_empty());
        }
        assert_eq!(cache.get(&key(1), 5), Some(&1));
        assert_eq!(cache.insert(key(5), 5, allocation, 5, generation), [2]);
        assert!(cache.get(&key(2), 5).is_none());
        assert_eq!(cache.get(&key(1), 5), Some(&1));
        assert_eq!(cache.get(&key(3), 5), Some(&3));
        assert_eq!(cache.get(&key(4), 5), Some(&4));
        assert_eq!(cache.insert(key(6), 6, allocation, 5, generation), [6]);
        assert!(cache.get(&key(6), 5).is_none());
        assert_eq!(cache.bytes, 4 * allocation);
    }

    #[test]
    fn the_meshlet_cache_releases_freed_ranges_and_skips_unusable_misses() {
        use super::MeshletCache;

        let allocation = 64 << 10;
        let mut cache = MeshletCache::new(2 * allocation);
        let key = (64, 3, 3, false);
        let generation = cache.generation;
        assert!(cache.insert(key, 1, allocation, 1, generation).is_empty());
        assert_eq!(cache.forget(|va| (64..128).contains(&va)), [1]);
        assert_eq!(cache.bytes, 0);
        assert_eq!(cache.insert(key, 2, allocation, 2, generation), [2]);
        assert_eq!(cache.insert(key, 3, 3 * allocation, 2, cache.generation), [3]);
        assert!(cache.get(&key, 2).is_none());
        assert_eq!(cache.bytes, 0);
    }

    #[test]
    fn a_lease_is_never_handed_out_twice_while_held_and_is_reused_once_given_back() {
        let mut pool: LeasePool<u32> = LeasePool::new();
        assert_eq!(LeasePool::<u32>::bucket(1), LEASE_MIN);
        assert_eq!(LeasePool::<u32>::bucket(LEASE_MIN + 1), LEASE_MIN * 2);
        assert_eq!(LeasePool::<u32>::bucket(3 << 20), 4 << 20);
        let b = LeasePool::<u32>::bucket(1 << 20);
        // Two builds in flight (two lists): neither finds a spare, both make
        // their own.
        assert_eq!(pool.take(b), None);
        assert_eq!(pool.take(b), None);
        // The first list is reset: its piece is the next build's.
        assert_eq!(pool.give(b, 1), None);
        assert_eq!(pool.take(LeasePool::<u32>::bucket(2 << 20)), None, "another size: not that piece");
        assert_eq!(pool.take(b), Some(1));
        assert_eq!(pool.take(b), None, "taken: not handed out again");
        // Past the spare bound a piece given back is let go.
        let big = LEASE_SPARE / 2;
        assert_eq!(pool.give(big, 2), None);
        assert_eq!(pool.give(big, 3), None);
        assert_eq!(pool.give(b, 4), Some(4), "over the spare bound: let go");
        assert_eq!(pool.free_bytes, LEASE_SPARE);
        assert!(pool.take(big).is_some());
        assert_eq!(pool.free_bytes, big);
    }

    #[test]
    fn a_program_is_counted_by_how_many_of_its_loops_were_lifted() {
        let q = |found: [u16; 2], lifted: [u16; 2]| RayQueries { found, lifted, ..Default::default() };
        assert_eq!(lift_class(&RayQueries::default()), None, "no traversal loop: not counted");
        assert_eq!(lift_class(&q([2, 3], [2, 3])), Some(0), "all lifted");
        assert_eq!(lift_class(&q([2, 3], [1, 3])), Some(1), "partly");
        assert_eq!(lift_class(&q([0, 4], [0, 0])), Some(2), "none: the software walk");
    }

    // --- BLAS budget, least recently used out (#3706) ---

    use super::{BlasLru, BlasMemory, Ledger, LiveBlas, OwnedBuild, OwnedGeometry, BLAS_HEAP_UNITS, blas_budget_for, first_free_run, mark_units, marked};

    fn blas(dest: u64, flags: u32) -> OwnedBuild {
        OwnedBuild {
            dest_va: dest,
            source_va: dest,
            is_tlas: false,
            is_rehydrate: false,
            flags,
            num_descs: 1,
            instance_descs_va: 0,
            geometries: vec![OwnedGeometry::Aabbs { flags: 0, count: 1, start_address: 0x1000, stride: 24 }],
            postbuild: vec![(0x2000, 0)],
        }
    }

    fn live(keys: &[u64]) -> Vec<LiveBlas> {
        keys.iter().map(|&k| LiveBlas { keys: vec![k], bytes: 100 }).collect()
    }

    fn keys_of(live: &[LiveBlas], picked: Vec<usize>) -> Vec<u64> {
        picked.into_iter().map(|i| live[i].keys[0]).collect()
    }

    #[test]
    fn readable_bytes_end_at_the_first_page_that_cannot_be_read() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // Three pages reserved, the first two committed.
        // SAFETY: plain allocation, freed below.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 3 << 12, MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        // SAFETY: inside the reservation.
        assert!(!unsafe { VirtualAlloc(base as _, 2 << 12, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        assert_eq!(super::readable_len(base + 100, 3 << 12), (2 << 12) - 100);
        assert_eq!(super::readable_len(base + 100, 50), 50);
        assert!(super::title_readable(base + 4000, 200), "across the first two pages");
        assert!(!super::title_readable(base + (2 << 12) - 8, 16), "into the third");
        assert_eq!(super::readable_len(base + (2 << 12), 16), 0);
        assert_eq!(super::readable_len(u64::MAX, 48), 0, "all ones");
        assert_eq!(super::readable_len(0xFFFF_8000_0000_0000, 48), 0, "the kernel's half");
        assert_eq!(super::readable_len(0x8000_0000_0000_0000, 48), 0, "not canonical");
        // SAFETY: our reservation.
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
    }

    #[test]
    fn the_budget_is_a_tenth_of_the_cards_capped_by_its_size() {
        assert_eq!(blas_budget_for(0), 256 << 20, "unknown: the least");
        assert_eq!(blas_budget_for(10_000 << 20), 1000 << 20);
        assert_eq!(blas_budget_for(22_000 << 20), 1536 << 20, "RTX 4090: capped");
        assert_eq!(blas_budget_for(30_500 << 20), 3050 << 20, "RTX 5090: a tenth");
        assert_eq!(blas_budget_for(64_000 << 20), 4096 << 20, "larger: capped higher");
    }

    /// The decodes from copies give what the decodes in place gave.
    #[test]
    fn decodes_from_copies_match_those_in_place() {
        use super::{
            decode_title_meshlet_ib_mapped, decode_title_meshlet_ib_read, decode_title_quant24_vb_mapped,
            decode_title_quant24_vb_read,
        };
        // A meshlet index buffer: header, 3 meshlets, 40 packed triangles
        // (one naming a meshlet past the count, one an index past the
        // vertex count), then the vertex indices.
        let (meshlets, tris) = (3u32, 40u32);
        let mut ib: Vec<u32> = vec![meshlets, tris, 0];
        for m in 0..meshlets {
            let base = m * 20;
            ib.extend_from_slice(&[0, base & 0xFFFF, 0, 0]);
        }
        for t in 0..tris {
            let meshlet = if t == 7 { 9 } else { t % meshlets };
            let (a, b, c) = (t % 20, (t + 3) % 20, (t * 7) % 20);
            ib.push(a | (b << 7) | (c << 14) | (meshlet << 21));
        }
        let mut vi: Vec<u16> = (0..80u16).map(|i| (i * 37) % 300).collect();
        vi[25] = 5000;
        let mut bytes: Vec<u8> = ib.iter().flat_map(|w| w.to_le_bytes()).collect();
        bytes.extend(vi.iter().flat_map(|v| v.to_le_bytes()));
        let va = bytes.as_ptr() as u64;
        for flip in [false, true] {
            let (mut a, mut b) = (vec![1u8; 3], vec![1u8; 3]);
            let ra = decode_title_meshlet_ib_mapped(va, tris * 3, 300, flip, &mut a);
            let rb = decode_title_meshlet_ib_read(va, tris * 3, 300, flip, &mut b).expect("readable");
            assert_eq!(ra, rb);
            assert!(ra.is_some());
            assert_eq!(a, b);
        }
        // Quant24 vertices: a 32-byte header, then 50 vertices of 12 bytes.
        let mut vb: Vec<u8> = Vec::new();
        for f in [1.5f32, -2.0, 0.25] {
            vb.extend_from_slice(&f.to_le_bytes());
        }
        vb.extend_from_slice(&1u32.to_le_bytes());
        for f in [0.001f32, 0.002, 0.5] {
            vb.extend_from_slice(&f.to_le_bytes());
        }
        vb.extend_from_slice(&0u32.to_le_bytes());
        for i in 0..50u32 {
            vb.extend_from_slice(&i.wrapping_mul(2_654_435_761).to_le_bytes());
            vb.extend_from_slice(&i.wrapping_mul(40_503).to_le_bytes());
            vb.extend_from_slice(&0xAAu32.to_le_bytes());
        }
        let va = vb.as_ptr() as u64 + 0x20;
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let ra = decode_title_quant24_vb_mapped(va, 50, 12, &mut a);
        let rb = decode_title_quant24_vb_read(va, 50, 12, &mut b).expect("readable");
        assert_eq!(ra.map(|r| r.0), rb.map(|r| r.0));
        assert!(ra.is_some());
        assert_eq!(a, b);
    }

    #[test]
    fn free_runs_are_found_across_words_and_given_back() {
        let mut used = [0u64; BLAS_HEAP_UNITS / 64];
        assert_eq!(first_free_run(&used, 1), Some(0));
        assert_eq!(first_free_run(&used, BLAS_HEAP_UNITS), Some(0));
        mark_units(&mut used, 0, 3, true);
        assert_eq!(first_free_run(&used, 2), Some(3));
        // A run crossing from a partly used word into free ones.
        mark_units(&mut used, 3, 60, true);
        assert_eq!(first_free_run(&used, 70), Some(63));
        // Whole words used, then a hole of exactly 64 at an aligned word.
        mark_units(&mut used, 0, BLAS_HEAP_UNITS, true);
        mark_units(&mut used, 128, 64, false);
        assert_eq!(first_free_run(&used, 65), None);
        assert_eq!(first_free_run(&used, 64), Some(128));
        assert_eq!(first_free_run(&used, 5), Some(128));
        // A hole spanning words, not aligned.
        mark_units(&mut used, 300, 100, false);
        assert_eq!(first_free_run(&used, 100), Some(300));
        assert_eq!(first_free_run(&used, 101), None);
        mark_units(&mut used, 0, BLAS_HEAP_UNITS, false);
        assert_eq!(first_free_run(&used, BLAS_HEAP_UNITS + 1), None);
    }

    /// Nothing is judged on a frame whose TLASes have not come back: a BLAS
    /// a TLAS in flight may name stays, however old its last known use.
    #[test]
    fn a_blas_a_tlas_in_flight_may_name_is_never_evicted() {
        let mut lru = BlasLru::new(100);
        lru.asked(&blas(0xA, 0), 5);
        let l = live(&[0xA]);
        let stamp = lru.submit(10);
        assert!(lru.victims(300, &l, 1, 8, |_| false).is_empty(), "the TLAS of frame 10 is in flight");
        // It came back naming 0xA: used at 10.
        lru.complete(stamp, [0xA]);
        let stamp2 = lru.submit(100);
        assert!(lru.victims(300, &l, 1, 8, |_| false).is_empty(), "horizon 100: used at 10, kept 100 frames");
        lru.complete(stamp2, []);
        assert_eq!(keys_of(&l, lru.victims(300, &l, 1, 8, |_| false)), vec![0xA], "all back, unused since 10");
        // One whose list was never reset stops holding the judgement back.
        let mut lru = BlasLru::new(100);
        lru.asked(&blas(0xA, 0), 5);
        let _lost = lru.submit(10);
        assert!(lru.victims(500, &l, 1, 8, |_| false).is_empty());
        assert_eq!(lru.victims(10 + super::FEEDBACK_LOST_FRAMES, &l, 1, 8, |_| false).len(), 1);
    }

    #[test]
    fn the_least_recently_named_go_first_and_only_as_many_as_needed() {
        let mut lru = BlasLru::new(10);
        for (k, f) in [(0xA, 50), (0xB, 20), (0xC, 30), (0xD, 95)] {
            lru.asked(&blas(k, 0), f);
        }
        let l = live(&[0xA, 0xB, 0xC, 0xD]);
        assert_eq!(keys_of(&l, lru.victims(100, &l, 250, 8, |_| false)), vec![0xB, 0xC, 0xA], "oldest first; 0xD too recent");
        assert_eq!(keys_of(&l, lru.victims(100, &l, 150, 8, |_| false)), vec![0xB, 0xC], "enough bytes");
        assert_eq!(keys_of(&l, lru.victims(100, &l, 1000, 1, |_| false)), vec![0xB], "at most one");
        assert_eq!(keys_of(&l, lru.victims(100, &l, 1000, 8, |k| k == 0xB)), vec![0xC, 0xA], "one waiting stays");
        // A mark of use moves one to the back.
        let s = lru.submit(95);
        lru.complete(s, [0xB]);
        assert_eq!(keys_of(&l, lru.victims(100, &l, 1000, 8, |_| false)), vec![0xC, 0xA]);
        // One with no request to build it from again never goes.
        let mut l2 = live(&[0xE]);
        l2[0].keys.push(0xC);
        assert!(lru.victims(100, &l2, 1000, 8, |_| false).is_empty(), "0xE has no request");
    }

    /// Bytes stay counted (pinned) while the lookup table, a TLAS or a list
    /// in flight holds them, and freed only once the last holder is let go
    /// past its fence.
    #[test]
    fn memory_is_counted_freed_only_past_the_last_fence() {
        let ledger: &'static Ledger = Box::leak(Box::default());
        let memory = std::sync::Arc::new(BlasMemory::new(4096, ledger));
        let in_tlas = memory.clone();
        assert_eq!(ledger.alive.load(super::Ordering::Relaxed), 4096);
        memory.evicted.store(true, super::Ordering::Relaxed);
        // Out of the lookup table: retired with its buffer (here, a list of
        // what waits for the fences).
        let mut retired = vec![memory];
        drop(in_tlas);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 0, "still retired, under a fence");
        assert_eq!(ledger.alive.load(super::Ordering::Relaxed), 4096);
        retired.clear();
        assert_eq!(ledger.alive.load(super::Ordering::Relaxed), 0);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 4096);
        assert_eq!(ledger.freed_evicted.load(super::Ordering::Relaxed), 4096);
        // The other way round: the fence passes first, a TLAS holds it on.
        let memory = std::sync::Arc::new(BlasMemory::new(512, ledger));
        let in_tlas = memory.clone();
        drop(memory);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 4096, "the TLAS still holds it");
        drop(in_tlas);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 4096 + 512);
        assert_eq!(ledger.freed_evicted.load(super::Ordering::Relaxed), 4096, "not evicted");
    }

    #[test]
    fn an_evicted_blas_named_again_is_built_again_from_the_titles_last_request() {
        let update = super::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;
        let mut lru = BlasLru::new(10);
        lru.asked(&blas(0xA, 0), 1);
        // A refit later: its geometries are the newest.
        let mut refit = blas(0xA, update | 4);
        refit.geometries = vec![OwnedGeometry::Aabbs { flags: 0, count: 2, start_address: 0x3000, stride: 24 }];
        lru.asked(&refit, 2);
        lru.evict(0xA);
        assert!(lru.take_wanted().is_empty(), "not named");
        // The card marks the slot of 0xA (the table lists it masked).
        let slots = [0, 0xA, 0xB, 0];
        let s = lru.submit(50);
        lru.complete(s, marked(&[0, s, s.wrapping_sub(1), s], s, &slots));
        let wanted = lru.take_wanted();
        assert_eq!(wanted.len(), 1);
        let (key, r) = &wanted[0];
        assert_eq!(*key, 0xA);
        assert_eq!(r.flags, 4, "a full build, not an update");
        assert_eq!(r.source_va, 0);
        assert!(r.postbuild.is_empty(), "the title reads no postbuild of ours");
        assert!(matches!(r.geometries[0], OwnedGeometry::Aabbs { count: 2, start_address: 0x3000, .. }));
        assert!(lru.rebuilding.contains(&0xA));
        // Its build goes through the frame's budget like any other.
        let mut backlog = Backlog::new();
        backlog.push(*key, r.clone(), BlasJob::Build, 48);
        let mut budget = Budget::new(SMALL);
        budget.roll(51);
        assert_eq!(backlog.take(&mut budget).len(), 1);
        // The title asking for it itself first replaces what was evicted.
        lru.evict(0xA);
        lru.asked(&blas(0xA, 0), 60);
        let s = lru.submit(61);
        lru.complete(s, [0xA]);
        assert!(lru.take_wanted().is_empty(), "the title's own build, nothing to build again");
        // Freed by the title: forgotten.
        lru.evict(0xA);
        lru.forget(|k| k == 0xA);
        let s = lru.submit(70);
        lru.complete(s, [0xA]);
        assert!(lru.take_wanted().is_empty());
    }

    #[test]
    fn a_copy_is_built_again_from_its_sources_request() {
        let mut lru = BlasLru::new(10);
        lru.asked(&blas(0xA, 0), 1);
        lru.copied(0xC, 0xA, 2);
        lru.evict(0xC);
        let s = lru.submit(3);
        lru.complete(s, [0xC]);
        let wanted = lru.take_wanted();
        assert_eq!(wanted.len(), 1);
        assert_eq!(wanted[0].1.dest_va, 0xC);
    }

    #[test]
    fn upload_lease_pool_buckets_arbitrary_sizes_and_caps_at_upload_spare() {
        let mut pool: LeasePool<u32> = LeasePool::new();
        // Arbitrary BLAS staging byte sizes collapse into a small set of power-of-2 buckets.
        let b1 = LeasePool::<u32>::bucket(17_408);
        let b2 = LeasePool::<u32>::bucket(52_320);
        assert_eq!(b1, LEASE_MIN);
        assert_eq!(b2, LEASE_MIN);
        let b3 = LeasePool::<u32>::bucket(89_120);
        let b4 = LeasePool::<u32>::bucket(120_000);
        assert_eq!(b3, 128 << 10);
        assert_eq!(b4, 128 << 10);
        assert_eq!(LeasePool::<u32>::bucket(3_210_480), 4 << 20);

        // Giving back a 128 KiB piece lets a later arbitrary size in (64 KiB, 128 KiB] reuse it.
        assert_eq!(pool.give_with(b3, 42, super::UPLOAD_LEASE_SPARE), None);
        assert_eq!(pool.take(b4), Some(42));
        assert_eq!(pool.free_bytes, 0);

        // Enforce the 64 MiB upload spare ceiling (`UPLOAD_LEASE_SPARE`).
        let half = super::UPLOAD_LEASE_SPARE / 2;
        assert_eq!(pool.give_with(half, 1, super::UPLOAD_LEASE_SPARE), None);
        assert_eq!(pool.give_with(half, 2, super::UPLOAD_LEASE_SPARE), None);
        assert_eq!(pool.give_with(LEASE_MIN, 3, super::UPLOAD_LEASE_SPARE), Some(3));
        assert_eq!(pool.free_bytes, super::UPLOAD_LEASE_SPARE);
    }

    #[test]
    fn upload_pool_switch_defaults_on_and_can_be_disabled() {
        const CHILD: &str = "VICTORY_HWRT_UPLOAD_POOL_TEST_CHILD";
        if std::env::var_os(CHILD).is_some() {
            println!("hwrt-upload-pool={}", super::upload_pool_on());
            return;
        }
        let check = |val: Option<&str>| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["upload_pool_switch_defaults_on_and_can_be_disabled", "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .env_remove("VICTORY_HW_RT_UPLOAD_POOL");
            if let Some(v) = val {
                cmd.env("VICTORY_HW_RT_UPLOAD_POOL", v);
            }
            let out = cmd.output().unwrap();
            assert!(out.status.success(), "{out:?}");
            let s = String::from_utf8(out.stdout).unwrap();
            s.lines()
                .find_map(|l| l.split_once("hwrt-upload-pool=").map(|(_, v)| v.trim()))
                .expect("child output")
                .parse::<bool>()
                .unwrap()
        };
        assert!(check(None), "VICTORY_HW_RT_UPLOAD_POOL defaults ON");
        assert!(check(Some("1")));
        assert!(!check(Some("0")), "VICTORY_HW_RT_UPLOAD_POOL=0 restores plane_upload path");
    }

    #[test]
    fn rt_stalls_v2_smooth_caps_and_env_overrides() {
        let smooth = super::caps_from_env(true, None, None, None);
        assert_eq!(smooth.builds, super::SMOOTH_BUILDS_PER_FRAME);
        assert_eq!(smooth.bytes, super::SMOOTH_BUILD_BYTES_PER_FRAME);
        assert_eq!(smooth.refits, super::SMOOTH_REFITS_PER_FRAME);

        let legacy = super::caps_from_env(false, None, None, None);
        assert_eq!(legacy.builds, super::BUILDS_PER_FRAME);
        assert_eq!(legacy.bytes, super::BUILD_BYTES_PER_FRAME);
        assert_eq!(legacy.refits, super::REFITS_PER_FRAME);

        let custom = super::caps_from_env(true, Some("64"), Some("16"), Some("1024"));
        assert_eq!(custom.builds, 64);
        assert_eq!(custom.bytes, 16 << 20);
        assert_eq!(custom.refits, 1024);

        // Zero or invalid env values fall back cleanly to the base caps.
        let invalid = super::caps_from_env(true, Some("0"), Some("abc"), Some("0"));
        assert_eq!(invalid.builds, super::SMOOTH_BUILDS_PER_FRAME);
        assert_eq!(invalid.bytes, super::SMOOTH_BUILD_BYTES_PER_FRAME);
        assert_eq!(invalid.refits, super::SMOOTH_REFITS_PER_FRAME);
    }

    #[test]
    fn rt_stalls_v2_smooth_budget_spreads_city_burst_across_frames() {
        let caps = super::caps_from_env(true, None, None, None);
        let mut budget = Budget::new(caps);
        let mut q: Backlog<u64> = Backlog::new();
        // Simulate a 120-BLAS city-block streaming burst (256 KiB each = 30 MiB total).
        for k in 1..=120u64 {
            q.push(k, k, BlasJob::Rehydrate, 256 << 10);
        }
        budget.roll(1);
        let f1 = q.take(&mut budget);
        assert_eq!(f1.len(), 48, "smooth cap admits 48 BLASes on frame 1 (12 MiB)");
        budget.roll(2);
        let f2 = q.take(&mut budget);
        assert_eq!(f2.len(), 48, "smooth cap admits next 48 BLASes on frame 2");
        budget.roll(3);
        let f3 = q.take(&mut budget);
        assert_eq!(f3.len(), 24, "remaining 24 BLASes drain cleanly on frame 3");
        assert!(q.is_empty());
    }

    #[test]
    fn rt_shadow_fix_switch_is_strictly_opt_in() {
        use std::ffi::OsStr;
        assert!(!super::rt_shadow_fix_for(None), "unset must stay off");
        assert!(!super::rt_shadow_fix_for(Some(OsStr::new("0"))));
        assert!(!super::rt_shadow_fix_for(Some(OsStr::new("true"))));
        assert!(!super::rt_shadow_fix_for(Some(OsStr::new("2"))));
        assert!(super::rt_shadow_fix_for(Some(OsStr::new("1"))));
        assert!(super::rt_shadow_fix_for(Some(OsStr::new(" 1 "))));
    }

    #[test]
    fn rt_on_backlog_masked_keys_keeps_refit_pending_blases_visible() {
        let mut q: Backlog<u64> = Backlog::new();
        q.push(0x1000, 1, BlasJob::Rehydrate, 4096);
        q.push(0x2000, 2, BlasJob::Refit, 4096);
        q.push(0x3000, 3, BlasJob::Build, 4096);
        let masked: Vec<u64> = q.masked_keys().collect();
        assert_eq!(masked, vec![0x1000, 0x3000], "refit-pending BLAS must stay unmasked");
    }

    #[test]
    fn rt_on_evict_safe_uses_longer_keep_window_and_smooth_cap() {
        let mut lru = BlasLru::new(super::EVICT_SAFE_KEEP_FRAMES);
        let mut all = Vec::new();
        for i in 1..=100u64 {
            lru.asked(&blas(i, 0), 10);
            all.push(LiveBlas { keys: vec![i], bytes: 1024 });
        }
        // At frame 200 (190 frames later): old 120-frame keep would have evicted all 100;
        // 300-frame EVICT_SAFE keep retains nearby objects across brief camera turns.
        assert!(lru.victims(200, &all, 100 * 1024, super::EVICT_SAFE_PER_FRAME, |_| false).is_empty());
        // At frame 400 (>300 frames later): capped smoothly at EVICT_SAFE_PER_FRAME (64).
        let victims = lru.victims(400, &all, 100 * 1024, super::EVICT_SAFE_PER_FRAME, |_| false);
        assert_eq!(victims.len(), super::EVICT_SAFE_PER_FRAME);
    }

    // --- VICTORY_HW_RT_PERF=1 unit tests (`hwrt_perf_*`) ---

    #[test]
    fn hwrt_perf_switch_is_strictly_opt_in_and_inert_without_hw_rt() {
        use std::ffi::OsStr;
        // 100% inert when VICTORY_HW_RT is unset or 0, even if VICTORY_HW_RT_PERF=1.
        assert!(!super::perf_on_for(false, None));
        assert!(!super::perf_on_for(false, Some(OsStr::new("1"))));
        assert!(!super::perf_on_for(false, Some(OsStr::new(" 1 "))));
        // Strictly opt-in under VICTORY_HW_RT=1 (unset = exact b3a1beafc behavior).
        assert!(!super::perf_on_for(true, None));
        assert!(!super::perf_on_for(true, Some(OsStr::new("0"))));
        assert!(!super::perf_on_for(true, Some(OsStr::new("true"))));
        assert!(!super::perf_on_for(true, Some(OsStr::new("2"))));
        assert!(super::perf_on_for(true, Some(OsStr::new("1"))));
        assert!(super::perf_on_for(true, Some(OsStr::new(" 1 "))));
    }

    #[test]
    fn hwrt_perf_blas_barrier_plan_elides_duplicate_global_barrier_and_never_misses_sync() {
        use super::{BlasBarrierState, SanitizeAction};

        // Case 1: perf ON, sanitized batch with consecutive copy_vb dispatches across 2 chunks.
        let mut st = BlasBarrierState::default();
        assert_eq!(
            st.on_sanitize(true, true, 2),
            SanitizeAction { emit_global_barrier: true, bind_root_sig: true, bind_pso: true }
        );
        // Second copy_vb in same batch: skips duplicate barrier, root sig, and PSO bind.
        assert_eq!(
            st.on_sanitize(true, true, 2),
            SanitizeAction { emit_global_barrier: false, bind_root_sig: false, bind_pso: false }
        );
        // Switch to clamp_ib: keeps root sig, binds only new PSO.
        assert_eq!(
            st.on_sanitize(true, true, 1),
            SanitizeAction { emit_global_barrier: false, bind_root_sig: false, bind_pso: true }
        );
        // Entering BuildAS waves: duplicate global barrier elided (sanitize already synced + to_read ran).
        assert!(!st.on_begin_waves(true));
        // BuildAS may clobber compute RS/PSO: next chunk MUST rebind RS + PSO, but title UAVs are still synced.
        assert_eq!(
            st.on_sanitize(true, true, 2),
            SanitizeAction { emit_global_barrier: false, bind_root_sig: true, bind_pso: true }
        );
        assert!(!st.on_begin_waves(true));

        // Case 2: perf ON, unsanitized batch (e.g. quant24+meshlet or AABBs) MUST still emit pre-wave barrier.
        let mut unsan = BlasBarrierState::default();
        assert!(unsan.on_begin_waves(true), "unsanitized batch must emit global barrier before BuildAS");
        assert!(!unsan.on_begin_waves(true), "subsequent wave in same blas_work stays synced");

        // Case 3: perf ON with VICTORY_HW_RT_SANITIZE_BARRIER=0: sanitize skipped pre-barrier, so BuildAS MUST emit it.
        let mut no_san_bar = BlasBarrierState::default();
        assert!(!no_san_bar.on_sanitize(true, false, 2).emit_global_barrier);
        assert!(no_san_bar.on_begin_waves(true), "must not skip BuildAS barrier if sanitize barrier was disabled");

        // Case 4: perf OFF (unset = exact b3a1beafc behavior).
        let mut legacy = BlasBarrierState::default();
        assert_eq!(
            legacy.on_sanitize(false, true, 2),
            SanitizeAction { emit_global_barrier: true, bind_root_sig: true, bind_pso: true }
        );
        assert_eq!(
            legacy.on_sanitize(false, true, 2),
            SanitizeAction { emit_global_barrier: false, bind_root_sig: true, bind_pso: true }
        );
        assert!(legacy.on_begin_waves(false), "legacy always emits pre-wave global barrier");
        assert!(legacy.on_sanitize(false, true, 2).emit_global_barrier, "legacy re-emits pre-sanitize each batch");
    }

    #[test]
    fn hwrt_perf_tlas_barrier_plan_batches_used_and_stats_transitions_and_preserves_order() {
        use super::TlasBarrierPlan;

        // Legacy (!perf): exact b3a1beafc plan (legacy UAV pre-remap, used_buf barrier before build, every-frame stats).
        assert_eq!(
            TlasBarrierPlan::for_build(false, true, true, true, 17),
            TlasBarrierPlan {
                enhanced_pre_remap: false,
                copy_stats: true,
                used_to_uav_before_build: true,
                fold_stats_barriers: false,
            }
        );

        // Perf ON, normal steady-state frame (TLAS #17): legacy UAV pre-remap (zero Enhanced/Legacy mixing),
        // defers used_buf->UAV to post-TLAS, skips stats copy.
        assert_eq!(
            TlasBarrierPlan::for_build(true, true, true, true, 17),
            TlasBarrierPlan {
                enhanced_pre_remap: false,
                copy_stats: false,
                used_to_uav_before_build: false,
                fold_stats_barriers: false,
            }
        );

        // Perf ON, initial (#1..5) and periodic (#60) TLAS: copies stats folded into post-remap + post-TLAS barriers.
        for n in [1, 5, 60, 120, 600] {
            assert_eq!(
                TlasBarrierPlan::for_build(true, true, true, true, n),
                TlasBarrierPlan {
                    enhanced_pre_remap: false,
                    copy_stats: true,
                    used_to_uav_before_build: false,
                    fold_stats_barriers: true,
                },
                "tlas #{n}"
            );
        }

        // Perf ON, empty TLAS (has_instances == false): zero remap/stats barriers.
        assert_eq!(
            TlasBarrierPlan::for_build(true, true, false, true, 1),
            TlasBarrierPlan {
                enhanced_pre_remap: false,
                copy_stats: false,
                used_to_uav_before_build: false,
                fold_stats_barriers: false,
            }
        );
    }

    #[test]
    fn hwrt_perf_chunks_batches_refits_without_exceeding_caps_and_preserves_order() {
        // 200 dynamic refits of 64 KiB each = 12.5 MiB: legacy (24, 4 MiB) splits into 9 chunks;
        // perf_chunks (64 builds, 256 refits, 16 MiB) batches into 1 single GPU wave!
        let refits: Vec<(BlasJob, u64)> = vec![(BlasJob::Refit, 64 << 10); 200];
        let legacy_bytes: Vec<u64> = refits.iter().map(|r| r.1).collect();
        assert_eq!(chunks(&legacy_bytes, super::SMOOTH_CHUNK_BUILDS, super::SMOOTH_CHUNK_BYTES).len(), 9);
        let perf = super::perf_chunks(&refits, 64, 256, 16 << 20);
        assert_eq!(perf, vec![0..200]);

        // On <=12 GB cards (8 MiB chunk cap): splits cleanly into 2 waves covering all 200 in order.
        let perf_12g = super::perf_chunks(&refits, 64, 256, 8 << 20);
        assert_eq!(perf_12g, vec![0..128, 128..200]);

        // Mixed builds + refits + single oversized build: preserves exact contiguous order with zero drops.
        let mixed = vec![
            (BlasJob::Build, 5 << 20),
            (BlasJob::Rehydrate, 5 << 20),
            (BlasJob::Refit, 2 << 20),
            (BlasJob::Build, 20 << 20), // oversized alone -> gets its own chunk
            (BlasJob::Refit, 1 << 20),
        ];
        let ranges = super::perf_chunks(&mixed, 2, 256, 16 << 20);
        assert_eq!(ranges, vec![0..3, 3..4, 4..5]);
    }

    #[test]
    fn hwrt_perf_quant24_simd_matches_reference_bit_for_bit() {
        use super::{
            decode_title_quant24_vb_mapped, decode_title_quant24_vb_perf, decode_title_quant24_vb_read,
        };
        for stride in [8u64, 12, 20] {
            for swizzle in [0u32, 1, 2, 7] {
                for vcount in [1u32, 7, 8, 9, 15, 16, 17, 63, 64, 65, 131] {
                    let mut vb = Vec::new();
                    let bias = [1.5f32, -2.25, 0.125];
                    let scale = [0.00125f32, -0.0025, 0.5];
                    for f in bias {
                        vb.extend_from_slice(&f.to_le_bytes());
                    }
                    vb.extend_from_slice(&swizzle.to_le_bytes());
                    for f in scale {
                        vb.extend_from_slice(&f.to_le_bytes());
                    }
                    vb.extend_from_slice(&0u32.to_le_bytes());
                    for i in 0..vcount {
                        let (w0, w1) = match i {
                            0 => (0x0000_0000u32, 0x0000_0000u32), // zero
                            1 => (0xFFFF_FFFFu32, 0xFFFF_FFFFu32), // max 24-bit & 16-bit
                            _ => (
                                i.wrapping_mul(2_654_435_761) ^ 0xA5A5_5A5A,
                                i.wrapping_mul(40_503) ^ 0x1234_5678,
                            ),
                        };
                        vb.extend_from_slice(&w0.to_le_bytes());
                        vb.extend_from_slice(&w1.to_le_bytes());
                        for _ in 8..stride {
                            vb.push(0xCC);
                        }
                    }
                    let va = vb.as_ptr() as u64 + 0x20;
                    let (mut ref_a, mut ref_m, mut perf_b) = (vec![0x77u8; 5], vec![0x77u8; 5], vec![0x77u8; 5]);
                    let ra = decode_title_quant24_vb_read(va, vcount, stride, &mut ref_a).expect("readable");
                    let rm = decode_title_quant24_vb_mapped(va, vcount, stride, &mut ref_m);
                    let rp = decode_title_quant24_vb_perf(va, vcount, stride, &mut perf_b).expect("readable");
                    assert_eq!(ra.map(|r| r.0), rp.map(|r| r.0), "stride={stride} swizzle={swizzle} n={vcount}");
                    assert_eq!(
                        ra.map(|r| r.4.map(f32::to_bits)),
                        rp.map(|r| r.4.map(f32::to_bits)),
                        "first_pos bits stride={stride} swizzle={swizzle} n={vcount}"
                    );
                    assert_eq!(ref_a, perf_b, "exact bytes vs read stride={stride} swizzle={swizzle} n={vcount}");
                    assert_eq!(ref_m, perf_b, "exact bytes vs mapped stride={stride} swizzle={swizzle} n={vcount}");
                    assert!(rm.is_some());
                }
            }
        }
        // Extreme FAR_BITS / >1e10 / Inf sanitization parity across AVX2+FMA lanes!
        let mut vb = Vec::new();
        for f in [1e10f32, -1e10, 0.0] {
            vb.extend_from_slice(&f.to_le_bytes());
        }
        vb.extend_from_slice(&2u32.to_le_bytes());
        for f in [1.0f32, -1.0, 1e35] {
            vb.extend_from_slice(&f.to_le_bytes());
        }
        vb.extend_from_slice(&0u32.to_le_bytes());
        for i in 0..17u32 {
            // Mix exact 1e10 (kept), >1e10 (NaN), and +Inf overflow (NaN) across all 8 lanes + tail.
            let w0: u32 = if i % 3 == 0 { 0 } else { (i + 1) << 8 };
            let w1: u32 = if i % 4 == 3 { 0xFFFF_0000 } else { 0 };
            vb.extend_from_slice(&w0.to_le_bytes());
            vb.extend_from_slice(&w1.to_le_bytes());
        }
        let va = vb.as_ptr() as u64 + 0x20;
        let (mut ref_a, mut perf_b) = (Vec::new(), Vec::new());
        let ra = decode_title_quant24_vb_read(va, 17, 8, &mut ref_a).expect("readable");
        let rp = decode_title_quant24_vb_perf(va, 17, 8, &mut perf_b).expect("readable");
        assert!(ra.is_some() && rp.is_some());
        assert_eq!(ref_a, perf_b, "FAR_BITS / Inf -> NaN sanitization must be bit-identical");
    }

    #[test]
    fn hwrt_perf_meshlet_decode_matches_reference_bit_for_bit() {
        use super::{
            decode_title_meshlet_ib_mapped, decode_title_meshlet_ib_perf, decode_title_meshlet_ib_read,
        };
        let (meshlets, tris) = (4u32, 73u32);
        let mut ib: Vec<u32> = vec![meshlets, tris, 0];
        // Include meshlet with base_vi >= 65536 (bit 16 carried in m0 bit 14!).
        let bases = [0u32, 32, 64, 0x1_0010];
        for &base in &bases {
            let m0 = (base & 0x1_0000) >> 2;
            let m1 = base & 0xFFFF;
            ib.extend_from_slice(&[m0, m1, 0, 0]);
        }
        for t in 0..tris {
            let meshlet = if t == 11 { 99 } else { t % meshlets };
            let (a, b, c) = (t % 20, (t + 5) % 20, (t * 3 + 1) % 20);
            ib.push(a | (b << 7) | (c << 14) | (meshlet << 21));
        }
        let mut vi: Vec<u16> = (0..(0x1_0010 + 32)).map(|i| ((i * 37) % 400) as u16).collect();
        vi[19] = 9999; // out-of-range vertex index -> degenerate (0, 0, 0)
        vi[0x1_0010 + 7] = 8888;
        let mut bytes: Vec<u8> = ib.iter().flat_map(|w| w.to_le_bytes()).collect();
        bytes.extend(vi.iter().flat_map(|v| v.to_le_bytes()));
        let va = bytes.as_ptr() as u64;

        for flip in [false, true] {
            for req in [tris * 3, (tris - 10) * 3, (tris + 20) * 3] {
                let (mut a, mut m, mut p) = (vec![0x33u8; 3], vec![0x33u8; 3], vec![0x33u8; 3]);
                let ra = decode_title_meshlet_ib_read(va, req, 400, flip, &mut a).expect("readable");
                let rm = decode_title_meshlet_ib_mapped(va, req, 400, flip, &mut m);
                let rp = decode_title_meshlet_ib_perf(va, req, 400, flip, &mut p).expect("readable");
                assert_eq!(ra, rp, "flip={flip} req={req}");
                assert_eq!(ra, rm, "mapped parity flip={flip} req={req}");
                assert_eq!(a, p, "exact bytes flip={flip} req={req}");
                assert_eq!(m, p, "exact bytes vs mapped flip={flip} req={req}");
            }
        }
    }

    #[test]
    fn hwrt_perf_table_entries_direct_matches_reference_exact() {
        let mut live = Vec::new();
        for i in 1..=200u64 {
            live.push((i * 0x1000, 0x8000_0000 + i * 0x100));
        }
        live.push((0, 0xDEAD)); // zero key skipped
        let mut waiting = HashSet::new();
        for i in (10..=190u64).step_by(10) {
            waiting.insert(i * 0x1000); // overlaps live
        }
        for i in 300..=340u64 {
            waiting.insert(i * 0x1000); // waiting-only
        }
        waiting.insert(0);

        let (ref_entries, ref_named) = table_entries(512, &live, &waiting);
        let mut direct_entries = vec![[0xCAFE, 0xBABE]; 17]; // dirty reused buffer
        let direct_named = super::table_entries_direct(512, &live, &waiting, &mut direct_entries);
        assert_eq!(ref_entries, direct_entries, "hash table slots must be 100% bit-identical");
        assert_eq!(ref_named, direct_named, "named live indices must match exactly");
        assert_eq!(remap_lookup(&direct_entries, 0x1000), Remap::Host(0x8000_0100));
        assert_eq!(remap_lookup(&direct_entries, 10 * 0x1000), Remap::NotReady);
        assert_eq!(remap_lookup(&direct_entries, 305 * 0x1000), Remap::NotReady);
        assert_eq!(remap_lookup(&direct_entries, 999 * 0x1000), Remap::Missing);
    }

    #[test]
    fn hwrt_perf_lease_pool_lru_reuse_and_vram_budget_trimming() {
        // Card-size-aware spare caps: tight on 8/12 GB cards, generous on 24/32 GB cards.
        assert_eq!(super::lease_spare_cap(8 << 30), 64 << 20);
        assert_eq!(super::lease_spare_cap(11 << 30), 96 << 20);
        assert_eq!(super::lease_spare_cap(15 << 30), 160 << 20);
        assert_eq!(super::lease_spare_cap(22 << 30), LEASE_SPARE);
        assert_eq!(super::wave_scratch_cap(11 << 30), 16 << 20);
        assert_eq!(super::wave_scratch_cap(22 << 30), 32 << 20);
        assert_eq!(super::upload_spare_cap(11 << 30, false), 48 << 20);
        assert_eq!(super::upload_spare_cap(22 << 30, false), super::UPLOAD_LEASE_SPARE);

        let mut pool: LeasePool<u32> = LeasePool::new();
        let cap = 8 << 20;
        // Dead cold 4 MiB startup buffers at frames 1 and 2 fill cap to 8 MiB.
        assert!(pool.give_perf(4 << 20, 101, 1, cap).is_empty());
        assert!(pool.give_perf(4 << 20, 102, 2, cap).is_empty());
        assert_eq!(pool.free_bytes, 8 << 20);

        // Hot 2 MiB returning at frame 50 evicts the COLDEST startup buffer (101 @ frame 1), NOT the hot piece!
        let evicted = pool.give_perf(2 << 20, 201, 50, cap);
        assert_eq!(evicted, vec![101]);
        assert_eq!(pool.free_bytes, 6 << 20);

        // take_perf: 1 MiB request reuses idle 2 MiB (<= 2x) piece 201; 256 KiB request does NOT take 4 MiB (> 2x)!
        assert_eq!(pool.take_perf(1 << 20), Some((2 << 20, 201)));
        assert_eq!(pool.take_perf(256 << 10), None);
        assert_eq!(pool.free_bytes, 4 << 20);

        // trim_idle: drops cold piece 102 (frame 2) at frame 500 when max_idle=120, keeping hot piece 301 (frame 490).
        assert!(pool.give_perf(2 << 20, 301, 490, cap).is_empty());
        let (trimmed, freed) = pool.trim_idle(500, 120, 2 << 20);
        assert_eq!(trimmed, vec![102]);
        assert_eq!(freed, 4 << 20);
        assert_eq!(pool.free_bytes, 2 << 20);
        assert_eq!(pool.take_perf(2 << 20), Some((2 << 20, 301)));
    }

    #[test]
    fn hwrt_perf_blas_suballoc_bitmap_and_evict_safe_dynamic_protection() {
        // Sub-allocation 2 KiB alignment & units=1 tzcnt fast path.
        assert_eq!(super::BLAS_POOL_UNIT, 2048);
        assert!(super::BLAS_POOL_UNIT.is_multiple_of(256));
        let mut bm = [0u64; super::BLAS_POOL_UNITS / 64];
        assert_eq!(first_free_run(&bm, 1), Some(0));
        mark_units(&mut bm, 0, 1, true);
        assert_eq!(first_free_run(&bm, 1), Some(1));
        mark_units(&mut bm, 1, 63, true);
        assert_eq!(first_free_run(&bm, 1), Some(64));
        mark_units(&mut bm, 64, 10, true);
        assert_eq!(first_free_run(&bm, 1), Some(74));
        mark_units(&mut bm, 0, 74, false);
        assert_eq!(first_free_run(&bm, 1), Some(0));

        // 8 KiB BLAS charges 8 KiB (4 units of 2 KiB) instead of 64 KiB placed alignment (8x less VRAM).
        let units_8k = 8192u64.div_ceil(super::BLAS_POOL_UNIT);
        assert_eq!(units_8k * super::BLAS_POOL_UNIT, 8192);

        // BlasLru::asked_perf with evict_safe=true skips recipe clones for ALLOW_UPDATE/PERFORM_UPDATE
        // dynamic BLASes while keeping them protected from eviction and still evicting cold static BLASes.
        let allow_upd = super::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 as u32;
        let perf_upd = super::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;
        let mut lru = BlasLru::new(super::EVICT_SAFE_KEEP_FRAMES);
        lru.asked_perf(&blas(0x1000, allow_upd), 10, true);
        lru.asked_perf(&blas(0x2000, perf_upd), 10, true);
        lru.asked_perf(&blas(0x3000, 0), 10, true); // static BLAS
        assert!(!lru.recipes.contains_key(&0x1000), "dynamic ALLOW_UPDATE BLAS skips dead recipe clone");
        assert!(!lru.recipes.contains_key(&0x2000), "dynamic PERFORM_UPDATE BLAS skips dead recipe clone");
        assert!(lru.recipes.contains_key(&0x3000), "static BLAS retains recipe for rehydration");
        assert!(lru.recipes[&0x3000].postbuild.is_empty());

        let all = live(&[0x1000, 0x2000, 0x3000]);
        let victims = lru.victims(500, &all, 300, super::EVICT_SAFE_PER_FRAME, |_| false);
        assert_eq!(keys_of(&all, victims), vec![0x3000], "dynamic BLASes are never evicted; stale static evicts");
    }

    #[test]
    fn hwrt_perf_bounds_guards_reject_invalid_aabbs_and_oversized_dispatches() {
        // AABB stride alignment (must be multiple of 8 under perf) and checked multiplication.
        assert_eq!(super::aabb_valid_bytes(4, 24, true), Some(96));
        assert_eq!(super::aabb_valid_bytes(4, 28, true), None, "unaligned AABB stride rejected");
        assert_eq!(super::aabb_valid_bytes(u64::MAX, 24, true), None, "overflow rejected");
        assert_eq!(super::aabb_valid_bytes(4, 28, false), Some(112), "unset perf keeps legacy behavior");

        // TLAS instance count dispatch bound (`SANITIZE_MOST = 65535 * 64`).
        assert!(super::tlas_instances_allowed(10_000, true));
        assert!(super::tlas_instances_allowed(super::SANITIZE_MOST, true));
        assert!(!super::tlas_instances_allowed(super::SANITIZE_MOST + 1, true));
        assert!(!super::tlas_instances_allowed(0, true));
        assert!(super::tlas_instances_allowed(super::SANITIZE_MOST + 1, false), "unset perf keeps legacy behavior");
    }

    #[test]
    fn hwrt_wave_c_enhanced_barrier_spec_valid_and_no_legacy_mixing_by_default() {
        use std::ffi::OsStr;
        use super::{
            D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY, TlasBarrierPlan,
        };

        // Opt-in switch defaults strictly OFF so legacy command lists never mix Enhanced Barriers.
        assert!(!super::enhanced_barrier_opt_in_for(None));
        assert!(!super::enhanced_barrier_opt_in_for(Some(OsStr::new("0"))));
        assert!(!super::enhanced_barrier_opt_in_for(Some(OsStr::new("true"))));
        assert!(super::enhanced_barrier_opt_in_for(Some(OsStr::new("1"))));
        assert!(super::enhanced_barrier_opt_in_for(Some(OsStr::new(" 1 "))));

        // TlasBarrierPlan NEVER enables `enhanced_pre_remap` (execute_build emits legacy barriers immediately after).
        for perf in [false, true] {
            for skin_sync in [false, true] {
                for has_inst in [false, true] {
                    assert!(
                        !TlasBarrierPlan::for_build(perf, skin_sync, has_inst, true, 1).enhanced_pre_remap,
                        "perf={perf} skin_sync={skin_sync} has_inst={has_inst}"
                    );
                }
            }
        }

        // Spec-complete opt-in D3D12_GLOBAL_BARRIER covers COPY + COMPUTE + BUILD_AS sync
        // and COPY_DEST + UAV + AS_WRITE -> SRV + UAV + AS_READ + AS_WRITE accesses.
        let g = super::hwrt_global_enhanced_barrier();
        let want_sync = D3D12_BARRIER_SYNC_COPY
            | D3D12_BARRIER_SYNC_COMPUTE_SHADING
            | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE;
        assert_eq!(g.SyncBefore, want_sync);
        assert_eq!(g.SyncAfter, want_sync);
        assert_eq!(
            g.AccessBefore,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE
                | D3D12_BARRIER_ACCESS_COPY_DEST
        );
        assert_eq!(
            g.AccessAfter,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
                | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE
        );
    }

    #[test]
    fn hwrt_wave_c_tlas_in_flight_pin_blocks_in_place_overwrite_and_recycles_pool() {
        use super::{AsKind, HwRtManager, TLAS_POOL_SPARE};

        // Unreferenced entry (`strong_count == 1`): may reuse in place when not forced/fresh.
        assert!(HwRtManager::can_reuse_as_in_place(AsKind::Tlas, false, false, 1));
        // Any in-flight builder or `tlas_gpu_va` tracer `HostList` holding `Arc<HostAs>` raises
        // `strong_count >= 2`, forcing a separate pooled TLAS buffer (never overwriting in place).
        assert!(!HwRtManager::can_reuse_as_in_place(AsKind::Tlas, false, false, 2));
        assert!(!HwRtManager::can_reuse_as_in_place(AsKind::Tlas, false, false, 3));
        assert!(!HwRtManager::can_reuse_as_in_place(AsKind::Tlas, false, true, 1));
        assert!(!HwRtManager::can_reuse_as_in_place(AsKind::Tlas, true, false, 1));

        // Fence-retired TLAS pool reuses exact power-of-2 buckets and respects TLAS_POOL_SPARE.
        let mut pool: LeasePool<u64> = LeasePool::new();
        let tlas_4m = 4 << 20;
        assert!(pool.give_perf(tlas_4m, 0x1000, 10, TLAS_POOL_SPARE).is_empty());
        assert!(pool.give_perf(tlas_4m, 0x2000, 11, TLAS_POOL_SPARE).is_empty());
        assert_eq!(pool.take(tlas_4m), Some(0x2000));
        assert_eq!(pool.take(tlas_4m), Some(0x1000));
        assert_eq!(pool.take(tlas_4m), None);
        // Filling beyond TLAS_POOL_SPARE evicts the oldest retired buffer cleanly.
        for i in 0..9u64 {
            let ev = pool.give_perf(tlas_4m, 0x1000 + i, i + 1, TLAS_POOL_SPARE);
            if i < 8 {
                assert!(ev.is_empty());
            } else {
                assert_eq!(ev, vec![0x1000]);
            }
        }
        assert_eq!(pool.free_bytes, TLAS_POOL_SPARE);
    }

    #[test]
    fn hwrt_wave_c_smooth_refits_and_balanced_perf_chunks_prevent_4x_spikes() {
        // Smooth mode keeps SMOOTH_REFITS_PER_FRAME (512), never overridden 4x to 2048.
        let smooth_caps = super::caps_from_env(true, None, None, None);
        assert_eq!(smooth_caps.refits, super::SMOOTH_REFITS_PER_FRAME);
        assert_eq!(smooth_caps.builds, super::SMOOTH_BUILDS_PER_FRAME);
        assert_eq!(smooth_caps.bytes, super::SMOOTH_BUILD_BYTES_PER_FRAME);

        // Smooth perf_chunk_limits cap builds at 24 (SMOOTH_CHUNK_BUILDS) and bytes at 8 MiB (4 MiB on <=12 GB).
        assert_eq!(super::perf_chunk_limits(true, 32 << 30), (super::SMOOTH_CHUNK_BUILDS, 128, 8 << 20));
        assert_eq!(super::perf_chunk_limits(true, 12 << 30), (super::SMOOTH_CHUNK_BUILDS, 128, super::SMOOTH_CHUNK_BYTES));
        // A 48-build / 12 MiB city-block burst splits into 2 smooth chunks on 24/32 GB cards (3 on 12 GB).
        let burst: Vec<(BlasJob, u64)> = vec![(BlasJob::Rehydrate, 256 << 10); 48];
        let (mb, mr, mbytes) = super::perf_chunk_limits(true, 32 << 30);
        assert_eq!(super::perf_chunks(&burst, mb, mr, mbytes), vec![0..24, 24..48]);
        let (mb12, mr12, mbytes12) = super::perf_chunk_limits(true, 12 << 30);
        assert_eq!(super::perf_chunks(&burst, mb12, mr12, mbytes12), vec![0..16, 16..32, 32..48]);
    }

    #[test]
    fn skin_order_uav_shaders_barrier_state_and_refit_source_guard() {
        use super::{BlasBarrierState, HwRtManager, REMAP_UAV_HLSL, SANITIZE_UAV_HLSL, SanitizeAction};

        // UAV-source shaders read g_src via RWByteAddressBuffer and compile as cs_5_1.
        assert!(SANITIZE_UAV_HLSL.contains("RWByteAddressBuffer g_src : register(u1);"));
        assert!(REMAP_UAV_HLSL.contains("RWByteAddressBuffer g_src : register(u3);"));
        for entry in [windows::core::s!("clamp_ib"), windows::core::s!("copy_vb")] {
            let code = crate::host::compile(SANITIZE_UAV_HLSL, entry, windows::core::s!("cs_5_1"));
            assert!(code.is_ok_and(|c| !c.is_empty()), "SANITIZE_UAV_HLSL compiles");
        }
        let remap_code = crate::host::compile(REMAP_UAV_HLSL, windows::core::s!("remap"), windows::core::s!("cs_5_1"));
        assert!(remap_code.is_ok_and(|c| !c.is_empty()), "REMAP_UAV_HLSL compiles");

        // BlasBarrierState switches compute root signatures cleanly between SRV (1,2) and UAV (3,4).
        let mut st = BlasBarrierState::default();
        assert_eq!(
            st.on_sanitize(true, true, 3),
            SanitizeAction { emit_global_barrier: true, bind_root_sig: true, bind_pso: true }
        );
        assert_eq!(
            st.on_sanitize(true, true, 4),
            SanitizeAction { emit_global_barrier: false, bind_root_sig: false, bind_pso: true }
        );
        assert_eq!(
            st.on_sanitize(true, true, 2),
            SanitizeAction { emit_global_barrier: false, bind_root_sig: true, bind_pso: true }
        );
        assert_eq!(
            st.on_sanitize(true, true, 1),
            SanitizeAction { emit_global_barrier: false, bind_root_sig: false, bind_pso: true }
        );
        assert_eq!(
            st.on_sanitize(true, true, 4),
            SanitizeAction { emit_global_barrier: false, bind_root_sig: true, bind_pso: true }
        );
        assert!(!st.on_begin_waves(true));
        assert_eq!(
            st.on_sanitize(true, true, 4),
            SanitizeAction { emit_global_barrier: false, bind_root_sig: true, bind_pso: true }
        );

        // Cross-list unsubmitted BLAS refit source guard (`VICTORY_SKIN_ORDER=1`).
        // Off: preserves legacy behavior.
        assert!(HwRtManager::can_refit_source(false, false, 0x1000, 0x2000));
        assert!(HwRtManager::can_refit_source(false, false, 0, 0x2000));
        // On: allows submitted or same-list BLASes, blocks unsubmitted cross-list BLASes.
        assert!(HwRtManager::can_refit_source(true, true, 0x1000, 0x2000));
        assert!(HwRtManager::can_refit_source(true, false, 0x2000, 0x2000));
        assert!(!HwRtManager::can_refit_source(true, false, 0x1000, 0x2000));
        assert!(!HwRtManager::can_refit_source(true, false, 0, 0x2000));
        assert!(!HwRtManager::can_refit_source(true, false, 0, 0));

        // In-place BLAS reuse guard against `Shown` / in-flight TLAS `Arc<BlasMemory>`.
        assert!(HwRtManager::can_reuse_blas_in_place(false, 1, Some(3)));
        assert!(!HwRtManager::can_reuse_blas_in_place(false, 2, Some(1)));
        assert!(HwRtManager::can_reuse_blas_in_place(true, 1, Some(1)));
        assert!(!HwRtManager::can_reuse_blas_in_place(true, 1, Some(2)));
        assert!(!HwRtManager::can_reuse_blas_in_place(true, 2, Some(1)));

        // Dynamic/skinned BLAS classification and non-masking in Backlog.
        let allow_upd = super::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 as u32;
        let perf_upd = super::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;
        let dyn_build = blas(0xD000, allow_upd);
        let dyn_refit = blas(0xD100, perf_upd);
        let static_build = blas(0x5000, 0);
        let mut rehydrate = blas(0x5100, allow_upd);
        rehydrate.is_rehydrate = true;
        assert!(HwRtManager::is_dynamic_blas(&dyn_build));
        assert!(HwRtManager::is_dynamic_blas(&dyn_refit));
        assert!(!HwRtManager::is_dynamic_blas(&static_build));
        assert!(!HwRtManager::is_dynamic_blas(&rehydrate));

        let mut waiting = Backlog::new();
        waiting.push(0xD000, dyn_build, BlasJob::Build, 1024);
        waiting.push(0xD100, dyn_refit, BlasJob::Refit, 1024);
        waiting.push(0x5000, static_build, BlasJob::Build, 1024);
        let masked_legacy: HashSet<u64> = waiting.masked_keys().collect();
        assert_eq!(masked_legacy, HashSet::from([0xD000, 0x5000]));
        let masked_skin: HashSet<u64> = waiting.masked_keys_where(HwRtManager::is_dynamic_blas).collect();
        assert_eq!(masked_skin, HashSet::from([0x5000]), "dynamic BLASes keep their live shown VA");
    }
}
