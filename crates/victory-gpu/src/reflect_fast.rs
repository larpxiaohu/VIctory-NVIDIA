//! Zero-FPS-loss runtime reflection pipeline helpers (`r6/rt-off-v2` +
//! `r8/robbery-white-bloom-fix`, ported and extended from `r5/reflect-env-water`
//! `ccd671ee5`, GPL-3.0-or-later).
//!
//! All features are strictly opt-in (unset = 100% invariant baseline path):
//!
//! - `VICTORY_REFLECT_FAST_CLEAR` (alias `VICTORY_RAYMISS_CLEAR`; defaults to
//!   `zero` when `VICTORY_INDOOR_BLOOM_FIX=1` and unset, else `off`):
//!   - `0` / `off` / `false`: disabled (even if `VICTORY_INDOOR_BLOOM_FIX=1`).
//!   - `1` / `zero` / `clear`: hardware `ClearUnorderedAccessViewFloat([0,0,0,0])`
//!     on half-res reflection UAV `u31` in place of skipped `CS_RayMiss`, with a
//!     resource-specific UAV barrier (`~0.005 ms`, zero shaders/PSOs, zero
//!     `place`/`gather`, zero depth reads, zero `self.tables()` walks).
//!   - `room` / `room:<scale>` (default `0.5`): 1-load room-mean fill
//!     (`cells[CELLS].rgb * scale`), falling back to `0.0` before `Radiance` runs.
//!   - `env` / `env:<scale>` (default `0.85`): 4-tap bilinear upper-hemisphere
//!     environment fill from `ambient.rs`'s L1-cached 64x36 `cells[]` screen-space
//!     radiance grid blended with `cells[CELLS]` slow room mean and capped to
//!     `<= 2.5 * room_luma` (~0.015 ms GPU, zero depth/`place`/`gather`/`CS_RayMiss`).
//!     Gives glossy car paint, tinted windows, and dark metallic trim immediate
//!     sky/horizon reflections where SSR misses while preserving indoor ceilings
//!     and letting `CS_ResolveScreenSpace` overwrite SSR hits right after.
//! - `VICTORY_REFLECT_ALPHA_KEEP=<cap|unclamped>` (unset / `0` = off): keeps
//!   native `CS_RayMiss(MISS_ALPHA)` running when RT is off and applies a 1-load
//!   room-luminance clamp (`<= cap * room_luma`) instead of heavy `place+gather`.
//! - `VICTORY_REFLECT_WATER_CLAMP=<cap>` (unset / `0` = off): optional 1-load
//!   room-luminance clamp after `CS_RayMiss(MISS_WATER)` (concept: SmXme `1ae261b`,
//!   GPL-3.0-or-later).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::s;

use crate::host::{HostList, host};
use crate::object::This;

/// What command-list binding state a [`clear_u31`] or [`clamp_u31`] call changed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ClearEffect {
    /// Nothing was recorded.
    None,
    /// Executed in the caller's already-bound shader-visible heap via hardware
    /// `ClearUnorderedAccessViewFloat`: 0 `SetDescriptorHeaps`, 0 root/PSO
    /// changes, 0 GPU WFI drains.
    Preserved,
    /// Executed a compute shader inside the caller's already-bound shader-visible
    /// heap: heaps and graphics state preserved, only compute root/PSO changed.
    ComputeState,
    /// Fallback path switched descriptor heaps to `FastPass::gpu_heap`: caller
    /// must invalidate cached heaps, roots, pipeline, and root args.
    HeapChanged,
}

/// How skipped `CS_RayMiss` fills half-res reflection UAV `u31`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum FastClearMode {
    Off,
    /// Pure hardware `ClearUnorderedAccessViewFloat([0.0, 0.0, 0.0, 0.0])`.
    Zero,
    /// Single-load room-mean fill (`cells[CELLS].rgb * scale`).
    Room(f32),
    /// 4-tap bilinear upper-hemisphere radiance fill from `cells[0..64*36]` +
    /// `cells[CELLS]` slow mean, luminance-capped to `<= 2.5 * room_luma`.
    Env(f32),
}

const DEFAULT_ROOM_SCALE: f32 = 0.5;
const DEFAULT_ENV_SCALE: f32 = 0.85;
const DEFAULT_ALPHA_CAP: f32 = 3.0;

pub(crate) fn parse_fast_clear(raw: Option<&str>, indoor_bloom_fix: bool) -> FastClearMode {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => {
            if indoor_bloom_fix {
                FastClearMode::Zero
            } else {
                FastClearMode::Off
            }
        }
        Some(v) if v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => {
            FastClearMode::Off
        }
        Some(v) if v == "1" || v.eq_ignore_ascii_case("zero") || v.eq_ignore_ascii_case("clear") => {
            FastClearMode::Zero
        }
        Some(v) if v.eq_ignore_ascii_case("room") => FastClearMode::Room(DEFAULT_ROOM_SCALE),
        Some(v) if v.eq_ignore_ascii_case("env") => FastClearMode::Env(DEFAULT_ENV_SCALE),
        Some(v) => {
            if let Some(rest) = v.strip_prefix("room:").or_else(|| v.strip_prefix("ROOM:"))
                && let Ok(scale) = rest.trim().parse::<f32>()
                && scale.is_finite()
                && scale > 0.0
            {
                return FastClearMode::Room(scale.clamp(0.05, 2.0));
            }
            if let Some(rest) = v.strip_prefix("env:").or_else(|| v.strip_prefix("ENV:"))
                && let Ok(scale) = rest.trim().parse::<f32>()
                && scale.is_finite()
                && scale > 0.0
            {
                return FastClearMode::Env(scale.clamp(0.05, 2.0));
            }
            FastClearMode::Off
        }
    }
}

pub(crate) fn fast_clear_mode() -> FastClearMode {
    static MODE: OnceLock<FastClearMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("VICTORY_REFLECT_FAST_CLEAR")
            .ok()
            .or_else(|| std::env::var("VICTORY_RAYMISS_CLEAR").ok());
        let mode = parse_fast_clear(raw.as_deref(), crate::ambient::indoor_bloom_fix());
        if mode != FastClearMode::Off {
            tracing::info!(
                ?mode,
                "reflection UAV u31 zero-WFI fast clear enabled (VICTORY_REFLECT_FAST_CLEAR / VICTORY_INDOOR_BLOOM_FIX)"
            );
        }
        mode
    })
}

/// Optional native `CS_RayMiss(MISS_ALPHA)` keep + 1-load room clamp.
/// `None` = off; `Some(0.0)` = unclamped; `Some(cap)` = clamp to `cap * room_luma`.
pub(crate) fn parse_alpha_keep(raw: Option<&str>) -> Option<f32> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => None,
        Some(v) if v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => None,
        Some(v) if v.eq_ignore_ascii_case("unclamped") => Some(0.0),
        Some(v) if v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") => {
            Some(DEFAULT_ALPHA_CAP)
        }
        Some(v) => v
            .parse::<f32>()
            .ok()
            .filter(|c| c.is_finite() && *c > 0.0)
            .map(|c| c.clamp(0.1, 16.0)),
    }
}

pub(crate) fn alpha_keep_cap() -> Option<f32> {
    static CAP: OnceLock<Option<f32>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let cap = parse_alpha_keep(std::env::var("VICTORY_REFLECT_ALPHA_KEEP").ok().as_deref());
        if let Some(c) = cap {
            tracing::info!(cap = c, "native alpha CS_RayMiss keep enabled (VICTORY_REFLECT_ALPHA_KEEP)");
        }
        cap
    })
}

/// Optional 1-load room-luminance clamp after `CS_RayMiss(MISS_WATER)`.
pub(crate) fn parse_water_clamp(raw: Option<&str>) -> Option<f32> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => None,
        Some(v) if v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => None,
        Some(v) => v
            .parse::<f32>()
            .ok()
            .filter(|c| c.is_finite() && *c > 0.0)
            .map(|c| c.clamp(0.1, 16.0)),
    }
}

pub(crate) fn water_clamp_cap() -> Option<f32> {
    static CAP: OnceLock<Option<f32>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let cap = parse_water_clamp(std::env::var("VICTORY_REFLECT_WATER_CLAMP").ok().as_deref());
        if let Some(c) = cap {
            tracing::info!(cap = c, "water CS_RayMiss room-luminance clamp enabled (VICTORY_REFLECT_WATER_CLAMP)");
        }
        cap
    })
}

const SLOTS: u32 = 512;

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(UAV(u0)), UAV(u1)"
#define CX 64u
#define CY 36u
#define CELLS (CX * CY)
cbuffer Set : register(b0) {
    float scale;
    uint width;
    uint height;
    uint flags;
};
RWTexture2D<float3> reflected : register(u0);
RWStructuredBuffer<float4> cells : register(u1);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

float3 clean3(float3 c) {
    return (any(isnan(c)) || any(isinf(c))) ? float3(0.0, 0.0, 0.0) : max(c, 0.0);
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void room_clear(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height) return;
    float3 fill = float3(0.0, 0.0, 0.0);
    if (scale > 0.0 && (flags & 1u) != 0u) {
        float4 room = cells[CELLS];
        if (room.a > 0.0) {
            fill = clean3(room.rgb) * scale;
        }
    }
    reflected[at.xy] = fill;
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void env_clear(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height) return;
    float3 fill = float3(0.0, 0.0, 0.0);
    if (scale > 0.0 && (flags & 1u) != 0u) {
        float4 room = cells[CELLS];
        if (room.a > 0.0) {
            float3 r = clean3(room.rgb);
            float room_luma = dot(r, LUMA);
            // Sample upper/reflected hemisphere of the L1-cached 64x36 radiance grid.
            // Preserves horizontal sky/sunset/neon color variation across car paint
            // and windows while reflecting the real indoor ceiling when inside.
            float u = (float(at.x) + 0.5) / float(width);
            float v = ((float(at.y) + 0.5) / float(height)) * 0.55;
            float gx = clamp(u * float(CX) - 0.5, 0.0, float(CX - 1u));
            float gy = clamp(v * float(CY) - 0.5, 0.0, float(CY - 1u));
            uint x0 = uint(floor(gx));
            uint y0 = uint(floor(gy));
            uint x1 = min(x0 + 1u, CX - 1u);
            uint y1 = min(y0 + 1u, CY - 1u);
            float fx = gx - float(x0);
            float fy = gy - float(y0);
            float3 c00 = clean3(cells[y0 * CX + x0].rgb);
            float3 c10 = clean3(cells[y0 * CX + x1].rgb);
            float3 c01 = clean3(cells[y1 * CX + x0].rgb);
            float3 c11 = clean3(cells[y1 * CX + x1].rgb);
            float3 env = lerp(lerp(c00, c10, fx), lerp(c01, c11, fx), fy);
            // Cap isolated lamp spikes while letting natural outdoor sky gradient pass.
            float max_luma = max(room_luma * 2.5, 0.02);
            float env_luma = dot(env, LUMA);
            if (env_luma > max_luma) {
                env *= max_luma / env_luma;
            }
            fill = lerp(r, env, 0.65) * scale;
        }
    }
    reflected[at.xy] = fill;
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void room_clamp(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height) return;
    float4 room = cells[CELLS];
    if (room.a == 0.0) return;
    float3 r = clean3(room.rgb);
    float cap = max(dot(r, LUMA) * scale, 0.01);
    float3 was = clean3(reflected[at.xy]);
    float has = dot(was, LUMA);
    if (has > cap) {
        reflected[at.xy] = was * (cap / has);
    }
}
"#;

struct ComputePass {
    root: ID3D12RootSignature,
    room_clear: ID3D12PipelineState,
    env_clear: ID3D12PipelineState,
    room_clamp: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for ComputePass {}
unsafe impl Sync for ComputePass {}

struct FastPass {
    /// Lazily compiled only when `room_clear`, `env_clear`, or `room_clamp` is used;
    /// pure hardware `ClearUnorderedAccessViewFloat` compiles ZERO shaders.
    compute: OnceLock<Option<ComputePass>>,
    _cpu_heap: ID3D12DescriptorHeap,
    gpu_heap: ID3D12DescriptorHeap,
    cpu_start: usize,
    gpu_cpu_start: usize,
    gpu_start: u64,
    step: u32,
    next: AtomicU32,
}

// SAFETY: D3D12 objects are free-threaded; slot ring is indexed atomically.
unsafe impl Send for FastPass {}
unsafe impl Sync for FastPass {}

fn make_compute(device: &ID3D12Device) -> windows::core::Result<ComputePass> {
    let clear_bc = crate::host::compile(SOURCE, s!("room_clear"), s!("cs_5_1"))?;
    let env_bc = crate::host::compile(SOURCE, s!("env_clear"), s!("cs_5_1"))?;
    let clamp_bc = crate::host::compile(SOURCE, s!("room_clamp"), s!("cs_5_1"))?;
    // SAFETY: plain D3D12 creations.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &clear_bc)?;
        let make_pso = |bc: &[u8]| -> windows::core::Result<ID3D12PipelineState> {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bc.as_ptr().cast(),
                    BytecodeLength: bc.len(),
                },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        };
        Ok(ComputePass {
            room_clear: make_pso(&clear_bc)?,
            env_clear: make_pso(&env_bc)?,
            room_clamp: make_pso(&clamp_bc)?,
            root,
        })
    }
}

fn make_pass(device: &ID3D12Device) -> windows::core::Result<FastPass> {
    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    // SAFETY: plain D3D12 heap creations and descriptor queries (no shader compile).
    unsafe {
        let cpu_heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: SLOTS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        })?;
        let gpu_heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: SLOTS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?;
        Ok(FastPass {
            compute: OnceLock::new(),
            cpu_start: cpu_heap.GetCPUDescriptorHandleForHeapStart().ptr,
            gpu_cpu_start: gpu_heap.GetCPUDescriptorHandleForHeapStart().ptr,
            gpu_start: gpu_heap.GetGPUDescriptorHandleForHeapStart().ptr,
            step: device.GetDescriptorHandleIncrementSize(kind),
            _cpu_heap: cpu_heap,
            gpu_heap,
            next: AtomicU32::new(0),
        })
    }
}

fn pass() -> Option<&'static FastPass> {
    static PASS: OnceLock<Option<FastPass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        make_pass(&host.device)
            .inspect_err(|e| tracing::warn!(error = %e, "reflection fast clear/env/clamp pass unavailable"))
            .ok()
    })
    .as_ref()
}

/// Emits a resource-specific UAV barrier (ordering only `resource`, never a
/// pipeline-wide NULL UAV barrier).
fn uav_barrier_for(list: &ID3D12GraphicsCommandList, resource: &ID3D12Resource) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: borrowed for the duration of ResourceBarrier; never released.
                pResource: unsafe { std::mem::transmute_copy(resource) },
            }),
        },
    };
    // SAFETY: an open list and live resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Telemetry counters logged every 10 s when any fast reflection op fires:
/// `[clear_zero, clear_room, clear_env, alpha_clamped, water_clamped, in_heap, heap_fallback]`.
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

fn note_stat(index: usize, effect: ClearEffect) {
    STATS[index].fetch_add(1, Ordering::Relaxed);
    match effect {
        ClearEffect::Preserved | ClearEffect::ComputeState => {
            STATS[5].fetch_add(1, Ordering::Relaxed);
        }
        ClearEffect::HeapChanged => {
            STATS[6].fetch_add(1, Ordering::Relaxed);
        }
        ClearEffect::None => {}
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let Ok(mut last) = LAST.try_lock() else { return };
    let now = std::time::Instant::now();
    let Some(since) = *last else {
        *last = Some(now);
        return;
    };
    let secs = now.duration_since(since).as_secs_f32();
    if secs < 10.0 {
        return;
    }
    *last = Some(now);
    let cz = STATS[0].swap(0, Ordering::Relaxed);
    let cr = STATS[1].swap(0, Ordering::Relaxed);
    let ce = STATS[2].swap(0, Ordering::Relaxed);
    let ac = STATS[3].swap(0, Ordering::Relaxed);
    let wc = STATS[4].swap(0, Ordering::Relaxed);
    let ih = STATS[5].swap(0, Ordering::Relaxed);
    let hf = STATS[6].swap(0, Ordering::Relaxed);
    if cz + cr + ce + ac + wc > 0 {
        tracing::info!(
            "reflection fast-clear (last {:.0} s): u31 {} zero / {} room / {} env, alpha clamped {}, water clamped {} (in_heap={}, heap_switch_fallback={})",
            secs,
            cz,
            cr,
            ce,
            ac,
            wc,
            ih,
            hf,
        );
    }
}

fn uav_desc_2d(format: DXGI_FORMAT, mip_slice: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV { MipSlice: mip_slice, PlaneSlice: 0 },
        },
    }
}

impl FastPass {
    fn bind_cpu_uav(
        &self,
        device: &ID3D12Device,
        tex: &ID3D12Resource,
        format: DXGI_FORMAT,
        mip_slice: u32,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next.fetch_add(1, Ordering::Relaxed) % SLOTS;
        let offset = (slot * self.step) as usize;
        let cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu_start + offset };
        let desc = uav_desc_2d(format, mip_slice);
        // SAFETY: live device, texture, and dedicated non-shader-visible CPU heap slot.
        unsafe {
            device.CreateUnorderedAccessView(tex, None::<&ID3D12Resource>, Some(&desc), cpu);
        }
        cpu
    }

    fn bind_uav(
        &self,
        device: &ID3D12Device,
        tex: &ID3D12Resource,
        format: DXGI_FORMAT,
        mip_slice: u32,
    ) -> (D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE) {
        let slot = self.next.fetch_add(1, Ordering::Relaxed) % SLOTS;
        let offset = (slot * self.step) as usize;
        let cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu_start + offset };
        let gpu_cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.gpu_cpu_start + offset };
        let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: self.gpu_start + u64::from(slot * self.step) };
        let desc = uav_desc_2d(format, mip_slice);
        // SAFETY: live device, texture, and dedicated heap slots.
        unsafe {
            device.CreateUnorderedAccessView(tex, None::<&ID3D12Resource>, Some(&desc), cpu);
            device.CreateUnorderedAccessView(tex, None::<&ID3D12Resource>, Some(&desc), gpu_cpu);
        }
        (cpu, gpu)
    }

    fn record_zero_clear(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        tex: &ID3D12Resource,
        format: DXGI_FORMAT,
        mip_slice: u32,
        in_heap_gpu: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    ) -> ClearEffect {
        let clear = [0.0f32; 4];
        if let Some(gpu) = in_heap_gpu {
            let cpu = self.bind_cpu_uav(device, tex, format, mip_slice);
            // SAFETY: open list, tex in UNORDERED_ACCESS, `gpu` resides in the
            // title's ALREADY-BOUND shader-visible view heap, `cpu` in `_cpu_heap`.
            unsafe {
                list.ClearUnorderedAccessViewFloat(gpu, cpu, tex, &clear, &[]);
            }
            uav_barrier_for(list, tex);
            ClearEffect::Preserved
        } else {
            let (cpu, gpu) = self.bind_uav(device, tex, format, mip_slice);
            // SAFETY: open list, tex in UNORDERED_ACCESS, `gpu` in bound `gpu_heap`.
            unsafe {
                list.SetDescriptorHeaps(&[Some(self.gpu_heap.clone())]);
                list.ClearUnorderedAccessViewFloat(gpu, cpu, tex, &clear, &[]);
            }
            uav_barrier_for(list, tex);
            ClearEffect::HeapChanged
        }
    }

    fn compute(&self, device: &ID3D12Device) -> Option<&ComputePass> {
        self.compute
            .get_or_init(|| {
                make_compute(device)
                    .inspect_err(|e| tracing::warn!(error = %e, "reflection fast compute pass unavailable"))
                    .ok()
            })
            .as_ref()
    }

    fn record_cells_fill(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        tex: &ID3D12Resource,
        format: DXGI_FORMAT,
        mip_slice: u32,
        size: [u32; 2],
        cells: &ID3D12Resource,
        scale: f32,
        env: bool,
        in_heap_gpu: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    ) -> ClearEffect {
        let Some(cp) = self.compute(device) else {
            return self.record_zero_clear(device, list, tex, format, mip_slice, in_heap_gpu);
        };
        let (gpu, effect) = if let Some(gpu) = in_heap_gpu {
            (gpu, ClearEffect::ComputeState)
        } else {
            let (_cpu, gpu) = self.bind_uav(device, tex, format, mip_slice);
            // SAFETY: open list and shader-visible fallback heap.
            unsafe { list.SetDescriptorHeaps(&[Some(self.gpu_heap.clone())]) };
            (gpu, ClearEffect::HeapChanged)
        };
        let words = [scale.to_bits(), size[0], size[1], 1u32];
        let pso = if env { &cp.env_clear } else { &cp.room_clear };
        // SAFETY: an open list, tex in UNORDERED_ACCESS, cells in UNORDERED_ACCESS.
        unsafe {
            list.SetComputeRootSignature(&cp.root);
            list.SetComputeRoot32BitConstants(0, 4, words.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, gpu);
            list.SetComputeRootUnorderedAccessView(2, cells.GetGPUVirtualAddress());
            list.SetPipelineState(pso);
            list.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        }
        uav_barrier_for(list, tex);
        effect
    }

    fn record_room_clamp(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        tex: &ID3D12Resource,
        format: DXGI_FORMAT,
        mip_slice: u32,
        size: [u32; 2],
        cells: &ID3D12Resource,
        cap: f32,
        in_heap_gpu: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    ) -> ClearEffect {
        let Some(cp) = self.compute(device) else {
            return ClearEffect::None;
        };
        let (gpu, effect) = if let Some(gpu) = in_heap_gpu {
            (gpu, ClearEffect::ComputeState)
        } else {
            let (_cpu, gpu) = self.bind_uav(device, tex, format, mip_slice);
            // SAFETY: open list and shader-visible fallback heap.
            unsafe { list.SetDescriptorHeaps(&[Some(self.gpu_heap.clone())]) };
            (gpu, ClearEffect::HeapChanged)
        };
        let words = [cap.to_bits(), size[0], size[1], 0u32];
        uav_barrier_for(list, tex);
        // SAFETY: an open list, tex in UNORDERED_ACCESS, cells in UNORDERED_ACCESS.
        unsafe {
            list.SetComputeRootSignature(&cp.root);
            list.SetComputeRoot32BitConstants(0, 4, words.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, gpu);
            list.SetComputeRootUnorderedAccessView(2, cells.GetGPUVirtualAddress());
            list.SetPipelineState(&cp.room_clamp);
            list.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        }
        uav_barrier_for(list, tex);
        effect
    }
}

const UNORDERED_ACCESS: u32 = 0x8;

/// Clears or fills `u31` (2D `R11G11B10_FLOAT` reflection UAV) in place of a
/// skipped `CS_RayMiss` dispatch. When `in_heap_gpu` is `Some(handle)` inside
/// the already-bound shader-visible view heap, executes with ZERO
/// `SetDescriptorHeaps` GPU Wait-For-Idle pipeline drains.
pub(crate) fn clear_u31(
    list: &HostList,
    resource: This,
    mip_slice: u32,
    in_heap_gpu: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
) -> ClearEffect {
    let mode = fast_clear_mode();
    if mode == FastClearMode::Off {
        return ClearEffect::None;
    }
    let (Some(host), Some(pass)) = (host(), pass()) else {
        return ClearEffect::None;
    };
    let Some(tex) = crate::resource::host_resource(resource) else {
        return ClearEffect::None;
    };
    // SAFETY: live resource.
    let desc = unsafe { tex.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.Format.0 != 26
        || desc.SampleDesc.Count != 1
        || !desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        || desc.Width == 0
        || desc.Height == 0
        || mip_slice >= u32::from(desc.MipLevels)
    {
        return ClearEffect::None;
    }
    let w = ((desc.Width as u32) >> mip_slice).max(1);
    let h = (desc.Height >> mip_slice).max(1);
    crate::list::ensure_state(list, resource, UNORDERED_ACCESS);
    list.keep(tex);
    let (stat_idx, effect) = match mode {
        FastClearMode::Off => return ClearEffect::None,
        FastClearMode::Zero => (
            0,
            pass.record_zero_clear(&host.device, &list.list, tex, desc.Format, mip_slice, in_heap_gpu),
        ),
        FastClearMode::Room(scale) => {
            if let Some(cells) = crate::ambient::cells_buffer() {
                list.keep(cells);
                (
                    1,
                    pass.record_cells_fill(
                        &host.device,
                        &list.list,
                        tex,
                        desc.Format,
                        mip_slice,
                        [w, h],
                        cells,
                        scale,
                        false,
                        in_heap_gpu,
                    ),
                )
            } else {
                (
                    0,
                    pass.record_zero_clear(&host.device, &list.list, tex, desc.Format, mip_slice, in_heap_gpu),
                )
            }
        }
        FastClearMode::Env(scale) => {
            if let Some(cells) = crate::ambient::cells_buffer() {
                list.keep(cells);
                (
                    2,
                    pass.record_cells_fill(
                        &host.device,
                        &list.list,
                        tex,
                        desc.Format,
                        mip_slice,
                        [w, h],
                        cells,
                        scale,
                        true,
                        in_heap_gpu,
                    ),
                )
            } else {
                (
                    0,
                    pass.record_zero_clear(&host.device, &list.list, tex, desc.Format, mip_slice, in_heap_gpu),
                )
            }
        }
    };
    if effect == ClearEffect::HeapChanged {
        list.keep(&pass.gpu_heap);
    }
    if effect != ClearEffect::None {
        list.changed_something();
        note_stat(stat_idx, effect);
    }
    effect
}

/// Applies the 1-load room-luminance clamp to `u31` after a native `CS_RayMiss`
/// dispatch (`is_water = false` for alpha, `true` for water).
pub(crate) fn clamp_u31(
    list: &HostList,
    resource: This,
    mip_slice: u32,
    cap: f32,
    is_water: bool,
    in_heap_gpu: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
) -> ClearEffect {
    if !(cap.is_finite() && cap > 0.0) {
        return ClearEffect::None;
    }
    let Some(cells) = crate::ambient::cells_buffer() else {
        return ClearEffect::None;
    };
    let (Some(host), Some(pass)) = (host(), pass()) else {
        return ClearEffect::None;
    };
    let Some(tex) = crate::resource::host_resource(resource) else {
        return ClearEffect::None;
    };
    // SAFETY: live resource.
    let desc = unsafe { tex.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.Format.0 != 26
        || desc.SampleDesc.Count != 1
        || !desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        || desc.Width == 0
        || desc.Height == 0
        || mip_slice >= u32::from(desc.MipLevels)
    {
        return ClearEffect::None;
    }
    let w = ((desc.Width as u32) >> mip_slice).max(1);
    let h = (desc.Height >> mip_slice).max(1);
    crate::list::ensure_state(list, resource, UNORDERED_ACCESS);
    list.keep(tex);
    list.keep(cells);
    let effect = pass.record_room_clamp(
        &host.device,
        &list.list,
        tex,
        desc.Format,
        mip_slice,
        [w, h],
        cells,
        cap,
        in_heap_gpu,
    );
    if effect == ClearEffect::HeapChanged {
        list.keep(&pass.gpu_heap);
    }
    if effect != ClearEffect::None {
        list.changed_something();
        note_stat(if is_water { 4 } else { 3 }, effect);
    }
    effect
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

    #[test]
    fn rt_off_v2_reflect_fast_switches_default_off() {
        assert_eq!(parse_fast_clear(None, false), FastClearMode::Off);
        assert_eq!(parse_fast_clear(Some(""), false), FastClearMode::Off);
        assert_eq!(parse_fast_clear(Some("0"), false), FastClearMode::Off);
        assert_eq!(parse_fast_clear(Some("off"), false), FastClearMode::Off);
        assert_eq!(parse_fast_clear(Some("1"), false), FastClearMode::Zero);
        assert_eq!(parse_fast_clear(Some("zero"), false), FastClearMode::Zero);
        assert_eq!(parse_fast_clear(Some("clear"), false), FastClearMode::Zero);
        assert_eq!(parse_fast_clear(Some("room"), false), FastClearMode::Room(DEFAULT_ROOM_SCALE));
        assert_eq!(parse_fast_clear(Some("room:0.75"), false), FastClearMode::Room(0.75));
        assert_eq!(parse_fast_clear(Some("env"), false), FastClearMode::Env(DEFAULT_ENV_SCALE));
        assert_eq!(parse_fast_clear(Some("env:1.1"), false), FastClearMode::Env(1.1));
        assert_eq!(parse_fast_clear(Some("env:99"), false), FastClearMode::Env(2.0));
        assert_eq!(parse_fast_clear(Some("env:-1"), false), FastClearMode::Off);
        assert_eq!(parse_alpha_keep(None), None);
        assert_eq!(parse_alpha_keep(Some("0")), None);
        assert_eq!(parse_alpha_keep(Some("1")), Some(DEFAULT_ALPHA_CAP));
        assert_eq!(parse_alpha_keep(Some("unclamped")), Some(0.0));
        assert_eq!(parse_alpha_keep(Some("4.5")), Some(4.5));
        assert_eq!(parse_water_clamp(None), None);
        assert_eq!(parse_water_clamp(Some("0")), None);
        assert_eq!(parse_water_clamp(Some("4")), Some(4.0));
    }

    #[test]
    fn robbery_bloom_reflect_fast_switches_and_shaders() {
        // Strictly off when both direct switch and master switch are unset.
        assert_eq!(parse_fast_clear(None, false), FastClearMode::Off);
        assert_eq!(parse_fast_clear(Some(""), false), FastClearMode::Off);
        assert_eq!(parse_fast_clear(Some("0"), false), FastClearMode::Off);
        assert_eq!(parse_fast_clear(Some("off"), false), FastClearMode::Off);
        // Master switch enables Zero clear by default; explicit 0/off overrides it.
        assert_eq!(parse_fast_clear(None, true), FastClearMode::Zero);
        assert_eq!(parse_fast_clear(Some("0"), true), FastClearMode::Off);
        assert_eq!(parse_fast_clear(Some("off"), true), FastClearMode::Off);
        assert_eq!(parse_fast_clear(Some("room:0.4"), true), FastClearMode::Room(0.4));
        assert_eq!(parse_fast_clear(Some("env"), false), FastClearMode::Env(DEFAULT_ENV_SCALE));
        assert_eq!(parse_fast_clear(Some("env:0.6"), false), FastClearMode::Env(0.6));
        assert_eq!(parse_water_clamp(None), None);
        assert_eq!(parse_water_clamp(Some("0")), None);
        assert_eq!(parse_water_clamp(Some("2.5")), Some(2.5));

        // All three HLSL kernels compile cleanly.
        assert!(crate::host::compile(SOURCE, s!("room_clear"), s!("cs_5_1")).is_ok());
        assert!(crate::host::compile(SOURCE, s!("env_clear"), s!("cs_5_1")).is_ok());
        assert!(crate::host::compile(SOURCE, s!("room_clamp"), s!("cs_5_1")).is_ok());
    }

    #[test]
    fn rt_off_v2_reflect_fast_shaders_compile() {
        assert!(crate::host::compile(SOURCE, s!("room_clear"), s!("cs_5_1")).is_ok());
        assert!(crate::host::compile(SOURCE, s!("env_clear"), s!("cs_5_1")).is_ok());
        assert!(crate::host::compile(SOURCE, s!("room_clamp"), s!("cs_5_1")).is_ok());
    }

    fn unpack_r11g11b10(word: u32) -> [f32; 3] {
        let f11 = |bits: u32| -> f32 {
            let exp = (bits >> 6) & 0x1f;
            let mant = bits & 0x3f;
            if exp == 0 {
                (mant as f32) * 2.0f32.powi(-20)
            } else if exp == 31 {
                f32::INFINITY
            } else {
                (1.0 + (mant as f32) / 64.0) * 2.0f32.powi(exp as i32 - 15)
            }
        };
        let f10 = |bits: u32| -> f32 {
            let exp = (bits >> 5) & 0x1f;
            let mant = bits & 0x1f;
            if exp == 0 {
                (mant as f32) * 2.0f32.powi(-19)
            } else if exp == 31 {
                f32::INFINITY
            } else {
                (1.0 + (mant as f32) / 32.0) * 2.0f32.powi(exp as i32 - 15)
            }
        };
        [f11(word & 0x7ff), f11((word >> 11) & 0x7ff), f10((word >> 22) & 0x3ff)]
    }

    #[test]
    fn rt_off_v2_reflect_fast_gpu_zero_room_env_clamp() {
        let Some(host) = host() else { return };
        let device = &host.device;
        let pass = make_pass(device).expect("fast pass compiles");
        const W: u32 = 16;
        const H: u32 = 8;
        const CX: usize = 64;
        const CY: usize = 36;
        const CELLS_OFFSET: usize = CX * CY;
        const CELLS_BYTES: u64 = ((CELLS_OFFSET + 1) * 16) as u64;

        // SAFETY: self-contained D3D12 resource/command-list test with synchronous fence wait.
        unsafe {
            let default_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let upload_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
            let readback_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };

            let mut tex: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &default_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: u64::from(W),
                        Height: H,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R11G11B10_FLOAT,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    None,
                    &mut tex,
                )
                .unwrap();
            let tex = tex.unwrap();

            let mut cells: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &default_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: CELLS_BYTES,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_UNKNOWN,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut cells,
                )
                .unwrap();
            let cells = cells.unwrap();

            let mut upload: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &upload_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: CELLS_BYTES,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_UNKNOWN,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut upload,
                )
                .unwrap();
            let upload = upload.unwrap();

            let row_pitch = 256u32;
            let mut readback: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: u64::from(row_pitch * H),
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_UNKNOWN,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
            let readback = readback.unwrap();

            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            list.Close().unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = windows::Win32::System::Threading::CreateEventW(None, false, false, None).unwrap();
            let mut fval = 0u64;

            let caller_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 4,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap();
            let caller_desc = uav_desc_2d(DXGI_FORMAT_R11G11B10_FLOAT, 0);
            device.CreateUnorderedAccessView(
                &tex,
                None::<&ID3D12Resource>,
                Some(&caller_desc),
                caller_heap.GetCPUDescriptorHandleForHeapStart(),
            );
            let caller_gpu = caller_heap.GetGPUDescriptorHandleForHeapStart();

            let run_and_read_xy = |fval: &mut u64,
                                   grid: &[[f32; 4]],
                                   seed: Option<[f32; 4]>,
                                   bind_caller_heap: bool,
                                   op: &dyn Fn(&ID3D12GraphicsCommandList),
                                   px: (u32, u32)|
             -> [f32; 3] {
                let mut ptr = std::ptr::null_mut();
                upload.Map(0, None, Some(&mut ptr)).unwrap();
                std::ptr::copy_nonoverlapping(grid.as_ptr(), ptr.cast::<[f32; 4]>(), CELLS_OFFSET + 1);
                upload.Unmap(0, None);

                alloc.Reset().unwrap();
                list.Reset(&alloc, None).unwrap();
                list.ResourceBarrier(&[crate::host::transition(
                    &cells,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
                list.CopyBufferRegion(&cells, 0, &upload, 0, CELLS_BYTES);
                list.ResourceBarrier(&[crate::host::transition(
                    &cells,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                if let Some(seed) = seed {
                    let (cpu, gpu) = pass.bind_uav(device, &tex, DXGI_FORMAT_R11G11B10_FLOAT, 0);
                    list.SetDescriptorHeaps(&[Some(pass.gpu_heap.clone())]);
                    list.ClearUnorderedAccessViewFloat(gpu, cpu, &tex, &seed, &[]);
                    uav_barrier_for(&list, &tex);
                }
                if bind_caller_heap {
                    list.SetDescriptorHeaps(&[Some(caller_heap.clone())]);
                }
                op(&list);
                list.ResourceBarrier(&[
                    crate::host::transition(
                        &tex,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    ),
                    crate::host::transition(
                        &cells,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COMMON,
                    ),
                ]);
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&tex),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R11G11B10_FLOAT,
                                Width: W,
                                Height: H,
                                Depth: 1,
                                RowPitch: row_pitch,
                            },
                        },
                    },
                };
                list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src, None);
                list.ResourceBarrier(&[crate::host::transition(
                    &tex,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).unwrap())]);
                *fval += 1;
                queue.Signal(&fence, *fval).unwrap();
                crate::host::wait_or_poll_host_fence(&fence, *fval, event, "rt_off_v2 reflect_fast test");

                let mut rptr = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut rptr)).unwrap();
                let base = rptr.cast::<u8>().add((px.1 * row_pitch + px.0 * 4) as usize);
                let word = *(base.cast::<u32>());
                readback.Unmap(0, None);
                unpack_r11g11b10(word)
            };

            let mut grid = vec![[0.0f32; 4]; CELLS_OFFSET + 1];

            // 1a. In-heap hardware zero clear: 0 SetDescriptorHeaps -> ClearEffect::Preserved.
            let cleared = run_and_read_xy(&mut fval, &grid, Some([12.0, 6.0, 3.0, 1.0]), true, &|l| {
                let eff = pass.record_zero_clear(device, l, &tex, DXGI_FORMAT_R11G11B10_FLOAT, 0, Some(caller_gpu));
                assert_eq!(eff, ClearEffect::Preserved);
            }, (0, 0));
            assert_eq!(cleared, [0.0, 0.0, 0.0], "in-heap zero clear must wipe stale u31");

            // 1b. Fallback zero clear (None) -> ClearEffect::HeapChanged.
            let cleared_fb = run_and_read_xy(&mut fval, &grid, Some([8.0, 4.0, 2.0, 1.0]), false, &|l| {
                let eff = pass.record_zero_clear(device, l, &tex, DXGI_FORMAT_R11G11B10_FLOAT, 0, None);
                assert_eq!(eff, ClearEffect::HeapChanged);
            }, (0, 0));
            assert_eq!(cleared_fb, [0.0, 0.0, 0.0], "fallback zero clear must wipe stale u31");

            // 2. env_clear with cells[CELLS].a == 0.0 writes 0.0 (Frame-0 safety, in-heap ComputeState).
            let unready = run_and_read_xy(&mut fval, &grid, Some([5.0, 5.0, 5.0, 1.0]), true, &|l| {
                let eff = pass.record_cells_fill(device, l, &tex, DXGI_FORMAT_R11G11B10_FLOAT, 0, [W, H], &cells, 0.85, true, Some(caller_gpu));
                assert_eq!(eff, ClearEffect::ComputeState);
            }, (0, 0));
            assert_eq!(unready, [0.0, 0.0, 0.0], "unready env_clear must write zero");

            // 3. room_clear fills cells[CELLS].rgb * scale in-heap.
            grid[CELLS_OFFSET] = [0.4, 0.2, 0.8, 1.0];
            let room_px = run_and_read_xy(&mut fval, &grid, Some([10.0, 10.0, 10.0, 1.0]), true, &|l| {
                let eff = pass.record_cells_fill(device, l, &tex, DXGI_FORMAT_R11G11B10_FLOAT, 0, [W, H], &cells, 0.5, false, Some(caller_gpu));
                assert_eq!(eff, ClearEffect::ComputeState);
            }, (0, 0));
            assert!((room_px[0] - 0.2).abs() < 0.02 && (room_px[2] - 0.4).abs() < 0.03, "room={room_px:?}");

            // 4. env_clear reflects left-vs-right sky variation outdoors (in-heap).
            for y in 0..CY {
                for x in 0..CX {
                    grid[y * CX + x] = if x < CX / 2 {
                        [0.2, 0.6, 1.4, 1.0] // cool blue sky on left
                    } else {
                        [1.4, 0.7, 0.2, 1.0] // warm sunset on right
                    };
                }
            }
            grid[CELLS_OFFSET] = [0.8, 0.65, 0.8, 1.0];
            let left_px = run_and_read_xy(&mut fval, &grid, Some([0.0; 4]), true, &|l| {
                let eff = pass.record_cells_fill(device, l, &tex, DXGI_FORMAT_R11G11B10_FLOAT, 0, [W, H], &cells, 1.0, true, Some(caller_gpu));
                assert_eq!(eff, ClearEffect::ComputeState);
            }, (1, 1));
            let right_px = run_and_read_xy(&mut fval, &grid, Some([0.0; 4]), true, &|l| {
                let eff = pass.record_cells_fill(device, l, &tex, DXGI_FORMAT_R11G11B10_FLOAT, 0, [W, H], &cells, 1.0, true, Some(caller_gpu));
                assert_eq!(eff, ClearEffect::ComputeState);
            }, (W - 2, 1));
            assert!(left_px[2] > left_px[0] * 1.5, "left side must reflect cool blue sky: {left_px:?}");
            assert!(right_px[0] > right_px[2] * 1.5, "right side must reflect warm sunset: {right_px:?}");

            // 5. env_clear caps indoor bright-lamp spike to <= 2.5 * room_luma.
            for cell in &mut grid[..CELLS_OFFSET] {
                *cell = [20.0, 20.0, 20.0, 1.0];
            }
            grid[CELLS_OFFSET] = [0.05, 0.05, 0.05, 1.0];
            let indoor_env = run_and_read_xy(&mut fval, &grid, Some([0.0; 4]), true, &|l| {
                let eff = pass.record_cells_fill(device, l, &tex, DXGI_FORMAT_R11G11B10_FLOAT, 0, [W, H], &cells, 1.0, true, Some(caller_gpu));
                assert_eq!(eff, ClearEffect::ComputeState);
            }, (4, 2));
            let indoor_luma = 0.2126 * indoor_env[0] + 0.7152 * indoor_env[1] + 0.0722 * indoor_env[2];
            // lerp(0.05, 2.5*0.05, 0.65) = 0.09875
            assert!((indoor_luma - 0.09875).abs() < 0.015, "indoor env cap failed: luma={indoor_luma} px={indoor_env:?}");

            // 6. room_clamp tames 20x indoor spike to 3.0 * room_luma (in-heap).
            let clamped = run_and_read_xy(&mut fval, &grid, Some([20.0, 20.0, 20.0, 1.0]), true, &|l| {
                let eff = pass.record_room_clamp(device, l, &tex, DXGI_FORMAT_R11G11B10_FLOAT, 0, [W, H], &cells, 3.0, Some(caller_gpu));
                assert_eq!(eff, ClearEffect::ComputeState);
            }, (0, 0));
            let clamped_luma = 0.2126 * clamped[0] + 0.7152 * clamped[1] + 0.0722 * clamped[2];
            assert!((clamped_luma - 0.15).abs() < 0.02, "room_clamp failed: luma={clamped_luma} px={clamped:?}");

            let _ = windows::Win32::Foundation::CloseHandle(event);
            assert!(device.GetDeviceRemovedReason().is_ok());
        }
    }

    /// Reproduces stale/aliased nuclear-white HDR texels in half-res `u31`
    /// (`R11G11B10_FLOAT`) when opaque `CS_RayMiss` is skipped, and verifies on
    /// real D3D12 hardware/WARP that:
    /// 1. Zero-WFI in-heap `record_zero_clear` wipes `u31` to `[0, 0, 0]` with
    ///    `ClearEffect::Preserved` (no `SetDescriptorHeaps`);
    /// 2. `record_room_clamp` crushes 100x sky-cube spikes `[50, 50, 50]` down
    ///    to `cap * room_luma` while leaving normal room reflections untouched.
    #[test]
    fn robbery_bloom_u31_in_heap_clear_and_sky_clamp_on_gpu() {
        use crate::indirect::tests::WarpHarness;

        let mut gpu = WarpHarness::new().expect("a D3D12 WARP adapter");
        let pass = make_pass(&gpu.device).expect("FastPass");
        let fmt = DXGI_FORMAT_R11G11B10_FLOAT;
        let w = 4u32;
        let h = 4u32;

        // Build R11G11B10_FLOAT test texture initialized with blinding bright HDR
        // value ~65000.0 (packed R=11b, G=11b, B=10b max finite: 0x3DF7_BF7B).
        let (init_buf, init_ptr, _) = gpu.shared_buffer(256 * 4);
        let (read_buf, read_ptr, _) = gpu.shared_buffer(256 * 4);
        let (cells_init, cells_init_ptr, _) = gpu.shared_buffer((2304 + 1) * 16);

        // Pack 64.0 in R11G11B10_FLOAT: exp = 6 + 15 = 21 (0b10101), mantissa = 0.
        // R: 21 << 6 = 0x540, G: (21 << 6) << 11 = 0x2A0000, B: (21 << 5) << 22 = 0xA8000000.
        let bright_64: u32 = (21u32 << 6) | ((21u32 << 6) << 11) | ((21u32 << 5) << 22);
        // Pack 0.25 in R11G11B10_FLOAT: exp = -2 + 15 = 13 (0b01101), mantissa = 0.
        let dim_quarter: u32 = (13u32 << 6) | ((13u32 << 6) << 11) | ((13u32 << 5) << 22);

        unsafe {
            let mut tex: Option<ID3D12Resource> = None;
            gpu.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: u64::from(w),
                        Height: h,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: fmt,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut tex,
                )
                .unwrap();
            let tex = tex.unwrap();

            let mut cells: Option<ID3D12Resource> = None;
            gpu.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: (2304 + 1) * 16,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut cells,
                )
                .unwrap();
            let cells = cells.unwrap();

            // Dark robbery store room mean at cells[2304] = [0.35, 0.35, 0.35, 1.0].
            std::ptr::write_bytes(cells_init_ptr, 0, (2304 + 1) * 16);
            let room_slot = cells_init_ptr.add(2304 * 16).cast::<f32>();
            std::ptr::copy_nonoverlapping([0.35f32, 0.35, 0.35, 1.0].as_ptr(), room_slot, 4);

            // Simulate title's already-bound shader-visible view heap with slot 0 = tex UAV.
            let title_heap: ID3D12DescriptorHeap = gpu
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 4,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap();
            let uav_desc = uav_desc_2d(fmt, 0);
            gpu.device.CreateUnorderedAccessView(
                &tex,
                None::<&ID3D12Resource>,
                Some(&uav_desc),
                title_heap.GetCPUDescriptorHandleForHeapStart(),
            );
            let in_heap_gpu = title_heap.GetGPUDescriptorHandleForHeapStart();

            let barrier = |r: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::transmute_copy(r),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            };
            let foot = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: fmt,
                    Width: w,
                    Height: h,
                    Depth: 1,
                    RowPitch: 256,
                },
            };
            let dst_tex = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&tex),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let src_init = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&init_buf),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: foot },
            };
            let dst_read = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&read_buf),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: foot },
            };

            // 1) Fill u31 with stale bright_64 HDR garbage -> zero-WFI in-heap clear -> verify 0.
            for row in 0..h as usize {
                let dst = init_ptr.add(row * 256).cast::<u32>();
                for col in 0..w as usize {
                    dst.add(col).write(bright_64);
                }
            }
            gpu.list.CopyBufferRegion(&cells, 0, &cells_init, 0, (2304 + 1) * 16);
            gpu.list.CopyTextureRegion(&dst_tex, 0, 0, 0, &src_init, None);
            gpu.list.ResourceBarrier(&[
                barrier(&cells, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                barrier(&tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ]);
            gpu.list.SetDescriptorHeaps(&[Some(title_heap.clone())]);
            let eff = pass.record_zero_clear(&gpu.device, &gpu.list, &tex, fmt, 0, Some(in_heap_gpu));
            assert_eq!(eff, ClearEffect::Preserved);
            gpu.list.ResourceBarrier(&[barrier(
                &tex,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            gpu.list.CopyTextureRegion(&dst_read, 0, 0, 0, &dst_tex, None);
            gpu.submit_and_wait();
            for row in 0..h as usize {
                let row_ptr = read_ptr.add(row * 256).cast::<u32>();
                for col in 0..w as usize {
                    assert_eq!(row_ptr.add(col).read(), 0, "stale u31 texel ({col},{row}) must clear to 0");
                }
            }

            // 2) Write mixed bright_64 (100x sky spike) & dim_quarter (0.25 room reflection) ->
            //    in-heap room_clamp(cap=2.0 -> 0.70 luma) crushes spike while preserving 0.25.
            for row in 0..h as usize {
                let dst = init_ptr.add(row * 256).cast::<u32>();
                for col in 0..w as usize {
                    dst.add(col).write(if col < 2 { bright_64 } else { dim_quarter });
                }
            }
            gpu.list.ResourceBarrier(&[barrier(
                &tex,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            gpu.list.CopyTextureRegion(&dst_tex, 0, 0, 0, &src_init, None);
            gpu.list.ResourceBarrier(&[barrier(
                &tex,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            gpu.list.SetDescriptorHeaps(&[Some(title_heap.clone())]);
            let eff2 = pass.record_room_clamp(
                &gpu.device,
                &gpu.list,
                &tex,
                fmt,
                0,
                [w, h],
                &cells,
                2.0,
                Some(in_heap_gpu),
            );
            assert_eq!(eff2, ClearEffect::ComputeState);
            gpu.list.ResourceBarrier(&[barrier(
                &tex,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            gpu.list.CopyTextureRegion(&dst_read, 0, 0, 0, &dst_tex, None);
            gpu.submit_and_wait();

            let unpack11 = |bits: u32| -> f32 {
                let e = ((bits >> 6) & 0x1F) as i32;
                let m = (bits & 0x3F) as f32;
                if e == 0 {
                    (m / 64.0) * 2.0f32.powi(-14)
                } else {
                    (1.0 + m / 64.0) * 2.0f32.powi(e - 15)
                }
            };
            let row0 = read_ptr.cast::<u32>();
            let clamped_r = unpack11(row0.add(0).read() & 0x7FF);
            let kept_r = unpack11(row0.add(2).read() & 0x7FF);
            assert!(
                (clamped_r - 0.70).abs() < 0.05,
                "64.0 sky spike must clamp to ~0.70 (2.0 * 0.35 room luma), got {clamped_r}"
            );
            assert!(
                (kept_r - 0.25).abs() < 0.02,
                "0.25 normal reflection must remain untouched, got {kept_r}"
            );
        }
    }
}
