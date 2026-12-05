//! Optional, late-loaded NVIDIA Video Effects (`VideoFrameGeneration`) frame generation.
//!
//! Ported by hand into pure Rust (no C++ glue DLL or CUDA Toolkit build step) from:
//! - the mapper v2 build (`crates/victory-gpu/src/host/vfg.rs`, `native/vfg.cpp`)
//! - Likely7/Veyra-NRVideo (`src/pipeline/VfgBackend.cpp`, `fd534f435cb98718eec1d75dd9204628443c74b6`)
//!
//! Only official NVIDIA binaries are loaded at runtime: `nvcuda.dll` from `System32`
//! (the NVIDIA display driver) and the five DLLs of NVIDIA's `nvidia-vfx` 0.2.0.0 runtime
//! fetched by the user via `Get-NVIDIA-VFG.cmd` / `victory get-vfg` (or pointed to by
//! `VICTORY_VFG_RUNTIME`). When `VICTORY_VFG_X` is unset (the default), this module
//! performs zero GPU/driver work and leaves DLSS-G / FSR 3 untouched.

use super::*;
use std::ffi::{CStr, OsString, c_char, c_int, c_uchar, c_uint, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{Component, Path, PathBuf, Prefix};
use std::ptr::{self, NonNull};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc;
use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, LUID};
use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE};
use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
    LOAD_LIBRARY_SEARCH_USER_DIRS, LoadLibraryExW,
};

/// Minimum NVIDIA CUDA driver API version (`cuDriverGetVersion`) required for
/// `cudart64_12.dll` and NVIDIA `nvidia-vfx` 0.2.0.0 (CUDA 12.0 = 12000).
pub const MIN_CUDA_DRIVER_VERSION: i32 = 12_000;

/// Default NVIDIA VFG quality preset: `1` = Medium (best balance of visual quality and speed).
pub const DEFAULT_QUALITY: u32 = 1;

/// Official NVIDIA runtime DLLs required by `VideoFrameGeneration`, in load order.
pub const REQUIRED_DLLS: [&str; 5] = [
    "cudart64_12.dll",
    "NVCVImage.dll",
    "nvngxruntime.dll",
    "NVVideoEffects.dll",
    "nvVFXVideoFrameGeneration.dll",
];

static REQUEST: OnceLock<Option<AtomicU32>> = OnceLock::new();
static SHOWN: AtomicU32 = AtomicU32::new(1);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static LAST_ERROR: Mutex<Option<String>> = Mutex::new(None);

fn set_last_error(reason: impl Into<String>) {
    *LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner()) = Some(reason.into());
}

fn clear_last_error() {
    *LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Last `WorkerSession` failure reason (cleared on successful frame or disable).
pub(crate) fn last_error() -> Option<String> {
    LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Parses `VICTORY_VFG_X`: `0` (ready, off) or `2..=6` (total frames shown per rendered frame).
pub(crate) fn parse_multiplier(value: &str) -> Option<u32> {
    value.trim().parse::<u32>().ok().filter(|n| *n == 0 || (2..=6).contains(n))
}

/// Parses `VICTORY_VFG_QUALITY`: `0..6` (Low, Medium, High, High/Med, High/Low, Med/Low).
pub(crate) fn parse_quality(value: &str) -> Option<u32> {
    value.trim().parse::<u32>().ok().filter(|q| *q < 6)
}

/// Parses `VICTORY_VFG_ASYNC`: GPU-side async D3D12/CUDA external semaphores are ON by default
/// (eliminating per-frame CPU `SetEventOnCompletion` + `cuStreamSynchronize` stalls). Set `0`
/// to fall back to synchronous CPU waits.
pub(crate) fn parse_async_fences(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => {
            false
        }
        _ => true,
    }
}

fn async_fences_enabled() -> bool {
    static ASYNC: OnceLock<bool> = OnceLock::new();
    *ASYNC.get_or_init(|| parse_async_fences(std::env::var("VICTORY_VFG_ASYNC").ok().as_deref()))
}

/// Parses `VICTORY_VFG_AUTO_SHOT_CHANGE`: controls SDK `AutomaticShotChangeDetectionEnabled`.
/// Unset defaults to `true` (`1`, today's behaviour). Setting `0`/`false`/`off` disables SDK
/// automatic shot-change detection, eliminating its synchronous GPU->CPU host stall inside
/// `NvVFX_Run` (making `VICTORY_VFG_ASYNC=1` truly non-blocking) and saving ~0.13 ms GPU/frame.
pub(crate) fn parse_auto_shot_change(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => {
            false
        }
        _ => true,
    }
}

/// Parses `VICTORY_VFG_SHOT_THRESHOLD`: optional positive finite float passed to
/// `NvVFX_SetF32("ShotDetectionThreshold", v)` before `NvVFX_Load`. Unset keeps the SDK default.
pub(crate) fn parse_shot_threshold(value: Option<&str>) -> Option<f32> {
    value
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
}

/// Parses `VICTORY_VFG_FLOW_RES`: optional optical-flow backbone height cap (`128..=2160`,
/// e.g. `360` or `432` vs SDK default `540` on Medium). Applied via `FGX_LARGE_FLOW_RESOLUTION`
/// (Medium/High) or `FGX_FLOW_RESOLUTION` (Low) before `NvVFX_Load` while keeping full output
/// resolution for frame warping and synthesis. Unset keeps the SDK default.
pub(crate) fn parse_flow_res(value: Option<&str>) -> Option<u32> {
    value
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|v| (128..=2160).contains(v))
}

/// Returns the internal `nvVFXVideoFrameGeneration.dll` flow-resolution environment variable
/// for `mode` (`0` = Low uses `FGX_FLOW_RESOLUTION`; `1`/`2` = Medium/High uses
/// `FGX_LARGE_FLOW_RESOLUTION`).
pub(crate) fn flow_res_env_name(mode: u32) -> &'static CStr {
    if mode == 0 {
        c"FGX_FLOW_RESOLUTION"
    } else {
        c"FGX_LARGE_FLOW_RESOLUTION"
    }
}

/// CUDA stream priority policy for `VICTORY_VFG_STREAM_PRIORITY`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StreamPriority {
    /// Default (`cuStreamCreate`, today's behaviour).
    Normal,
    /// Greatest priority reported by `cuCtxGetStreamPriorityRange` (e.g. `-5` on RTX 4070).
    High,
    /// Least priority reported by `cuCtxGetStreamPriorityRange` (e.g. `0`).
    Low,
    /// Explicit CUDA priority integer (clamped to the device's `[greatest, least]` range).
    Explicit(i32),
}

/// Parses `VICTORY_VFG_STREAM_PRIORITY`: `normal`/`default`/`0` (unset default), `high`/`max`,
/// `low`/`min`, or an explicit signed integer.
pub(crate) fn parse_stream_priority(value: Option<&str>) -> StreamPriority {
    let Some(v) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return StreamPriority::Normal;
    };
    if v.eq_ignore_ascii_case("normal") || v.eq_ignore_ascii_case("default") {
        StreamPriority::Normal
    } else if v.eq_ignore_ascii_case("high")
        || v.eq_ignore_ascii_case("max")
        || v.eq_ignore_ascii_case("greatest")
    {
        StreamPriority::High
    } else if v.eq_ignore_ascii_case("low")
        || v.eq_ignore_ascii_case("min")
        || v.eq_ignore_ascii_case("least")
    {
        StreamPriority::Low
    } else if let Ok(n) = v.parse::<i32>() {
        if n == 0 {
            StreamPriority::Normal
        } else {
            StreamPriority::Explicit(n)
        }
    } else {
        StreamPriority::Normal
    }
}

/// Resolves a `StreamPriority` against `(least, greatest)` from `cuCtxGetStreamPriorityRange`.
/// Returns `None` when `Normal` (meaning plain `cuStreamCreate` should be used).
pub(crate) fn resolve_cuda_stream_priority(
    policy: StreamPriority,
    least: i32,
    greatest: i32,
) -> Option<i32> {
    let lo = least.min(greatest);
    let hi = least.max(greatest);
    match policy {
        StreamPriority::Normal => None,
        StreamPriority::High => Some(greatest),
        StreamPriority::Low => Some(least),
        StreamPriority::Explicit(n) => Some(n.clamp(lo, hi)),
    }
}

/// Parses `VICTORY_VFG_TIMESTEP`: optional temporal position in `(0.0, 1.0)` exclusive.
/// When set at 2X, switches SDK to explicit timestep mode (`FrameMultiplier = 0`, `Timestep = t`).
/// Unset keeps multiplier/index mode (today's behaviour).
pub(crate) fn parse_timestep(value: Option<&str>) -> Option<f32> {
    value
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0 && *v < 1.0)
}

/// Isolated CUDA context policy for `VICTORY_VFG_ISOLATED_CTX`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IsolatedCtx {
    /// Default: isolated context on Ada SM 8.9 when Medium (mode 1) is active.
    Auto,
    ForceOn,
    ForceOff,
}

/// Parses `VICTORY_VFG_ISOLATED_CTX`: `auto` (unset default), `1`/`true`/`on`, or `0`/`false`/`off`.
pub(crate) fn parse_isolated_ctx(value: Option<&str>) -> IsolatedCtx {
    let Some(v) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return IsolatedCtx::Auto;
    };
    if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") {
        IsolatedCtx::ForceOn
    } else if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") {
        IsolatedCtx::ForceOff
    } else {
        IsolatedCtx::Auto
    }
}

/// Resolves whether to create a private CUDA context given `policy` and device/mode info.
pub(crate) fn resolve_isolated_context(
    policy: IsolatedCtx,
    major: i32,
    minor: i32,
    primary_mode: u32,
    secondary_mode: Option<u32>,
) -> bool {
    match policy {
        IsolatedCtx::Auto => needs_isolated_context(major, minor, primary_mode, secondary_mode),
        IsolatedCtx::ForceOn => true,
        IsolatedCtx::ForceOff => false,
    }
}

/// Tunable `VICTORY_VFG_*` parameters read once from the environment.
/// All unset = today's exact behaviour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct VfgParams {
    pub(crate) auto_shot_change: bool,
    pub(crate) shot_threshold: Option<f32>,
    pub(crate) flow_res: Option<u32>,
    pub(crate) stream_priority: StreamPriority,
    pub(crate) timestep: Option<f32>,
    pub(crate) isolated_ctx: IsolatedCtx,
}

impl Default for VfgParams {
    fn default() -> Self {
        Self {
            auto_shot_change: true,
            shot_threshold: None,
            flow_res: None,
            stream_priority: StreamPriority::Normal,
            timestep: None,
            isolated_ctx: IsolatedCtx::Auto,
        }
    }
}

impl VfgParams {
    fn from_env() -> Self {
        Self {
            auto_shot_change: parse_auto_shot_change(
                std::env::var("VICTORY_VFG_AUTO_SHOT_CHANGE").ok().as_deref(),
            ),
            shot_threshold: parse_shot_threshold(
                std::env::var("VICTORY_VFG_SHOT_THRESHOLD").ok().as_deref(),
            ),
            flow_res: parse_flow_res(std::env::var("VICTORY_VFG_FLOW_RES").ok().as_deref()),
            stream_priority: parse_stream_priority(
                std::env::var("VICTORY_VFG_STREAM_PRIORITY").ok().as_deref(),
            ),
            timestep: parse_timestep(std::env::var("VICTORY_VFG_TIMESTEP").ok().as_deref()),
            isolated_ctx: parse_isolated_ctx(
                std::env::var("VICTORY_VFG_ISOLATED_CTX").ok().as_deref(),
            ),
        }
    }

    /// Explicit `Timestep` mode applies only at 2X (single intermediate subframe); higher
    /// multipliers use `FrameMultiplier` + `FrameIndex`.
    pub(crate) fn effective_timestep(&self, times: u32) -> Option<f32> {
        self.timestep.filter(|_| times == 2)
    }
}

fn vfg_params() -> VfgParams {
    static PARAMS: OnceLock<VfgParams> = OnceLock::new();
    *PARAMS.get_or_init(VfgParams::from_env)
}

unsafe extern "C" {
    // Updates both UCRT's `_environ` table (read by `nvVFXVideoFrameGeneration.dll`'s
    // `getenv()`) and the Win32 environment block.
    fn _putenv_s(name: *const c_char, value: *const c_char) -> c_int;
}

fn set_crt_env(name: &CStr, value: &CStr) -> bool {
    // SAFETY: both pointers are valid NUL-terminated C strings.
    unsafe { _putenv_s(name.as_ptr(), value.as_ptr()) == 0 }
}

/// Maps a quality preset (`0..6`) and frame multiplier (`2..=6`) to `(primary_mode, secondary_mode)`.
/// Mixed presets (`3..6`) use the primary model for the middle subframe and the secondary model
/// for the remaining subframes; at 2X there is only one generated frame so no secondary is loaded.
pub(crate) fn quality_modes(preset: u32, times: u32) -> Option<(u32, Option<u32>)> {
    const PRIMARY: [u32; 6] = [0, 1, 2, 2, 2, 1];
    const SECONDARY: [u32; 6] = [0, 1, 2, 1, 0, 0];
    let idx = usize::try_from(preset).ok()?;
    if idx >= PRIMARY.len() || !(2..=6).contains(&times) {
        return None;
    }
    let mixed = preset >= 3 && times > 2;
    Some((PRIMARY[idx], mixed.then_some(SECONDARY[idx])))
}

/// Whether interpolated subframe `sub` (`1..times`) uses the secondary model in a mixed preset.
pub(crate) fn subframe_uses_secondary(sub: u32, times: u32, mixed: bool) -> bool {
    mixed && sub != (times + 1) / 2
}

/// Whether Ada Lovelace (SM 8.9, RTX 40-series) needs an isolated private CUDA context
/// when running the Medium (mode 1) VFG model, preventing a Medium-model fault from
/// poisoning the primary CUDA context shared with other features.
pub(crate) fn needs_isolated_context(
    major: i32,
    minor: i32,
    primary_mode: u32,
    secondary_mode: Option<u32>,
) -> bool {
    major == 8 && minor == 9 && (primary_mode == 1 || secondary_mode == Some(1))
}

/// NVIDIA Maxine Video Effects AI models require Turing (SM 7.5) or newer Tensor Cores.
pub(crate) fn compute_capability_supported(major: i32, minor: i32) -> bool {
    major > 7 || (major == 7 && minor >= 5)
}

/// Whether `version` from `cuDriverGetVersion` satisfies CUDA 12.0+.
pub(crate) fn cuda_driver_supported(version: i32) -> bool {
    version >= MIN_CUDA_DRIVER_VERSION
}

/// Whether an adapter description names an NVIDIA RTX / Tensor-Core GPU that can run
/// NVIDIA Maxine Video Effects (`VideoFrameGeneration`): GeForce RTX 20/30/40/50,
/// Quadro RTX, RTX A-series, RTX Ada, RTX PRO Blackwell, TITAN RTX, or Tensor-Core
/// workstation/datacenter NVIDIA GPUs (L4/L40/A10/A16/A30/A40/A100/H100/H200/T4/TITAN V).
pub(crate) fn vfg_capable_card(name: &str) -> bool {
    let upper = name.trim().to_ascii_uppercase();
    if upper.is_empty() {
        return false;
    }
    if upper.contains("RADEON")
        || upper.contains("AMD")
        || upper.contains("INTEL")
        || upper.contains("ARC")
        || upper.contains("MICROSOFT")
        || upper.contains("BASIC RENDER")
        || upper.contains("WARP")
    {
        return false;
    }
    if upper.contains("GTX") || upper.contains(" GT ") || upper.contains("MX") {
        return false;
    }
    if upper.contains("RTX") {
        return true;
    }
    if !upper.contains("NVIDIA") {
        return false;
    }
    const TENSOR_TOKENS: &[&str] = &[
        "TITAN V",
        " L4",
        " L40",
        " A10",
        " A16",
        " A30",
        " A40",
        " A100",
        " H100",
        " H200",
        " B100",
        " B200",
        " T4",
    ];
    TENSOR_TOKENS.iter().any(|tok| upper.contains(tok))
}

/// Full capability decision for showing NVIDIA VFG in the F1 menu.
pub(crate) fn vfg_capable_adapter(adapter_name: &str, cuda_driver_version: Option<i32>) -> bool {
    vfg_capable_card(adapter_name) && cuda_driver_version.is_some_and(cuda_driver_supported)
}

/// Supported swap-chain formats for VFG's D3D12-to-NvCVImage copy.
pub(crate) fn supported_swap_chain_format(format: DXGI_FORMAT) -> bool {
    format == DXGI_FORMAT_R8G8B8A8_UNORM || format == DXGI_FORMAT_R10G10B10A2_UNORM
}

/// Queries the installed NVIDIA display driver's CUDA driver version via `System32\nvcuda.dll`
/// (`cuDriverGetVersion`) without initializing a CUDA context.
pub(crate) fn cuda_driver_version() -> Option<i32> {
    static VERSION: OnceLock<Option<i32>> = OnceLock::new();
    *VERSION.get_or_init(|| {
        let dll = Module::load_system(Path::new("nvcuda.dll")).ok()?;
        let sym = dll.symbol(c"cuDriverGetVersion").ok()?;
        // SAFETY: `cuDriverGetVersion` has signature `CUresult CUDAAPI (int *driverVersion)`.
        let get_version: unsafe extern "system" fn(*mut c_int) -> c_int =
            unsafe { std::mem::transmute(sym) };
        let mut version: c_int = 0;
        // SAFETY: writes to stack `version`; does not require `cuInit`.
        let status = unsafe { get_version(&mut version) };
        (status == CUDA_SUCCESS && version > 0).then_some(version)
    })
}

/// Whether this PC's GPU and NVIDIA driver support NVIDIA VFG (for gating the F1 menu option).
pub(crate) fn supported() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let Some(name) = crate::streamline::adapter_name() else {
            return false;
        };
        vfg_capable_adapter(&name, cuda_driver_version())
    })
}

/// Whether `dir` contains all five official NVIDIA `nvidia-vfx` runtime DLLs.
pub(crate) fn has_runtime_files(dir: &Path) -> bool {
    REQUIRED_DLLS.iter().all(|dll| dir.join(dll).is_file())
}

/// Candidate folders searched for the official NVIDIA `nvidia-vfx` runtime DLLs.
pub(crate) fn runtime_search_dirs(
    env_runtime: Option<PathBuf>,
    victory_home: Option<PathBuf>,
    exe_dir: Option<&Path>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(p) = env_runtime.filter(|p| !p.as_os_str().is_empty()) {
        dirs.push(p);
    }
    if let Some(home) = victory_home {
        dirs.push(home.join("nvidia-sdk").join("vfg"));
    }
    if let Some(exe) = exe_dir {
        dirs.push(exe.join("nvidia-sdk").join("vfg"));
        if let Some(repo) = exe.parent().and_then(Path::parent) {
            dirs.push(repo.join("nvidia-sdk").join("vfg"));
        }
    }
    dirs
}

/// Resolves the directory containing the five official NVIDIA VFG runtime DLLs, if present.
pub(crate) fn runtime_dir() -> Option<PathBuf> {
    let env_runtime = std::env::var_os("VICTORY_VFG_RUNTIME").map(PathBuf::from);
    let victory_home = std::env::var_os("VICTORY_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(|b| PathBuf::from(b).join("victory")));
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf));
    runtime_search_dirs(env_runtime, victory_home, exe_dir.as_deref())
        .into_iter()
        .find(|d| has_runtime_files(d))
}

fn quality() -> &'static AtomicU32 {
    static QUALITY: OnceLock<AtomicU32> = OnceLock::new();
    QUALITY.get_or_init(|| {
        AtomicU32::new(
            std::env::var("VICTORY_VFG_QUALITY")
                .ok()
                .and_then(|q| parse_quality(&q))
                .unwrap_or(DEFAULT_QUALITY),
        )
    })
}

pub(crate) fn set_quality(value: &str) {
    quality().store(parse_quality(value).unwrap_or(DEFAULT_QUALITY), Ordering::Relaxed);
}

fn request() -> Option<&'static AtomicU32> {
    REQUEST
        .get_or_init(|| {
            std::env::var("VICTORY_VFG_X")
                .ok()
                .and_then(|v| parse_multiplier(&v))
                .map(AtomicU32::new)
        })
        .as_ref()
}

pub(crate) fn selected() -> bool {
    request().is_some()
}

pub(crate) fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

pub(crate) fn set(times: u32) {
    if let Some(request) = request() {
        let clamped = if times == 0 { 0 } else { times.clamp(2, 6) };
        request.store(clamped, Ordering::Relaxed);
    }
}

pub(crate) fn shown() -> u32 {
    SHOWN.load(Ordering::Relaxed)
}

/// Sanitizes text into uppercase glyphs supported by `host/font.rs`.
pub(crate) fn sanitize_ui_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = false;
    for ch in text.chars() {
        let up = ch.to_ascii_uppercase();
        let mapped = match up {
            '0'..='9'
            | 'A'..='Z'
            | '.'
            | '/'
            | '-'
            | '>'
            | '<'
            | '*'
            | ':'
            | '_'
            | '='
            | '('
            | ')'
            | '+'
            | ','
            | '!'
            | '?' => Some(up),
            '\\' => Some('/'),
            _ => None,
        };
        match mapped {
            Some(c) => {
                out.push(c);
                prev_space = false;
            }
            None if !prev_space && !out.is_empty() => {
                out.push(' ');
                prev_space = true;
            }
            None => {}
        }
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
}

fn truncate_ui(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        return s.to_owned();
    }
    if max_len <= 3 {
        return s.chars().take(max_len).collect();
    }
    let mut out: String = s.chars().take(max_len - 3).collect();
    while out.ends_with(' ') {
        out.pop();
    }
    out.push_str("...");
    out
}

/// Short readable VFG failure summary for `vfg::notice()` and the F1 about-box
/// (strictly bitmap-font glyphs, <= `max_len` characters).
pub(crate) fn short_error(reason: &str, max_len: usize) -> String {
    let upper = reason.to_ascii_uppercase();
    let summary = if upper.contains("RUNTIME DLLS NOT FOUND") {
        "VFG DLLS MISSING (GET-NVIDIA-VFG.CMD)".to_owned()
    } else if upper.contains("CANNOT LOAD") {
        if let Some(rest) = reason.strip_prefix("Cannot load ") {
            let path_part = rest.split(": ").next().unwrap_or(rest).trim();
            let file = Path::new(path_part)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("DLL");
            format!("DLL LOAD FAILED: {}", sanitize_ui_text(file))
        } else {
            "DLL LOAD FAILED".to_owned()
        }
    } else if upper.contains("E_OUTOFMEMORY")
        || upper.contains("0X8007000E")
        || upper.contains("OUT OF MEMORY")
    {
        "VRAM OOM (LOWER RES OR USE FSR 3)".to_owned()
    } else if upper.contains("COMPUTE CAPABILITY") {
        match reason.rsplit_once("found ") {
            Some((_, sm)) => format!("SM {} UNSUPPORTED (NEEDS 7.5+)", sanitize_ui_text(sm)),
            None => "GPU SM UNSUPPORTED (NEEDS 7.5+)".to_owned(),
        }
    } else {
        sanitize_ui_text(reason)
    };
    truncate_ui(&summary, max_len)
}

/// Ultra-compact failure tag for the F1 `FRAME GENERATION` row (`1X OUT (ERR: ...)`).
pub(crate) fn short_error_tag(reason: &str, max_len: usize) -> String {
    let upper = reason.to_ascii_uppercase();
    let tag = if upper.contains("VRAM OOM")
        || upper.contains("E_OUTOFMEMORY")
        || upper.contains("0X8007000E")
        || upper.contains("OUT OF MEMORY")
    {
        "VRAM OOM".to_owned()
    } else if upper.contains("RUNTIME DLLS NOT FOUND") {
        "NO DLLS".to_owned()
    } else if upper.contains("CANNOT LOAD") {
        "DLL ERR".to_owned()
    } else if upper.contains("NVVFX_LOAD") {
        // Pull numeric status code from e.g. "NvVFX_Load (-105, SM 8.6)" -> "LOAD -105".
        let code = reason
            .split_once('(')
            .map(|(_, r)| r.split([',', ')']).next().unwrap_or("").trim())
            .filter(|c| !c.is_empty());
        match code {
            Some(c) => format!("LOAD {}", sanitize_ui_text(c)),
            None => "LOAD ERR".to_owned(),
        }
    } else if upper.contains("COMPUTE CAPABILITY") {
        match reason.rsplit_once("found ") {
            Some((_, sm)) => format!("SM {}", sanitize_ui_text(sm)),
            None => "BAD SM".to_owned(),
        }
    } else {
        sanitize_ui_text(reason)
    };
    truncate_ui(&tag, max_len)
}

/// On-screen / startup notice lines (each <= 52 chars) when VFG is selected.
pub(crate) fn notice() -> Vec<String> {
    let err = (!active()).then(last_error).flatten();
    notice_with(supported(), runtime_dir().is_some(), err.as_deref())
}

fn notice_with(is_supported: bool, has_files: bool, err: Option<&str>) -> Vec<String> {
    let mut lines = vec!["FRAME GEN TYPE: NVIDIA VFG (F1: OFF / 2X-6X)".to_owned()];
    if !is_supported {
        lines.push("NVIDIA VFG: REQUIRES NVIDIA RTX + CUDA 12 DRIVER".to_owned());
    } else if !has_files {
        lines.push("NVIDIA VFG FILES MISSING: RUN GET-NVIDIA-VFG.CMD".to_owned());
    } else if let Some(reason) = err {
        const PREFIX: &str = "VFG ERR: ";
        let detail = short_error(reason, 52 - PREFIX.len());
        lines.push(format!("{PREFIX}{detail}"));
    }
    lines
}

#[derive(Default)]
pub(super) struct Generator {
    captured_previous: bool,
    attempted: Option<(u32, u32)>,
    worker: Option<WorkerSession>,
    copies: Option<(ID3D12Fence, u64)>,
}

impl Generator {
    pub(super) fn copies_idle(&self) -> bool {
        self.copies.as_ref().is_none_or(|(fence, value)| {
            // Device removal returns u64::MAX, which also retires the old swap chain.
            unsafe { fence.GetCompletedValue() >= *value }
        })
    }

    fn retire(&mut self) {
        self.worker = None; // Closing the command channel schedules teardown on its owner.
        self.captured_previous = false;
        ACTIVE.store(false, Ordering::Relaxed);
    }

    pub(super) fn prepare(
        &mut self,
        host: &Host,
        chain: &IDXGISwapChain3,
        back: &ID3D12Resource,
    ) -> u32 {
        let Some(request) = request() else { return 0 };
        let times = request.load(Ordering::Relaxed);
        let previous = std::mem::take(&mut self.captured_previous);
        SHOWN.store(1, Ordering::Relaxed);
        if times == 0 {
            self.retire();
            self.attempted = None;
            clear_last_error();
            return 0;
        }
        // Keep presenting with the current model while the user browses presets in F1.
        let requested = quality().load(Ordering::Relaxed);
        let preset = if crate::SETTINGS_MENU_OPEN.load(Ordering::Relaxed) {
            self.attempted.map_or(requested, |(_, preset)| preset)
        } else {
            requested
        };
        if self.attempted != Some((times, preset)) {
            self.retire();
            // Only a resource descriptor crosses threads so ResizeBuffers can release
            // back buffers even if a driver call on the worker never returns.
            let desc = unsafe { back.GetDesc() };
            match WorkerSession::start(host, desc, times, preset) {
                Ok(None) => return 0, // Previous worker is still retiring.
                Ok(worker) => {
                    clear_last_error();
                    self.worker = worker;
                }
                Err(reason) => {
                    set_last_error(reason.clone());
                    tracing::warn!(%reason, "Could not start NVIDIA VFG worker");
                }
            }
            self.attempted = Some((times, preset));
            return 0;
        }
        let Some(worker) = self.worker.as_mut() else {
            return 0;
        };
        match worker.frame(
            chain,
            previous,
            &mut self.copies,
            &mut self.captured_previous,
        ) {
            Ok(count) => {
                if count > 0 || active() {
                    clear_last_error();
                }
                SHOWN.store(1 + count, Ordering::Relaxed);
                count
            }
            Err(reason) => {
                set_last_error(reason.clone());
                tracing::warn!(%reason, "NVIDIA VFG stopped; presenting rendered frames");
                self.retire();
                0
            }
        }
    }
}

impl Drop for Generator {
    fn drop(&mut self) {
        ACTIVE.store(false, Ordering::Relaxed);
        SHOWN.store(1, Ordering::Relaxed);
    }
}

// A quality or multiplier change can disconnect an in-flight driver call. Admit another
// model only after the old worker has actually released its CUDA/VFX resources.
static WORKER_RUNNING: AtomicBool = AtomicBool::new(false);
struct WorkerPermit;
impl Drop for WorkerPermit {
    fn drop(&mut self) {
        WORKER_RUNNING.store(false, Ordering::Release);
    }
}

type Reply = Result<SessionAccess, String>;

struct WorkerSession {
    infer: mpsc::Sender<()>,
    replies: mpsc::Receiver<Reply>,
    access: Option<SessionAccess>,
    reported: bool,
    timed_out: bool,
}

impl WorkerSession {
    fn start(
        host: &Host,
        desc: D3D12_RESOURCE_DESC,
        times: u32,
        preset: u32,
    ) -> Result<Option<Self>, String> {
        if WORKER_RUNNING
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Ok(None);
        }
        let permit = WorkerPermit;
        let device = host.device.clone();
        let queue = host.queue.clone();
        let adapter = host.adapter.clone();
        let (infer, commands) = mpsc::channel();
        let (reply, replies) = mpsc::channel();
        std::thread::Builder::new()
            .name("victory-vfg".into())
            .spawn(move || {
                let _permit = permit;
                let run = || -> Result<(), String> {
                    let vram_before = adapter_local_vram_mb(adapter.as_ref());
                    let (fence, fence_shared): (ID3D12Fence, bool) = if async_fences_enabled() {
                        match unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_SHARED) } {
                            Ok(f) => (f, true),
                            Err(_) => (
                                unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
                                    .map_err(|e| format!("create VFG fence: {e}"))?,
                                false,
                            ),
                        }
                    } else {
                        (
                            unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
                                .map_err(|e| format!("create VFG fence: {e}"))?,
                            false,
                        )
                    };
                    let params = vfg_params();
                    let mut session = Box::new(Session::open(
                        device,
                        queue,
                        fence.clone(),
                        fence_shared,
                        &desc,
                        times,
                        preset,
                        params,
                    )?);
                    let vram_after = adapter_local_vram_mb(adapter.as_ref());
                    let vram_delta_mb = match (vram_before, vram_after) {
                        (Some((b, _)), Some((a, _))) => Some(a as i64 - b as i64),
                        _ => None,
                    };
                    let shared_buffers_mb = session.shared_buffers_bytes() >> 20;
                    tracing::info!(
                        times,
                        preset,
                        width = desc.Width,
                        height = desc.Height,
                        async_fences = session.async_sync.is_some(),
                        auto_shot_change = session.params.auto_shot_change,
                        shot_threshold = session.params.shot_threshold,
                        flow_res = session.params.flow_res,
                        stream_priority = session.stream_priority,
                        timestep = session.params.effective_timestep(times),
                        private_context = session.private_context,
                        shared_buffers_mb,
                        vram_before_mb = vram_before.map(|(u, _)| u),
                        vram_after_mb = vram_after.map(|(u, _)| u),
                        vram_budget_mb = vram_after.map(|(_, b)| b),
                        vram_delta_mb,
                        "NVIDIA VFG models loaded"
                    );
                    while reply
                        .send(Ok(SessionAccess {
                            session: NonNull::from(&mut *session),
                            fence: fence.clone(),
                        }))
                        .is_ok()
                        && commands.recv().is_ok()
                    {
                        session.infer()?;
                    }
                    Ok(())
                };
                if let Err(reason) = run() {
                    let _ = reply.send(Err(reason));
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Some(Self {
            infer,
            replies,
            access: None,
            reported: false,
            timed_out: false,
        }))
    }

    fn frame(
        &mut self,
        chain: &IDXGISwapChain3,
        previous: bool,
        copies: &mut Option<(ID3D12Fence, u64)>,
        captured: &mut bool,
    ) -> Result<u32, String> {
        if self.access.is_none() {
            match self.replies.try_recv() {
                Ok(reply) => self.access = Some(reply?),
                Err(mpsc::TryRecvError::Empty) => return Ok(0),
                Err(mpsc::TryRecvError::Disconnected) => return Err("VFG worker exited".into()),
            }
        }
        let access = self.access.as_mut().unwrap();
        ACTIVE.store(true, Ordering::Relaxed);
        *captured = access.capture(chain, copies)?;
        if !*captured || !previous {
            return Ok(0);
        }
        // Hand exclusive access back to the worker until CUDA inference completes.
        self.access.take();
        self.infer.send(()).map_err(|_| "VFG worker exited")?;
        match self.replies.recv_timeout(Duration::from_millis(500)) {
            Ok(reply) => {
                let mut access = reply?;
                let shown = access.display(chain, copies)?;
                self.access = Some(access);
                if shown > 0 && !self.reported {
                    tracing::info!(generated = shown, "NVIDIA VFG generated frames presented");
                    self.reported = true;
                }
                Ok(shown)
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if !self.timed_out {
                    tracing::warn!(
                        "NVIDIA VFG pair exceeded 500 ms; showing real frame while the worker finishes"
                    );
                    self.timed_out = true;
                }
                Ok(0)
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => Err("VFG worker exited".into()),
        }
    }
}

// Exclusive access token sent from the worker thread to the presenter thread while
// the worker is blocked waiting on `commands.recv()`. Relinquished before sending
// an inference command and never used after closing the channel.
struct SessionAccess {
    session: NonNull<Session>,
    fence: ID3D12Fence,
}

// SAFETY: only one thread at a time holds `SessionAccess` and touches `Session`.
unsafe impl Send for SessionAccess {}

impl SessionAccess {
    fn capture(
        &mut self,
        chain: &IDXGISwapChain3,
        copies: &mut Option<(ID3D12Fence, u64)>,
    ) -> Result<bool, String> {
        // SAFETY: exclusive access while worker is parked on `commands.recv()`.
        let session = unsafe { self.session.as_mut() };
        let res = session.capture(chain);
        if session.sequence != 0 {
            *copies = Some((self.fence.clone(), session.sequence));
        }
        res
    }

    fn display(
        &mut self,
        chain: &IDXGISwapChain3,
        copies: &mut Option<(ID3D12Fence, u64)>,
    ) -> Result<u32, String> {
        // SAFETY: exclusive access while worker is parked on `commands.recv()`.
        let session = unsafe { self.session.as_mut() };
        let res = session.display(chain);
        if session.sequence != 0 {
            *copies = Some((self.fence.clone(), session.sequence));
        }
        res
    }
}

// --- Pure-Rust CUDA Driver API + NvCVImage + NvVFX FFI ---

const CUDA_SUCCESS: c_int = 0;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_CTX_SCHED_AUTO: c_uint = 0x00;
const CU_STREAM_NON_BLOCKING: c_uint = 0x01;
const CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE: c_uint = 5;
const CUDA_EXTERNAL_MEMORY_DEDICATED: c_uint = 0x01;
const CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE: c_uint = 4;

type CuDevice = c_int;
type CuContext = *mut c_void;
type CuStream = *mut c_void;
type CuExternalMemory = *mut c_void;
type CuExternalSemaphore = *mut c_void;
type CuDevicePtr = u64;

#[repr(C)]
struct CudaExternalMemoryHandleDesc {
    handle_type: c_uint,
    _pad0: c_uint,
    win32_handle: *mut c_void,
    win32_name: *const c_void,
    size: u64,
    flags: c_uint,
    reserved: [c_uint; 16],
}

#[repr(C)]
struct CudaExternalMemoryBufferDesc {
    offset: u64,
    size: u64,
    flags: c_uint,
    reserved: [c_uint; 16],
}

#[repr(C)]
struct CudaExternalSemaphoreHandleDesc {
    handle_type: c_uint,
    _pad0: c_uint,
    win32_handle: *mut c_void,
    win32_name: *const c_void,
    flags: c_uint,
    reserved: [c_uint; 16],
}

#[repr(C)]
struct CudaExternalSemaphoreWaitParams {
    fence_value: u64,
    nv_sci_sync: u64,
    keyed_mutex_key: u64,
    keyed_mutex_timeout_ms: c_uint,
    _pad0: c_uint,
    params_reserved: [c_uint; 10],
    flags: c_uint,
    reserved: [c_uint; 16],
}

#[repr(C)]
struct CudaExternalSemaphoreSignalParams {
    fence_value: u64,
    nv_sci_sync: u64,
    keyed_mutex_key: u64,
    params_reserved: [c_uint; 12],
    flags: c_uint,
    reserved: [c_uint; 16],
}

impl CudaExternalSemaphoreWaitParams {
    fn fence(value: u64) -> Self {
        Self {
            fence_value: value,
            nv_sci_sync: 0,
            keyed_mutex_key: 0,
            keyed_mutex_timeout_ms: 0,
            _pad0: 0,
            params_reserved: [0; 10],
            flags: 0,
            reserved: [0; 16],
        }
    }
}

impl CudaExternalSemaphoreSignalParams {
    fn fence(value: u64) -> Self {
        Self {
            fence_value: value,
            nv_sci_sync: 0,
            keyed_mutex_key: 0,
            params_reserved: [0; 12],
            flags: 0,
            reserved: [0; 16],
        }
    }
}

fn wide(path: &Path) -> Vec<u16> {
    path.as_os_str().encode_wide().chain(Some(0)).collect()
}

/// Strips Windows verbatim path prefixes (`\\?\C:\...`, `\\?\UNC\server\share\...`).
/// `NvVFX_CreateEffect` returns `-2` when its DLLs are loaded via a verbatim path.
pub(crate) fn strip_verbatim_prefix(path: &Path) -> PathBuf {
    let mut parts = path.components();
    let Some(Component::Prefix(prefix)) = parts.next() else {
        return path.to_path_buf();
    };
    let mut directory = match prefix.kind() {
        Prefix::VerbatimDisk(drive) => PathBuf::from(format!("{}:\\", char::from(drive))),
        Prefix::VerbatimUNC(server, share) => {
            let mut root = OsString::from(r"\\");
            root.push(server);
            root.push(r"\");
            root.push(share);
            PathBuf::from(root)
        }
        _ => return path.to_path_buf(),
    };
    for part in parts {
        if let Component::Normal(name) = part {
            directory.push(name);
        }
    }
    directory
}

fn sdk_directory(path: &Path) -> std::io::Result<PathBuf> {
    Ok(strip_verbatim_prefix(&path.canonicalize()?))
}

struct Module(HMODULE);

impl Module {
    fn load(path: &Path, flags: u32) -> Result<Self, String> {
        let w = wide(path);
        // SAFETY: `w` is NUL-terminated UTF-16; flags restrict search path.
        let dll = unsafe { LoadLibraryExW(w.as_ptr(), ptr::null_mut(), flags) };
        if dll.is_null() {
            return Err(format!(
                "Cannot load {}: {}",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }
        Ok(Self(dll))
    }

    fn load_system(name: &Path) -> Result<Self, String> {
        Self::load(name, LOAD_LIBRARY_SEARCH_SYSTEM32)
    }

    fn symbol(&self, name: &CStr) -> Result<*const c_void, String> {
        // SAFETY: `self.0` is a live HMODULE and `name` is NUL-terminated ASCII.
        unsafe { GetProcAddress(self.0, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("Missing entry point {}", name.to_string_lossy()))
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: owned HMODULE returned by `LoadLibraryExW`.
        unsafe { FreeLibrary(self.0) };
    }
}

macro_rules! bind_fn {
    ($module:expr, $sym:literal, $ty:ty) => {{
        let ptr = $module.symbol($sym)?;
        // SAFETY: symbol signatures match the CUDA Driver / NvCVImage / NvVFX C ABIs.
        unsafe { std::mem::transmute::<*const c_void, $ty>(ptr) }
    }};
}

struct CudaExtSemApi {
    import: unsafe extern "system" fn(
        *mut CuExternalSemaphore,
        *const CudaExternalSemaphoreHandleDesc,
    ) -> c_int,
    destroy: unsafe extern "system" fn(CuExternalSemaphore) -> c_int,
    wait_async: unsafe extern "system" fn(
        *const CuExternalSemaphore,
        *const CudaExternalSemaphoreWaitParams,
        c_uint,
        CuStream,
    ) -> c_int,
    signal_async: unsafe extern "system" fn(
        *const CuExternalSemaphore,
        *const CudaExternalSemaphoreSignalParams,
        c_uint,
        CuStream,
    ) -> c_int,
}

impl CudaExtSemApi {
    fn try_load(driver: &Module) -> Option<Self> {
        Some(Self {
            import: unsafe { std::mem::transmute(driver.symbol(c"cuImportExternalSemaphore").ok()?) },
            destroy: unsafe {
                std::mem::transmute(driver.symbol(c"cuDestroyExternalSemaphore").ok()?)
            },
            wait_async: unsafe {
                std::mem::transmute(driver.symbol(c"cuWaitExternalSemaphoresAsync").ok()?)
            },
            signal_async: unsafe {
                std::mem::transmute(driver.symbol(c"cuSignalExternalSemaphoresAsync").ok()?)
            },
        })
    }
}

struct CudaStreamPriorityApi {
    get_range: unsafe extern "system" fn(*mut c_int, *mut c_int) -> c_int,
    create_with_priority: unsafe extern "system" fn(*mut CuStream, c_uint, c_int) -> c_int,
}

impl CudaStreamPriorityApi {
    fn try_load(driver: &Module) -> Option<Self> {
        Some(Self {
            get_range: unsafe {
                std::mem::transmute(driver.symbol(c"cuCtxGetStreamPriorityRange").ok()?)
            },
            create_with_priority: unsafe {
                std::mem::transmute(driver.symbol(c"cuStreamCreateWithPriority").ok()?)
            },
        })
    }
}

struct Api {
    // Loaded in dependency order; dropped in reverse declaration order (SDK DLLs before nvcuda).
    cu_init: unsafe extern "system" fn(c_uint) -> c_int,
    cu_device_get_count: unsafe extern "system" fn(*mut c_int) -> c_int,
    cu_device_get: unsafe extern "system" fn(*mut CuDevice, c_int) -> c_int,
    cu_device_get_luid: unsafe extern "system" fn(*mut c_char, *mut c_uint, CuDevice) -> c_int,
    cu_device_get_attribute: unsafe extern "system" fn(*mut c_int, c_int, CuDevice) -> c_int,
    cu_ctx_create: unsafe extern "system" fn(*mut CuContext, c_uint, CuDevice) -> c_int,
    cu_ctx_destroy: unsafe extern "system" fn(CuContext) -> c_int,
    cu_primary_ctx_retain: unsafe extern "system" fn(*mut CuContext, CuDevice) -> c_int,
    cu_primary_ctx_release: unsafe extern "system" fn(CuDevice) -> c_int,
    cu_ctx_push: unsafe extern "system" fn(CuContext) -> c_int,
    cu_ctx_pop: unsafe extern "system" fn(*mut CuContext) -> c_int,
    cu_stream_create: unsafe extern "system" fn(*mut CuStream, c_uint) -> c_int,
    cu_stream_prio: Option<CudaStreamPriorityApi>,
    cu_stream_destroy: unsafe extern "system" fn(CuStream) -> c_int,
    cu_stream_sync: unsafe extern "system" fn(CuStream) -> c_int,
    cu_import_ext_mem: unsafe extern "system" fn(
        *mut CuExternalMemory,
        *const CudaExternalMemoryHandleDesc,
    ) -> c_int,
    cu_ext_mem_map: unsafe extern "system" fn(
        *mut CuDevicePtr,
        CuExternalMemory,
        *const CudaExternalMemoryBufferDesc,
    ) -> c_int,
    cu_mem_free: unsafe extern "system" fn(CuDevicePtr) -> c_int,
    cu_destroy_ext_mem: unsafe extern "system" fn(CuExternalMemory) -> c_int,
    cu_ext_sem: Option<CudaExtSemApi>,
    vfx_create: unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int,
    vfx_destroy: unsafe extern "C" fn(*mut c_void),
    vfx_set_u32: unsafe extern "C" fn(*mut c_void, *const c_char, c_uint) -> c_int,
    vfx_set_f32: unsafe extern "C" fn(*mut c_void, *const c_char, f32) -> c_int,
    vfx_set_image: unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_void) -> c_int,
    vfx_set_stream: unsafe extern "C" fn(*mut c_void, *const c_char, CuStream) -> c_int,
    vfx_load: unsafe extern "C" fn(*mut c_void) -> c_int,
    vfx_run: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
    img_create: unsafe extern "C" fn(
        c_uint,
        c_uint,
        c_int,
        c_int,
        c_uint,
        c_uint,
        c_uint,
        *mut *mut c_void,
    ) -> c_int,
    img_dealloc: unsafe extern "C" fn(*mut c_void),
    img_destroy: unsafe extern "C" fn(*mut c_void),
    img_init: unsafe extern "C" fn(
        *mut c_void,
        c_uint,
        c_uint,
        c_int,
        *mut c_void,
        c_int,
        c_int,
        c_uint,
        c_uint,
    ) -> c_int,
    img_from_d3d: unsafe extern "C" fn(u32, *mut c_int, *mut c_int, *mut c_uchar) -> c_int,
    // Keep loaded DLLs alive for the lifetime of `Api`; dropped in reverse order of this Vec.
    _sdk: Vec<Module>,
    _driver: Module,
}

impl Api {
    fn load(directory: &Path) -> Result<Self, String> {
        let driver = Module::load_system(Path::new("nvcuda.dll"))?;
        let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR
            | LOAD_LIBRARY_SEARCH_SYSTEM32
            | LOAD_LIBRARY_SEARCH_USER_DIRS;
        let mut sdk = Vec::with_capacity(REQUIRED_DLLS.len());
        for name in REQUIRED_DLLS {
            sdk.push(Module::load(&directory.join(name), flags)?);
        }
        let images = &sdk[1]; // NVCVImage.dll
        let core = &sdk[3]; // NVVideoEffects.dll
        Ok(Self {
            cu_init: bind_fn!(driver, c"cuInit", _),
            cu_device_get_count: bind_fn!(driver, c"cuDeviceGetCount", _),
            cu_device_get: bind_fn!(driver, c"cuDeviceGet", _),
            cu_device_get_luid: bind_fn!(driver, c"cuDeviceGetLuid", _),
            cu_device_get_attribute: bind_fn!(driver, c"cuDeviceGetAttribute", _),
            cu_ctx_create: bind_fn!(driver, c"cuCtxCreate_v2", _),
            cu_ctx_destroy: bind_fn!(driver, c"cuCtxDestroy_v2", _),
            cu_primary_ctx_retain: bind_fn!(driver, c"cuDevicePrimaryCtxRetain", _),
            cu_primary_ctx_release: bind_fn!(driver, c"cuDevicePrimaryCtxRelease_v2", _),
            cu_ctx_push: bind_fn!(driver, c"cuCtxPushCurrent_v2", _),
            cu_ctx_pop: bind_fn!(driver, c"cuCtxPopCurrent_v2", _),
            cu_stream_create: bind_fn!(driver, c"cuStreamCreate", _),
            cu_stream_prio: CudaStreamPriorityApi::try_load(&driver),
            cu_stream_destroy: bind_fn!(driver, c"cuStreamDestroy_v2", _),
            cu_stream_sync: bind_fn!(driver, c"cuStreamSynchronize", _),
            cu_import_ext_mem: bind_fn!(driver, c"cuImportExternalMemory", _),
            cu_ext_mem_map: bind_fn!(driver, c"cuExternalMemoryGetMappedBuffer", _),
            cu_mem_free: bind_fn!(driver, c"cuMemFree_v2", _),
            cu_destroy_ext_mem: bind_fn!(driver, c"cuDestroyExternalMemory", _),
            cu_ext_sem: CudaExtSemApi::try_load(&driver),
            vfx_create: bind_fn!(core, c"NvVFX_CreateEffect", _),
            vfx_destroy: bind_fn!(core, c"NvVFX_DestroyEffect", _),
            vfx_set_u32: bind_fn!(core, c"NvVFX_SetU32", _),
            vfx_set_f32: bind_fn!(core, c"NvVFX_SetF32", _),
            vfx_set_image: bind_fn!(core, c"NvVFX_SetImage", _),
            vfx_set_stream: bind_fn!(core, c"NvVFX_SetCudaStream", _),
            vfx_load: bind_fn!(core, c"NvVFX_Load", _),
            vfx_run: bind_fn!(core, c"NvVFX_Run", _),
            img_create: bind_fn!(images, c"NvCVImage_Create", _),
            img_dealloc: bind_fn!(images, c"NvCVImage_Dealloc", _),
            img_destroy: bind_fn!(images, c"NvCVImage_Destroy", _),
            img_init: bind_fn!(images, c"NvCVImage_Init", _),
            img_from_d3d: bind_fn!(images, c"NvCVImage_FromD3DFormat", _),
            _sdk: sdk,
            _driver: driver,
        })
    }
}

fn check_code(code: c_int, op: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{op} ({code})"))
    }
}

struct CudaGuard<'a> {
    api: &'a Api,
}

impl<'a> CudaGuard<'a> {
    fn push(api: &'a Api, ctx: CuContext) -> Result<Self, String> {
        check_code(unsafe { (api.cu_ctx_push)(ctx) }, "cuCtxPushCurrent")?;
        Ok(Self { api })
    }
}

impl Drop for CudaGuard<'_> {
    fn drop(&mut self) {
        let mut prev: CuContext = ptr::null_mut();
        unsafe { (self.api.cu_ctx_pop)(&mut prev) };
    }
}

struct SharedFrame {
    resource: ID3D12Resource,
    memory: CuExternalMemory,
    pointer: CuDevicePtr,
    image: *mut c_void,
}

struct CopySlot {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
}

/// GPU-side D3D12 <-> CUDA synchronization using shared fences (`ID3D12Fence` imported as
/// `CUexternalSemaphore`), avoiding CPU-side `SetEventOnCompletion` and `cuStreamSynchronize`
/// stalls between game rendering, VFG inference, and display copies.
struct AsyncSync {
    cuda_fence: ID3D12Fence,
    d3d_sem: CuExternalSemaphore,
    cuda_sem: CuExternalSemaphore,
    cuda_sequence: AtomicU64,
    fence_event: HANDLE,
}

struct Session {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    sequence: u64,
    async_sync: Option<AsyncSync>,
    gpu: CuDevice,
    sm: (i32, i32),
    context: CuContext,
    private_context: bool,
    stream: CuStream,
    stream_priority: Option<i32>,
    params: VfgParams,
    effects: [*mut c_void; 2],
    frames: Vec<SharedFrame>,
    commands: Vec<CopySlot>,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    times: u32,
    parity: usize,
    // Declared last so DLLs are freed only after Drop cleans up CUDA/VFX/D3D12 state.
    api: Api,
}

impl Session {
    fn open(
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        fence: ID3D12Fence,
        fence_shared: bool,
        desc: &D3D12_RESOURCE_DESC,
        times: u32,
        preset: u32,
        params: VfgParams,
    ) -> Result<Self, String> {
        let Some((primary_mode, secondary_mode)) = quality_modes(preset, times) else {
            return Err(format!("Invalid VFG configuration (times={times}, preset={preset})"));
        };
        if !supported_swap_chain_format(desc.Format) {
            return Err(format!("Unsupported VFG swap-chain encoding ({})", desc.Format.0));
        }
        let runtime = runtime_dir().ok_or_else(|| {
            "NVIDIA VFG runtime DLLs not found (run Get-NVIDIA-VFG.cmd or `victory get-vfg`, or set VICTORY_VFG_RUNTIME)".to_owned()
        })?;
        let runtime = sdk_directory(&runtime).map_err(|e| format!("{}: {e}", runtime.display()))?;
        let api = Api::load(&runtime)?;

        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        unsafe {
            device.GetCopyableFootprints(desc, 0, 1, 0, Some(&mut footprint), None, None, None);
        }

        let mut session = Self {
            device,
            queue,
            fence,
            sequence: 0,
            async_sync: None,
            gpu: 0,
            sm: (0, 0),
            context: ptr::null_mut(),
            private_context: false,
            stream: ptr::null_mut(),
            stream_priority: None,
            params,
            effects: [ptr::null_mut(); 2],
            frames: Vec::new(),
            commands: Vec::new(),
            footprint,
            times,
            parity: 0,
            api,
        };
        session.initialize(desc, primary_mode, secondary_mode, fence_shared)?;
        Ok(session)
    }

    fn initialize(
        &mut self,
        desc: &D3D12_RESOURCE_DESC,
        primary_mode: u32,
        secondary_mode: Option<u32>,
        fence_shared: bool,
    ) -> Result<(), String> {
        check_code(unsafe { (self.api.cu_init)(0) }, "cuInit")?;
        let mut count: c_int = 0;
        check_code(
            unsafe { (self.api.cu_device_get_count)(&mut count) },
            "cuDeviceGetCount",
        )?;
        let target: LUID = unsafe { self.device.GetAdapterLuid() };
        let target_bytes = luid_bytes(target);
        for i in 0..count {
            let mut candidate: CuDevice = 0;
            check_code(
                unsafe { (self.api.cu_device_get)(&mut candidate, i) },
                "cuDeviceGet",
            )?;
            let mut id_bytes = [0u8; 8];
            let mut mask: c_uint = 0;
            let got = unsafe {
                (self.api.cu_device_get_luid)(
                    id_bytes.as_mut_ptr().cast(),
                    &mut mask,
                    candidate,
                )
            };
            if got == CUDA_SUCCESS && mask != 0 && id_bytes == target_bytes {
                self.gpu = candidate;
                let mut major: c_int = 0;
                let mut minor: c_int = 0;
                check_code(
                    unsafe {
                        (self.api.cu_device_get_attribute)(
                            &mut major,
                            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                            candidate,
                        )
                    },
                    "CUDA compute major",
                )?;
                check_code(
                    unsafe {
                        (self.api.cu_device_get_attribute)(
                            &mut minor,
                            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                            candidate,
                        )
                    },
                    "CUDA compute minor",
                )?;
                if !compute_capability_supported(major, minor) {
                    return Err(format!(
                        "NVIDIA VFG requires compute capability 7.5+ (Turing/RTX or newer); found {major}.{minor}"
                    ));
                }
                self.sm = (major, minor);
                self.private_context = resolve_isolated_context(
                    self.params.isolated_ctx,
                    major,
                    minor,
                    primary_mode,
                    secondary_mode,
                );
                if self.private_context {
                    check_code(
                        unsafe {
                            (self.api.cu_ctx_create)(&mut self.context, CU_CTX_SCHED_AUTO, candidate)
                        },
                        "create isolated VFG context",
                    )?;
                    let mut prev: CuContext = ptr::null_mut();
                    check_code(
                        unsafe { (self.api.cu_ctx_pop)(&mut prev) },
                        "pop isolated VFG context",
                    )?;
                } else {
                    check_code(
                        unsafe { (self.api.cu_primary_ctx_retain)(&mut self.context, candidate) },
                        "retain CUDA primary context",
                    )?;
                }
                break;
            }
        }
        if self.context.is_null() {
            return Err("No CUDA device matches the D3D12 adapter".to_owned());
        }

        let _guard = CudaGuard::push(&self.api, self.context)?;
        if self.params.stream_priority != StreamPriority::Normal
            && let Some(prio_api) = &self.api.cu_stream_prio
        {
            let (mut least, mut greatest): (c_int, c_int) = (0, 0);
            if unsafe { (prio_api.get_range)(&mut least, &mut greatest) } == CUDA_SUCCESS
                && let Some(prio) =
                    resolve_cuda_stream_priority(self.params.stream_priority, least, greatest)
                && unsafe {
                    (prio_api.create_with_priority)(&mut self.stream, CU_STREAM_NON_BLOCKING, prio)
                } == CUDA_SUCCESS
            {
                self.stream_priority = Some(prio);
            }
        }
        if self.stream.is_null() {
            check_code(
                unsafe { (self.api.cu_stream_create)(&mut self.stream, CU_STREAM_NON_BLOCKING) },
                "create CUDA stream",
            )?;
        }

        let (mut pixel, mut component, mut layout): (c_int, c_int, c_uchar) = (0, 0, 0);
        if desc.Format == DXGI_FORMAT_R10G10B10A2_UNORM {
            pixel = 13;
            component = 11;
        } else {
            check_code(
                unsafe {
                    (self.api.img_from_d3d)(
                        desc.Format.0 as u32,
                        &mut pixel,
                        &mut component,
                        &mut layout,
                    )
                },
                "NvCVImage_FromD3DFormat",
            )?;
        }

        let slots = (self.times + 1) as usize;
        for _ in 0..slots {
            let frame = self.make_shared_frame(pixel, component, u32::from(layout))?;
            self.frames.push(frame);
            let allocator: ID3D12CommandAllocator = unsafe {
                self.device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            }
            .map_err(|e| format!("create VFG allocator: {e}"))?;
            let list: ID3D12GraphicsCommandList = unsafe {
                self.device.CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &allocator,
                    None,
                )
            }
            .map_err(|e| format!("create VFG copy list: {e}"))?;
            unsafe { list.Close() }.map_err(|e| format!("close initial VFG list: {e}"))?;
            self.commands.push(CopySlot { allocator, list });
        }

        self.effects[0] = self.load_model(primary_mode, desc.Height)?;
        if let Some(sec) = secondary_mode {
            self.effects[1] = self.load_model(sec, desc.Height)?;
        }
        if fence_shared {
            match self.init_async_sync() {
                Ok(sync) => self.async_sync = Some(sync),
                Err(reason) => tracing::info!(
                    %reason,
                    "NVIDIA VFG async D3D12/CUDA fences unavailable; using synchronous fallback"
                ),
            }
        }
        Ok(())
    }

    fn import_fence_semaphore(
        &self,
        sem_api: &CudaExtSemApi,
        fence: &ID3D12Fence,
    ) -> Result<CuExternalSemaphore, String> {
        let shared = unsafe {
            self.device
                .CreateSharedHandle(fence, None, GENERIC_ALL.0, PCWSTR::null())
        }
        .map_err(|e| format!("share VFG fence: {e}"))?;
        let desc = CudaExternalSemaphoreHandleDesc {
            handle_type: CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE,
            _pad0: 0,
            win32_handle: shared.0,
            win32_name: ptr::null(),
            flags: 0,
            reserved: [0; 16],
        };
        let mut sem: CuExternalSemaphore = ptr::null_mut();
        let res = unsafe { (sem_api.import)(&mut sem, &desc) };
        let _ = unsafe { CloseHandle(shared) };
        check_code(res, "cuImportExternalSemaphore")?;
        Ok(sem)
    }

    fn init_async_sync(&self) -> Result<AsyncSync, String> {
        let sem_api = self
            .api
            .cu_ext_sem
            .as_ref()
            .ok_or_else(|| "nvcuda.dll missing external semaphore exports".to_owned())?;
        let d3d_sem = self.import_fence_semaphore(sem_api, &self.fence)?;
        let cuda_fence: ID3D12Fence =
            match unsafe { self.device.CreateFence(0, D3D12_FENCE_FLAG_SHARED) } {
                Ok(f) => f,
                Err(e) => {
                    unsafe { (sem_api.destroy)(d3d_sem) };
                    return Err(format!("create VFG CUDA fence: {e}"));
                }
            };
        let cuda_sem = match self.import_fence_semaphore(sem_api, &cuda_fence) {
            Ok(s) => s,
            Err(e) => {
                unsafe { (sem_api.destroy)(d3d_sem) };
                return Err(e);
            }
        };
        let fence_event = match unsafe { CreateEventW(None, false, false, PCWSTR::null()) } {
            Ok(ev) => ev,
            Err(e) => {
                unsafe {
                    (sem_api.destroy)(cuda_sem);
                    (sem_api.destroy)(d3d_sem);
                }
                return Err(format!("create VFG fence event: {e}"));
            }
        };
        Ok(AsyncSync {
            cuda_fence,
            d3d_sem,
            cuda_sem,
            cuda_sequence: AtomicU64::new(0),
            fence_event,
        })
    }

    fn make_shared_frame(
        &self,
        pixel: c_int,
        component: c_int,
        layout: c_uint,
    ) -> Result<SharedFrame, String> {
        let f = &self.footprint.Footprint;
        let bytes = u64::from(f.RowPitch) * u64::from(f.Height);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut resource: Option<ID3D12Resource> = None;
        unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_SHARED,
                &buf_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut resource,
            )
        }
        .map_err(|e| format!("create shared VFG buffer: {e}"))?;
        let resource = resource.ok_or_else(|| "create shared VFG buffer returned null".to_owned())?;

        let shared_handle = unsafe {
            self.device
                .CreateSharedHandle(&resource, None, GENERIC_ALL.0, PCWSTR::null())
        }
        .map_err(|e| format!("share VFG buffer: {e}"))?;

        let alloc = unsafe { self.device.GetResourceAllocationInfo(0, &[buf_desc]) };
        let handle_desc = CudaExternalMemoryHandleDesc {
            handle_type: CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE,
            _pad0: 0,
            win32_handle: shared_handle.0,
            win32_name: ptr::null(),
            size: alloc.SizeInBytes,
            flags: CUDA_EXTERNAL_MEMORY_DEDICATED,
            reserved: [0; 16],
        };
        let mut memory: CuExternalMemory = ptr::null_mut();
        let import_res = unsafe { (self.api.cu_import_ext_mem)(&mut memory, &handle_desc) };
        let _ = unsafe { CloseHandle(shared_handle) };
        check_code(import_res, "cuImportExternalMemory")?;

        let map_desc = CudaExternalMemoryBufferDesc {
            offset: 0,
            size: bytes,
            flags: 0,
            reserved: [0; 16],
        };
        let mut pointer: CuDevicePtr = 0;
        let map_res = unsafe { (self.api.cu_ext_mem_map)(&mut pointer, memory, &map_desc) };
        if map_res != 0 {
            unsafe { (self.api.cu_destroy_ext_mem)(memory) };
            return Err(format!("map encoded buffer ({map_res})"));
        }

        let mut image: *mut c_void = ptr::null_mut();
        let create_res =
            unsafe { (self.api.img_create)(1, 1, pixel, component, layout, 0, 1, &mut image) };
        if create_res != 0 {
            unsafe {
                (self.api.cu_mem_free)(pointer);
                (self.api.cu_destroy_ext_mem)(memory);
            }
            return Err(format!("NvCVImage_Create ({create_res})"));
        }
        unsafe { (self.api.img_dealloc)(image) };
        let init_res = unsafe {
            (self.api.img_init)(
                image,
                f.Width,
                f.Height,
                f.RowPitch as c_int,
                pointer as usize as *mut c_void,
                pixel,
                component,
                layout,
                1,
            )
        };
        if init_res != 0 {
            unsafe {
                (self.api.img_destroy)(image);
                (self.api.cu_mem_free)(pointer);
                (self.api.cu_destroy_ext_mem)(memory);
            }
            return Err(format!("NvCVImage_Init ({init_res})"));
        }

        Ok(SharedFrame { resource, memory, pointer, image })
    }

    fn load_model(&self, mode: u32, height: u32) -> Result<*mut c_void, String> {
        if let Some(flow_res) = self.params.flow_res {
            let val = std::ffi::CString::new(flow_res.to_string())
                .map_err(|e| format!("format VFG flow_res: {e}"))?;
            set_crt_env(flow_res_env_name(mode), &val);
        }
        let mut effect: *mut c_void = ptr::null_mut();
        check_code(
            unsafe { (self.api.vfx_create)(c"VideoFrameGeneration".as_ptr(), &mut effect) },
            "NvVFX_CreateEffect(VideoFrameGeneration)",
        )?;
        let setup = (|| -> Result<(), String> {
            check_code(
                unsafe { (self.api.vfx_set_stream)(effect, c"CudaStream".as_ptr(), self.stream) },
                "set CUDA stream",
            )?;
            self.set_u32(effect, c"InputWidth", self.footprint.Footprint.Width)?;
            self.set_u32(effect, c"InputHeight", height)?;
            self.set_u32(effect, c"Mode", mode)?;
            self.set_u32(
                effect,
                c"AutomaticShotChangeDetectionEnabled",
                u32::from(self.params.auto_shot_change),
            )?;
            if let Some(threshold) = self.params.shot_threshold {
                self.set_f32(effect, c"ShotDetectionThreshold", threshold)?;
            }
            self.set_image(effect, c"SrcImage0", 0)?;
            self.set_image(effect, c"SrcImage1", 1)?;
            let load_code = unsafe { (self.api.vfx_load)(effect) };
            if load_code != 0 {
                let oom = if load_code == -7 || load_code == -202 { ", VRAM OOM" } else { "" };
                return Err(format!(
                    "NvVFX_Load ({load_code}, SM {}.{}{oom})",
                    self.sm.0, self.sm.1
                ));
            }
            self.set_image(effect, c"DstImage0", 2)?;
            let multiplier = if self.params.effective_timestep(self.times).is_some() {
                0
            } else {
                self.times
            };
            self.set_u32(effect, c"FrameMultiplier", multiplier)?;
            Ok(())
        })();
        if let Err(err) = setup {
            unsafe { (self.api.vfx_destroy)(effect) };
            return Err(err);
        }
        Ok(effect)
    }

    fn set_image(&self, effect: *mut c_void, name: &CStr, slot: usize) -> Result<(), String> {
        check_code(
            unsafe { (self.api.vfx_set_image)(effect, name.as_ptr(), self.frames[slot].image) },
            &name.to_string_lossy(),
        )
    }

    fn set_u32(&self, effect: *mut c_void, name: &CStr, v: u32) -> Result<(), String> {
        check_code(
            unsafe { (self.api.vfx_set_u32)(effect, name.as_ptr(), v) },
            &name.to_string_lossy(),
        )
    }

    fn set_f32(&self, effect: *mut c_void, name: &CStr, v: f32) -> Result<(), String> {
        check_code(
            unsafe { (self.api.vfx_set_f32)(effect, name.as_ptr(), v) },
            &name.to_string_lossy(),
        )
    }

    fn shared_buffers_bytes(&self) -> u64 {
        let f = &self.footprint.Footprint;
        u64::from(f.RowPitch) * u64::from(f.Height) * (self.frames.len() as u64)
    }

    fn signal_copies(&mut self) -> Result<(), String> {
        let next = self.sequence + 1;
        unsafe { self.queue.Signal(&self.fence, next) }
            .map_err(|e| format!("signal VFG copies: {e}"))?;
        self.sequence = next;
        Ok(())
    }

    fn copy_only(
        &mut self,
        chain: &IDXGISwapChain3,
        cmd_index: usize,
        slot: usize,
        capture: bool,
    ) -> Result<(), String> {
        let back: ID3D12Resource =
            unsafe { chain.GetBuffer(chain.GetCurrentBackBufferIndex()) }
                .map_err(|e| format!("get current back buffer: {e}"))?;
        let cmd = &self.commands[cmd_index];
        unsafe { cmd.allocator.Reset() }.map_err(|e| format!("reset copy allocator: {e}"))?;
        unsafe { cmd.list.Reset(&cmd.allocator, None) }
            .map_err(|e| format!("reset copy list: {e}"))?;
        let buffer = &self.frames[slot].resource;
        let (tex_state, buf_state) = if capture {
            (D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)
        } else {
            (D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)
        };
        let tex_loc = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer not released by CopyTextureRegion.
            pResource: unsafe { std::mem::transmute_copy(&back) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let buf_loc = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer not released by CopyTextureRegion.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: self.footprint },
        };
        unsafe {
            cmd.list.ResourceBarrier(&[
                super::transition(&back, D3D12_RESOURCE_STATE_PRESENT, tex_state),
                super::transition(buffer, D3D12_RESOURCE_STATE_COMMON, buf_state),
            ]);
            if capture {
                cmd.list.CopyTextureRegion(&buf_loc, 0, 0, 0, &tex_loc, None);
            } else {
                cmd.list.CopyTextureRegion(&tex_loc, 0, 0, 0, &buf_loc, None);
            }
            cmd.list.ResourceBarrier(&[
                super::transition(buffer, buf_state, D3D12_RESOURCE_STATE_COMMON),
                super::transition(&back, tex_state, D3D12_RESOURCE_STATE_PRESENT),
            ]);
            cmd.list.Close().map_err(|e| format!("close copy list: {e}"))?;
            self.queue.ExecuteCommandLists(&[Some(cmd.list.clone().into())]);
        }
        Ok(())
    }

    fn capture(&mut self, chain: &IDXGISwapChain3) -> Result<bool, String> {
        let completed = unsafe { self.fence.GetCompletedValue() };
        if completed == u64::MAX {
            return Err("VFG device removed".to_owned());
        }
        // Previous capture & display copies and their allocators must be retired first.
        if completed < self.sequence {
            if let Some(sync) = &self.async_sync {
                // Async mode overlapped the next frame's CPU work with the previous frame's GPU VFG.
                // Wait only for any remaining GPU tail (bounded by 500 ms so a stall never hangs).
                unsafe { self.fence.SetEventOnCompletion(self.sequence, sync.fence_event) }
                    .map_err(|e| format!("wait VFG previous frame: {e}"))?;
                let waited = unsafe { WaitForSingleObject(sync.fence_event, 500) };
                let now = unsafe { self.fence.GetCompletedValue() };
                if now == u64::MAX {
                    return Err("VFG device removed".to_owned());
                }
                if waited != WAIT_OBJECT_0 || now < self.sequence {
                    return Ok(false);
                }
            } else {
                return Ok(false);
            }
        }
        self.parity ^= 1;
        let slot = self.parity;
        self.copy_only(chain, 0, slot, true)?;
        self.signal_copies()?;
        Ok(true)
    }

    fn infer(&self) -> Result<(), String> {
        let _guard = CudaGuard::push(&self.api, self.context)?;
        if let (Some(sync), Some(sem_api)) = (&self.async_sync, &self.api.cu_ext_sem) {
            let wait = CudaExternalSemaphoreWaitParams::fence(self.sequence);
            check_code(
                unsafe { (sem_api.wait_async)(&sync.d3d_sem, &wait, 1, self.stream) },
                "cuWaitExternalSemaphoresAsync",
            )?;
        } else {
            unsafe { self.fence.SetEventOnCompletion(self.sequence, HANDLE::default()) }
                .map_err(|e| format!("wait for VFG input: {e}"))?;
            if unsafe { self.fence.GetCompletedValue() } == u64::MAX {
                return Err("VFG device removed".to_owned());
            }
        }
        for effect in self.effects {
            if effect.is_null() {
                continue;
            }
            self.set_image(effect, c"SrcImage0", 1 - self.parity)?;
            self.set_image(effect, c"SrcImage1", self.parity)?;
            self.set_u32(effect, c"ShotChange", 0)?;
        }
        let mixed = !self.effects[1].is_null();
        let explicit_timestep = self.params.effective_timestep(self.times);
        for sub in 1..self.times {
            let effect = if subframe_uses_secondary(sub, self.times, mixed) {
                self.effects[1]
            } else {
                self.effects[0]
            };
            self.set_image(effect, c"DstImage0", (1 + sub) as usize)?;
            if let Some(t) = explicit_timestep {
                self.set_f32(effect, c"Timestep", t)?;
            } else {
                self.set_u32(effect, c"FrameIndex", sub)?;
            }
            check_code(unsafe { (self.api.vfx_run)(effect, 1) }, "NvVFX_Run")?;
        }
        if let (Some(sync), Some(sem_api)) = (&self.async_sync, &self.api.cu_ext_sem) {
            let next = sync.cuda_sequence.fetch_add(1, Ordering::AcqRel) + 1;
            let signal = CudaExternalSemaphoreSignalParams::fence(next);
            check_code(
                unsafe { (sem_api.signal_async)(&sync.cuda_sem, &signal, 1, self.stream) },
                "cuSignalExternalSemaphoresAsync",
            )?;
        } else {
            check_code(unsafe { (self.api.cu_stream_sync)(self.stream) }, "finish VFG pair")?;
        }
        Ok(())
    }

    fn display(&mut self, chain: &IDXGISwapChain3) -> Result<u32, String> {
        if let Some(sync) = &self.async_sync {
            let target = sync.cuda_sequence.load(Ordering::Acquire);
            if target != 0 {
                unsafe { self.queue.Wait(&sync.cuda_fence, target) }
                    .map_err(|e| format!("queue wait on VFG CUDA fence: {e}"))?;
            }
        }
        let mut presented = 0u32;
        let mut submitted = false;
        let mut err: Option<String> = None;
        for sub in 1..self.times {
            if let Err(e) = self.copy_only(chain, sub as usize, (1 + sub) as usize, false) {
                err = Some(e);
                break;
            }
            submitted = true;
            // A busy flip queue may need a brief wait to scan out the preceding frame.
            let deadline = Instant::now() + Duration::from_millis(100);
            let mut hr = unsafe { chain.Present(1, DXGI_PRESENT_DO_NOT_WAIT) };
            while hr == DXGI_ERROR_WAS_STILL_DRAWING && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
                hr = unsafe { chain.Present(1, DXGI_PRESENT_DO_NOT_WAIT) };
            }
            if hr == DXGI_ERROR_WAS_STILL_DRAWING {
                break;
            }
            if hr.is_err() {
                err = Some(format!("present generated frame ({hr})"));
                break;
            }
            if hr != windows::Win32::Foundation::S_OK {
                break;
            }
            presented += 1;
        }
        // Always restore the current real frame to whichever buffer DXGI now owns.
        let restore = self.copy_only(chain, self.times as usize, self.parity, false);
        if restore.is_ok() {
            submitted = true;
        }
        let sig = if submitted { self.signal_copies() } else { Ok(()) };
        if let Some(e) = err {
            return Err(e);
        }
        restore?;
        sig?;
        Ok(presented)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if self.sequence != 0 && unsafe { self.fence.GetCompletedValue() } < self.sequence {
            let _ = unsafe { self.fence.SetEventOnCompletion(self.sequence, HANDLE::default()) };
        }
        if let Some(sync) = &self.async_sync {
            let target = sync.cuda_sequence.load(Ordering::Acquire);
            if target != 0 && unsafe { sync.cuda_fence.GetCompletedValue() } < target {
                let _ = unsafe { sync.cuda_fence.SetEventOnCompletion(target, HANDLE::default()) };
            }
        }
        if !self.context.is_null() {
            if unsafe { (self.api.cu_ctx_push)(self.context) } == CUDA_SUCCESS {
                if !self.stream.is_null() {
                    unsafe { (self.api.cu_stream_sync)(self.stream) };
                }
                for effect in self.effects {
                    if !effect.is_null() {
                        unsafe { (self.api.vfx_destroy)(effect) };
                    }
                }
                for frame in &self.frames {
                    if !frame.image.is_null() {
                        unsafe { (self.api.img_destroy)(frame.image) };
                    }
                    if frame.pointer != 0 {
                        unsafe { (self.api.cu_mem_free)(frame.pointer) };
                    }
                    if !frame.memory.is_null() {
                        unsafe { (self.api.cu_destroy_ext_mem)(frame.memory) };
                    }
                }
                if let (Some(sync), Some(sem_api)) = (&self.async_sync, &self.api.cu_ext_sem) {
                    if !sync.cuda_sem.is_null() {
                        unsafe { (sem_api.destroy)(sync.cuda_sem) };
                    }
                    if !sync.d3d_sem.is_null() {
                        unsafe { (sem_api.destroy)(sync.d3d_sem) };
                    }
                }
                if !self.stream.is_null() {
                    unsafe { (self.api.cu_stream_destroy)(self.stream) };
                }
                let mut prev: CuContext = ptr::null_mut();
                unsafe { (self.api.cu_ctx_pop)(&mut prev) };
            }
            if self.private_context {
                unsafe { (self.api.cu_ctx_destroy)(self.context) };
            } else {
                unsafe { (self.api.cu_primary_ctx_release)(self.gpu) };
            }
        }
        if let Some(sync) = &self.async_sync {
            let _ = unsafe { CloseHandle(sync.fence_event) };
        }
    }
}

fn adapter_local_vram_mb(adapter: Option<&IDXGIAdapter3>) -> Option<(u64, u64)> {
    let adapter = adapter?;
    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    // SAFETY: plain DXGI memory query on a live adapter.
    unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }.ok()?;
    Some((info.CurrentUsage >> 20, info.Budget >> 20))
}

fn luid_bytes(luid: LUID) -> [u8; 8] {
    let mut out = [0u8; 8];
    out[..4].copy_from_slice(&luid.LowPart.to_ne_bytes());
    out[4..].copy_from_slice(&luid.HighPart.to_ne_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn option_parsing_multiplier_and_quality() {
        for (input, expected) in [
            ("0", Some(0)),
            ("2", Some(2)),
            ("3", Some(3)),
            ("4", Some(4)),
            ("5", Some(5)),
            ("6", Some(6)),
            (" 4 ", Some(4)),
            ("1", None),
            ("7", None),
            ("-1", None),
            ("", None),
            ("auto", None),
        ] {
            assert_eq!(parse_multiplier(input), expected, "multiplier {input:?}");
        }
        for (input, expected) in [
            ("0", Some(0)),
            ("1", Some(1)),
            ("2", Some(2)),
            ("3", Some(3)),
            ("4", Some(4)),
            ("5", Some(5)),
            (" 2 ", Some(2)),
            ("6", None),
            ("-1", None),
            ("", None),
            ("high", None),
        ] {
            assert_eq!(parse_quality(input), expected, "quality {input:?}");
        }
        assert_eq!(DEFAULT_QUALITY, 1);
    }

    #[test]
    fn quality_presets_and_subframe_selection() {
        assert_eq!(quality_modes(0, 2), Some((0, None)));
        assert_eq!(quality_modes(1, 4), Some((1, None)));
        assert_eq!(quality_modes(2, 6), Some((2, None)));
        // Mixed presets at 2X only have one generated frame -> no secondary loaded.
        assert_eq!(quality_modes(3, 2), Some((2, None)));
        assert_eq!(quality_modes(4, 2), Some((2, None)));
        assert_eq!(quality_modes(5, 2), Some((1, None)));
        // Mixed presets at 3X..6X load both primary and secondary.
        assert_eq!(quality_modes(3, 4), Some((2, Some(1))));
        assert_eq!(quality_modes(4, 4), Some((2, Some(0))));
        assert_eq!(quality_modes(5, 3), Some((1, Some(0))));
        // Invalid preset or multiplier rejected.
        assert_eq!(quality_modes(6, 4), None);
        assert_eq!(quality_modes(0, 1), None);
        assert_eq!(quality_modes(0, 7), None);
        // Middle subframe (times+1)/2 uses primary, others use secondary when mixed.
        assert!(!subframe_uses_secondary(1, 2, false));
        assert!(subframe_uses_secondary(1, 4, true));
        assert!(!subframe_uses_secondary(2, 4, true)); // (4+1)/2 == 2 -> primary
        assert!(subframe_uses_secondary(3, 4, true));
    }

    #[test]
    fn capability_check_cards_drivers_and_compute() {
        // Supported RTX / Tensor-Core cards.
        for card in [
            "NVIDIA GeForce RTX 2060",
            "NVIDIA GeForce RTX 3080 Ti",
            "NVIDIA GeForce RTX 4070",
            "NVIDIA GeForce RTX 5070 Ti",
            "NVIDIA GeForce RTX 5090 Laptop GPU",
            "NVIDIA Quadro RTX 4000",
            "NVIDIA RTX A4000",
            "NVIDIA RTX 2000 Ada Generation",
            "NVIDIA RTX PRO 4000 Blackwell SFF Edition",
            "NVIDIA TITAN RTX",
            "NVIDIA L40S",
        ] {
            assert!(vfg_capable_card(card), "should support {card}");
            assert!(vfg_capable_adapter(card, Some(12_060)));
            assert!(vfg_capable_adapter(card, Some(12_000)));
            assert!(!vfg_capable_adapter(card, Some(11_080)));
            assert!(!vfg_capable_adapter(card, None));
        }
        // Unsupported cards: GTX, MX, AMD, Intel, software, empty.
        for card in [
            "",
            "NVIDIA GeForce GTX 1080 Ti",
            "NVIDIA GeForce GTX 1660 SUPER",
            "NVIDIA GeForce GT 1030",
            "NVIDIA GeForce MX450",
            "AMD Radeon RX 7900 XTX",
            "Intel(R) Arc(TM) A770 Graphics",
            "Intel(R) UHD Graphics 770",
            "Microsoft Basic Render Driver",
        ] {
            assert!(!vfg_capable_card(card), "should reject {card}");
            assert!(!vfg_capable_adapter(card, Some(12_080)));
        }
        // Compute capability >= 7.5 (Turing+).
        assert!(!compute_capability_supported(6, 1));
        assert!(!compute_capability_supported(7, 0));
        assert!(compute_capability_supported(7, 5));
        assert!(compute_capability_supported(8, 6));
        assert!(compute_capability_supported(8, 9));
        assert!(compute_capability_supported(12, 0));
        // Ada SM 8.9 isolation only when Medium (mode 1) is active.
        assert!(needs_isolated_context(8, 9, 1, None));
        assert!(needs_isolated_context(8, 9, 2, Some(1)));
        assert!(!needs_isolated_context(8, 9, 0, None));
        assert!(!needs_isolated_context(8, 9, 2, Some(0)));
        assert!(!needs_isolated_context(8, 6, 1, None));
        assert!(!needs_isolated_context(12, 0, 1, None));
    }

    #[test]
    fn cuda_external_memory_abi_layout_matches_cuda12() {
        assert_eq!(size_of::<CudaExternalMemoryHandleDesc>(), 104);
        assert_eq!(offset_of!(CudaExternalMemoryHandleDesc, handle_type), 0);
        assert_eq!(offset_of!(CudaExternalMemoryHandleDesc, win32_handle), 8);
        assert_eq!(offset_of!(CudaExternalMemoryHandleDesc, win32_name), 16);
        assert_eq!(offset_of!(CudaExternalMemoryHandleDesc, size), 24);
        assert_eq!(offset_of!(CudaExternalMemoryHandleDesc, flags), 32);
        assert_eq!(offset_of!(CudaExternalMemoryHandleDesc, reserved), 36);

        assert_eq!(size_of::<CudaExternalMemoryBufferDesc>(), 88);
        assert_eq!(offset_of!(CudaExternalMemoryBufferDesc, offset), 0);
        assert_eq!(offset_of!(CudaExternalMemoryBufferDesc, size), 8);
        assert_eq!(offset_of!(CudaExternalMemoryBufferDesc, flags), 16);
        assert_eq!(offset_of!(CudaExternalMemoryBufferDesc, reserved), 20);

        assert_eq!(size_of::<CudaExternalSemaphoreHandleDesc>(), 96);
        assert_eq!(offset_of!(CudaExternalSemaphoreHandleDesc, handle_type), 0);
        assert_eq!(offset_of!(CudaExternalSemaphoreHandleDesc, win32_handle), 8);
        assert_eq!(offset_of!(CudaExternalSemaphoreHandleDesc, win32_name), 16);
        assert_eq!(offset_of!(CudaExternalSemaphoreHandleDesc, flags), 24);
        assert_eq!(offset_of!(CudaExternalSemaphoreHandleDesc, reserved), 28);

        assert_eq!(size_of::<CudaExternalSemaphoreWaitParams>(), 144);
        assert_eq!(offset_of!(CudaExternalSemaphoreWaitParams, fence_value), 0);
        assert_eq!(offset_of!(CudaExternalSemaphoreWaitParams, flags), 72);
        assert_eq!(offset_of!(CudaExternalSemaphoreWaitParams, reserved), 76);

        assert_eq!(size_of::<CudaExternalSemaphoreSignalParams>(), 144);
        assert_eq!(offset_of!(CudaExternalSemaphoreSignalParams, fence_value), 0);
        assert_eq!(offset_of!(CudaExternalSemaphoreSignalParams, flags), 72);
        assert_eq!(offset_of!(CudaExternalSemaphoreSignalParams, reserved), 76);
    }

    #[test]
    fn async_fences_switch_parsing() {
        assert!(parse_async_fences(None));
        assert!(parse_async_fences(Some("")));
        assert!(parse_async_fences(Some("1")));
        assert!(parse_async_fences(Some("true")));
        assert!(!parse_async_fences(Some("0")));
        assert!(!parse_async_fences(Some(" 0 ")));
        assert!(!parse_async_fences(Some("false")));
        assert!(!parse_async_fences(Some("off")));
    }

    #[test]
    fn vfg_param_switches_and_unset_defaults() {
        // Default VfgParams must preserve today's exact behaviour when all new env vars are unset.
        let def = VfgParams::default();
        assert!(def.auto_shot_change);
        assert_eq!(def.shot_threshold, None);
        assert_eq!(def.flow_res, None);
        assert_eq!(def.stream_priority, StreamPriority::Normal);
        assert_eq!(def.timestep, None);
        assert_eq!(def.isolated_ctx, IsolatedCtx::Auto);
        assert_eq!(def.effective_timestep(2), None);

        // VICTORY_VFG_AUTO_SHOT_CHANGE
        assert!(parse_auto_shot_change(None));
        assert!(parse_auto_shot_change(Some("")));
        assert!(parse_auto_shot_change(Some("1")));
        assert!(parse_auto_shot_change(Some("true")));
        assert!(!parse_auto_shot_change(Some("0")));
        assert!(!parse_auto_shot_change(Some(" 0 ")));
        assert!(!parse_auto_shot_change(Some("false")));
        assert!(!parse_auto_shot_change(Some("OFF")));

        // VICTORY_VFG_SHOT_THRESHOLD
        assert_eq!(parse_shot_threshold(None), None);
        assert_eq!(parse_shot_threshold(Some("")), None);
        assert_eq!(parse_shot_threshold(Some("0")), None);
        assert_eq!(parse_shot_threshold(Some("-0.5")), None);
        assert_eq!(parse_shot_threshold(Some("NaN")), None);
        assert_eq!(parse_shot_threshold(Some("inf")), None);
        assert_eq!(parse_shot_threshold(Some("0.35")), Some(0.35));

        // VICTORY_VFG_FLOW_RES and mode -> env var mapping
        assert_eq!(parse_flow_res(None), None);
        assert_eq!(parse_flow_res(Some("")), None);
        assert_eq!(parse_flow_res(Some("127")), None);
        assert_eq!(parse_flow_res(Some("2161")), None);
        assert_eq!(parse_flow_res(Some("abc")), None);
        assert_eq!(parse_flow_res(Some("128")), Some(128));
        assert_eq!(parse_flow_res(Some(" 360 ")), Some(360));
        assert_eq!(parse_flow_res(Some("432")), Some(432));
        assert_eq!(parse_flow_res(Some("540")), Some(540));
        assert_eq!(parse_flow_res(Some("2160")), Some(2160));
        assert_eq!(flow_res_env_name(0), c"FGX_FLOW_RESOLUTION");
        assert_eq!(flow_res_env_name(1), c"FGX_LARGE_FLOW_RESOLUTION");
        assert_eq!(flow_res_env_name(2), c"FGX_LARGE_FLOW_RESOLUTION");

        // VICTORY_VFG_STREAM_PRIORITY and clamping to CUDA [greatest=-5, least=0]
        assert_eq!(parse_stream_priority(None), StreamPriority::Normal);
        assert_eq!(parse_stream_priority(Some("")), StreamPriority::Normal);
        assert_eq!(parse_stream_priority(Some("normal")), StreamPriority::Normal);
        assert_eq!(parse_stream_priority(Some("default")), StreamPriority::Normal);
        assert_eq!(parse_stream_priority(Some("0")), StreamPriority::Normal);
        assert_eq!(parse_stream_priority(Some("high")), StreamPriority::High);
        assert_eq!(parse_stream_priority(Some("MAX")), StreamPriority::High);
        assert_eq!(parse_stream_priority(Some("low")), StreamPriority::Low);
        assert_eq!(parse_stream_priority(Some("-3")), StreamPriority::Explicit(-3));
        assert_eq!(parse_stream_priority(Some("bogus")), StreamPriority::Normal);
        assert_eq!(resolve_cuda_stream_priority(StreamPriority::Normal, 0, -5), None);
        assert_eq!(resolve_cuda_stream_priority(StreamPriority::High, 0, -5), Some(-5));
        assert_eq!(resolve_cuda_stream_priority(StreamPriority::Low, 0, -5), Some(0));
        assert_eq!(resolve_cuda_stream_priority(StreamPriority::Explicit(-3), 0, -5), Some(-3));
        assert_eq!(resolve_cuda_stream_priority(StreamPriority::Explicit(-99), 0, -5), Some(-5));
        assert_eq!(resolve_cuda_stream_priority(StreamPriority::Explicit(5), 0, -5), Some(0));

        // VICTORY_VFG_TIMESTEP (strictly inside (0.0, 1.0), effective only at 2X)
        assert_eq!(parse_timestep(None), None);
        assert_eq!(parse_timestep(Some("")), None);
        assert_eq!(parse_timestep(Some("0.0")), None);
        assert_eq!(parse_timestep(Some("1.0")), None);
        assert_eq!(parse_timestep(Some("-0.5")), None);
        assert_eq!(parse_timestep(Some("1.2")), None);
        assert_eq!(parse_timestep(Some("NaN")), None);
        assert_eq!(parse_timestep(Some("0.5")), Some(0.5));
        let with_ts = VfgParams { timestep: Some(0.45), ..VfgParams::default() };
        assert_eq!(with_ts.effective_timestep(2), Some(0.45));
        assert_eq!(with_ts.effective_timestep(3), None);
        assert_eq!(with_ts.effective_timestep(4), None);

        // VICTORY_VFG_ISOLATED_CTX
        assert_eq!(parse_isolated_ctx(None), IsolatedCtx::Auto);
        assert_eq!(parse_isolated_ctx(Some("auto")), IsolatedCtx::Auto);
        assert_eq!(parse_isolated_ctx(Some("1")), IsolatedCtx::ForceOn);
        assert_eq!(parse_isolated_ctx(Some("true")), IsolatedCtx::ForceOn);
        assert_eq!(parse_isolated_ctx(Some("0")), IsolatedCtx::ForceOff);
        assert_eq!(parse_isolated_ctx(Some("off")), IsolatedCtx::ForceOff);
        assert!(resolve_isolated_context(IsolatedCtx::Auto, 8, 9, 1, None));
        assert!(!resolve_isolated_context(IsolatedCtx::Auto, 8, 9, 0, None));
        assert!(resolve_isolated_context(IsolatedCtx::ForceOn, 8, 6, 0, None));
        assert!(!resolve_isolated_context(IsolatedCtx::ForceOff, 8, 9, 1, None));

        // UCRT `_putenv_s` helper propagates to process env cleanly.
        assert!(set_crt_env(c"VICTORY_VFG_TEST_CRT_ENV", c"360"));
        assert_eq!(std::env::var("VICTORY_VFG_TEST_CRT_ENV").ok().as_deref(), Some("360"));
        assert!(set_crt_env(c"VICTORY_VFG_TEST_CRT_ENV", c""));
    }

    #[test]
    fn verbatim_prefix_and_runtime_search_order() {
        assert_eq!(
            strip_verbatim_prefix(Path::new(r"\\?\C:\sdk\vfg")),
            PathBuf::from(r"C:\sdk\vfg")
        );
        assert_eq!(
            strip_verbatim_prefix(Path::new(r"\\?\UNC\server\share\vfg")),
            PathBuf::from(r"\\server\share\vfg")
        );
        assert_eq!(
            strip_verbatim_prefix(Path::new(r"D:\plain\vfg")),
            PathBuf::from(r"D:\plain\vfg")
        );
        let dirs = runtime_search_dirs(
            Some(PathBuf::from(r"C:\custom\vfg")),
            Some(PathBuf::from(r"C:\home\victory")),
            Some(Path::new(r"C:\repo\target\release")),
        );
        assert_eq!(
            dirs,
            vec![
                PathBuf::from(r"C:\custom\vfg"),
                PathBuf::from(r"C:\home\victory\nvidia-sdk\vfg"),
                PathBuf::from(r"C:\repo\target\release\nvidia-sdk\vfg"),
                PathBuf::from(r"C:\repo\nvidia-sdk\vfg"),
            ]
        );
    }

    #[test]
    fn live_driver_probe_and_notice_lines_fit() {
        let ver = cuda_driver_version();
        if let Some(v) = ver {
            assert!(v >= 10_000, "unexpected CUDA driver version {v}");
            // Verify external semaphore and stream priority exports resolve cleanly on an installed NVIDIA driver.
            let driver = Module::load_system(Path::new("nvcuda.dll")).expect("nvcuda.dll");
            assert!(CudaExtSemApi::try_load(&driver).is_some());
            assert!(CudaStreamPriorityApi::try_load(&driver).is_some());
        }
        let _ = supported();
        let lines = notice();
        assert!(!lines.is_empty());
        for line in &lines {
            assert!(line.len() <= 52, "notice line too long ({}): {line}", line.len());
        }
    }

    #[test]
    fn vfg_error_storage_formatting_and_notice_fit() {
        clear_last_error();
        assert_eq!(last_error(), None);
        set_last_error("NvVFX_Load (-105, SM 8.6)");
        assert_eq!(last_error().as_deref(), Some("NvVFX_Load (-105, SM 8.6)"));

        // Notice includes readable error line within 52 columns and valid font glyphs.
        let lines = notice_with(true, true, last_error().as_deref());
        assert_eq!(lines.len(), 2);
        assert!(lines[1].contains("NVVFX_LOAD (-105, SM 8.6)"), "{lines:?}");
        for line in &lines {
            assert!(line.len() <= 52, "notice line too long ({}): {line}", line.len());
            for c in line.bytes() {
                assert_ne!(
                    super::super::font::glyph(c.to_ascii_uppercase()),
                    super::super::font::glyph(b'#'),
                    "unsupported glyph in {line:?}: {}",
                    c as char
                );
            }
        }

        // Key RTX 3060 Ti / 8 GB failure modes format cleanly for both notice and compact row tag.
        assert_eq!(short_error_tag("NvVFX_Load (-105, SM 8.6)", 12), "LOAD -105");
        assert_eq!(short_error_tag("NvVFX_Load (-7, SM 8.6, VRAM OOM)", 12), "VRAM OOM");
        assert_eq!(
            short_error_tag("create shared VFG buffer: E_OUTOFMEMORY (0x8007000E)", 12),
            "VRAM OOM"
        );
        assert_eq!(
            short_error_tag("NVIDIA VFG runtime DLLs not found (run Get-NVIDIA-VFG.cmd)", 12),
            "NO DLLS"
        );
        assert_eq!(
            short_error_tag("Cannot load C:\\sdk\\NVVideoEffects.dll: module not found", 12),
            "DLL ERR"
        );
        assert_eq!(
            short_error("Cannot load C:\\sdk\\NVVideoEffects.dll: module not found", 43),
            "DLL LOAD FAILED: NVVIDEOEFFECTS.DLL"
        );
        assert_eq!(
            short_error(
                "NVIDIA VFG requires compute capability 7.5+ (Turing/RTX or newer); found 6.1",
                43
            ),
            "SM 6.1 UNSUPPORTED (NEEDS 7.5+)"
        );

        clear_last_error();
        assert_eq!(last_error(), None);
        assert_eq!(notice_with(true, true, None).len(), 1);
    }
}
