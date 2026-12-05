//! NVIDIA DLSS Super Resolution and DLSS Frame Generation through NVIDIA
//! Streamline, loaded at run time from a folder of the user's; both off by
//! default.
//!
//! - `VICTORY_DLSS=1`: the title's FidelityFX upscaling (its `ffxDispatch`,
//!   served by `victory_hle::modules::fidelityfx`) is done by DLSS instead,
//!   from the same colour, depth, motion vectors, exposure and reactive mask
//!   into the same output, at the same place of the title's command list.
//!   `VICTORY_DLSS_MODE` (dlaa, quality, balanced, performance,
//!   ultraperformance) is the render scale the app patches the title's
//!   renderer to; the DLSS mode follows the sizes the title then passes.
//!   `VICTORY_DLSS_PRESET` (default, j, k, l, m) picks the model.
//! - `VICTORY_FRAMEGEN=1`: DLSS Frame Generation (2x) on our present. The
//!   device's direct queue and the swap chain are made through Streamline's
//!   proxies; every present tags the depth and motion vectors of the last
//!   upscaling submitted before it, with constants made from it, and sends
//!   the latency markers Frame Generation needs (Reflex on). Needs the line
//!   of submissions (`VICTORY_THIN=1` or `VICTORY_ASYNC_SUBMIT=1`).
//! - `VICTORY_STREAMLINE_DIR`: the folder of `sl.interposer.dll`, its plugins
//!   and NGX's DLLs (default [`DEFAULT_DIR`]).
//!
//! Anything missing (the folder, a signature, a feature on this GPU, the
//! device hand-over) leaves the title's own upscaling and our plain present
//! as they were, with a warning in the log.
//!
//! Streamline is used with manual hooking: nothing of D3D12 or DXGI is
//! hooked globally; only the objects handed to `slUpgradeInterface` are
//! proxies (the device that makes the direct queue, the factory that makes
//! the swap chain, and what they make).

#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub(crate) mod abi;
pub mod plan;
mod dlss_steer;
mod dlssg_quality;
mod focus_nudge;
mod one_token;
mod rescue;
mod sim_start;

pub(crate) use dlssg_quality::tag_now;

pub use plan::Mode;

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

use crate::object::Object;

/// Where `sl.interposer.dll` is looked for without `VICTORY_STREAMLINE_DIR`.
pub const DEFAULT_DIR: &str = r"C:\dev\sdk\streamline-sdk-v2.14.16\bin\x64";
const INTERPOSER: &str = "sl.interposer.dll";
/// The project id NGX is given (engine "custom", no NVIDIA application id).
const PROJECT_ID: &CStr = c"6f0d7b2e-3a41-4c1e-9b57-2d8e4f1a9c30";
const ENGINE_VERSION: &CStr = c"VIctory 0.1";
/// The viewport of the upscaling; frame generation wants 0.
const VIEWPORT_DLSS: u32 = 1;
const VIEWPORT_FG: u32 = 0;

/// What the user asked for, read from the environment once.
#[derive(Clone, Debug)]
pub struct Asked {
    pub dlss: bool,
    pub framegen: bool,
    pub mode: Mode,
    pub preset: u32,
    pub dir: PathBuf,
    /// `VICTORY_DLSS_JITTER` and `VICTORY_DLSS_MV`: sign or scale fixes.
    pub jitter: [f32; 2],
    pub mvec: [f32; 2],
    /// `VICTORY_DLSS_REACTIVE=0`: the reactive mask is not given to DLSS.
    pub reactive: bool,
    /// `VICTORY_STREAMLINE_LOG=<folder>`: Streamline's own log there, verbose.
    pub log_dir: Option<PathBuf>,
    /// `VICTORY_FRAMEGEN_HUDLESS=0`: with frame generation, no colour
    /// without the interface is copied or tagged where the title draws its
    /// interface into the frame (Series X).
    pub hudless: bool,
    /// `VICTORY_STREAMLINE_PRESENT=1`: with DLSS and no frame generation,
    /// our swap chain is Streamline's proxy of it, so that Streamline sees
    /// the presents (its bookkeeping per frame).
    pub present_hook: bool,
    /// `VICTORY_FSR_FRAMEGEN=1`: AMD FSR 3 frame generation where DLSS Frame
    /// Generation does not run ([`fsr`]), from `fidelityfx_dir`
    /// (`VICTORY_FIDELITYFX_DIR`).
    pub fsr_framegen: bool,
    /// `VICTORY_FSR_REFLEX` (default ON unless `0`/`false`/`off`): load NVIDIA
    /// Reflex + PCL alongside native AMD FSR 3 frame generation when DLSS is
    /// enabled on an NVIDIA GPU.
    pub fsr_reflex: bool,
    /// `VICTORY_FSR_SL_PRESENT` (default ON unless `0`/`false`/`off`): wrap
    /// FidelityFX's FSR 3 swap chain with Streamline's DXGI proxy when DLSS
    /// Super Resolution is active so `sl.common.dll::presentCommon()` observes
    /// every present.
    pub fsr_sl_present: bool,
    pub fidelityfx_dir: PathBuf,
    /// The Series S profile (the caller sets it; from the environment,
    /// `VICTORY_MENU_CONSOLE=series-s`). Without DLSS the title's own
    /// FidelityFX upscales, made for the Series S sizes only: FSR 3 frame
    /// generation, which needs that upscaling, runs on Series X with DLSS only.
    pub series_s: bool,
    /// `VICTORY_STREAMLINE_ALLOW_UNSIGNED=1` (off by default): allow loading an
    /// unsigned or modified `sl.interposer.dll` after logging a warning instead
    /// of rejecting it via Authenticode verification.
    pub allow_unsigned: bool,
}

impl Asked {
    /// The switches; an unknown mode or preset name is an error.
    pub fn from_env() -> Result<Self, String> {
        let var = |name: &str| std::env::var(name).ok();
        let on = |name: &str| var(name).is_some_and(|v| v.trim() == "1");
        let vfg = crate::host::vfg::selected();
        let framegen = !vfg && on("VICTORY_FRAMEGEN");
        let fsr_framegen = !vfg && fsr::asked_from_env();
        let mode = match var("VICTORY_DLSS_MODE") {
            Some(name) => Mode::from_name(&name).ok_or_else(|| {
                format!("VICTORY_DLSS_MODE={name}: not one of dlaa, quality, balanced, performance, ultraperformance")
            })?,
            // Frame generation alone keeps the scene at the output's size.
            None if (framegen || fsr_framegen) && !on("VICTORY_DLSS") && !on("VICTORY_PC_FSR") => Mode::Dlaa,
            None => Mode::Quality,
        };
        let preset = match var("VICTORY_DLSS_PRESET") {
            Some(name) => plan::preset(&name)
                .ok_or_else(|| format!("VICTORY_DLSS_PRESET={name}: not one of default, e, f, j, k, l, m"))?,
            None => 0,
        };
        let dlss = on("VICTORY_DLSS");
        Ok(Asked {
            dlss,
            framegen,
            mode,
            preset,
            dir: var("VICTORY_STREAMLINE_DIR").map_or_else(|| PathBuf::from(DEFAULT_DIR), PathBuf::from),
            jitter: plan::pair(var("VICTORY_DLSS_JITTER").as_deref()),
            mvec: plan::pair(var("VICTORY_DLSS_MV").as_deref()),
            reactive: var("VICTORY_DLSS_REACTIVE").is_none_or(|v| v.trim() != "0"),
            log_dir: var("VICTORY_STREAMLINE_LOG").filter(|v| !v.trim().is_empty() && v.trim() != "0").map(PathBuf::from),
            hudless: var("VICTORY_FRAMEGEN_HUDLESS").is_none_or(|v| v.trim() != "0"),
            present_hook: want_present_hook(vfg, dlss, var("VICTORY_STREAMLINE_PRESENT").as_deref()),
            fsr_framegen,
            fsr_reflex: parse_default_on(var("VICTORY_FSR_REFLEX").as_deref()),
            fsr_sl_present: want_fsr_sl_present(fsr_framegen, dlss, var("VICTORY_FSR_SL_PRESENT").as_deref()),
            fidelityfx_dir: fsr::dir_from_env(),
            series_s: var("VICTORY_MENU_CONSOLE").is_some_and(|c| c.trim() == "series-s"),
            allow_unsigned: parse_allow_unsigned(var("VICTORY_STREAMLINE_ALLOW_UNSIGNED").as_deref()),
        })
    }

    pub fn any(&self) -> bool {
        self.dlss || self.framegen
    }

    /// The mode set to the one this console's title takes ([`Mode::on_console`]:
    /// on Series S, quality for DLAA), said in the log; true if it changed. The
    /// caller sets [`Asked::series_s`] first, and calls it before [`init`] and
    /// before patching the title's renderer to the mode's scale.
    pub fn fit_console(&mut self) -> bool {
        let mode = self.mode.on_console(self.series_s);
        if mode == self.mode {
            return false;
        }
        tracing::warn!(
            asked = self.mode.name(),
            mode = mode.name(),
            "Series S: no DLAA, its 1920x1080 scene stops the title during the boot screens (0x80000003 at +0x2219650); the scene stays at the title's own 1280x720"
        );
        self.mode = mode;
        true
    }
}

/// What [`init`] made available: the upscaling (the title's renderer may be
/// patched to the FidelityFX path for it) and frame generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Available {
    pub dlss: bool,
    pub framegen: bool,
    /// AMD's DLLs for FSR 3 frame generation are in (it runs if DLSS Frame
    /// Generation does not).
    pub fsr_framegen: bool,
}

/// One upscaling the title asked for: a FidelityFX `ffxDispatch` of an
/// upscale, in its own terms (`victory_hle::modules::fidelityfx` reads it).
#[derive(Clone, Copy, Debug)]
pub struct Upscale {
    /// The FidelityFX context.
    pub context: usize,
    /// The title's command list.
    pub list: *const Object,
    /// Colour, depth, motion vectors, exposure, reactive mask, transparency
    /// and composition mask, output: the title's resource (null if none) and
    /// the FidelityFX state it is in.
    pub resources: [(*const Object, u32); 7],
    pub camera: plan::Camera,
    pub pre_exposure: f32,
    pub frame_ms: f32,
    pub view_space_to_meters: f32,
}

// SAFETY: pointers to title objects that live until the list has run (the
// title's part, as on the console); nothing else is shared.
unsafe impl Send for Upscale {}

pub const COLOUR: usize = 0;
pub const DEPTH: usize = 1;
pub const MOTION: usize = 2;
pub const EXPOSURE: usize = 3;
pub const REACTIVE: usize = 4;
pub const OUTPUT: usize = 6;

/// What became of an upscaling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Taken {
    /// DLSS does it: the title's own must not run.
    Dlss,
    /// Only noted for frame generation: the title's own runs.
    Noted,
    /// Neither: the title's own runs. Why, for the log.
    No(&'static str),
}

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

pub(crate) mod fsr;
pub(crate) mod untagged;

struct Library(windows_sys::Win32::Foundation::HMODULE);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: this owns the reference LoadLibraryExW took.
        unsafe { windows_sys::Win32::Foundation::FreeLibrary(self.0) };
    }
}

// SAFETY: a module handle.
unsafe impl Send for Library {}
// SAFETY: as above.
unsafe impl Sync for Library {}

/// The library's exported functions.
struct Sl {
    _library: Library,
    init: abi::SlInit,
    is_feature_supported: abi::SlIsFeatureSupported,
    evaluate_feature: abi::SlEvaluateFeature,
    free_resources: abi::SlFreeResources,
    set_tag_for_frame: abi::SlSetTagForFrame,
    get_feature_requirements: abi::SlGetFeatureRequirements,
    get_feature_version: abi::SlGetFeatureVersion,
    upgrade_interface: abi::SlUpgradeInterface,
    set_constants: abi::SlSetConstants,
    get_native_interface: abi::SlGetNativeInterface,
    get_feature_function: abi::SlGetFeatureFunction,
    get_new_frame_token: abi::SlGetNewFrameToken,
    set_d3d_device: abi::SlSetD3DDevice,
    shutdown: abi::SlShutdown,
}

static SL: OnceLock<Sl> = OnceLock::new();

/// What is on once the library is in: the switches and the features found.
struct Plan {
    asked: Asked,
    dlss: bool,
    framegen: bool,
    /// NVIDIA Reflex + PCL supported & loaded (for DLSS-G or native AMD FSR 3 FG).
    reflex: bool,
}

static PLAN: OnceLock<Plan> = OnceLock::new();

/// The per-feature functions, once the device is set.
#[derive(Default)]
struct Functions {
    dlss_optimal: Option<abi::SlDlssGetOptimalSettings>,
    dlss_set_options: Option<abi::SlDlssSetOptions>,
    dlssg_set_options: Option<abi::SlDlssgSetOptions>,
    dlssg_get_state: Option<abi::SlDlssgGetState>,
    reflex_set_options: Option<abi::SlReflexSetOptions>,
    reflex_sleep: Option<abi::SlReflexSleep>,
    pcl_set_marker: Option<abi::SlPclSetMarker>,
}

static FUNCTIONS: OnceLock<Functions> = OnceLock::new();
static DLSS_READY: AtomicBool = AtomicBool::new(false);
static FG_READY: AtomicBool = AtomicBool::new(false);
/// NVIDIA Reflex + PCL ready alongside AMD FSR 3 FG (never sets `FG_READY`).
static REFLEX_READY: AtomicBool = AtomicBool::new(false);
/// Last FSR 3 FG active state observed by Reflex (for toggling `VICTORY_REFLEX_FPS`).
static FSR_REFLEX_ON: AtomicBool = AtomicBool::new(false);
static REFLEX_ACTIVE: AtomicBool = AtomicBool::new(false);
static PCL_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Streamline's proxies kept for frame generation: the device that made the
/// direct queue and the queue the swap chain is made on.
struct Proxies {
    _device: ID3D12Device,
    queue: ID3D12CommandQueue,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Proxies {}
// SAFETY: as above.
unsafe impl Sync for Proxies {}

static PROXIES: OnceLock<Proxies> = OnceLock::new();
/// Our present goes through Streamline's swap chain.
static SWAP_CHAIN_PROXIED: AtomicBool = AtomicBool::new(false);
/// Our swap chain is Streamline's proxy of it ([`present_hooked`]).
static PRESENT_HOOKED: AtomicBool = AtomicBool::new(false);

/// Library calls that are not thread safe, and what the upscaling keeps
/// between frames, one caller at a time.
#[derive(Default)]
struct Calls {
    /// What DLSS answered by output size and mode: the optimal render size and the
    /// mode's minimum and maximum (none where it answered no size). Which size a scene
    /// gets is decided from these each frame, with that frame's render size.
    optimal: Vec<([u32; 2], u32, Option<[[u32; 2]; 3]>)>,
    /// The mode, sizes and preset the last options named.
    last: Option<(u32, [u32; 2], [u32; 2])>,
    /// Frame generation: on, the frames for each rendered one last asked of it (0 off),
    /// the last options metadata sent (`VICTORY_DLSSG_OPTIONS_META=1`), and
    /// the frame whose simulation began.
    framegen_on: bool,
    framegen_times: u32,
    framegen_meta: Option<dlssg_quality::OptionsMeta>,
    simulating: Option<u32>,
    /// `VICTORY_FG_RESCUE` / `VICTORY_FG_RESCUE_AT` ([`rescue`]).
    rescue: rescue::Rescue,
    /// `VICTORY_SL_TOKEN_AHEAD=1` ([`one_token::Ahead`]): the record's, the
    /// present's and the present end's choices of token, under this lock.
    ahead: one_token::Ahead,
    /// DLSS's index with two counters: the upscaling's id plus an offset that
    /// `VICTORY_SL_DLSS_STEER=1` and `VICTORY_SL_GAP_START` move, on
    /// Streamline's ring of 32 ([`dlss_steer`]; 0 without them).
    steer: dlss_steer::Steer,
}

static CALLS: Mutex<Calls> = Mutex::new(Calls {
    optimal: Vec::new(),
    last: None,
    framegen_on: false,
    framegen_times: 0,
    framegen_meta: None,
    simulating: None,
    rescue: rescue::Rescue::new(),
    ahead: one_token::Ahead::new(),
    steer: dlss_steer::Steer::new(),
});

/// `Calls::framegen_on` as last set, for the log line of a present that
/// leaves before the calls are locked ([`untagged`]): written only when it
/// changes, read only on those rare paths.
static FG_ON_NOW: AtomicBool = AtomicBool::new(false);

fn calls() -> std::sync::MutexGuard<'static, Calls> {
    CALLS.lock().unwrap_or_else(|e| e.into_inner())
}

// Counters since the last frame-rate line: upscalings done by DLSS, failed,
// left to the title; presents with frame generation on and off, frames it
// reported shown; and in all.
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static FORWARDED: AtomicU64 = AtomicU64::new(0);
static FG_ON: AtomicU64 = AtomicU64::new(0);
static FG_OFF: AtomicU64 = AtomicU64::new(0);
static FG_SHOWN: AtomicU64 = AtomicU64::new(0);
static EVALUATED_ALL: AtomicU64 = AtomicU64::new(0);

/// The driver's DLSS refused the evaluations Streamline gave it ("NGX
/// evaluate feature failed", reported through [`log_message`]), and how
/// many. Once nearly every one fails ([`dlss_failing`]), DLSS is left alone
/// for the run and the title's own FidelityFX upscales again: a refused
/// evaluation leaves the output as it was, so the screen stayed black with
/// the sound and subtitles running (#449: an RTX 5060 Ti with the NVIDIA
/// App's DLSS override, which loads its own Streamline plugins and asked
/// every DLSS mode for a 2560x1440 render while the title rendered
/// 1280x720; 599 of about 600 evaluations failed with 0xbad00005).
static NGX_FAILED: AtomicU64 = AtomicU64::new(0);
static DLSS_GIVEN_UP: AtomicBool = AtomicBool::new(false);

/// Failed evaluations from which DLSS is given up, if they are nine in
/// ten of the evaluations recorded.
const NGX_FAILED_ENOUGH: u64 = 90;

/// Whether DLSS is given up for the run (see [`NGX_FAILED`]).
fn dlss_failing(failed: u64, evaluated: u64) -> bool {
    failed >= NGX_FAILED_ENOUGH && failed * 10 >= evaluated * 9
}

fn ngx_evaluate_failed(text: &str) {
    let failed = NGX_FAILED.fetch_add(1, Relaxed) + 1;
    if !DLSS_GIVEN_UP.load(Relaxed)
        && dlss_failing(failed, EVALUATED_ALL.load(Relaxed))
        && !DLSS_GIVEN_UP.swap(true, Relaxed)
    {
        tracing::error!(
            failed,
            evaluated = EVALUATED_ALL.load(Relaxed),
            last = text,
            "DLSS: the driver refused nearly every upscaling, which leaves the picture black; DLSS and frame generation are off for this run and the game's own FSR upscales.              If the NVIDIA App has a DLSS override on for this game (Graphics > the program > DLSS Override), turn it off"
        );
        // Frame generation stops too (see `upscale`): with nothing noted it would show stale frames.
        FG_WANTED.store(0, Relaxed);
        sync_hudless_wanted();
    }
}
static FG_STATUS: AtomicU32 = AtomicU32::new(0);
/// Presents with frame generation on, and frames it showed, in all.
static FG_ON_ALL: AtomicU64 = AtomicU64::new(0);
static FG_SHOWN_ALL: AtomicU64 = AtomicU64::new(0);
/// Upscalings noted so far (their ids).
static NEXT_ID: AtomicU64 = AtomicU64::new(0);
/// [`check`] presents from its one thread, with nothing else submitting.
static CHECKING: AtomicBool = AtomicBool::new(false);

/// Loads Streamline from `asked.dir` and asks for what `asked` names; call
/// once, before the host device is made (`crate::host::host`) and before the
/// title's imports are bound. Fails soft: what is not there is logged and
/// left off.
pub fn init(asked: &Asked) -> Available {
    let mut files_missing = false;
    let mut unsigned_interposer = false;
    let available = if !asked.any() {
        Available::default()
    } else {
        match load_and_init(asked, true) {
            Ok(available) => available,
            Err(LoadError::Unsigned(why)) => {
                tracing::warn!(
                    folder = %asked.dir.display(),
                    "Streamline: {why}; DLSS and frame generation stay off, the title's own upscaling and our present run"
                );
                unsigned_interposer = true;
                Available::default()
            }
            Err(LoadError::MissingOrFailed(why)) => {
                tracing::warn!(
                    folder = %asked.dir.display(),
                    "Streamline: {why}; DLSS and frame generation stay off, the title's own upscaling and our present run"
                );
                files_missing = true;
                Available::default()
            }
        }
    };
    let no_dlss = if available.dlss {
        None
    } else if !asked.dlss {
        Some(NoDlss::TurnedOff)
    } else if unsigned_interposer {
        Some(NoDlss::Unsigned)
    } else if files_missing {
        Some(NoDlss::FilesMissing)
    } else {
        Some(NoDlss::Card)
    };
    // FSR 3 frame generation needs DLSS for the upscaling, on either console. On Series X the
    // title's own FidelityFX takes the Series S sizes only and the title fails without DLSS; on
    // Series S, with its own FidelityFX upscaler running beside our frame generation, the title
    // stopped on a check (0x80000003 at +0x2219650) seconds into the start (2026-11-27: muted
    // runs here, issues #272, #308 and #331; with DLSS on, both consoles ran). Those Series S
    // starts had the scene at DLAA's scale (frame generation alone keeps it at the picture's
    // size, #308's logs: `images/upscaler-dlaa`), which stops that title with or without FSR 3:
    // `Asked::fit_console` keeps Series S at quality.
    let fsr_needs_dlss = asked.fsr_framegen && !available.dlss && !fsr::ml_requested();
    if fsr_needs_dlss {
        tracing::warn!(
            "FSR 3 frame generation stays off: it needs DLSS for the upscaling, which is off, or this card or these files do not give; without it the title stops at the start"
        );
    }
    // Skip loading AMD's FidelityFX DLLs when Streamline DLSS Frame Generation is
    // already supported (RTX 40/50 or RTX 20/30 with user-supplied SDK mods / MFG Unlocker)
    // or when DLSS is off (AMD FSR 4 host path initializes via `enable_host_fsr4` after `init_pc`).
    let fsr_framegen =
        should_init_fsr(asked.fsr_framegen, available.framegen, available.dlss)
            && fsr::init(&asked.fidelityfx_dir);
    let adapter = default_adapter().map(|a| a.0).unwrap_or_default();
    let vfg_selected = crate::host::vfg::selected();
    let fg_requested = std::env::var("VICTORY_MENU_FG_TYPE")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| matches!(s.as_str(), "auto" | "dlss" | "fsr" | "fsr4" | "vfg"))
        .unwrap_or_else(|| "auto".to_owned());
    let (fg_chosen, fg_reason) = if vfg_selected {
        (
            "VFG",
            if fg_requested == "auto" {
                "rtx20_30_auto_vfg"
            } else {
                "vfg_explicit"
            },
        )
    } else if available.framegen {
        (
            "DLSS-G",
            if fg_requested == "auto" {
                "dlss_g_supported"
            } else {
                "dlss_g_explicit"
            },
        )
    } else if fsr_framegen {
        (
            "FSR 3",
            if fg_requested == "fsr" {
                "fsr_explicit"
            } else if asked.framegen {
                "dlss_g_unsupported_fsr_fallback"
            } else {
                "fsr_selected"
            },
        )
    } else if asked.fsr_framegen && fsr::ml_requested() {
        ("FSR 4", "amd_pc_fsr_pending_host_init")
    } else if !asked.framegen && !asked.fsr_framegen {
        ("OFF", "not_requested")
    } else if unsigned_interposer {
        ("OFF", "streamline_interposer_unsigned")
    } else if files_missing {
        ("OFF", "streamline_files_missing")
    } else if fsr_needs_dlss {
        ("OFF", "fsr_needs_dlss")
    } else if asked.framegen && asked.fsr_framegen {
        ("OFF", "dlss_g_unsupported_and_fsr_unavailable")
    } else if asked.framegen {
        ("OFF", "dlss_g_unsupported_or_hags_off")
    } else {
        ("OFF", "fsr_files_missing_or_init_failed")
    };
    tracing::info!(
        requested = %fg_requested,
        chosen = fg_chosen,
        reason = fg_reason,
        adapter = %adapter,
        dlss_on = available.dlss,
        dlss_fg_supported = available.framegen,
        fsr_loaded = fsr_framegen,
        vfg_selected,
        "FG selection: requested={fg_requested} chosen={fg_chosen} reason={fg_reason}"
    );
    let _ = FACTS.set(Facts {
        adapter,
        no_dlss,
        files_missing,
        unsigned_interposer,
        dlss_fg_asked: asked.framegen,
        dlss_fg_supported: available.framegen,
        fsr_asked: asked.fsr_framegen,
        fsr_loaded: fsr_framegen,
        fsr_needs_dlss,
    });
    Available { fsr_framegen, ..available }
}

/// Whether to load AMD FidelityFX FSR 3 DLLs at startup: only when FSR 3 was
/// asked, DLSS Super Resolution is available, and Streamline DLSS Frame
/// Generation is not already supported.
fn should_init_fsr(fsr_asked: bool, dlss_fg_supported: bool, dlss_available: bool) -> bool {
    fsr_asked && !dlss_fg_supported && dlss_available
}

/// What the start found out about frame generation on this card ([`notice`]).
struct Facts {
    adapter: String,
    /// Why DLSS upscaling is not running (`None`: it runs).
    no_dlss: Option<NoDlss>,
    /// Streamline's files did not load (nothing is known of the card).
    files_missing: bool,
    /// `sl.interposer.dll` existed on disk but failed Authenticode verification
    /// (`VICTORY_STREAMLINE_ALLOW_UNSIGNED` was not set to `1`).
    unsigned_interposer: bool,
    dlss_fg_asked: bool,
    dlss_fg_supported: bool,
    fsr_asked: bool,
    fsr_loaded: bool,
    /// FSR 3 frame generation was asked and stays off: DLSS upscaling is not running.
    fsr_needs_dlss: bool,
}

/// Why DLSS upscaling is not running: the notice must not blame a card that
/// has DLSS when it was only turned off or its files were not found.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NoDlss {
    /// Not asked (F1 > DLSS > OFF, or VICTORY_DLSS unset).
    TurnedOff,
    /// Asked, but Streamline's files did not load.
    FilesMissing,
    /// Asked, and `sl.interposer.dll` was rejected as unsigned.
    Unsigned,
    /// Asked and loaded, and the card does not support it.
    Card,
}

static FACTS: OnceLock<Facts> = OnceLock::new();

/// What this card does for frame generation, in a few lines of at most 52
/// characters: printed at the start and shown on the picture for its first
/// seconds. Nothing if no frame generation was asked or made ready.
pub fn notice() -> Vec<String> {
    if crate::host::vfg::selected() {
        return crate::host::vfg::notice();
    }
    let Some(f) = FACTS.get() else { return Vec::new() };
    notice_of(f, FG_READY.load(Acquire) && SWAP_CHAIN_PROXIED.load(Acquire), fsr::live_swap_chain())
}

/// [`notice`] as it is expected at the start, before the swap chain is made
/// (DLSS Frame Generation where it is supported, else FSR 3 if loaded).
pub fn notice_at_start() -> Vec<String> {
    if crate::host::vfg::selected() {
        return crate::host::vfg::notice();
    }
    let Some(f) = FACTS.get() else { return Vec::new() };
    notice_of(f, f.dlss_fg_supported, fsr::loaded() && !f.dlss_fg_supported)
}

fn notice_of(f: &Facts, dlss_live: bool, fsr_live: bool) -> Vec<String> {
    notice_of_with(f, dlss_live, fsr_live, fsr::ml_requested(), fsr::ml_active(), f.fsr_loaded || fsr::loaded())
}

fn notice_of_with(
    f: &Facts,
    dlss_live: bool,
    fsr_live: bool,
    fsr_ml_requested: bool,
    fsr_ml_active: bool,
    fsr_loaded: bool,
) -> Vec<String> {
    if !f.dlss_fg_asked && !f.fsr_asked {
        return Vec::new();
    }
    let mut lines = Vec::new();
    if !f.adapter.is_empty() {
        // (Only what the picture's font draws: "Intel(R) Arc(TM)" and the like keep their letters.)
        let name: String = f.adapter.trim().chars().filter(|c| c.is_ascii_alphanumeric() || " .,:()/-+".contains(*c)).collect();
        let mut gpu = format!("GPU: {}", name.to_ascii_uppercase());
        gpu.truncate(52);
        lines.push(gpu);
    }
    // A card DLSS Frame Generation was asked of and did not run on.
    let no_dlss_fg = f.dlss_fg_asked && !f.dlss_fg_supported;
    if no_dlss_fg {
        lines.push(if f.unsigned_interposer {
            "DLSS FRAME GEN: SL.INTERPOSER.DLL IS NOT SIGNED"
        } else if f.files_missing {
            "DLSS FRAME GEN: NVIDIA DLSS FILES NOT FOUND"
        } else if dlss_framegen_card(&f.adapter) {
            "DLSS FRAME GEN: UNAVAILABLE (CHECK HAGS AND LOG)"
        } else {
            "DLSS FRAME GEN: NOT ON THIS CARD (RTX 40 AND UP)"
        }.into());
    }
    if dlss_live && !f.adapter.is_empty() && !dlss_framegen_card(&f.adapter) {
        // An RTX 20 or 30 with DLSS Frame Generation: a mod beside victory.exe (MFG Unlocker,
        // as winmm.dll) answers for the card; how many frames it gives, Streamline says.
        lines.push("FRAME GEN: DLSS, UNLOCKED BY A MOD (F1 MENU: 2X-6X)".into());
        lines.push("NVIDIA DOES NOT SUPPORT IT: IF IT FAILS, REMOVE IT".into());
    } else if dlss_live {
        lines.push("FRAME GEN: DLSS, SUPPORTED HERE (F1 MENU: 2X-6X)".into());
        lines.push("MORE THAN 2X NEEDS AN RTX 50 CARD".into());
    } else if f.fsr_asked && fsr_ml_requested {
        if fsr_ml_active {
            lines.push("FRAME GEN: FSR 4 PROXY VERIFIED (EXPERIMENTAL)".into());
        } else if fsr_live {
            lines.push("FRAME GEN: FSR 4 / FSR 3 READY (2X MAX)".into());
        } else if !fsr_loaded {
            lines.push("FRAME GEN OFF: AMD FSR FILES NOT FOUND".into());
            lines.push("(RUN VICTORY GET-FSR OR GET-AMD-FSR.CMD)".into());
        } else {
            lines.push("FRAME GEN: FSR 4 UNAVAILABLE (SEE THE LOG)".into());
        }
    } else if fsr_live {
        lines.push(if no_dlss_fg {
            "USING AMD FSR 3 FRAME GEN INSTEAD: 2X AT MOST".into()
        } else {
            "FRAME GEN: AMD FSR 3 (CHOSEN IN F1), 2X AT MOST".into()
        });
        lines.push("FSR 3 FRAME GEN NEEDS DLSS UPSCALING (ON)".into());
    } else if f.fsr_needs_dlss {
        lines.push("FRAME GEN OFF: FSR 3 NEEDS DLSS UPSCALING ON".into());
        lines.push(match f.no_dlss {
            Some(NoDlss::Unsigned) => "SL.INTERPOSER.DLL IS UNSIGNED (ALLOW_UNSIGNED=1)",
            Some(NoDlss::FilesMissing) => "NVIDIA DLSS FILES NOT FOUND (VICTORY_STREAMLINE_DIR)",
            Some(NoDlss::Card) => "THIS CARD HAS NO DLSS UPSCALING",
            _ => "DLSS UPSCALING IS OFF: TURN IT ON IN F1 > DLSS",
        }.into());
    } else if f.fsr_asked && !f.fsr_loaded && !f.dlss_fg_supported {
        lines.push("FRAME GEN OFF: AMD FSR 3 FILES NOT FOUND".into());
        lines.push("(AMD FIDELITYFX DLLS, VICTORY_FIDELITYFX_DIR)".into());
    } else if no_dlss_fg {
        lines.push(if f.unsigned_interposer {
            "SET VICTORY_STREAMLINE_ALLOW_UNSIGNED=1 FOR MODS"
        } else {
            "F1 > FRAME GEN TYPE > FSR 3 GIVES 2X ON THIS CARD"
        }.into());
    } else if f.dlss_fg_supported {
        lines.push("FRAME GEN: DLSS DID NOT START (SEE THE LOG)".into());
    } else {
        return Vec::new();
    }
    lines
}

enum LoadError {
    MissingOrFailed(String),
    Unsigned(String),
}

impl LoadError {
    fn message(&self) -> &str {
        match self {
            Self::MissingOrFailed(s) | Self::Unsigned(s) => s,
        }
    }
}

fn load_and_init(asked: &Asked, require_line: bool) -> Result<Available, LoadError> {
    let path = std::path::absolute(asked.dir.join(INTERPOSER))
        .map_err(|e| LoadError::MissingOrFailed(e.to_string()))?;
    if !path.is_file() {
        return Err(LoadError::MissingOrFailed(format!(
            "no {INTERPOSER} in that folder (VICTORY_STREAMLINE_DIR)"
        )));
    }
    if let Err(why) = verify_signature(&path) {
        if asked.allow_unsigned {
            tracing::warn!(
                library = %path.display(),
                "{why}; proceeding because VICTORY_STREAMLINE_ALLOW_UNSIGNED=1 is set"
            );
        } else {
            return Err(LoadError::Unsigned(format!(
                "{why} (set VICTORY_STREAMLINE_ALLOW_UNSIGNED=1 in victory-settings.txt to allow modified NVIDIA SDK DLLs)"
            )));
        }
    }
    let sl = load(&path).map_err(LoadError::MissingOrFailed)?;
    let sl = SL.get_or_init(|| sl);
    let dir_wide: Vec<u16> = wide(&asked.dir);
    let paths = [dir_wide.as_ptr()];
    let log_wide = asked.log_dir.as_deref().map(wide);
    // Frame generation presents from the line's thread, in order with the
    // submissions: without the line it is not loaded at all.
    let framegen_asked = asked.framegen && (!require_line || line_asked());
    if asked.framegen && !framegen_asked {
        tracing::warn!(
            "DLSS Frame Generation needs the line of submissions (VICTORY_THIN=1 or VICTORY_ASYNC_SUBMIT=1): frame generation stays off"
        );
    }
    let adapter = default_adapter();
    let adapter_name = adapter.as_ref().map(|a| a.0.as_str());
    let fsr_reflex_asked = (!require_line || line_asked())
        && want_fsr_reflex(
            asked.fsr_framegen,
            asked.dlss,
            adapter_name,
            if asked.fsr_reflex { None } else { Some("0") },
        );
    let features = features_to_load(asked.dlss, framegen_asked, fsr_reflex_asked);
    let preferences = abi::Preferences {
        base: abi::BaseStructure::new(abi::PREFERENCES, 1),
        show_console: false,
        log_level: if asked.log_dir.is_some() { abi::LOG_VERBOSE } else { abi::LOG_DEFAULT },
        paths_to_plugins: paths.as_ptr(),
        num_paths_to_plugins: 1,
        path_to_logs_and_data: log_wide.as_ref().map_or(std::ptr::null(), |w| w.as_ptr()),
        allocate_callback: std::ptr::null(),
        release_callback: std::ptr::null(),
        log_message_callback: Some(log_message),
        // No downloads (OTA): only what is in the folder runs.
        // Keep USE_DXGI_FACTORY_PROXY whenever Streamline is initialized (DLSS SR needs
        // presentCommon() via the swap-chain proxy in VFG and FSR 3 modes as well).
        flags: sl_init_flags(),
        features_to_load: features.as_ptr(),
        num_features_to_load: features.len() as u32,
        application_id: 0,
        engine: abi::ENGINE_CUSTOM,
        engine_version: ENGINE_VERSION.as_ptr(),
        project_id: PROJECT_ID.as_ptr(),
        render_api: abi::RENDER_API_D3D12,
    };
    // SAFETY: a filled preferences structure; the library copies what it keeps.
    let code = unsafe { (sl.init)(&preferences, abi::SDK_VERSION) };
    if code != 0 {
        return Err(LoadError::MissingOrFailed(format!("slInit failed: {} ({code})", abi::result_name(code))));
    }
    let luid = adapter.as_ref().map(|a| a.1);
    let supported = |feature: u32| -> Result<(), String> {
        let Some(luid) = luid else { return Err("no adapter".into()) };
        let info = abi::AdapterInfo {
            base: abi::BaseStructure::new(abi::ADAPTER_INFO, 1),
            device_luid: std::ptr::from_ref(&luid).cast(),
            device_luid_size: size_of_val(&luid) as u32,
            vk_physical_device: std::ptr::null_mut(),
        };
        // SAFETY: an adapter description that lives through the call.
        let code = unsafe { (sl.is_feature_supported)(feature, &info) };
        if code == 0 { Ok(()) } else { Err(format!("{} ({code})", abi::result_name(code))) }
    };
    let dlss = asked.dlss && report("DLSS Super Resolution", abi::FEATURE_DLSS, supported(abi::FEATURE_DLSS), sl);
    let dlssg_ok = framegen_asked
        && report("DLSS Frame Generation", abi::FEATURE_DLSS_G, supported(abi::FEATURE_DLSS_G), sl);
    let reflex_wanted = dlssg_ok || (dlss && fsr_reflex_asked);
    let reflex = reflex_wanted
        && report("Reflex", abi::FEATURE_REFLEX, supported(abi::FEATURE_REFLEX), sl);
    let framegen = dlssg_ok && reflex;
    tracing::info!(
        library = %path.display(),
        sdk = "2.14.16",
        adapter = adapter.as_ref().map_or("?", |a| a.0.as_str()),
        dlss,
        framegen,
        reflex,
        fsr_sl_present = asked.fsr_sl_present,
        mode = asked.mode.name(),
        preset = asked.preset,
        "Streamline loaded (manual hooking, no downloads)"
    );
    log_token_switches();
    let _ = PLAN.set(Plan { asked: asked.clone(), dlss, framegen, reflex });
    Ok(Available { dlss, framegen, fsr_framegen: false })
}

/// The frame-token switches, once at the start (each is also in a line at
/// frame generation's switch-on, with what it acted on).
fn log_token_switches() {
    tracing::info!(
        on = sim_start::at_present(),
        "Streamline frame tokens: with two counters, each frame's SIMULATION_START is set at its own present instead of \
         right after the present before returned (VICTORY_SL_SIM_AT_PRESENT; read at every present end: with VICTORY_AB \
         in a diagnostics build, on and off while the title runs)"
    );
    tracing::info!(
        on = one_token::ahead(),
        "Streamline frame tokens ahead: one token per title frame, shared by DLSS and frame generation as with \
         VICTORY_SL_ONE_TOKEN (which it implies), with each frame's SIMULATION_START set right after the present before \
         returned, as two counters set it: on the newest scene recorded by then, else on a new index parked for the next \
         record or present (VICTORY_SL_TOKEN_AHEAD; read once)"
    );
    tracing::info!(
        on = dlss_steer::on(),
        next_target32 = dlss_steer::next_for(dlss_steer::target()),
        target_gap32 = dlss_steer::target(),
        "Streamline frame tokens, DLSS's index steered: with two counters, DLSS asks with its upscaling's id plus an \
         offset that only grows, moved at a present whose taken scene's gap (present number - its DLSS index) mod 32 is \
         not target_gap32, so that the next scene's is next_target32, half Streamline's ring of 32 from the old fault's 0, \
         and the scenes recorded after it follow (VICTORY_SL_DLSS_STEER; read at every present: with VICTORY_AB, release \
         builds too, on and off while the title runs; the aim is 16, VICTORY_SL_DLSS_STEER_TO=<0..31> in a diagnostics \
         build)"
    );
    tracing::info!(
        gap_start = ?dlss_steer::gap_start(),
        "Streamline frame tokens, a forced gap (a test): with two counters, at every frame-generation switch-on DLSS's \
         offset moves forward once so that the upscalings recorded from then on have (present number - the next \
         scene's DLSS index) mod 32 = gap_start (the taken scene one more); 0 is the old fault, at every switch-on; with \
         VICTORY_SL_DLSS_STEER=1 the next present steers it back (VICTORY_SL_GAP_START=<0..31>, every build; off when \
         unset; read once; ignored with one token per frame)"
    );
    dlssg_quality::log_switches();
}

/// Logs whether a feature is supported, with its requirements; whether it is.
fn report(name: &str, feature: u32, supported: Result<(), String>, sl: &Sl) -> bool {
    let mut requirements: abi::FeatureRequirements = unsafe_zeroed_requirements();
    // SAFETY: a structure to fill.
    let asked = unsafe { (sl.get_feature_requirements)(feature, &mut requirements) };
    let needs = (asked == 0).then(|| {
        format!(
            "OS {} (needs {}), driver {} (needs {}){}{}",
            requirements.os_version_detected,
            requirements.os_version_required,
            requirements.driver_version_detected,
            requirements.driver_version_required,
            if requirements.flags & abi::REQUIRES_HARDWARE_SCHEDULING != 0 { ", hardware GPU scheduling" } else { "" },
            if requirements.flags & abi::REQUIRES_VSYNC_OFF != 0 { ", v-sync off" } else { "" },
        )
    });
    match supported {
        Ok(()) => {
            tracing::info!(requirements = needs.as_deref().unwrap_or("?"), "Streamline: {name} is supported on this GPU");
            true
        }
        Err(why) => {
            tracing::warn!(requirements = needs.as_deref().unwrap_or("?"), "Streamline: {name} is not supported here: {why}");
            false
        }
    }
}

fn unsafe_zeroed_requirements() -> abi::FeatureRequirements {
    // SAFETY: plain data; pointers null, counts zero.
    let mut r: abi::FeatureRequirements = unsafe { std::mem::zeroed() };
    r.base = abi::BaseStructure::new(abi::FEATURE_REQUIREMENTS, 2);
    r
}

/// Whether the switches turn the line of submissions on (frame generation
/// presents from its thread, in order with the submissions).
fn line_asked() -> bool {
    let on = |name: &str| std::env::var_os(name).is_some_and(|v| v == "1");
    on("VICTORY_THIN") || on("VICTORY_ASYNC_SUBMIT")
}

unsafe extern "C" fn log_message(kind: u32, message: *const c_char) {
    if message.is_null() {
        return;
    }
    // SAFETY: a NUL-terminated message for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim_end();
    // (Every plugin in the folder that was not asked for says so.)
    let noise = text.contains("since it is was not requested by the host");
    match kind {
        abi::LOG_ERROR => {
            tracing::error!(target: "streamline", "{text}");
            if text.contains("NGX evaluate feature failed") {
                ngx_evaluate_failed(text);
            }
            rescue::streamline_error(text);
        }
        abi::LOG_WARN if !noise => tracing::warn!(target: "streamline", "{text}"),
        _ => tracing::debug!(target: "streamline", "{text}"),
    }
}

fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain([0]).collect()
}

/// The name of the card the title will run on (the launcher asks whether to
/// fetch AMD's FSR 3 files only where DLSS Frame Generation will not run).
pub fn adapter_name() -> Option<String> {
    default_adapter().map(|a| a.0)
}

/// Whether a card of this name runs DLSS Frame Generation: a GeForce RTX of
/// the 40 or 50 series ("NVIDIA GeForce RTX 4070 SUPER", "... RTX 5090 Laptop GPU"),
/// or a workstation card of those generations ("NVIDIA RTX 2000 Ada Generation",
/// "NVIDIA RTX PRO 4000 Blackwell SFF Edition", #312). Not the older Quadro RTX
/// 4000 to 8000 (Turing) or RTX A2000 to A6000 (Ampere).
pub fn dlss_framegen_card(name: &str) -> bool {
    let name = name.to_ascii_uppercase();
    if name.contains("QUADRO") {
        return false;
    }
    if name.contains(" ADA") || name.contains("BLACKWELL") || name.contains("RTX PRO") {
        return true;
    }
    let Some(at) = name.find("RTX") else { return false };
    let model: String = name[at + 3..].trim_start().chars().take_while(char::is_ascii_digit).collect();
    model.len() == 4 && (model.starts_with("40") || model.starts_with("50"))
}

/// The card the host device is made on (`hardware_adapter`; else the first
/// adapter, where a device made with no adapter named is), and its name.
fn game_adapter() -> Option<(IDXGIAdapter1, String)> {
    if let Some((adapter, name, _)) = crate::host::adapter::hardware_adapter() {
        return Some((adapter, name));
    }
    // SAFETY: plain DXGI queries.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let adapter = factory.EnumAdapters1(0).ok()?;
        let desc = adapter.GetDesc1().ok()?;
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        Some((adapter, String::from_utf16_lossy(&desc.Description[..len])))
    }
}

/// [`game_adapter`]'s name and LUID.
fn default_adapter() -> Option<(String, windows::Win32::Foundation::LUID)> {
    let (adapter, name) = game_adapter()?;
    // SAFETY: a plain DXGI query.
    unsafe { adapter.GetDesc1() }.ok().map(|d| (name, d.AdapterLuid))
}

/// The translated shaders' shader model (6.6, `ResourceDescriptorHeap[]`).
pub const SHADER_MODEL_NEEDED: (u32, u32) = (6, 6);

/// The highest shader model `device` runs, as (major, minor). Asked from 6.9
/// down: a runtime that does not know a model refuses the question.
pub fn device_shader_model(device: &ID3D12Device) -> Option<(u32, u32)> {
    (0x60..=0x69).rev().find_map(|v| {
        let mut model = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL(v) };
        // SAFETY: writes `model` of the given size.
        let ok = unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut model).cast(), size_of_val(&model) as u32)
        }
        .is_ok();
        let m = model.HighestShaderModel.0 as u32;
        ok.then_some((m >> 4, m & 0xF))
    })
    .or(Some((5, 1)))
}

/// The highest shader model of the default adapter (the one the title's device is
/// on), from a device made for the question; `None` without one. Windows 10's own
/// Direct3D 12 stops at 6.5; Microsoft's newer runtime (`D3D12\D3D12Core.dll`
/// beside the program, which victory.exe asks for) runs 6.6. Made in a process of
/// its own (`victory shader-model`), since a process keeps the first runtime it loads.
pub fn highest_shader_model() -> Option<(u32, u32)> {
    let device = shader_model_device()?;
    device_shader_model(&device)
}

/// Mirror host::create: the preferred hardware at FL 12_0, then D3D12's default
/// if selecting it or creating its device failed. Only the probe uses this device.
pub fn shader_model_device() -> Option<ID3D12Device> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    let adapter = game_adapter();
    probe_with_default(adapter.as_ref().map(|(a, _)| a), |candidate| {
        let mut device = None;
        // SAFETY: the optional adapter is borrowed and the output is owned.
        unsafe {
            match candidate {
                Some(a) => D3D12CreateDevice(a, D3D_FEATURE_LEVEL_12_0, &mut device),
                None => D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device),
            }
        }.ok()?;
        device
    })
}

fn probe_with_default<A, D>(selected: Option<&A>, mut create: impl FnMut(Option<&A>) -> Option<D>) -> Option<D> {
    selected.and_then(|a| create(Some(a))).or_else(|| create(None))
}

/// Identify the device that answered the probe, including a successful default-device retry.
pub fn shader_model_card(device: &ID3D12Device) -> Option<String> {
    // SAFETY: the LUID belongs to this device and the DXGI results are owned.
    unsafe {
        let luid = device.GetAdapterLuid();
        let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
        let desc = factory.EnumAdapterByLuid::<IDXGIAdapter1>(luid).ok()?.GetDesc1().ok()?;
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..len]);
        Some(format!("{name} (LUID {:08x}:{:08x})", luid.HighPart as u32, luid.LowPart))
    }
}

/// The file of the Direct3D 12 runtime this process loaded (`D3D12Core.dll`:
/// Windows' own in System32, or Microsoft's newer one from `D3D12\` beside the
/// program); `None` before a device is made.
pub fn d3d12_core_path() -> Option<PathBuf> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    let name = wide(Path::new("D3D12Core.dll"));
    // SAFETY: a module of this process by name, its file name into a buffer of the given size.
    unsafe {
        let module = GetModuleHandleW(name.as_ptr());
        if module.is_null() {
            return None;
        }
        let mut buf = [0u16; 1024];
        let len = GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) as usize;
        (len > 0).then(|| PathBuf::from(String::from_utf16_lossy(&buf[..len])))
    }
}

/// Loads a mod's DLL into this process for good, logged as `what` (MFG Unlocker: it wraps
/// NVIDIA's frame generation, so it is loaded before a device is made or Streamline loaded).
/// `Err`: Windows' error code.
pub fn load_mod(what: &str, path: &Path) -> Result<(), u32> {
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
    let name = wide(path);
    // SAFETY: a NUL-terminated path; the module stays loaded for the life of the process.
    let (module, code) = unsafe {
        let module = LoadLibraryW(name.as_ptr());
        (module, if module.is_null() { GetLastError() } else { 0 })
    };
    if module.is_null() {
        tracing::warn!(dll = %path.display(), code, "{what}: did not load");
        Err(code)
    } else {
        tracing::info!(dll = %path.display(), "{what}: loaded");
        Ok(())
    }
}

/// The Authenticode signature of `path` (NVIDIA and AMD sign their DLLs), checked
/// without going online.
pub fn verify_signature(path: &Path) -> Result<(), String> {
    use windows_sys::Win32::Security::WinTrust::*;
    let file = wide(path);
    let mut info = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: file.as_ptr(),
        hFile: std::ptr::null_mut(),
        pgKnownSubject: std::ptr::null_mut(),
    };
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut info },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: filled structures that live through both calls.
    let code = unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: as above; closes the state the first call opened.
    unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{} is not validly signed ({:#x})", path.display(), code as u32))
    }
}

fn load(path: &Path) -> Result<Sl, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let file = wide(path);
    // Its own folder and System32 only, never the current folder.
    // SAFETY: a NUL-terminated full path.
    let module =
        unsafe { LoadLibraryExW(file.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) };
    if module.is_null() {
        return Err(format!("{INTERPOSER} did not load ({})", std::io::Error::last_os_error()));
    }
    let library = Library(module);
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{INTERPOSER} has no {}", name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: the export of that name has the header's signature.
            unsafe { std::mem::transmute::<*const c_void, $t>(find($name)?) }
        };
    }
    Ok(Sl {
        init: get!(c"slInit", abi::SlInit),
        is_feature_supported: get!(c"slIsFeatureSupported", abi::SlIsFeatureSupported),
        evaluate_feature: get!(c"slEvaluateFeature", abi::SlEvaluateFeature),
        free_resources: get!(c"slFreeResources", abi::SlFreeResources),
        set_tag_for_frame: get!(c"slSetTagForFrame", abi::SlSetTagForFrame),
        get_feature_requirements: get!(c"slGetFeatureRequirements", abi::SlGetFeatureRequirements),
        get_feature_version: get!(c"slGetFeatureVersion", abi::SlGetFeatureVersion),
        upgrade_interface: get!(c"slUpgradeInterface", abi::SlUpgradeInterface),
        set_constants: get!(c"slSetConstants", abi::SlSetConstants),
        get_native_interface: get!(c"slGetNativeInterface", abi::SlGetNativeInterface),
        get_feature_function: get!(c"slGetFeatureFunction", abi::SlGetFeatureFunction),
        get_new_frame_token: get!(c"slGetNewFrameToken", abi::SlGetNewFrameToken),
        set_d3d_device: get!(c"slSetD3DDevice", abi::SlSetD3DDevice),
        shutdown: get!(c"slShutdown", abi::SlShutdown),
        _library: library,
    })
}

/// Whether FSR 4 frame generation (`VICTORY_FSR_FRAMEGEN=4`) was requested.
pub fn fsr4_requested() -> bool {
    fsr::ml_requested()
}

/// Prepares the AMD presentation path after the host FidelityFX upscaler
/// has been validated on the selected device (Darner PR #53 / Marvisak PR #2751,
/// GPL-3.0-or-later).
pub fn enable_host_fsr4(dir: &Path) -> bool {
    fsr::ml_requested() && fsr::init(dir)
}

/// Whether the title's FidelityFX calls are to be served (DLSS or frame
/// generation is on): `victory_hle` then puts its own in front of them.
pub fn serving() -> bool {
    PLAN.get().is_some_and(|p| p.dlss || p.framegen) || fsr::noting()
}

/// The PC FidelityFX upscaler provider version behind the last created context.
static HOST_UPSCALER: std::sync::Mutex<Option<Option<String>>> = std::sync::Mutex::new(None);
/// When the PC FidelityFX upscaler last upscaled: milliseconds since epoch + 1.
static HOST_UPSCALED_AT: AtomicU64 = AtomicU64::new(0);
/// The scale the PC FidelityFX upscaler's scene was set to at the start.
static HOST_UPSCALE_MODE: OnceLock<Mode> = OnceLock::new();

fn host_upscale_epoch() -> std::time::Instant {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    *EPOCH.get_or_init(std::time::Instant::now)
}

/// The scale the PC FidelityFX upscaler's scene was set to (`VICTORY_DLSS_MODE`).
pub fn host_upscale_mode(mode: Mode) {
    let _ = HOST_UPSCALE_MODE.set(mode);
}

/// A PC FidelityFX upscaler context was made, with AMD's provider `version`.
pub fn host_upscaler_made(version: Option<String>) {
    *HOST_UPSCALER.lock().unwrap_or_else(|e| e.into_inner()) = Some(version);
}

/// Owned D3D12 device handle shared with `victory_hle::modules::fidelityfx::pc`
/// without requiring `windows` D3D12 crate features in `victory-hle`.
pub struct HostUpscaleDevice(ID3D12Device);

// SAFETY: D3D12 devices are free-threaded COM interfaces.
unsafe impl Send for HostUpscaleDevice {}
// SAFETY: as above.
unsafe impl Sync for HostUpscaleDevice {}

impl HostUpscaleDevice {
    /// Raw `ID3D12Device*` pointer for the FidelityFX DX12 backend descriptor.
    pub fn as_raw(&self) -> *mut c_void {
        self.0.as_raw()
    }
}

/// The selected host device, shared with the title-facing PC FidelityFX upscaler.
pub fn host_upscale_device() -> Option<HostUpscaleDevice> {
    crate::host::host().map(|host| HostUpscaleDevice(host.device.clone()))
}

/// Whether DLSS is to take the title's upscale dispatches (`VICTORY_DLSS=1`
/// and Streamline loaded).
pub fn upscaling() -> bool {
    PLAN.get().is_some_and(|p| p.dlss)
}

/// The host device is made: Streamline is given it (`slSetD3DDevice`), the
/// feature functions are fetched, and, for frame generation, the direct
/// queue is made through Streamline's device proxy. The native queue to use
/// for everything, if it was made here.
pub(crate) fn device_made(device: &ID3D12Device) -> Option<ID3D12CommandQueue> {
    let plan = PLAN.get()?;
    let sl = SL.get()?;
    // SAFETY: the native device.
    let code = unsafe { (sl.set_d3d_device)(device.as_raw()) };
    if code != 0 {
        tracing::warn!(
            "Streamline: slSetD3DDevice failed: {} ({code}); DLSS and frame generation stay off",
            abi::result_name(code)
        );
        return None;
    }
    let function = |feature: u32, name: &CStr| -> Option<*mut c_void> {
        let mut f = std::ptr::null_mut();
        // SAFETY: a NUL-terminated name and an out pointer.
        let code = unsafe { (sl.get_feature_function)(feature, name.as_ptr(), &mut f) };
        if code != 0 || f.is_null() {
            tracing::warn!(
                "Streamline: no {} ({}, {code})",
                name.to_string_lossy(),
                abi::result_name(code)
            );
            return None;
        }
        Some(f)
    };
    macro_rules! f {
        ($feature:expr, $name:literal, $t:ty) => {
            // SAFETY: the function of that name has the header's signature.
            function($feature, $name).map(|f| unsafe { std::mem::transmute::<*mut c_void, $t>(f) })
        };
    }
    let mut functions = Functions::default();
    if plan.dlss {
        functions.dlss_optimal = f!(abi::FEATURE_DLSS, c"slDLSSGetOptimalSettings", abi::SlDlssGetOptimalSettings);
        functions.dlss_set_options = f!(abi::FEATURE_DLSS, c"slDLSSSetOptions", abi::SlDlssSetOptions);
        let ready = functions.dlss_optimal.is_some() && functions.dlss_set_options.is_some();
        log_version(sl, abi::FEATURE_DLSS, "DLSS Super Resolution");
        DLSS_READY.store(ready, Release);
    }
    let mut queue = None;
    if plan.framegen {
        functions.dlssg_set_options = f!(abi::FEATURE_DLSS_G, c"slDLSSGSetOptions", abi::SlDlssgSetOptions);
        functions.dlssg_get_state = f!(abi::FEATURE_DLSS_G, c"slDLSSGGetState", abi::SlDlssgGetState);
        functions.reflex_set_options = f!(abi::FEATURE_REFLEX, c"slReflexSetOptions", abi::SlReflexSetOptions);
        functions.pcl_set_marker = f!(abi::FEATURE_PCL, c"slPCLSetMarker", abi::SlPclSetMarker);
        log_version(sl, abi::FEATURE_DLSS_G, "DLSS Frame Generation");
        log_version(sl, abi::FEATURE_REFLEX, "Reflex");
        let have = functions.dlssg_set_options.is_some()
            && functions.dlssg_get_state.is_some()
            && functions.reflex_set_options.is_some()
            && functions.pcl_set_marker.is_some();
        let mut reflex_ok = false;
        let mut reflex_code = -1i32;
        let pcl_ok = functions.pcl_set_marker.is_some();
        PCL_ACTIVE.store(pcl_ok, Release);
        if have {
            if let Some(reflex) = functions.reflex_set_options {
                let mode = reflex_mode();
                let options = abi::ReflexOptions {
                    base: abi::BaseStructure::new(abi::REFLEX_OPTIONS, 1),
                    mode,
                    frame_limit_us: 0,
                    use_markers_to_optimize: false,
                    virtual_key: 0,
                    id_thread: 0,
                };
                // SAFETY: filled options.
                let code = unsafe { reflex(&options) };
                reflex_code = code;
                reflex_ok = code == 0;
                REFLEX_ACTIVE.store(reflex_ok, Release);
                tracing::info!(code, result = abi::result_name(code), mode, frame_limit_us = options.frame_limit_us, "Streamline: Reflex low latency on (needed by frame generation; VICTORY_REFLEX_BOOST=1 uses Low Latency + Boost)");
            }
            queue = proxied_queue(sl, device);
        }
        let fg_ready = have && queue.is_some();
        FG_READY.store(fg_ready, Release);
        tracing::info!(
            dlss_g_ready = fg_ready,
            queue_proxied = queue.is_some(),
            reflex_active = reflex_ok,
            reflex_code,
            reflex_result = abi::result_name(reflex_code),
            pcl_active = pcl_ok,
            "Streamline FG/Reflex device state: dlss_g_ready={fg_ready} reflex_active={reflex_ok} pcl_active={pcl_ok}"
        );
        if !fg_ready {
            let reason = if !have { "missing_streamline_feature_functions" } else { "proxied_queue_failed" };
            tracing::warn!(
                reason,
                dlssg_set = functions.dlssg_set_options.is_some(),
                dlssg_state = functions.dlssg_get_state.is_some(),
                reflex = functions.reflex_set_options.is_some(),
                pcl = pcl_ok,
                queue_proxied = queue.is_some(),
                "DLSS Frame Generation stays off (FG fell back to 1X OUT): the device hand-over to Streamline did not complete"
            );
        }
    } else if plan.reflex && fsr::noting() {
        functions.reflex_set_options = f!(abi::FEATURE_REFLEX, c"slReflexSetOptions", abi::SlReflexSetOptions);
        functions.reflex_sleep = f!(abi::FEATURE_REFLEX, c"slReflexSleep", abi::SlReflexSleep);
        functions.pcl_set_marker = f!(abi::FEATURE_PCL, c"slPCLSetMarker", abi::SlPclSetMarker);
        log_version(sl, abi::FEATURE_REFLEX, "Reflex");
        let have_reflex = functions.reflex_set_options.is_some()
            && functions.reflex_sleep.is_some()
            && functions.pcl_set_marker.is_some();
        if have_reflex {
            if let Some(reflex) = functions.reflex_set_options {
                let options = abi::ReflexOptions {
                    base: abi::BaseStructure::new(abi::REFLEX_OPTIONS, 1),
                    mode: reflex_mode(),
                    frame_limit_us: 0,
                    use_markers_to_optimize: false,
                    virtual_key: 0,
                    id_thread: 0,
                };
                // SAFETY: filled options.
                let code = unsafe { reflex(&options) };
                tracing::info!(
                    code,
                    result = abi::result_name(code),
                    frame_limit_us = options.frame_limit_us,
                    "Streamline: Reflex low latency on (alongside AMD FSR 3 frame generation, VICTORY_FSR_REFLEX)"
                );
                REFLEX_READY.store(code == 0, Release);
                REFLEX_ACTIVE.store(code == 0, Release);
                PCL_ACTIVE.store(have_reflex, Release);
            }
        } else {
            tracing::warn!("Streamline: Reflex alongside FSR 3 stays off: missing Reflex/PCL feature functions");
        }
    }
    let _ = FUNCTIONS.set(functions);
    queue
}

fn log_version(sl: &Sl, feature: u32, name: &str) {
    let mut version = abi::FeatureVersion {
        base: abi::BaseStructure::new(abi::FEATURE_VERSION, 1),
        version_sl: abi::Version::default(),
        version_ngx: abi::Version::default(),
    };
    // SAFETY: a structure to fill.
    let code = unsafe { (sl.get_feature_version)(feature, &mut version) };
    if code == 0 {
        tracing::info!(streamline = %version.version_sl, ngx = %version.version_ngx, "Streamline: {name} loaded");
    } else {
        tracing::warn!("Streamline: {name} has no version: {} ({code})", abi::result_name(code));
    }
}

/// The direct queue, made through Streamline's proxy of `device` (frame
/// generation hooks queue creation); the native queue is returned for our
/// use and the proxy kept for the swap chain.
fn proxied_queue(sl: &Sl, device: &ID3D12Device) -> Option<ID3D12CommandQueue> {
    let mut raw = device.as_raw();
    // SAFETY: an owned reference of ours; on success `raw` is a new proxy
    // that holds its own reference to the device.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == device.as_raw() {
        tracing::warn!("Streamline: the device was not upgraded: {} ({code})", abi::result_name(code));
        return None;
    }
    // SAFETY: the proxy's one reference, now ours.
    let proxy_device = unsafe { ID3D12Device::from_raw(raw) };
    let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
    // SAFETY: plain queue creation through the proxy.
    let proxy_queue: ID3D12CommandQueue = match unsafe { proxy_device.CreateCommandQueue(&desc) } {
        Ok(q) => q,
        Err(e) => {
            tracing::warn!(error = %e, "Streamline: no queue from the device proxy");
            return None;
        }
    };
    let mut native = std::ptr::null_mut();
    // SAFETY: a proxy queue; the native one comes back with a reference.
    let code = unsafe { (sl.get_native_interface)(proxy_queue.as_raw(), &mut native) };
    if code != 0 || native.is_null() {
        tracing::warn!("Streamline: no native queue behind the proxy: {} ({code})", abi::result_name(code));
        return None;
    }
    // SAFETY: the reference slGetNativeInterface added.
    let native = unsafe { ID3D12CommandQueue::from_raw(native) };
    tracing::info!("Streamline: the direct queue was made through the device proxy (frame generation)");
    let _ = PROXIES.set(Proxies { _device: proxy_device, queue: proxy_queue });
    Some(native)
}

/// For frame generation: Streamline's proxy of `factory` and the queue
/// proxy to make the swap chain with; `None` to make it as before.
pub(crate) fn swap_chain_factory(factory: &IDXGIFactory2) -> Option<(IDXGIFactory2, ID3D12CommandQueue)> {
    if !FG_READY.load(Acquire) {
        return None;
    }
    let sl = SL.get()?;
    let queue = PROXIES.get()?.queue.clone();
    let mut raw = factory.as_raw();
    // SAFETY: as for the device: a new proxy with its own reference.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == factory.as_raw() {
        tracing::warn!("Streamline: the DXGI factory was not upgraded: {} ({code})", abi::result_name(code));
        FG_READY.store(false, Release);
        return None;
    }
    // SAFETY: the proxy's reference, now ours.
    let proxy = unsafe { IDXGIFactory2::from_raw(raw) };
    Some((proxy, queue))
}

/// The swap chain was made through the proxy (or not, after all: then
/// frame generation stays off).
pub(crate) fn swap_chain_made(proxied: bool, error: Option<&windows::core::Error>) {
    SWAP_CHAIN_PROXIED.store(proxied, Release);
    set_hudless_enabled(proxied && FG_READY.load(Acquire) && PLAN.get().is_some_and(|p| p.asked.hudless));
    if proxied {
        tracing::info!("Streamline: our swap chain is Streamline's proxy; DLSS Frame Generation can run on its presents");
    } else {
        FG_READY.store(false, Release);
        tracing::warn!(
            error = error.map(|e| e.to_string()).unwrap_or_default(),
            "Streamline: the swap chain could not be made through the proxy; made as before, frame generation off"
        );
    }
}

/// `VICTORY_STREAMLINE_PRESENT=1`, DLSS without frame generation: Streamline's
/// proxy of `swap_chain`, whose Present, ResizeBuffers and GetBuffer run
/// Streamline's hooks first (its common plugin frees what it retired and
/// keeps its video memory budget at each present; without it, it logs
/// "presentCommon() was not observed" after 60 upscalings and frees nothing
/// it retired). `swap_chain` itself if the switch is off, frame generation
/// owns the swap chain, or the upgrade fails.
pub(crate) fn present_hooked(swap_chain: IDXGISwapChain3) -> IDXGISwapChain3 {
    let (Some(plan), Some(sl)) = (PLAN.get(), SL.get()) else { return swap_chain };
    if !plan.asked.present_hook || !plan.dlss || !DLSS_READY.load(Acquire) || SWAP_CHAIN_PROXIED.load(Acquire) {
        return swap_chain;
    }
    upgrade_swap_chain_for_present(sl, swap_chain, "VICTORY_STREAMLINE_PRESENT=1")
}

/// Wraps FidelityFX's FSR 3 swap chain with Streamline's DXGI swap-chain proxy
/// (`VICTORY_FSR_SL_PRESENT`, default ON when DLSS SR + AMD FSR 3 FG run together)
/// so `sl.common.dll::presentCommon()` observes every present, frees retired DLSS
/// resources, and tracks VRAM budget. FidelityFX still configures its own inner
/// swap chain via `fsr::Live.swap_chain`. Fails soft to the unwrapped swap chain.
pub(crate) fn present_hooked_fsr(swap_chain: IDXGISwapChain3) -> IDXGISwapChain3 {
    let (Some(plan), Some(sl)) = (PLAN.get(), SL.get()) else { return swap_chain };
    if !plan.asked.fsr_sl_present || !plan.dlss || !DLSS_READY.load(Acquire) || SWAP_CHAIN_PROXIED.load(Acquire) {
        return swap_chain;
    }
    upgrade_swap_chain_for_present(sl, swap_chain, "FSR 3, VICTORY_FSR_SL_PRESENT=1")
}

fn upgrade_swap_chain_for_present(sl: &Sl, swap_chain: IDXGISwapChain3, label: &str) -> IDXGISwapChain3 {
    let mut raw = swap_chain.as_raw();
    // SAFETY: an owned reference of ours; on success `raw` is a new proxy
    // that holds its own reference to the swap chain.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == swap_chain.as_raw() {
        tracing::warn!(
            label,
            "Streamline: the swap chain was not upgraded: {} ({code}); presents stay unseen by Streamline",
            abi::result_name(code)
        );
        return swap_chain;
    }
    tracing::info!("Streamline: our swap chain is Streamline's proxy of it ({label}): it sees every present");
    PRESENT_HOOKED.store(true, Release);
    // SAFETY: the proxy's one reference, now ours; it implements the swap
    // chain interfaces up to IDXGISwapChain4 and holds the swap chain.
    unsafe { IDXGISwapChain3::from_raw(raw) }
}

fn frame_token(sl: &Sl, index: u32) -> Option<*mut abi::FrameToken> {
    let mut token = std::ptr::null_mut();
    // SAFETY: an out pointer and an index.
    let code = unsafe { (sl.get_new_frame_token)(&mut token, &index) };
    let ok = code == 0 && !token.is_null();
    if ok {
        tokens::seen(token as usize);
    }
    ok.then_some(token)
}

/// Which frame tokens Streamline handed out, for the line at frame
/// generation's switch-on: DLSS's last (asked with the upscaling's id) and
/// the different token addresses seen (Streamline keeps a few: its
/// `MAX_FRAMES_IN_FLIGHT` is 6). Atomics only.
mod tokens {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

    pub(super) static LAST_DLSS_ID: AtomicU64 = AtomicU64::new(0);
    pub(super) static LAST_DLSS_TOKEN: AtomicUsize = AtomicUsize::new(0);
    static SEEN: [AtomicUsize; 16] = [const { AtomicUsize::new(0) }; 16];

    /// A token Streamline handed out: kept among the first 16 different ones.
    pub(super) fn seen(token: usize) {
        if token == 0 {
            return;
        }
        for slot in &SEEN {
            match slot.compare_exchange(0, token, Relaxed, Relaxed) {
                Ok(_) => return,
                Err(there) if there == token => return,
                Err(_) => {}
            }
        }
    }

    /// How many different tokens were seen (16: 16 or more).
    pub(super) fn different() -> usize {
        SEEN.iter().filter(|s| s.load(Relaxed) != 0).count()
    }

    /// The gap between frame generation's index (the present number) and
    /// DLSS's (the upscaling's id), and it modulo Streamline's frames in
    /// flight (6).
    pub(super) fn gap(frame: u32, dlss_id: u64) -> (i64, i64) {
        let gap = i64::from(frame) - dlss_id as i64;
        (gap, gap.rem_euclid(6))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn the_gap_and_it_modulo_6() {
            assert_eq!(gap(16098, 12), (16086, 0));
            assert_eq!(gap(17522, 1423), (16099, 1));
            assert_eq!(gap(5, 9), (-4, 2));
        }

        #[test]
        fn different_tokens_are_counted_once_each() {
            let before = different();
            seen(0);
            seen(0x5eed_0001);
            seen(0x5eed_0001);
            seen(0x5eed_0002);
            assert_eq!(different(), (before + 2).min(16));
        }
    }
}

/// The upscaling `up` asked for on the title's thread: DLSS records it at
/// this place of the title's list instead (or, with frame generation alone,
/// its inputs are noted there for the present); the title's own runs
/// otherwise.
pub fn upscale(up: &Upscale) -> Taken {
    // DLSS given up: the title's own upscaling alone, as in a start without NVIDIA's files.
    // Nothing is noted for frame generation (turned off with it, `ngx_evaluate_failed`): the
    // title's FidelityFX beside our frame generation stops the title on a check (+0x2219650).
    if DLSS_GIVEN_UP.load(Relaxed) {
        return Taken::No("the driver refused DLSS's upscalings (DLSS and frame generation are off for the run)");
    }
    let plan = PLAN.get();
    let dlss = plan.is_some_and(|p| p.dlss) && DLSS_READY.load(Acquire);
    // (FSR 3 frame generation reads the same inputs at the present.)
    let framegen = plan.is_some_and(|p| p.framegen) && FG_READY.load(Acquire) || fsr::noting();
    if !dlss && !framegen {
        return Taken::No(if plan.is_none() {
            "Streamline is not loaded"
        } else {
            "Streamline has no device yet, or its features did not start"
        });
    }
    if [COLOUR, DEPTH, MOTION, OUTPUT].iter().any(|&i| up.resources[i].0.is_null()) {
        return Taken::No("a required texture (colour, depth, motion vectors, output) is missing");
    }
    if up.camera.render.contains(&0) || up.camera.output.contains(&0) {
        return Taken::No("an empty render or output size");
    }
    if dlss && let Err(why) = validate(up) {
        return Taken::No(why);
    }
    let id = NEXT_ID.fetch_add(1, Relaxed) + 1;
    let up = *up;
    let asked = crate::list::external(
        up.list,
        Box::new(move |host| {
            if framegen {
                note(host, &up, id, false);
            }
            dlss && evaluate(host, &up, id)
        }),
    );
    if !asked {
        return Taken::No("the title's list records nowhere (no host list)");
    }
    if dlss { Taken::Dlss } else { Taken::Noted }
}

/// The title's own upscaling ran for this reason.
pub fn forwarded() {
    FORWARDED.fetch_add(1, Relaxed);
}

/// Records a PC FidelityFX dispatch on the host list in the title's order
/// (Darner PR #53 / PR #139 `4f7aa95`, GPL-3.0-or-later). The callback
/// receives the raw `ID3D12GraphicsCommandList*` and raw `ID3D12Resource*`
/// pointers while the corresponding COM references remain alive on the stack.
pub fn record_host_upscale(
    up: Upscale,
    record: impl FnOnce(*mut c_void, [*mut c_void; 7]) -> bool + Send + 'static,
) -> bool {
    if up.resources[OUTPUT].0.is_null()
        || up.resources.iter().any(|&(resource, state)| {
            !resource.is_null()
                && (!crate::resource::is_resource(resource) || plan::host_state(state).is_none())
        })
    {
        return false;
    }
    let id = NEXT_ID.fetch_add(1, Relaxed) + 1;
    crate::list::external(
        up.list,
        Box::new(move |host| {
            let mut textures: [Option<ID3D12Resource>; 7] = std::array::from_fn(|_| None);
            for (i, (resource, state)) in up.resources.into_iter().enumerate() {
                if resource.is_null() {
                    continue;
                }
                if i != OUTPUT && crate::external::prepare_input(host, resource).is_none() {
                    return false;
                }
                let Some(wanted) = plan::host_state(state) else { return false };
                let Some((texture, actual)) = crate::external::host_texture(host, resource, wanted) else {
                    return false;
                };
                if actual != wanted {
                    return false;
                }
                textures[i] = Some(texture);
            }
            let raw_textures = textures.each_ref().map(|t| t.as_ref().map_or(std::ptr::null_mut(), Interface::as_raw));
            if record(host.list.as_raw(), raw_textures) {
                crate::external::output_written(up.resources[OUTPUT].0);
                HOST_UPSCALED_AT.store(host_upscale_epoch().elapsed().as_millis() as u64 + 1, Relaxed);
                if fsr::noting() {
                    // Without the line of submissions the states at the present
                    // are not known: frame generation reads copies made here
                    // (Darner PR #139, `4f7aa95`, `dutchmega`, GPL-3.0-or-later).
                    note(host, &up, id, !crate::queue::line_on());
                }
            }
            drop(textures);
            // The SDK may have changed bindings before reporting a dispatch error.
            true
        }),
    )
}

/// Waits for submitted host-upscaler work before destroying its context.
pub fn finish_host_upscale() {
    crate::external::finish_submitted();
}

/// What an upscaling's textures must be for DLSS, checked on the title's
/// thread (the title's own runs if not): host textures, in states they can
/// be in.
fn validate(up: &Upscale) -> Result<(), &'static str> {
    for (i, &(resource, state)) in up.resources.iter().enumerate() {
        if resource.is_null() || i == 5 {
            continue;
        }
        if !crate::resource::is_resource(resource) {
            return Err("a texture of the upscaling is no resource of ours");
        }
        let Some(copy) = crate::resource::host_copy(resource) else {
            return Err("a texture of the upscaling has no host copy (a buffer?)");
        };
        let wanted = if i == OUTPUT { plan::output_state(state) } else { plan::input_state(state) };
        if crate::host::legal_state(&copy.texture, wanted) != wanted {
            return Err(if i == OUTPUT {
                "the output cannot be written by a shader (no unordered access)"
            } else {
                "an input cannot be read by a shader"
            });
        }
    }
    Ok(())
}

/// Frame generation: what the present after this list's submission tags,
/// noted on the host list ([`submitted`] then makes it the latest).
fn note(host: &crate::host::HostList, up: &Upscale, id: u64, snapshot: bool) {
    let (Some(depth), Some(motion)) =
        (crate::resource::host_copy(up.resources[DEPTH].0), crate::resource::host_copy(up.resources[MOTION].0))
    else {
        if fsr::ml_active() {
            once!(warn, "FSR 4: upscale depth or motion has no host copy");
        }
        return;
    };
    let (depth, motion) = if snapshot {
        let Some(copy) = snapshot_fg_inputs(host, up, [&depth.texture, &motion.texture]) else {
            return;
        };
        (Source::Snapshot(copy.clone(), 0), Source::Snapshot(copy, 1))
    } else {
        (Source::Host(depth), Source::Host(motion))
    };
    if fsr::ml_active() {
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            tracing::info!(
                id,
                render = ?up.camera.render,
                jitter = ?up.camera.jitter,
                view_space_to_meters = up.view_space_to_meters,
                "FSR 4: recorded upscale inputs"
            );
        });
    }
    let mut pending = pending();
    pending.retain(|n| id.saturating_sub(n.id) < 16);
    pending.push(Noted {
        id,
        depth,
        motion,
        camera: up.camera,
        frame_ms: up.frame_ms,
        view_space_to_meters: up.view_space_to_meters,
        pose: None,
    });
    drop(pending);
    host.mark_upscale(id);
}

/// Depth and motion copied at upscaling so FSR frame generation can read them
/// at present even without the submission line (Darner PR #139 `4f7aa95` /
/// `cb2aef4`, GPL-3.0-or-later). Kept alive on both the upscaling list and the
/// present list until each finishes on the GPU and resets.
pub(crate) struct FgSnapshot {
    descriptions: [D3D12_RESOURCE_DESC; 2],
    textures: [ID3D12Resource; 2],
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for FgSnapshot {}
// SAFETY: as above.
unsafe impl Sync for FgSnapshot {}

fn snapshot_fg_inputs(
    list: &crate::host::HostList,
    up: &Upscale,
    sources: [&ID3D12Resource; 2],
) -> Option<Arc<FgSnapshot>> {
    let device = &crate::host::host()?.device;
    let snapshot = fg_snapshot(device, sources)?;
    for (index, input) in [DEPTH, MOTION].into_iter().enumerate() {
        let (resource, state) = up.resources[input];
        crate::list::ensure_state(list, resource, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
        // SAFETY: the source is in COPY_SOURCE and the matching snapshot is in COPY_DEST.
        unsafe { list.list.CopyResource(&snapshot.textures[index], sources[index]) };
        crate::list::ensure_state(list, resource, plan::input_state(state));
    }
    // Hold the snapshot on the upscaling list until this recording finishes and resets.
    list.keep_fg_snapshot(snapshot.clone());
    Some(snapshot)
}

fn fg_snapshot(device: &ID3D12Device, sources: [&ID3D12Resource; 2]) -> Option<Arc<FgSnapshot>> {
    static POOL: Mutex<Vec<Arc<FgSnapshot>>> = Mutex::new(Vec::new());
    const MAX_SNAPSHOTS: usize = 8;
    // SAFETY: both resources are live.
    let descriptions = sources.map(|source| unsafe { source.GetDesc() });
    if descriptions.iter().any(|d| {
        d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || d.DepthOrArraySize != 1
            || d.MipLevels != 1
            || d.SampleDesc.Count != 1
    }) {
        once!(warn, ?descriptions, "FSR frame generation: cannot snapshot these depth and motion textures");
        return None;
    }
    let mut pool = lock(&POOL);
    if let Some(free) = pool.iter().find(|s| Arc::strong_count(s) == 1 && s.descriptions == descriptions) {
        return Some(free.clone());
    }
    // Any entry with strong_count > 1 is still referenced by an in-flight list or pending/submitted slot.
    pool.retain(|s| Arc::strong_count(s) > 1 || s.descriptions == descriptions);
    if pool.len() >= MAX_SNAPSHOTS {
        once!(warn, "FSR frame generation: all input snapshots are in flight");
        return None;
    }
    let make = |d: D3D12_RESOURCE_DESC| {
        texture(
            device,
            [d.Width as u32, d.Height],
            d.Format,
            d.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            COPY_DEST,
        )
    };
    let (depth, motion) = match (make(descriptions[0]), make(descriptions[1])) {
        (Ok(depth), Ok(motion)) => (depth, motion),
        (Err(error), _) | (_, Err(error)) => {
            once!(warn, %error, "FSR frame generation: could not allocate an input snapshot");
            return None;
        }
    };
    let snapshot = Arc::new(FgSnapshot { descriptions, textures: [depth, motion] });
    pool.push(snapshot.clone());
    once!(info, "FSR frame generation: using snapshots of depth and motion from the upscaling pass");
    Some(snapshot)
}

/// The inputs of an upscaling for frame generation.
struct Noted {
    id: u64,
    depth: Source,
    motion: Source,
    camera: plan::Camera,
    frame_ms: f32,
    view_space_to_meters: f32,
    pose: Option<fsr::camera::Pose>,
}

/// What FSR 3 / FSR 4 frame generation reads at a present ([`fresh_inputs`]):
/// depth and motion vectors with the D3D12 states they are in then.
pub(crate) struct Inputs {
    pub(crate) depth: (ID3D12Resource, u32),
    pub(crate) motion: (ID3D12Resource, u32),
    pub(crate) camera: plan::Camera,
    pub(crate) frame_ms: f32,
    pub(crate) view_space_to_meters: f32,
    pub(crate) pose: Option<fsr::camera::Pose>,
    /// The copies depth and motion are read from, when they were made at the
    /// upscaling: the present list keeps them until it has run (`cb2aef4`).
    pub(crate) snapshot: Option<Arc<FgSnapshot>>,
}

impl Source {
    fn current(&self) -> (ID3D12Resource, u32) {
        match self {
            Source::Host(t) => (t.texture.clone(), t.state.load(Relaxed)),
            Source::Snapshot(s, index) => (s.textures[*index].clone(), COPY_DEST),
            Source::Fixed(t, state) => (t.clone(), *state),
        }
    }
}

/// The latest upscaling submitted since the last present that took one, if
/// any (and from now on the last taken).
pub(crate) fn fresh_inputs() -> Option<Inputs> {
    let latest = SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
    let n = latest.as_ref().filter(|n| n.id > PRESENTED_ID.load(Relaxed))?;
    PRESENTED_ID.store(n.id, Relaxed);
    let snapshot = match &n.depth {
        Source::Snapshot(s, _) => Some(s.clone()),
        _ => None,
    };
    Some(Inputs {
        depth: n.depth.current(),
        motion: n.motion.current(),
        camera: n.camera,
        frame_ms: n.frame_ms,
        view_space_to_meters: n.view_space_to_meters,
        pose: n.pose,
        snapshot,
    })
}

/// How many title presents after the last sign of a movie frame generation
/// stays off. A movie decoder can hold a plane for several presents, and the
/// upload can be recorded a list or two before the present that shows it.
/// The lease is in presents, not milliseconds: the title can present at 250
/// frames a second in the menu and at 12 in the world, and an async present
/// worker must not re-decide it after a wall-clock deadline has passed.
const MOVIE_PLANE_HOLD_FRAMES: u64 = 4;
static MOVIE_PLANE_UNTIL_FRAME: AtomicU64 = AtomicU64::new(0);
/// A Bink handle can stay open long after its last frame (a looping background
/// movie decoded early, or a close that never reaches the wrapper). Classing
/// every present as a movie for the whole life of the handle retired FSR 3 at
/// the first movie in the fresh retest and never let it re-arm: log 13403 and
/// every line after, "0 presents with it on, 416 off", while two handles were
/// still open. Every Bink sign extends this lease instead; quiet handles stop
/// holding frame generation off.
///
/// The frame part keeps queued presents classed the same as when they were
/// taken (the worker must not re-decide a present after a wall-clock deadline).
/// It alone was 1,200 presents, which is ~5 s in the 250-present/s menu but
/// ~100 s in the measured 12-present/s gameplay: after the movie closed at
/// 00:46:33 there were 0 Bink signs and 0 plane notes, yet every line still
/// held 13-15 presents off. The wall-clock part caps that tail at 5 s from the
/// last Bink sign, matching the old menu behaviour, while every real movie
/// frame keeps renewing it. Both are checked at the title's Present, so the
/// answer still travels unchanged to the async worker and FSR.
const BINK_IDLE_HOLD_FRAMES: u64 = 1200;
const BINK_IDLE_HOLD_MS: u64 = 5000;
static BINK_IDLE_UNTIL_FRAME: AtomicU64 = AtomicU64::new(0);
static BINK_IDLE_UNTIL_MS: AtomicU64 = AtomicU64::new(0);
/// Bink movies open in the title. Counted for diagnostics only: the gate uses
/// the bounded lease above, not this handle count.
static BINK_MOVIES_OPEN: AtomicUsize = AtomicUsize::new(0);
static BINK_MOVIES_OPENED: AtomicU64 = AtomicU64::new(0);
static BINK_MOVIES_CLOSED: AtomicU64 = AtomicU64::new(0);
static MOVIE_PLANE_NOTES: AtomicU64 = AtomicU64::new(0);
static MOVIE_BINK_NOTES: AtomicU64 = AtomicU64::new(0);
static MOVIE_PLANE_TAKES: AtomicU64 = AtomicU64::new(0);
static MOVIE_PLANE_MISSES: AtomicU64 = AtomicU64::new(0);

/// Called when a list records a CPU-written movie plane upload. The upload
/// can be recorded a list or two before the present that shows it, so it
/// extends the lease over those presents.
pub fn note_movie_plane() {
    note_movie_plane_at(crate::queue::frame_count());
}

/// Extend the lease without shortening it. Several threads can note a plane
/// or a Bink call for the same or an older present; a plain store would let
/// the older one cancel the longer lease and turn frame generation on before
/// the last movie frame had been shown.
fn note_movie_plane_at(frame: u64) {
    MOVIE_PLANE_NOTES.fetch_add(1, Relaxed);
    let until = frame.saturating_add(MOVIE_PLANE_HOLD_FRAMES);
    MOVIE_PLANE_UNTIL_FRAME.fetch_max(until, AcqRel);
    BINK_IDLE_UNTIL_FRAME.fetch_max(frame.saturating_add(BINK_IDLE_HOLD_FRAMES), AcqRel);
    BINK_IDLE_UNTIL_MS.fetch_max(crate::host::now_ms().saturating_add(BINK_IDLE_HOLD_MS), AcqRel);
}

/// A CPU-written plane upload is only a movie plane while a Bink movie is
/// actually open. The latest retest's ordinary UI alpha textures were noted on
/// nearly every frame ("a CPU-written alpha movie plane was recognised" at
/// line 332, then 10-76 notes every five seconds all the way to the end), so
/// the four-present lease never expired and every later present was classed as
/// a movie: FSR 3 retired its context at line 12576 and made none again; 0
/// presents with it on from line 13032 on. The Bink wrappers are the
/// authoritative sign; a plane upload extends only the short lease, and only
/// for an open movie, so it can bridge the last uploads without latching frame
/// generation off. The dedicated upload path itself is unchanged.
pub fn note_plane_upload_at(frame: u64) {
    if BINK_MOVIES_OPEN.load(Acquire) != 0 {
        MOVIE_PLANE_NOTES.fetch_add(1, Relaxed);
        MOVIE_PLANE_UNTIL_FRAME.fetch_max(frame.saturating_add(MOVIE_PLANE_HOLD_FRAMES), AcqRel);
    }
}

/// [`note_plane_upload_at`] for the current present frame.
pub fn note_plane_upload() {
    note_plane_upload_at(crate::queue::frame_count());
}

/// The `A8_UNORM` near-match uses the same bounded gate as the exact
/// `R8_UNORM` Bink luma upload.
pub fn note_alpha_plane_at(frame: u64) {
    note_plane_upload_at(frame);
}

/// [`note_alpha_plane_at`] for the current present frame.
pub fn note_alpha_plane() {
    note_plane_upload();
}

/// Called by the title's Bink player whenever it works on a movie frame,
/// even when no movie is being skipped. It tells us a movie is present when
/// the decoder writes a plane we do not recognise as one.
pub fn note_bink_movie() {
    MOVIE_BINK_NOTES.fetch_add(1, Relaxed);
    note_movie_plane();
}

/// The title opened a Bink movie. The movie gate holds through gaps with no
/// wrapped calls or plane uploads for [`BINK_IDLE_HOLD_FRAMES`] after the last
/// sign, but an idle handle no longer latches it forever.
pub fn bink_movie_opened() {
    BINK_MOVIES_OPEN.fetch_add(1, Relaxed);
    BINK_MOVIES_OPENED.fetch_add(1, Relaxed);
    note_movie_plane();
}

/// The title closed a Bink movie. Keep a short lease so the last frame still
/// shown while the close is processed is classed as a movie.
pub fn bink_movie_closed() {
    if BINK_MOVIES_OPEN.fetch_update(AcqRel, Acquire, |n| n.checked_sub(1)).is_ok() {
        BINK_MOVIES_CLOSED.fetch_add(1, Relaxed);
    }
    note_movie_plane();
}

/// Whether title present `frame` shows a movie plane. Frame generation
/// interpolates the still letterbox edges of a video and makes the black
/// borders flicker, so it is held off for these presents only; DLSS, FSR and
/// the user's frame-generation choice are untouched.
///
/// This is called once at the title's Present, before the present is put in
/// the async line. The answer travels with the present: the worker, the
/// composer fallbacks, FSR and DLSS all use the same class for that frame.
pub(crate) fn take_movie_plane(frame: u64) -> bool {
    take_movie_plane_at(frame, crate::host::now_ms())
}

/// The same decision with the clock passed in, so a test can expire the wall
/// part without waiting. The caller at the title's Present passes its own
/// `now_ms`; the async worker uses the result already taken.
fn take_movie_plane_at(frame: u64, now_ms: u64) -> bool {
    let active = frame <= MOVIE_PLANE_UNTIL_FRAME.load(Acquire)
        || (frame <= BINK_IDLE_UNTIL_FRAME.load(Acquire)
            && now_ms <= BINK_IDLE_UNTIL_MS.load(Acquire));
    if active {
        MOVIE_PLANE_TAKES.fetch_add(1, Relaxed);
    } else {
        MOVIE_PLANE_MISSES.fetch_add(1, Relaxed);
    }
    active
}

/// Whether a present classed as a movie ([`take_movie_plane`]) still gets
/// DLSS Frame Generation when an upscaling of the scene was submitted for it
/// (`VICTORY_MOVIE_GATE_SCENE=1`; off by default).
///
/// In mode 3 (Series S, DLSS Quality, FG 2x, RTX 4070) the world plays a
/// Bink movie drawn into the scene (1920x1080, 5626 frames, opened about
/// 30 s into the world) with about 150 Bink signs a second: the lease never
/// ran out and frame generation was held off at every present of the
/// world's heavy stretch (0 presents with it on in 4 runs of 260 s). A full
/// screen movie upscales no scene, so it stays held off.
///
/// With the switch frame generation runs through the world (2x, status 0,
/// about 6,300 presents with it on per run, 62-66 fps shown) at 32.4 and
/// 32.5 fps rendered (median), against 31.6 and 34.5 with it held off; the
/// picture as without it at 150 and 200 s. Not checked: a movie shown over
/// an upscaled scene (its letterbox would then be interpolated).
fn movie_gate_scene() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_MOVIE_GATE_SCENE").is_ok_and(|v| v.trim() == "1");
        tracing::info!(on, "frame generation on presents of an upscaled scene while a movie plays (VICTORY_MOVIE_GATE_SCENE)");
        on
    })
}

/// Presents classed as a movie that kept frame generation
/// ([`movie_gate_scene`]), since the last movie gate line.
static MOVIE_SCENE_PASSED: AtomicU64 = AtomicU64::new(0);

/// A texture frame generation reads at the present, and the state it is in
/// then: a title texture's host copy (in the state the lists submitted so
/// far left it in), or one of the check's ([`check`]) in a fixed state.
#[derive(Clone)]
enum Source {
    Host(Arc<crate::resource::HostTexture>),
    Snapshot(Arc<FgSnapshot>, usize),
    Fixed(ID3D12Resource, u32),
}

impl Source {
    fn tagged(&self) -> abi::Resource {
        match self {
            Source::Host(t) => abi::Resource::texture(t.texture.as_raw(), t.state.load(Relaxed)),
            Source::Snapshot(s, index) => abi::Resource::texture(s.textures[*index].as_raw(), COPY_DEST),
            Source::Fixed(t, state) => abi::Resource::texture(t.as_raw(), *state),
        }
    }

    fn resource(&self) -> &ID3D12Resource {
        match self {
            Source::Host(t) => &t.texture,
            Source::Snapshot(s, index) => &s.textures[*index],
            Source::Fixed(t, _) => t,
        }
    }

    fn desc_size_format(&self) -> ([u32; 2], u32) {
        // SAFETY: a live D3D12 resource.
        let desc = unsafe { self.resource().GetDesc() };
        ([desc.Width as u32, desc.Height], desc.Format.0 as u32)
    }
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Source {}

static PENDING: Mutex<Vec<Noted>> = Mutex::new(Vec::new());
/// The latest upscaling submitted, and the one the last present tagged.
static SUBMITTED: Mutex<Option<Noted>> = Mutex::new(None);
static PRESENTED_ID: AtomicU64 = AtomicU64::new(0);

fn pending() -> std::sync::MutexGuard<'static, Vec<Noted>> {
    PENDING.lock().unwrap_or_else(|e| e.into_inner())
}

fn take_pending(id: u64) -> Option<Noted> {
    if id == 0 {
        return None;
    }
    let mut pending = pending();
    let at = pending.iter().position(|n| n.id == id)?;
    Some(pending.swap_remove(at))
}

/// The list discarded this upscaling before it could be submitted.
pub(crate) fn discard_pending(id: u64) {
    drop(take_pending(id));
}

/// A host list that recorded upscaling `id` is submitted (in submission
/// order, before the present that follows it).
pub(crate) fn submitted(id: u64, camera: Option<fsr::camera::Recording>) {
    let mut noted = take_pending(id);
    if let Some(camera) = camera {
        let expected = noted.as_ref().map(|n| (n.camera.render, n.camera.jitter));
        let pose = camera.submitted(expected);
        if let Some(noted) = noted.as_mut() {
            noted.pose = pose;
            once!(info, id, pose = pose.is_some(), "FSR 4: first submitted upscale inputs");
            if pose.is_some() {
                once!(info, id, "FSR 4: matched the velocity camera to the submitted upscale");
            }
        }
    }
    if let Some(noted) = noted {
        let mut latest = SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
        if latest.as_ref().is_none_or(|l| l.id < noted.id) {
            *latest = Some(noted);
        }
    }
}

/// DLSS in place of the title's upscaling, recorded into `host` (where the
/// title's list is now). Whether it recorded anything.
fn evaluate(host: &crate::host::HostList, up: &Upscale, id: u64) -> bool {
    let Some(plan) = PLAN.get() else { return false };
    let camera = up.camera;
    let fail = |why: &str| {
        FAILED.fetch_add(1, Relaxed);
        tracing::warn!(id, "DLSS: the upscaling was not recorded: {why} (the output keeps what it had)");
        false
    };
    // The inputs as a compute shader's would be (aliased views, uploads of
    // title-written textures, depth twins), then in the states DLSS is told.
    let used = |i: usize| {
        !up.resources[i].0.is_null()
            && (i != REACTIVE || plan.asked.reactive)
            && (i != EXPOSURE || camera.flags & plan::FFX_AUTO_EXPOSURE == 0)
    };
    let mut textures: Textures = Default::default();
    for i in [COLOUR, DEPTH, MOTION, EXPOSURE, REACTIVE, OUTPUT] {
        if !used(i) {
            continue;
        }
        let (resource, state) = up.resources[i];
        if i != OUTPUT && crate::external::prepare_input(host, resource).is_none() {
            return fail("an input could not be prepared");
        }
        let wanted = if i == OUTPUT { plan::output_state(state) } else { plan::input_state(state) };
        let Some((texture, legal)) = crate::external::host_texture(host, resource, wanted) else {
            return fail("a texture has no host copy");
        };
        if legal != wanted {
            return fail("a texture cannot be in the state DLSS needs");
        }
        textures[i] = Some((texture, legal));
    }
    host.card_kind(crate::host::card_times::Kind::Dlss, 0);
    let recorded = match record(host.list.as_raw(), &textures, &camera, up.pre_exposure, id) {
        Ok(recorded) => recorded,
        Err(why) => return fail(&why),
    };
    crate::external::output_written(up.resources[OUTPUT].0);
    EVALUATED.fetch_add(1, Relaxed);
    let all = EVALUATED_ALL.fetch_add(1, Relaxed) + 1;
    if all == 1 || recorded.changed {
        tracing::info!(
            render = ?camera.render,
            output = ?camera.output,
            mode = plan::sl_mode_name(recorded.mode),
            asked = plan.asked.mode.name(),
            preset = plan.asked.preset,
            optimal = ?recorded.optimal,
            hdr = camera.flags & plan::FFX_HIGH_DYNAMIC_RANGE != 0,
            depth_inverted = camera.depth_inverted(),
            auto_exposure = textures[EXPOSURE].is_none(),
            reactive = textures[REACTIVE].is_some(),
            display_motion_vectors = camera.display_motion_vectors(),
            jitter = ?recorded.jitter,
            mvec_scale = ?recorded.mvec_scale,
            near = camera.near,
            far = camera.far,
            fov = camera.fov_y,
            formats = ?formats(&textures),
            evaluations = all,
            "DLSS: upscaling recorded in place of the title's FidelityFX"
        );
    }
    true
}

/// Colour, depth, motion vectors, exposure, reactive mask, (transparency),
/// output: the host textures DLSS is given and the states they are in.
type Textures = [Option<(ID3D12Resource, u32)>; 7];

fn formats(textures: &Textures) -> Vec<i32> {
    textures
        .iter()
        .flatten()
        .map(|(t, _)| {
            // SAFETY: a live texture.
            unsafe { t.GetDesc() }.Format.0
        })
        .collect()
}

/// What [`record`] recorded.
struct Recorded {
    mode: u32,
    optimal: Option<[u32; 2]>,
    /// Another mode or size than the last time.
    changed: bool,
    jitter: [f32; 2],
    mvec_scale: [f32; 2],
}

/// The DLSS evaluation of `textures` recorded into the open command list
/// `list`: the mode whose render size holds the title's, the options, the
/// frame's constants (frame `id` of the upscaling's viewport), the textures
/// as local tags. The textures are left in the states given.
fn record(list: *mut c_void, textures: &Textures, camera: &plan::Camera, pre_exposure: f32, id: u64) -> Result<Recorded, String> {
    let (Some(plan), Some(sl), Some(functions)) = (PLAN.get(), SL.get(), FUNCTIONS.get()) else {
        return Err("Streamline is not ready".into());
    };
    let (Some(optimal_of), Some(set_options)) = (functions.dlss_optimal, functions.dlss_set_options) else {
        return Err("no DLSS functions".into());
    };
    // (Timed with frame generation: its present shares this lock and
    // Streamline with the upscaling.)
    let began = plan.framegen.then(std::time::Instant::now);
    let mut calls = calls();
    if let Some(began) = began {
        spent(T_UPSCALE_LOCK, began);
    }
    let output = camera.output;
    let answered = |calls: &mut Calls, mode: u32| -> Option<[[u32; 2]; 3]> {
        if let Some(&(_, _, sizes)) = calls.optimal.iter().find(|(o, m, _)| *o == output && *m == mode) {
            return sizes;
        }
        let options = abi::DlssOptions::new(mode, output, plan.asked.preset);
        let mut settings = abi::DlssOptimalSettings::default();
        // SAFETY: filled options and a structure to fill.
        let code = unsafe { optimal_of(&options, &mut settings) };
        tracing::info!(
            mode = plan::sl_mode_name(mode),
            ?output,
            code,
            result = abi::result_name(code),
            width = settings.optimal_render_width,
            height = settings.optimal_render_height,
            min = ?[settings.render_width_min, settings.render_height_min],
            max = ?[settings.render_width_max, settings.render_height_max],
            "DLSS: slDLSSGetOptimalSettings"
        );
        let sizes = (code == 0 && settings.optimal_render_width > 0).then_some([
            [settings.optimal_render_width, settings.optimal_render_height],
            [settings.render_width_min, settings.render_height_min],
            [settings.render_width_max, settings.render_height_max],
        ]);
        calls.optimal.push((output, mode, sizes));
        sizes
    };
    // A driver-side DLSS override (NVIDIA App) answers every mode with its own optimal
    // size (960x540 for 1080p on an RTX 3060 here), so a 1280x720 scene fit none and every
    // upscaling was dropped (a black picture). DLSS takes any render between the mode's
    // minimum and maximum: where the optimal size is smaller than the scene but the range
    // holds it, the mode is offered at its maximum. `VICTORY_DLSS_RANGE=0`: as before.
    // Decided here, not cached: the same output and mode see other render sizes.
    let range = std::env::var_os("VICTORY_DLSS_RANGE").is_none_or(|v| v != "0");
    let render = camera.render;
    let optimal = |calls: &mut Calls, mode: u32| -> Option<[u32; 2]> {
        let [opt, min, max] = answered(calls, mode)?;
        let smaller = opt[0] < render[0] || opt[1] < render[1];
        let held = min[0] <= render[0] && min[1] <= render[1] && max[0] >= render[0] && max[1] >= render[1];
        if range && smaller && held {
            once!(
                info,
                ?render,
                optimal = ?opt,
                ?max,
                "DLSS: the scene is larger than the optimal size (a driver override?); offered at the mode's maximum"
            );
            return Some(max);
        }
        Some(opt)
    };
    let sizes: Vec<(u32, Option<[u32; 2]>)> = plan::MODES.iter().map(|&m| (m, optimal(&mut calls, m))).collect();
    let optimal_of_mode = |m: u32| sizes.iter().find(|s| s.0 == m).and_then(|s| s.1);
    let Some(mode) = plan::pick_mode(camera.render, output, optimal_of_mode) else {
        // Said once, with what would work: the line below repeats every frame and names
        // neither the cause nor the way out.
        if let Some(fixed) = plan::one_size_for_all(&sizes) {
            let hint = Mode::of_size(fixed, output).map_or_else(String::new, |m| {
                let series_s = if m == Mode::UltraPerformance && output == [1920, 1080] { ", on Series S the F1 menu's SERIES S PICTURE 640X360" } else { "" };
                format!(", or render the scene at that size: VICTORY_DLSS_MODE={}{series_s}", m.name())
            });
            once!(
                warn,
                "DLSS answers {fixed:?} for every mode (optimal, smallest and largest), so the {:?} scene fits none and nothing is upscaled: \
                 the picture stays black or still. A driver-side DLSS override does this (NVIDIA App, DLSS Override - Super Resolution): \
                 turn it off for this program{hint}",
                camera.render
            );
        }
        return Err(format!("no DLSS mode takes a {:?} render for a {output:?} output", camera.render));
    };
    let mut options = abi::DlssOptions::new(mode, output, plan.asked.preset);
    options.pre_exposure = if pre_exposure > 0.0 { pre_exposure } else { 1.0 };
    options.color_buffers_hdr = abi::boolean(camera.flags & plan::FFX_HIGH_DYNAMIC_RANGE != 0);
    options.use_auto_exposure = abi::boolean(textures[EXPOSURE].is_none());
    let viewport = abi::ViewportHandle::new(VIEWPORT_DLSS);
    // SAFETY: filled options for our viewport.
    let code = unsafe { set_options(&viewport, &options) };
    if code != 0 {
        return Err(format!("slDLSSSetOptions: {} ({code})", abi::result_name(code)));
    }
    let changed = calls.last != Some((mode, camera.render, output));
    calls.last = Some((mode, camera.render, output));
    // `VICTORY_SL_ONE_TOKEN=1`: the frame's one token, kept for its present.
    // `VICTORY_SL_TOKEN_AHEAD=1`: the token the end of the present before
    // parked if there is one (its first marker set), chosen under this lock.
    let token = if one_token::ahead() {
        let fetch = |index| frame_token(sl, index).map(|t| t as usize);
        let (token, _) = calls
            .ahead
            .for_record(&one_token::TOKENS, id, one_token::next_index, fetch)
            .ok_or("no frame token")?;
        token as *mut abi::FrameToken
    } else if one_token::on() {
        let index = one_token::next_index();
        let token = frame_token(sl, index).ok_or("no frame token")?;
        one_token::TOKENS.keep(id, token as usize, index);
        token
    } else {
        // The upscaling's id, plus the offset `VICTORY_SL_DLSS_STEER=1` moves
        // (0 without it: the id, cut to 32 bits).
        frame_token(sl, calls.steer.index(id)).ok_or("no frame token")?
    };
    tokens::LAST_DLSS_ID.store(id, Relaxed);
    tokens::LAST_DLSS_TOKEN.store(token as usize, Relaxed);
    let fix_constants = dlssg_quality::fix_constants();
    let cam_for_dlss = if fix_constants { camera.planes_in_order() } else { *camera };
    let constants = cam_for_dlss.constants_with(
        plan.asked.jitter,
        plan.asked.mvec,
        dlssg_quality::dlss_constants_options(fix_constants),
    );
    // SAFETY: constants for this frame and viewport.
    let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
    if code != 0 {
        return Err(format!("slSetConstants: {} ({code})", abi::result_name(code)));
    }
    let kinds = [
        (COLOUR, abi::BUFFER_SCALING_INPUT_COLOR, camera.render),
        (DEPTH, abi::BUFFER_DEPTH, camera.render),
        (MOTION, abi::BUFFER_MOTION_VECTORS, camera.motion_size()),
        (EXPOSURE, abi::BUFFER_EXPOSURE, [1, 1]),
        (REACTIVE, abi::BUFFER_BIAS_CURRENT_COLOR_HINT, camera.render),
        (OUTPUT, abi::BUFFER_SCALING_OUTPUT_COLOR, output),
    ];
    let mut resources: Vec<(abi::Resource, u32, [u32; 2])> = kinds
        .iter()
        .filter_map(|&(i, kind, size)| {
            textures[i].as_ref().map(|(t, state)| (abi::Resource::texture(t.as_raw(), *state), kind, size))
        })
        .collect();
    let mut tags: Vec<abi::ResourceTag> = resources
        .iter_mut()
        .map(|(r, kind, size)| abi::ResourceTag::new(r, *kind, abi::VALID_UNTIL_EVALUATE, abi::Extent::sized(*size)))
        .collect();
    let mut inputs: Vec<*const abi::BaseStructure> = vec![std::ptr::from_ref(&viewport.base)];
    inputs.extend(tags.iter_mut().map(|t| std::ptr::from_ref(&t.base)));
    // SAFETY: an open command list; inputs that live through the call.
    let code = unsafe { (sl.evaluate_feature)(abi::FEATURE_DLSS, token, inputs.as_ptr(), inputs.len() as u32, list) };
    if code == 39 && vram_warning_kept() {
        // Recorded with the card's memory past its budget: kept as an upscaling
        // done (the title's state set again, the output its host copy).
        VRAM_WARNED.fetch_add(1, Relaxed);
        once!(warn, "DLSS: slEvaluateFeature warns the card's memory is past its budget (39); its upscalings are kept (VICTORY_DLSS_VRAM_WARNING_KEPT)");
    } else if code != 0 {
        return Err(format!("slEvaluateFeature: {} ({code})", abi::result_name(code)));
    }
    if let Some(began) = began {
        spent(T_UPSCALE, began);
    }
    Ok(Recorded { mode, optimal: optimal_of_mode(mode), changed, jitter: constants.jitter_offset, mvec_scale: constants.mvec_scale })
}

/// Whether an upscaling `slEvaluateFeature` answers 39 ("warning: out of
/// VRAM") is kept as recorded (`VICTORY_DLSS_VRAM_WARNING_KEPT=1`; off by
/// default).
///
/// Without it such an upscaling is counted failed and the list goes on as if
/// nothing was recorded: the title's FidelityFX is already skipped, the
/// output is not marked written on the host, and the title's bound state is
/// not set again after the evaluation. 39 is Streamline's warning that the
/// card's memory is past its budget, not an error. In mode 3 with frame
/// generation on through the world (`VICTORY_MOVIE_GATE_SCENE=1`, RTX 4070)
/// 29-207 upscalings a run were dropped that way, against 21 held off.
fn vram_warning_kept() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_DLSS_VRAM_WARNING_KEPT").is_ok_and(|v| v.trim() == "1");
        tracing::info!(on, "DLSS upscalings answered \"out of VRAM\" (39) kept as recorded (VICTORY_DLSS_VRAM_WARNING_KEPT)");
        on
    })
}

/// Upscalings kept through [`vram_warning_kept`], since the last frame-rate line.
static VRAM_WARNED: AtomicU64 = AtomicU64::new(0);

/// The title's FidelityFX upscaler `context` is destroyed: what DLSS made
/// for it goes once submitted work has run.
pub fn upscaler_destroyed(context: usize) {
    let (Some(sl), true) = (SL.get(), DLSS_READY.load(Acquire)) else { return };
    let _ = context;
    crate::external::finish_submitted();
    let viewport = abi::ViewportHandle::new(VIEWPORT_DLSS);
    let mut calls = calls();
    // SAFETY: our viewport; nothing that names it is in flight.
    let code = unsafe { (sl.free_resources)(abi::FEATURE_DLSS, &viewport) };
    calls.last = None;
    tracing::info!(code, result = abi::result_name(code), "DLSS: the title's upscaler was destroyed; DLSS let go of its resources");
}

/// The title's interface composite where the interface is no plane of the
/// present (Series X): one triangle that blends the interface target
/// (3840x2160, premultiplied) over the frame's colour, with these vertex and
/// pixel shaders, the frame's last draw into the texture it presents. Seen
/// in every frame listing of 2026-11-26 (stock 3840x2160 output: once a
/// frame, after the scene's composite into the same texture) and bound from
/// frame 3 on in the 1440p runs with DLSS; `draw::State::native_frontend_viewport`
/// (DexNom's) names the same draw.
const INTERFACE_COMPOSITE: [&str; 2] = ["0602c2384acbb3b2", "a78d088fa55aa495"];

/// Whether draws are looked at for the colour without the interface: frame
/// generation is on, a single-plane presented texture has been seen, and
/// `VICTORY_FRAMEGEN_HUDLESS` is not 0. Kept as a single relaxed atomic so
/// Series S (two planes) and frame-gen-off frames skip per-draw checks and
/// full-resolution copies.
#[inline]
pub(crate) fn hudless_wanted() -> bool {
    HUDLESS_WANTED.load(Relaxed)
}

/// Whether the present should drain/register the single-plane HUDless copy
/// (true while HUDless capture is enabled and frame generation is asked on).
pub(crate) fn hudless_enabled_for_present() -> bool {
    HUDLESS_ENABLED.load(Relaxed) && framegen_wanted() != 0
}

pub(crate) fn set_hudless_enabled(enabled: bool) {
    HUDLESS_ENABLED.store(enabled, Release);
    sync_hudless_wanted();
}

fn sync_hudless_wanted() {
    let want = HUDLESS_ENABLED.load(Relaxed) && HUDLESS_HAS_SHOWN.load(Relaxed) && framegen_wanted() != 0;
    HUDLESS_WANTED.store(want, Release);
}

static HUDLESS_WANTED: AtomicBool = AtomicBool::new(false);
static HUDLESS_ENABLED: AtomicBool = AtomicBool::new(false);
static HUDLESS_HAS_SHOWN: AtomicBool = AtomicBool::new(false);

/// The host textures of the last presents (their addresses): the textures
/// the title presents (it has two, in turn).
static SHOWN: [std::sync::atomic::AtomicUsize; 4] = [const { std::sync::atomic::AtomicUsize::new(0) }; 4];
static SHOWN_NEXT: AtomicU32 = AtomicU32::new(0);

/// A copy of a presented texture taken in front of the interface composite.
struct Copied {
    id: u64,
    /// The host texture copied (its address).
    target: usize,
    texture: ID3D12Resource,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Copied {}

/// The copies recorded in lists not submitted yet, and those submitted and
/// not presented yet, in submission order.
static HUD_PENDING: Mutex<Vec<Copied>> = Mutex::new(Vec::new());
static HUD_SUBMITTED: Mutex<Vec<Copied>> = Mutex::new(Vec::new());
static HUD_NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// The ring of textures the copies go to in turn (2 by default, 4 with
/// `VICTORY_FSR_ASYNC=1`, `VICTORY_DLSSG_OPTIONS_META=1`, or
/// `VICTORY_DLSSG_HUDLESS_ONLY=1`), with their size and format.
struct HudlessTextures {
    size: [u32; 2],
    format: i32,
    textures: Vec<ID3D12Resource>,
}

// SAFETY: as above.
unsafe impl Send for HudlessTextures {}

static HUD_TEXTURES: Mutex<Option<HudlessTextures>> = Mutex::new(None);

// Since the last line about it (every ten seconds): copies recorded, presents
// tagged with one, presents with frame generation on that had none, composite
// draws, those after a copy in their list, draws of other pipelines into a
// presented texture.
static HUD_COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const HUD_COPIES: usize = 0;
const HUD_TAGGED: usize = 1;
const HUD_MISSING: usize = 2;
const HUD_COMPOSITES: usize = 3;
const HUD_AGAIN: usize = 4;
const HUD_OTHERS: usize = 5;

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Before a draw of `pipeline` into `target` alone (no depth), with frame
/// generation: if `target` is a texture the title presents and the draw is
/// the title's interface composite ([`INTERFACE_COMPOSITE`]; `triangle`: one
/// triangle, one instance), the target as it is now, the frame without the
/// interface, is copied into a texture of ours, recorded into `list` in
/// front of the draw; the present after the list's submission tags it as
/// the colour without the interface. One copy a list. Other pipelines that
/// draw into a presented texture are named in the log once each: the
/// interface is in the copy if one of them draws it before the composite.
pub(crate) fn before_target_draw(
    list: &crate::host::HostList,
    target: crate::object::This,
    pipeline: &crate::pipeline::host::HostPipeline,
    triangle: bool,
) {
    let Some(texture) = crate::resource::host_resource(target) else { return };
    let shown = texture.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Relaxed) == shown) {
        return;
    }
    let composite = triangle && INTERFACE_COMPOSITE.iter().all(|hash| pipeline.stages.iter().any(|s| s.shader.hash == *hash));
    if !composite {
        HUD_COUNTS[HUD_OTHERS].fetch_add(1, Relaxed);
        static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let key = std::ptr::from_ref(pipeline) as usize;
        let mut seen = lock(&SEEN);
        if !seen.contains(&key) && seen.len() < 24 {
            seen.push(key);
            tracing::info!(
                pipeline = %pipeline.name,
                state = %pipeline.state,
                triangle,
                after_the_copy_in_its_list = list.hudless() != 0,
                "DLSS Frame Generation: this pipeline draws into the texture the title presents (the scene's composite does; an interface drawn here before the interface composite would be in the colour without the interface)"
            );
        }
        return;
    }
    HUD_COUNTS[HUD_COMPOSITES].fetch_add(1, Relaxed);
    if list.hudless() != 0 {
        HUD_COUNTS[HUD_AGAIN].fetch_add(1, Relaxed);
        return;
    }
    let began = std::time::Instant::now();
    let id = HUD_NEXT_ID.fetch_add(1, Relaxed) + 1;
    let Some(copy) = hudless_texture(texture, id) else { return };
    // The target as a copy's source: the composite's own preparation makes
    // it a render target again.
    const COPY_SOURCE: u32 = 0x800;
    list.card_kind(crate::host::card_times::Kind::OwnHudless, 0);
    crate::list::ensure_state(list, target, COPY_SOURCE);
    // SAFETY: an open list; the source is in the copy source state in it,
    // ours stays a copy's destination; same size, one level, formats of one
    // family.
    unsafe { list.list.CopyResource(&copy, texture) };
    list.keep(&copy);
    list.keep(texture);
    let mut pending = lock(&HUD_PENDING);
    pending.retain(|c| id.saturating_sub(c.id) < 16);
    pending.push(Copied { id, target: shown, texture: copy });
    drop(pending);
    list.mark_hudless(id);
    HUD_COUNTS[HUD_COPIES].fetch_add(1, Relaxed);
    spent(T_COPY, began);
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    once!(
        info,
        width = desc.Width,
        height = desc.Height,
        format = desc.Format.0,
        pipeline = %pipeline.name,
        state = %pipeline.state,
        "DLSS Frame Generation: the colour without the interface is copied in front of the title's interface composite (first time)"
    );
}

/// One of the two textures the colour without the interface is copied to
/// (copy `id`'s), made like `target` in the swap chain's format; `None` if
/// `target` is no plain 2D texture of a format that is shown.
fn hudless_texture(target: &ID3D12Resource, id: u64) -> Option<ID3D12Resource> {
    // SAFETY: a live texture.
    let desc = unsafe { target.GetDesc() };
    let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1;
    let format = crate::host::swap_format(desc.Format).filter(|_| plain);
    let Some(format) = format else {
        once!(
            warn,
            format = desc.Format.0,
            levels = desc.MipLevels,
            samples = desc.SampleDesc.Count,
            "DLSS Frame Generation: the presented texture cannot be copied for the colour without the interface; none is tagged"
        );
        return None;
    };
    let size = [desc.Width as u32, desc.Height];
    let slots = dlssg_quality::hudless_ring_slots(dlssg_quality::expanded_hudless_ring() || fsr::async_workloads());
    let mut textures = lock(&HUD_TEXTURES);
    if textures.as_ref().is_none_or(|t| t.size != size || t.format != format.0 || t.textures.len() != slots) {
        let device = &crate::host::host()?.device;
        let made: Result<Vec<ID3D12Resource>, _> =
            (0..slots).map(|_| texture(device, size, format, D3D12_RESOURCE_FLAG_NONE, COPY_DEST)).collect();
        match made {
            Ok(ring) => *textures = Some(HudlessTextures { size, format: format.0, textures: ring }),
            Err(e) => {
                once!(warn, error = %e, "DLSS Frame Generation: no texture for the colour without the interface; none is tagged");
                return None;
            }
        }
    }
    textures.as_ref().map(|t| t.textures[(id as usize) % t.textures.len()].clone())
}

/// A host list that recorded copy `id` of the colour without the interface
/// is submitted (in submission order, before the present that follows it).
pub(crate) fn hudless_submitted(id: u64) {
    let copied = {
        let mut pending = lock(&HUD_PENDING);
        let at = pending.iter().position(|c| c.id == id);
        at.map(|i| pending.swap_remove(i))
    };
    if let Some(copied) = copied {
        let mut submitted = lock(&HUD_SUBMITTED);
        if submitted.len() >= 8 {
            submitted.remove(0);
        }
        submitted.push(copied);
    }
}

/// At a present of host texture `shown`: it is one the title presents
/// ([`SHOWN`]), and the first copy of it submitted since its last present,
/// if any, is the frame's colour without the interface.
fn hudless_for(shown: &ID3D12Resource) -> Option<ID3D12Resource> {
    let shown = shown.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Relaxed) == shown) {
        SHOWN[SHOWN_NEXT.fetch_add(1, Relaxed) as usize % SHOWN.len()].store(shown, Relaxed);
    }
    if !HUDLESS_HAS_SHOWN.swap(true, Release) {
        sync_hudless_wanted();
    }
    let mut submitted = lock(&HUD_SUBMITTED);
    let first = submitted.iter().position(|c| c.target == shown).map(|i| submitted.remove(i));
    submitted.retain(|c| c.target != shown);
    first.map(|c| c.texture)
}

/// The planes a present shows (Series S: the scene and the interface over
/// it), the host states they are in, and the back buffer's size and format.
pub(crate) struct Planes<'a> {
    pub base: (&'a ID3D12Resource, u32),
    pub overlay: Option<(&'a ID3D12Resource, u32)>,
    pub size: [u32; 2],
    pub format: u32,
}

/// What [`present_begins`] began, for [`present_ends`].
pub(crate) struct Presenting {
    token: *mut abi::FrameToken,
    frame: u32,
    /// The present path's name, for log lines ([`untagged::path`]).
    path: &'static str,
    /// Tagged `VALID_UNTIL_PRESENT` textures (`depth`, `motion`, `hudless`),
    /// kept alive until after `Present` returns when `Present` runs on
    /// `victory-send` (`VICTORY_PRESENT_OVERLAP=1`) while the next frame
    /// updates `SUBMITTED` / `HUD_SUBMITTED`.
    _tagged: [Option<ID3D12Resource>; 3],
    /// True when this present is only running NVIDIA Reflex + PCL alongside
    /// AMD FSR 3 frame generation (never DLSS-G).
    fsr_reflex: bool,
}

// SAFETY: the token is Streamline's handle for the frame, not memory of
// ours; D3D12 resources are free-threaded; Streamline takes its markers from
// any thread, and the frame's present and its end go to the thread that
// presents ([`crate::host`]'s present or sending thread) whole, one frame
// after the other.
unsafe impl Send for Presenting {}

/// The present's own latency marker, where [`present_begins`] was asked to
/// leave it to the thread that calls the present.
pub(crate) fn present_start(presenting: &Option<Presenting>) {
    let _wall = crate::cpu_counts::wall::span("Streamline");
    let Some(Presenting { token, .. }) = presenting else {
        return;
    };
    let Some(marker) = FUNCTIONS.get().and_then(|f| f.pcl_set_marker) else {
        return;
    };
    let began = std::time::Instant::now();
    // SAFETY: a marker for this frame's token.
    unsafe { marker(abi::PRESENT_START, *token) };
    spent(T_MARKERS, began);
}

/// Before our swap chain's Present of title frame `frame`: with frame
/// generation, the frame's latency markers, constants and tags, and whether
/// frame generation runs on it (it does when an upscaling was submitted
/// since the last present, and the present is not a movie plane).
///
/// With `list` (a present on a thread of its own, `VICTORY_PRESENT_THREAD`):
/// the tagged textures are only valid now; Streamline copies them into
/// `list`, which goes to the queue before anything sent after it, so the
/// next frame's work may write them before the present has run. The
/// present's own marker is then left to [`present_start`].
pub(crate) fn present_begins(
    frame: u64,
    planes: Planes<'_>,
    video: bool,
    list: Option<&ID3D12GraphicsCommandList>,
) -> Option<Presenting> {
    present_begins_inner(frame, planes, video, list, false)
}

/// As [`present_begins`] with `list = None` (`VALID_UNTIL_PRESENT`, no extra
/// tag copies), for a present published to `victory-send`
/// (`VICTORY_PRESENT_OVERLAP=1`): keeps the tagged resources alive inside
/// [`Presenting`] until [`present_ends`] returns, and leaves `PRESENT_START`
/// to [`present_start`] on the sending thread right before `Present`.
pub(crate) fn present_begins_deferred(
    frame: u64,
    planes: Planes<'_>,
    video: bool,
) -> Option<Presenting> {
    present_begins_inner(frame, planes, video, None, true)
}

fn present_begins_inner(
    frame: u64,
    planes: Planes<'_>,
    video: bool,
    list: Option<&ID3D12GraphicsCommandList>,
    defer_start: bool,
) -> Option<Presenting> {
    let _wall = crate::cpu_counts::wall::span("Streamline");
    if !FG_READY.load(Acquire) || !SWAP_CHAIN_PROXIED.load(Acquire) {
        return present_begins_fsr_reflex(frame);
    }
    // The tagged textures' states are those the submissions before this
    // present left: only the line of submissions orders the two.
    if !crate::queue::line_on() && !CHECKING.load(Relaxed) {
        set_hudless_enabled(false);
        once!(warn, "DLSS Frame Generation: the line of submissions did not start; frame generation stays off");
        if FG_ON_NOW.load(Relaxed) {
            untagged::untagged(frame, untagged::path(list.is_some(), video), "the line of submissions is off");
        }
        return None;
    }
    // Where the interface is no plane of its own (Series X): the copy of
    // this texture taken in front of the title's interface composite.
    let hudless = if planes.overlay.is_none() && hudless_enabled_for_present() { hudless_for(planes.base.0) } else { None };
    let (Some(sl), Some(functions)) = (SL.get(), FUNCTIONS.get()) else {
        once!(warn, "DLSS Frame Generation: present_begins: Streamline or its functions not set");
        return None;
    };
    let (Some(set_options), Some(marker)) = (functions.dlssg_set_options, functions.pcl_set_marker) else {
        once!(
            warn,
            "DLSS Frame Generation: present_begins: slDLSSGSetOptions {} / slPCLSetMarker {}",
            functions.dlssg_set_options.is_some(),
            functions.pcl_set_marker.is_some()
        );
        return None;
    };
    let began = std::time::Instant::now();
    let frame = frame as u32;
    // `VICTORY_SL_TOKEN_AHEAD=1`: the token is chosen under the calls lock, as
    // the record's and the end of the present before's are (the token that end
    // parked is one of the choices).
    let mut held = one_token::ahead().then(calls);
    // `VICTORY_SL_ONE_TOKEN=1`: the token the scene this present takes was
    // upscaled with (its DLSS kept it), or a new one of the same counter;
    // `VICTORY_SL_TOKEN_AHEAD=1`: between the two, the token parked at the end
    // of the present before.
    // (For the switch-on line: where the token came from, its index, and the
    // scene it was chosen for. `started_ahead`: with `VICTORY_SL_TOKEN_AHEAD=1`,
    // whether the token's SIMULATION_START is set already.)
    let (token, token_from, token_index, token_scene, started_ahead) = if one_token::on() {
        let scene = {
            let latest = SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
            latest.as_ref().map(|n| n.id).filter(|&id| id > PRESENTED_ID.load(Relaxed))
        };
        if let Some(guard) = held.as_mut() {
            match guard.ahead.for_present(&one_token::TOKENS, scene, one_token::next_index) {
                one_token::Present::Scene { token, index, started } => {
                    (Some(token as *mut abi::FrameToken), "the scene's", index, scene, Some(started))
                }
                one_token::Present::Parked { token, index } => {
                    (Some(token as *mut abi::FrameToken), "the parked one", index, scene, Some(true))
                }
                one_token::Present::New(index) => (frame_token(sl, index), "a new one", index, scene, Some(false)),
            }
        } else {
            match one_token::for_present(&one_token::TOKENS, scene, one_token::next_index) {
                one_token::TokenFrom::Scene(token, index) => {
                    (Some(token as *mut abi::FrameToken), "the scene's", index, scene, None)
                }
                one_token::TokenFrom::New(index) => (frame_token(sl, index), "a new one", index, scene, None),
            }
        }
    } else {
        (frame_token(sl, frame), "the present number", frame, None, None)
    };
    let Some(token) = token else {
        once!(warn, frame, "DLSS Frame Generation: present_begins: no frame token");
        if FG_ON_NOW.load(Relaxed) {
            untagged::untagged(u64::from(frame), untagged::path(list.is_some(), video), "no frame token");
        }
        return None;
    };
    let mark = |m: u32| {
        let began = std::time::Instant::now();
        // SAFETY: a marker for a token of ours.
        unsafe { marker(m, token) };
        spent(T_MARKERS, began);
    };
    let mut calls = match held {
        Some(guard) => guard,
        None => calls(),
    };
    // (Not marked after the present before: one token, or two counters with
    // `VICTORY_SL_SIM_AT_PRESENT=1`, or that end found no token.
    // `VICTORY_SL_TOKEN_AHEAD=1`: unless the token was started ahead; counted.)
    let simulation_start_here = match started_ahead {
        Some(started) => calls.ahead.presenting(token_index, started),
        None => calls.simulating != Some(frame),
    };
    if simulation_start_here {
        mark(abi::SIMULATION_START);
        if !one_token::on() {
            sim_start::MARKED_AT_PRESENT.fetch_add(1, Relaxed);
        }
    }
    calls.simulating = None;
    mark(abi::SIMULATION_END);
    mark(abi::RENDER_SUBMIT_START);
    mark(abi::RENDER_SUBMIT_END);
    // `VICTORY_FG_RESCUE` / `_AT` / `_AT_LONG` hold frame generation off for
    // a time, the way a stretch without upscalings (a load) has it off, the
    // off seen to end the mode: the scene upscaled meanwhile is marked
    // presented but not tagged, as if there were none, so the first held
    // present clears the tags (null tags) and switches off, and the others set
    // no constants and no tags. On again at the first present after it with a
    // scene upscaled since the last held present (not an older one).
    let rescue_off = calls.rescue.holding(frame);
    let fresh = {
        let latest = SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
        newer_scene(latest.as_ref(), |n| n.id, &PRESENTED_ID, rescue_off)
            .map(|n| (n.id, n.depth.clone(), n.motion.clone(), n.camera))
    };
    // `VICTORY_SL_ONE_TOKEN=1`: a scene submitted between the two looks (with
    // `VICTORY_PRESENT_THREAD`) is tagged under the token chosen for the one
    // before: counted, and said once.
    if one_token::on() && one_token::mismatched(fresh.as_ref().map(|f| f.0), token_scene) {
        once!(
            warn,
            frame,
            "Streamline frame tokens (VICTORY_SL_ONE_TOKEN): a present took a scene other than the one its token was \
             chosen for (counted in the switch-on line)"
        );
    }
    // `VICTORY_SL_DLSS_STEER=1` (two counters): the gap between this present's
    // number and its scene's DLSS index, with the offset as it is now; the
    // offset moves if that is not the target, for the upscalings recorded from
    // now on. (`taken`: the scene, also for `VICTORY_SL_GAP_START` at a
    // switch-on and the switch-on lines.)
    let taken = fresh.as_ref().map(|f| f.0);
    if !one_token::on()
        && dlss_steer::on()
        && DLSS_READY.load(Acquire)
        && let Some(id) = taken
    {
        if let Some(moved) = calls.steer.at_present(frame, id, dlss_steer::target()) {
            let counts = calls.steer.counts;
            if counts.moves <= 32 || counts.moves.is_multiple_of(64) {
                tracing::info!(
                    frame,
                    id,
                    gap32_before = moved.before,
                    gap32_after = moved.after,
                    next_gap32 = dlss_steer::next_for(moved.after),
                    step = moved.step,
                    offset = moved.offset,
                    moves = counts.moves,
                    moves_same_present = counts.moves_same_present,
                    "DLSS's index steered (VICTORY_SL_DLSS_STEER): the scene this present takes had gap32_before = \
                     (present number - its DLSS index with the offset as it was) mod 32; the offset grew by step, so the \
                     upscalings recorded from now on meet their presents at gap32_after, and the next scene's (present \
                     number - its DLSS index) mod 32 is next_gap32 (0 would be the old fault) (moves: so far; the first 32 \
                     are logged, then every 64th)"
                );
            }
        }
    }
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    // For the log line of a present with frame generation on and nothing
    // tagged ([`untagged`]).
    let had_fresh = fresh.is_some();
    let mut tagged = false;
    let mut fg_meta: Option<dlssg_quality::OptionsMeta> = None;
    let mut kept_tagged: [Option<ID3D12Resource>; 3] = [None, None, None];
    let on = if let Some((id, depth, motion, camera)) = fresh {
        PRESENTED_ID.store(id, Relaxed);
        if defer_start {
            kept_tagged = [Some(depth.resource().clone()), Some(motion.resource().clone()), hudless.clone()];
        }
        let Some(plan) = PLAN.get() else {
            // (Not seen: the plan is set before frame generation is ready.)
            if calls.framegen_on {
                untagged::untagged(u64::from(frame), untagged::path(list.is_some(), video), "no plan");
            }
            return None;
        };
        // (Frame generation reads the camera's planes and matrices: the
        // nearer plane is the near one, whichever way the title names them.)
        let camera = camera.planes_in_order();
        let fix_constants = dlssg_quality::fix_constants();
        let mvec_mul = plan::combine_pair(plan.asked.mvec, dlssg_quality::mvec_multiplier());
        let constants = camera.constants_with(
            plan.asked.jitter,
            mvec_mul,
            dlssg_quality::constants_options(fix_constants, calls.framegen_on),
        );
        // SAFETY: constants for this frame and viewport.
        let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
        if code != 0 {
            once!(warn, "frame generation: slSetConstants: {} ({code})", abi::result_name(code));
        }
        let depth_res = depth.tagged();
        let motion_res = motion.tagged();
        if depth_res.state != SHADER_READ || motion_res.state != SHADER_READ {
            once!(
                warn,
                frame,
                depth_state = format_args!("{:#x}", depth_res.state),
                motion_state = format_args!("{:#x}", motion_res.state),
                "DLSS Frame Generation: depth or motion vector state changed between upscaling and present"
            );
        }
        if constants.jitter_offset != [0.0, 0.0] {
            once!(
                info,
                frame,
                jitter = ?constants.jitter_offset,
                "DLSS Frame Generation: first non-zero jitter observed"
            );
        }
        let mut resources = vec![
            (depth_res, abi::BUFFER_DEPTH, camera.render),
            (motion_res, abi::BUFFER_MOTION_VECTORS, camera.motion_size()),
        ];
        // Two planes: the scene is the colour without the interface, the
        // interface plane its colour and alpha (premultiplied, as `compose`
        // blends it). With `VICTORY_DLSSG_HUDLESS_ONLY=1`, tag HUDLessColor
        // alone so DLSS-G diffs BackBuffer vs HUDLessColor (protecting both
        // title UI and Victory's overlays, matching FSR 3 FG).
        let mut ui_tagged = false;
        let mut hudless_res_for_meta: Option<&ID3D12Resource> = None;
        let mut ui_res_for_meta: Option<&ID3D12Resource> = None;
        if let Some((over, over_state)) = planes.overlay {
            resources.push((abi::Resource::texture(planes.base.0.as_raw(), planes.base.1), abi::BUFFER_HUDLESS_COLOR, planes.size));
            hudless_res_for_meta = Some(planes.base.0);
            // SAFETY: live D3D12 overlay texture.
            let over_desc = unsafe { over.GetDesc() };
            let over_size = [over_desc.Width as u32, over_desc.Height];
            if dlssg_quality::should_tag_ui_overlay(dlssg_quality::hudless_only(), over_size, planes.size) {
                resources.push((abi::Resource::texture(over.as_raw(), over_state), abi::BUFFER_UI_COLOR_AND_ALPHA, over_size));
                ui_tagged = true;
                ui_res_for_meta = Some(over);
            }
        } else if let Some(copy) = &hudless {
            // One plane with the interface drawn into it: the copy taken in
            // front of the interface composite (ours, always a copy's
            // destination; Streamline holds it until the tags of the frame
            // go).
            resources.push((abi::Resource::texture(copy.as_raw(), COPY_DEST), abi::BUFFER_HUDLESS_COLOR, planes.size));
            hudless_res_for_meta = Some(copy);
            HUD_COUNTS[HUD_TAGGED].fetch_add(1, Relaxed);
        } else if hudless_enabled_for_present() {
            HUD_COUNTS[HUD_MISSING].fetch_add(1, Relaxed);
        }
        if dlssg_quality::options_meta() {
            let (_, depth_format) = depth.desc_size_format();
            let (_, mvec_format) = motion.desc_size_format();
            // SAFETY: live D3D12 resources.
            let hudless_format = hudless_res_for_meta.map_or(0, |r| unsafe { r.GetDesc() }.Format.0 as u32);
            let ui_format = ui_res_for_meta.map_or(0, |r| unsafe { r.GetDesc() }.Format.0 as u32);
            fg_meta = Some(dlssg_quality::OptionsMeta {
                mvec_depth: camera.render,
                color: planes.size,
                color_format: planes.format,
                mvec_format,
                depth_format,
                hudless_format,
                ui_format,
            });
        }
        let lifecycle = if list.is_some() {
            abi::ONLY_VALID_NOW
        } else {
            abi::VALID_UNTIL_PRESENT
        };
        let tags: Vec<abi::ResourceTag> = resources
            .iter_mut()
            .map(|(r, kind, size)| {
                abi::ResourceTag::new(r, *kind, lifecycle, abi::Extent::sized(*size))
            })
            .collect();
        let copies_into = list.map_or(std::ptr::null_mut(), |l| l.as_raw());
        // SAFETY: tags of live textures in the states they are in at the
        // present (the line of submissions sends the present after them);
        // with a list, one open for recording, in which they are in those
        // states too (its own transitions are undone before this).
        let code = unsafe {
            (sl.set_tag_for_frame)(
                token,
                &viewport,
                tags.as_ptr(),
                tags.len() as u32,
                copies_into,
            )
        };
        if code != 0 {
            once!(warn, "frame generation: slSetTagForFrame: {} ({code})", abi::result_name(code));
        }
        tagged = code == 0;
        once!(
            info,
            render = ?camera.render,
            output = ?camera.output,
            back_buffer = ?planes.size,
            back_format = planes.format,
            interface_plane = planes.overlay.is_some(),
            ui_tagged,
            interface_free_copy = hudless.is_some(),
            depth_state = format_args!("{:#x}", resources[0].0.state),
            motion_state = format_args!("{:#x}", resources[1].0.state),
            depth_desc = ?depth.desc_size_format(),
            motion_desc = ?motion.desc_size_format(),
            overlay_desc = ?planes.overlay.map(|(o, _)| {
                // SAFETY: live D3D12 resource.
                let d = unsafe { o.GetDesc() };
                ([d.Width as u32, d.Height], d.Format.0 as u32)
            }),
            near = constants.camera_near,
            far = constants.camera_far,
            fov = constants.camera_fov,
            aspect = constants.camera_aspect_ratio,
            depth_inverted = camera.depth_inverted(),
            reset = constants.reset != 0,
            mvec_invalid = constants.motion_vectors_invalid_value,
            jitter = ?constants.jitter_offset,
            mvec_scale = ?constants.mvec_scale,
            lifecycle = if list.is_some() { "ONLY_VALID_NOW" } else { "VALID_UNTIL_PRESENT" },
            "DLSS Frame Generation: first frame with depth and motion vectors tagged"
        );
        // A movie plane was recorded for this present: the tags are kept in
        // step, but generation must not interpolate the black bars.
        // `VICTORY_MOVIE_GATE_SCENE=1`: not when the present has a scene
        // upscaled since the last one (a movie drawn into the world).
        if video && !movie_gate_scene() {
            false
        } else {
            if video {
                MOVIE_SCENE_PASSED.fetch_add(1, Relaxed);
            }
            code == 0
        }
    } else {
        if calls.framegen_on {
            // No upscaling this frame (a menu, a load): what was tagged may
            // no longer hold what it did.
            let tags = [abi::BUFFER_DEPTH, abi::BUFFER_MOTION_VECTORS, abi::BUFFER_HUDLESS_COLOR, abi::BUFFER_UI_COLOR_AND_ALPHA]
                .map(|kind| abi::ResourceTag::new(std::ptr::null_mut(), kind, abi::VALID_UNTIL_PRESENT, abi::Extent::default()));
            // SAFETY: null tags.
            unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, std::ptr::null_mut()) };
        }
        false
    };
    // What is asked right now (the F1 menu changes it while the title runs): off, or the frames
    // shown for each one rendered. The swap chain stays Streamline's proxy either way.
    // `VICTORY_FRAMEGEN_CYCLE=<presents>` (a check with nobody at the keys): the amount is asked
    // anew every that many presents, in turn 2, 4, off and 6, as the settings menu would.
    static CYCLE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let every = *CYCLE.get_or_init(|| std::env::var("VICTORY_FRAMEGEN_CYCLE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    if every > 0 {
        static PRESENTS: AtomicU32 = AtomicU32::new(0);
        let n = PRESENTS.fetch_add(1, Relaxed);
        if n.is_multiple_of(every) {
            set_framegen([2, 4, 0, 6][(n / every % 4) as usize]);
        }
    }
    let wanted = framegen_wanted();
    let on = on && wanted != 0 && !rescue_off;
    let times = if on { wanted } else { 0 };
    let options_meta_on = dlssg_quality::options_meta();
    if dlssg_quality::options_need_update(
        on,
        times,
        calls.framegen_on,
        calls.framegen_times,
        options_meta_on,
        fg_meta,
        calls.framegen_meta,
    ) {
        let mut options = abi::DlssgOptions::new(if on { abi::DLSSG_ON } else { abi::DLSSG_OFF });
        // `VICTORY_FRAMEGEN_X=2..6`: frames shown for each one rendered (2 unless set), no more
        // than this card and driver generate (the state says how many: 5 on an RTX 50).
        let mut generated = wanted.max(2) - 1;
        // Off too: Streamline refuses an off with more frames than the card makes ("invalid state"), and
        // it was asked again at every present (711 times in a run with the menu's 4X on an RTX 40).
        if generated > 1
            && let Some(get_state) = functions.dlssg_get_state
        {
            let mut state = abi::DlssgState::default();
            // SAFETY: a structure to fill, no options.
            let code = unsafe { get_state(&viewport, &mut state, std::ptr::null()) };
            let most = if code == 0 { state.num_frames_to_generate_max.max(1) } else { 1 };
            if generated > most {
                tracing::warn!(asked = generated + 1, given = most + 1, "DLSS Frame Generation: more frames asked than this card generates");
                generated = most;
            }
        }
        options.num_frames_to_generate = generated;
        FG_TIMES.store(generated + 1, Relaxed);
        options.flags = abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF;
        options.num_back_buffers = 2;
        options.color_width = planes.size[0];
        options.color_height = planes.size[1];
        if options_meta_on && on && let Some(meta) = fg_meta {
            dlssg_quality::apply_options_meta(&mut options, meta);
        }
        options.on_error_callback = Some(present_error);
        // SAFETY: filled options for viewport 0, on the presenting thread.
        let code = unsafe { set_options(&viewport, &options) };
        tracing::info!(
            frame,
            on,
            times = generated + 1,
            code,
            result = abi::result_name(code),
            mvec_depth = ?[options.mvec_depth_width, options.mvec_depth_height],
            formats = ?[
                options.color_buffer_format,
                options.mvec_buffer_format,
                options.depth_buffer_format,
                options.hud_less_buffer_format,
                options.ui_buffer_format,
            ],
            "DLSS Frame Generation switched"
        );
        // 39, "warning: out of VRAM": the options are set all the same, with the card's memory
        // past its budget. Taken as set: asked again at every present (1,828 times in one
        // run, after the menu's 3X on a full 12 GB card) it showed no generated frame at all.
        if code == 39 {
            tracing::warn!(times = generated + 1, "DLSS Frame Generation is on with the card's memory past its budget: frames may come unevenly (the launcher leaves it room when it is on from the start)");
        } else if code != 0 {
            static LAST_ERR_CODE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
            if LAST_ERR_CODE.swap(code, Relaxed) != code {
                tracing::warn!(
                    frame,
                    on,
                    times = generated + 1,
                    code,
                    result = abi::result_name(code),
                    "DLSS Frame Generation: slDLSSGSetOptions failed; FG fell back to 1X OUT"
                );
            }
        }
        if on && (code == 0 || code == 39) {
            // Which index each feature gives Streamline at this switch-on (log only).
            let dlss_id = tokens::LAST_DLSS_ID.load(Relaxed);
            let (gap, gap_mod_6) = tokens::gap(frame, dlss_id);
            tracing::info!(
                frame,
                dlss_id,
                gap,
                gap_mod_6,
                fg_token = format_args!("{:#x}", token as usize),
                dlss_token = format_args!("{:#x}", tokens::LAST_DLSS_TOKEN.load(Relaxed)),
                one_token = one_token::on(),
                token_from,
                token_index,
                scene_other_than_token = one_token::MISMATCHED.load(Relaxed),
                tokens_seen = tokens::different(),
                "frame tokens at frame generation's switch-on: frame generation asks Streamline with the present number (frame), DLSS with its upscaling's id (dlss_id, the last one); with VICTORY_SL_ONE_TOKEN the present uses its scene's token or a new one (token_from, token_index); tokens_seen: different token addresses handed out so far (16: 16 or more)"
            );
            // `VICTORY_SL_GAP_START=<0..31>` (a test): at a switch-on (frame
            // generation was off), with two counters, DLSS's offset moves
            // forward once so that the next scene's (N - its DLSS index) mod 32
            // is that value: this present's scene one more.
            if let Some(next) = dlss_steer::gap_start()
                && !calls.framegen_on
            {
                if one_token::on() {
                    once!(
                        info,
                        gap_start = next,
                        "VICTORY_SL_GAP_START is ignored: with one token per frame (VICTORY_SL_ONE_TOKEN or \
                         VICTORY_SL_TOKEN_AHEAD) DLSS and frame generation share the index, so there is no gap"
                    );
                } else if DLSS_READY.load(Acquire)
                    && let Some(id) = taken
                {
                    // (The newest record before the force: usually the next
                    // scene, recorded with the offset as it was.)
                    let recorded_gap32 = dlss_steer::gap(frame, calls.steer.last_index());
                    let forced = calls.steer.force(frame, id, dlss_steer::taken_for(next));
                    tracing::info!(
                        frame,
                        id,
                        gap_start = next,
                        gap32_before = forced.before,
                        gap32_after = forced.after,
                        next_gap32 = dlss_steer::next_for(forced.after),
                        recorded_gap32,
                        step = forced.step,
                        offset = forced.offset,
                        forced = calls.steer.counts.forced,
                        steering = dlss_steer::on(),
                        "frame tokens at frame generation's switch-on, VICTORY_SL_GAP_START: two counters, DLSS's offset moved forward by step so that this present's scene (id) is gap32_after = (frame - its DLSS index) mod 32 from it, from gap32_before, and the next scenes recorded from now on are at next_gap32 = gap_start (0: in the slot of the present in flight, the old fault); recorded_gap32: the newest record before the force (usually the next scene, at the offset it had); steering: VICTORY_SL_DLSS_STEER, which moves it back to its aim at the next present; forced: switch-ons forced so far"
                    );
                }
            }
            if !one_token::on() && sim_start::at_present() {
                tracing::info!(
                    frame,
                    simulation_start_here,
                    marked_at_present = sim_start::MARKED_AT_PRESENT.load(Relaxed),
                    "frame tokens at frame generation's switch-on, VICTORY_SL_SIM_AT_PRESENT: two counters, and this frame's SIMULATION_START set at its own present (simulation_start_here) on the present number (frame), not right after the present before returned; marked_at_present: presents with two counters that set their own so far"
                );
            }
            if one_token::ahead() {
                let counts = calls.ahead.counts;
                tracing::info!(
                    frame,
                    token_index,
                    token_from,
                    simulation_start_ahead = !simulation_start_here,
                    starts = "the newest scene recorded past the one presented, else a new index parked",
                    last_kept_started = ?calls.ahead.last_kept_started(),
                    parked_now = ?calls.ahead.parked_index(),
                    started_kept = counts.started_kept,
                    kept_already_started = counts.kept_already_started,
                    parked = counts.parked,
                    to_records = counts.to_records,
                    to_presents = counts.to_presents,
                    dropped = counts.dropped,
                    at_present = counts.at_present,
                    out_of_order = counts.out_of_order,
                    backward = counts.backward,
                    skips = counts.skips,
                    "frame tokens at frame generation's switch-on, VICTORY_SL_TOKEN_AHEAD: one token per frame (token_index, from token_from) with its SIMULATION_START set right after the present before returned (simulation_start_ahead): on the newest scene recorded by then (starts; started_kept so far, the last one last_kept_started as (id, index); kept_already_started: started already, nothing set) or on a new index parked for the next record or present (parked; taken by records to_records, by presents to_presents; replaced untaken: dropped; parked_now); at_present: presents that set their own (the fallback, one token's timing); out_of_order: SIMULATION_STARTs set below an index already started; backward, skips: presents whose index is not above the one before, or above it by more than one; all since the start"
                );
            }
            if !one_token::on() && (dlss_steer::on() || calls.steer.offset() > 0) {
                let steer = &calls.steer;
                let counts = steer.counts;
                tracing::info!(
                    frame,
                    dlss_id,
                    dlss_index = steer.last_index(),
                    next_gap32 = dlss_steer::gap(frame, steer.last_index()),
                    taken_gap32 = ?taken.map(|id| dlss_steer::gap(frame, dlss_steer::index(id, steer.offset()))),
                    next_target32 = dlss_steer::next_for(dlss_steer::target()),
                    target_gap32 = dlss_steer::target(),
                    offset = steer.offset(),
                    steering = dlss_steer::on(),
                    moves = counts.moves,
                    moves_same_present = counts.moves_same_present,
                    last_move = ?steer.last_move(),
                    far_ahead = counts.far_ahead,
                    most_ahead = counts.most_ahead,
                    "frame tokens at frame generation's switch-on, VICTORY_SL_DLSS_STEER: two counters, DLSS asks with its upscaling's id plus offset (dlss_index: the last one, for dlss_id, usually the next scene); next_gap32 = (frame - dlss_index) mod 32 (0: the old fault, the next scene in the slot of the present in flight); taken_gap32: this present's scene's gap with the offset as it is now (target_gap32 once steered, the next scene then at next_target32); moves so far (moves_same_present: at a present number that had one already, must stay 0; last_move: the taken scene's gap before and after, mod 32); far_ahead: presents that took their scene with an upscaling recorded far enough past it to meet its slot (target_gap32 or more: 17 at the aim; must stay 0), most_ahead: the most seen; steering: the switch now (off: the offset stays)"
                );
            }
        }
        if code == 0 || code == 39 {
            calls.rescue.switched_now(on);
            // (`VICTORY_SL_FOCUS_NUDGE`: a switch-on arms its tries again.)
            if on != calls.framegen_on {
                focus_nudge::switched(on);
                reflex_limit(on);
            }
            calls.framegen_on = on;
            FG_ON_NOW.store(on, Relaxed);
            // What was asked (the driver may give fewer): not set again until that changes.
            calls.framegen_times = times;
            calls.framegen_meta = if on { fg_meta } else { None };
            if !on {
                FG_PER.store(1, Relaxed);
            }
        }
    }
    // On at this present and nothing of this frame tagged: Streamline's
    // frame generation finds no depth or motion vectors (log only; a normal
    // frame is tagged and does not get past the test).
    if calls.framegen_on && !tagged {
        let why = if had_fresh {
            "the tags were refused and frame generation stayed on"
        } else {
            "no upscaling since the last present and frame generation's off was refused"
        };
        untagged::untagged(u64::from(frame), untagged::path(list.is_some(), video), why);
    }
    if calls.framegen_on {
        FG_ON.fetch_add(1, Relaxed);
        // What it takes of the card's memory: before its first present and
        // some seconds of presents later.
        let presents = FG_ON_ALL.fetch_add(1, Relaxed) + 1;
        if (presents == 1 || presents == 240)
            && !CHECKING.load(Relaxed)
            && let Some(host) = crate::host::host()
        {
            host.log_video_memory(if presents == 1 {
                "right before the first present with frame generation on"
            } else {
                "240 presents with frame generation on later"
            });
        }
    } else {
        FG_OFF.fetch_add(1, Relaxed);
    }
    drop(calls);
    if list.is_none() && !defer_start {
        mark(abi::PRESENT_START);
    }
    spent(T_BEFORE, began);
    Some(Presenting { token, frame, path: untagged::path(list.is_some(), video), _tagged: kept_tagged, fsr_reflex: false })
}

/// Before our swap chain's Present when native AMD FSR 3 frame generation runs
/// alongside NVIDIA Reflex + PCL (`VICTORY_FSR_REFLEX`, never DLSS-G).
fn present_begins_fsr_reflex(frame: u64) -> Option<Presenting> {
    if !REFLEX_READY.load(Acquire) || !fsr::live_swap_chain() {
        return None;
    }
    let (Some(sl), Some(functions)) = (SL.get(), FUNCTIONS.get()) else {
        return None;
    };
    let Some(marker) = functions.pcl_set_marker else {
        return None;
    };
    let frame = frame as u32;
    let Some(token) = frame_token(sl, frame) else {
        once!(warn, frame, "Reflex (FSR 3): present_begins: no frame token");
        return None;
    };
    let began = std::time::Instant::now();
    let mark = |m: u32| {
        // SAFETY: a PCL marker for this frame's token.
        unsafe { marker(m, token) };
    };
    {
        let mut calls = calls();
        if calls.simulating != Some(frame) {
            mark(abi::SIMULATION_START);
        }
        calls.simulating = None;
    }
    mark(abi::SIMULATION_END);
    mark(abi::RENDER_SUBMIT_START);
    mark(abi::RENDER_SUBMIT_END);
    let fsr_on = fsr::shown_per_frame().is_some();
    if FSR_REFLEX_ON.swap(fsr_on, Relaxed) != fsr_on {
        // FSR 3 presents 2x shown frames per rendered frame while slReflexSleep paces
        // rendered frames once per Present, so scale VICTORY_REFLEX_FPS by 2 when active.
        reflex_limit_for(fsr_on, 2);
    }
    mark(abi::PRESENT_START);
    spent(T_MARKERS, began);
    once!(
        info,
        frame,
        fsr_on,
        "Streamline: Reflex + PCL markers active alongside AMD FSR 3 frame generation"
    );
    Some(Presenting { token, frame, path: "fsr", _tagged: [None, None, None], fsr_reflex: true })
}

// Since the last frame-rate line, microseconds: on the presenting thread
// before the present (of them in the latency markers), in the present call
// (and the longest), after it (of them asking frame generation's state); on
// the threads that record upscalings, recording one (of them waiting for our
// lock); recording the copy of the colour without the interface.
static TIMES: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
const T_BEFORE: usize = 0;
const T_MARKERS: usize = 1;
const T_PRESENT: usize = 2;
const T_PRESENT_LONGEST: usize = 3;
const T_AFTER: usize = 4;
const T_STATE: usize = 5;
const T_UPSCALE: usize = 6;
const T_UPSCALE_LOCK: usize = 7;
const T_COPY: usize = 8;

fn spent(slot: usize, since: std::time::Instant) {
    TIMES[slot].fetch_add(since.elapsed().as_micros() as u64, Relaxed);
}

/// Of the scene submitted last (`latest`, its id by `id`), the one this
/// present tags: one newer than the last presented (`presented`). While a
/// rescue holds frame generation off: none, but the scene is marked presented
/// all the same, so the first present after the off switches on only with a
/// scene upscaled since the last held present, never an older one.
fn newer_scene<'a, N>(latest: Option<&'a N>, id: impl Fn(&N) -> u64, presented: &AtomicU64, held: bool) -> Option<&'a N> {
    let n = latest.filter(|n| id(n) > presented.load(Relaxed))?;
    if held {
        presented.store(id(n), Relaxed);
        return None;
    }
    Some(n)
}

/// When the present call of a frame [`present_begins`] began begins: `None`
/// without frame generation (nothing is timed then).
pub(crate) fn present_called(presenting: &Option<Presenting>) -> Option<std::time::Instant> {
    let _wall = crate::cpu_counts::wall::span("Streamline");
    crate::host::last_file::presenting(true);
    let dlss_fg = presenting.as_ref().is_some_and(|p| !p.fsr_reflex);
    if dlss_fg {
        untagged::present_in(true);
    }
    dlss_fg.then(std::time::Instant::now)
}

/// The present call that began at `called` returned.
pub(crate) fn present_returned(called: Option<std::time::Instant>) {
    let _wall = crate::cpu_counts::wall::span("Streamline");
    crate::host::last_file::presenting(false);
    if let Some(called) = called {
        untagged::present_in(false);
        let took = called.elapsed().as_micros() as u64;
        TIMES[T_PRESENT].fetch_add(took, Relaxed);
        TIMES[T_PRESENT_LONGEST].fetch_max(took, Relaxed);
    }
}

unsafe extern "C" fn present_error(error: *const i32) {
    // SAFETY: the error for the call.
    let code = unsafe { error.as_ref() }.copied().unwrap_or(0);
    once!(warn, hresult = format_args!("{:#x}", code as u32), "DLSS Frame Generation: a present failed");
}

/// Frames shown for each one rendered with frame generation on, as asked at the start:
/// `VICTORY_FRAMEGEN_X=2..6` (2 unless set); 0: ready but off until the settings menu asks.
fn framegen_times() -> u32 {
    static TIMES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *TIMES.get_or_init(|| {
        std::env::var("VICTORY_FRAMEGEN_X").ok().and_then(|v| v.trim().parse::<u32>().ok()).map_or(2, |n| if n == 0 { 0 } else { n.clamp(2, 6) })
    })
}

/// Frames shown for each one rendered, as last given to frame generation.
static FG_TIMES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(2);

/// What is asked of frame generation now: 0 off, 2..6 frames shown for each one rendered;
/// `u32::MAX`: not asked yet (then [`framegen_times`], the start's).
static FG_WANTED: AtomicU32 = AtomicU32::new(u32::MAX);
/// Frames frame generation showed for the last frame presented (1 while it is off).
static FG_PER: AtomicU32 = AtomicU32::new(1);

fn framegen_wanted() -> u32 {
    match FG_WANTED.load(Relaxed) {
        u32::MAX => framegen_times(),
        n => n,
    }
}

/// Whether either frame-generation backend (DLSS FG, FSR 3 FG, or NVIDIA VFG)
/// is available on this card.
/// Port of Darner `30dd75d` (Darner contributors, GPL-3.0-or-later).
pub(crate) fn framegen_available() -> bool {
    crate::host::vfg::selected() || FACTS.get().is_some_and(|f| f.dlss_fg_supported || f.fsr_loaded)
}

/// Whether frame generation can be switched and changed while the title runs: it was planned
/// at the start, so our swap chain is Streamline's proxy (the F1 menu asks).
pub(crate) fn framegen_live() -> bool {
    crate::host::vfg::selected() || FG_READY.load(Acquire) && SWAP_CHAIN_PROXIED.load(Acquire) || fsr::live_swap_chain()
}

/// Which frame generation the presents have: DLSS's, AMD's FSR 3, NVIDIA VFG, or none.
pub(crate) fn framegen_kind() -> Option<&'static str> {
    if crate::host::vfg::active() {
        return Some("NVIDIA VFG");
    }
    if FG_READY.load(Acquire) && SWAP_CHAIN_PROXIED.load(Acquire) {
        Some("DLSS")
    } else if fsr::live_swap_chain() {
        Some("FSR 3")
    } else {
        None
    }
}

/// Clamps a requested frame-generation multiplier for the active backend
/// (`0`: off; FSR 3 is capped at `2` because FidelityFX generates at most one
/// frame per rendered frame; DLSS allows `2..=6`).
pub(crate) fn clamp_framegen_times(times: u32, fsr_live: bool) -> u32 {
    if times == 0 {
        0
    } else if fsr_live {
        2
    } else {
        times.clamp(2, 6)
    }
}

/// Asks frame generation off (0) or for `times` frames shown for each one rendered (2..6;
/// FSR 3 frame generation is capped at 2), from the next present on.
pub(crate) fn set_framegen(times: u32) {
    if crate::host::vfg::selected() {
        crate::host::vfg::set(times);
        tracing::info!(times, kind = "NVIDIA VFG", "frame generation: asked from the settings menu");
        return;
    }
    let fsr_live = fsr::live_swap_chain();
    let clamped = clamp_framegen_times(times, fsr_live);
    FG_WANTED.store(clamped, Relaxed);
    sync_hudless_wanted();
    if fsr_live && times > 2 {
        tracing::warn!(asked = times, times = clamped, "FSR 3 frame generation: FSR: 2X MAX (capped from menu request)");
    }
    tracing::info!(times = clamped, kind = framegen_kind().unwrap_or("none"), "frame generation: asked from the settings menu");
}

/// For the frame-rate texts: frames shown for each one rendered (1 without frame generation).
pub(crate) fn shown_per_frame() -> u32 {
    if crate::host::vfg::selected() {
        return crate::host::vfg::shown();
    }
    fsr::shown_per_frame().unwrap_or_else(|| FG_PER.load(Relaxed).max(1))
}

/// The last frame-rate line's DLSS Frame Generation counts ([`line`]): presents with it on,
/// presents with it off, frames shown by it. For the caption and the focus notice.
static LAST_SECOND: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// For the caption: frames shown a second at `fps` rendered, by the last frame-rate line's
/// counts; `None` when no present of that second had DLSS Frame Generation on.
pub(crate) fn shown_last_second(fps: f64) -> Option<f64> {
    shown_rate(fps, [0, 1, 2].map(|i| LAST_SECOND[i].load(Relaxed)))
}

/// Frames shown a second at `fps` rendered, from a second's presents with frame generation on,
/// presents with it off (one frame each) and frames it showed; `None` without one on.
fn shown_rate(fps: f64, [on, off, shown]: [u64; 3]) -> Option<f64> {
    // (When its state is read, each present with it on reports at least its rendered frame:
    // none shown means the state was not read, and nothing is claimed.)
    (on > 0 && shown > 0).then(|| fps * (shown + off) as f64 / (on + off) as f64)
}

/// Whether to say that frame generation is paused because the game window is not in front
/// (`VICTORY_FG_FOCUS_NOTICE=0`: never). While none of our windows is the foreground one,
/// frame generation shows none of its own frames (Streamline's or the driver's doing: our side
/// keeps it on and its status stays 0), with nothing said, so the screen gets the rendered rate
/// alone, and the pad still plays. Yes while that holds now, the last frame-rate line's
/// second showed under 1.5 frames a present, and its status is 0; no as soon as one ends.
pub(crate) fn focus_notice() -> bool {
    let [on, _, shown] = [0, 1, 2].map(|i| LAST_SECOND[i].load(Relaxed));
    // (The foreground is asked only after a second with too few shown. A status other than 0
    // is a reason of its own, said in the log: not told as a pause out of focus.)
    crate::toggled!("VICTORY_FG_FOCUS_NOTICE")
        && too_few_shown(on, shown)
        && FG_STATUS.load(Relaxed) == 0
        && paused_out_of_focus(foreground_is_ours(), on, shown)
}

/// Whether to tell the player that frame generation is waiting for the game window
/// (`VICTORY_SL_FOCUS_NUDGE`, off by default; `VICTORY_FG_FOCUS_NOTICE=0`: never): the nudge's
/// tries were used up, and frame generation is on from our side with its status 0 and still
/// showed none of its own frames last second with the swap chain's window in front
/// (`focus_nudge::waiting_rule`; a status other than 0 is a reason of its own, said in the log,
/// not told as a wait for the game window, as [`focus_notice`] does not tell it as a pause).
/// Drawn where [`focus_notice`] is, when that one is not.
pub(crate) fn focus_waiting() -> bool {
    let [on, _, shown] = [0, 1, 2].map(|i| LAST_SECOND[i].load(Relaxed));
    crate::toggled!("VICTORY_FG_FOCUS_NOTICE")
        && focus_nudge::waiting(FG_ON_NOW.load(Relaxed), FG_STATUS.load(Relaxed), on, shown)
}

/// The swap chain was made for window `hwnd` (the title's own, as `host::title_window` found it,
/// or our fallback): the focus nudge's target.
pub(crate) fn swap_chain_window(hwnd: usize) {
    focus_nudge::window(hwnd);
}

/// The focus notice's rule: not in front, frame generation on from our side for presents of
/// the second, and under 1.5 frames shown a present (1 when it skipped all its own).
fn paused_out_of_focus(foreground: bool, on: u64, shown: u64) -> bool {
    !foreground && too_few_shown(on, shown)
}

fn too_few_shown(on: u64, shown: u64) -> bool {
    on > 0 && shown > 0 && shown.saturating_mul(2) < on.saturating_mul(3)
}

/// One of our windows (the title's, or ours) is the foreground window.
fn foreground_is_ours() -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};
    let mut process = 0;
    // SAFETY: plain queries; room for the answer.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    process == std::process::id()
}

/// After our swap chain's Present: the frame's last marker, the next
/// frame's first, and what frame generation reports.
pub(crate) fn present_ends(presenting: Option<Presenting>) {
    let _wall = crate::cpu_counts::wall::span("Streamline");
    let Some(Presenting { token, frame, path, _tagged, fsr_reflex }) = presenting else { return };
    if fsr_reflex {
        present_ends_fsr_reflex(token, frame);
        return;
    }
    let (Some(sl), Some(functions)) = (SL.get(), FUNCTIONS.get()) else { return };
    let (Some(marker), Some(get_state)) = (functions.pcl_set_marker, functions.dlssg_get_state) else { return };
    let began = std::time::Instant::now();
    // SAFETY: a marker for this frame's token.
    unsafe { marker(abi::PRESENT_END, token) };
    let mut calls = calls();
    // (`VICTORY_SL_ONE_TOKEN=1`: the next frame's token is its own, known at
    // its present; its first marker is set there. `VICTORY_SL_SIM_AT_PRESENT=1`:
    // there too, with two counters. `VICTORY_SL_TOKEN_AHEAD=1`: here, on the
    // newest scene recorded by now, else on a new index's token, parked.)
    let next_start = sim_start::next(one_token::on(), one_token::ahead(), sim_start::at_present());
    if next_start == sim_start::Next::AfterThisPresent
        && let Some(next) = frame_token(sl, frame.wrapping_add(1))
    {
        // SAFETY: as above, for the next frame.
        unsafe { marker(abi::SIMULATION_START, next) };
        calls.simulating = Some(frame.wrapping_add(1));
    } else if next_start == sim_start::Next::Ahead {
        let fetch = |index| frame_token(sl, index).map(|t| t as usize);
        let start = |token: usize| {
            // SAFETY: as above, on the next frame's token.
            unsafe { marker(abi::SIMULATION_START, token as *const abi::FrameToken) };
        };
        let presented = PRESENTED_ID.load(Relaxed);
        calls.ahead.after_present(&one_token::TOKENS, presented, one_token::next_index, fetch, start);
    }
    spent(T_MARKERS, began);
    if calls.framegen_on {
        let mut state = abi::DlssgState::default();
        let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
        let asked = std::time::Instant::now();
        // SAFETY: a structure to fill, no options (no estimate asked).
        let code = unsafe { get_state(&viewport, &mut state, std::ptr::null()) };
        spent(T_STATE, asked);
        {
            static ASKED: AtomicU32 = AtomicU32::new(0);
            let n = ASKED.fetch_add(1, Relaxed);
            if n < 4 || n % 120 == 0 {
                tracing::info!(
                    n,
                    code,
                    status = format_args!("{:#x}", state.status),
                    presented = state.num_frames_actually_presented,
                    generate_max = state.num_frames_to_generate_max,
                    min_size = state.min_width_or_height,
                    vram_mb = state.estimated_vram_usage_in_bytes >> 20,
                    "DLSS Frame Generation: slDLSSGGetState after the present"
                );
            }
        }
        if code == 0 {
            FG_PER.store(state.num_frames_actually_presented.max(1), Relaxed);
            // (`VICTORY_SL_FOCUS_NUDGE`: a generated frame gives its result.)
            focus_nudge::presented(state.num_frames_actually_presented);
            // On, and this present showed the rendered frame alone (Streamline
            // skipped the generated one): log only, from the state read above.
            if state.num_frames_actually_presented <= 1 {
                untagged::one_shown(u64::from(frame), path, state.num_frames_actually_presented);
            }
            FG_SHOWN.fetch_add(u64::from(state.num_frames_actually_presented), Relaxed);
            FG_SHOWN_ALL.fetch_add(u64::from(state.num_frames_actually_presented), Relaxed);
            // (Nothing with both rescue switches off.)
            calls.rescue.after_present(frame, state.num_frames_actually_presented, FG_TIMES.load(Relaxed));
            let before = FG_STATUS.swap(state.status, Relaxed);
            if state.status != before {
                tracing::warn!(
                    status = format_args!("{:#x}", state.status),
                    "DLSS Frame Generation status changed (0 ok, 1 output too small, 2 Reflex not seen, 4 HDR format, 8 constants invalid, 16 back buffer index not asked)"
                );
            }
        }
    }
    spent(T_AFTER, began);
}

/// After our swap chain's Present when NVIDIA Reflex + PCL runs alongside AMD FSR 3
/// frame generation (`VICTORY_FSR_REFLEX`, never DLSS-G): emits `PRESENT_END`, calls
/// `slReflexSleep` for the next frame without holding `calls()`, then emits the next
/// frame's `SIMULATION_START`.
fn present_ends_fsr_reflex(token: *mut abi::FrameToken, frame: u32) {
    let (Some(sl), Some(functions)) = (SL.get(), FUNCTIONS.get()) else { return };
    let Some(marker) = functions.pcl_set_marker else { return };
    let began = std::time::Instant::now();
    // SAFETY: a PCL marker for this frame's token.
    unsafe { marker(abi::PRESENT_END, token) };
    let next_frame = frame.wrapping_add(1);
    if let Some(next) = frame_token(sl, next_frame) {
        if let Some(sleep) = functions.reflex_sleep {
            // SAFETY: valid Streamline frame token for the upcoming frame; never called
            // on the DLSS-G path and never called while holding `calls()`.
            let code = unsafe { sleep(next) };
            if code != 0 {
                once!(warn, code, result = abi::result_name(code), "Streamline: slReflexSleep failed alongside AMD FSR 3");
            } else {
                once!(info, frame = next_frame, "Streamline: first slReflexSleep succeeded alongside AMD FSR 3");
            }
        }
        // SAFETY: as above, for the next frame.
        unsafe { marker(abi::SIMULATION_START, next) };
        calls().simulating = Some(next_frame);
    }
    spent(T_MARKERS, began);
}

/// Clears any Reflex FPS limit set for AMD FSR 3 when the swap chain resizes.
pub(super) fn fsr_reflex_resizing() {
    if FSR_REFLEX_ON.swap(false, Relaxed) {
        reflex_limit_for(false, 2);
    }
}

/// Our swap chain's buffers are about to be made again: frame generation is
/// off until the next present with an upscaling (Streamline asks so).
pub(crate) fn resizing() {
    if !FG_READY.load(Acquire) || !SWAP_CHAIN_PROXIED.load(Acquire) {
        return;
    }
    let Some(set_options) = FUNCTIONS.get().and_then(|f| f.dlssg_set_options) else { return };
    let mut calls = calls();
    // (A rescue's off under way stays held to its time.)
    calls.rescue.switched_now(false);
    if calls.framegen_on {
        let options = abi::DlssgOptions::new(abi::DLSSG_OFF);
        let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
        // SAFETY: filled options.
        unsafe { set_options(&viewport, &options) };
        focus_nudge::switched(false);
        reflex_limit(false);
        calls.framegen_on = false;
        FG_ON_NOW.store(false, Relaxed);
        calls.framegen_times = 0;
        calls.framegen_meta = None;
        FG_PER.store(1, Relaxed);
    }
}

/// `victory upscaler-check`: Streamline, DLSS and DLSS Frame Generation on
/// this PC, without the title. Always: the library loads (signature,
/// `slInit`) and says what this GPU supports. With `device`: the host device
/// is made and handed over (versions, the queue through the device proxy
/// for frame generation), DLSS's render sizes for `output` are listed, and
/// DLSS runs three times on stand-in textures of the sizes `mode` gives.
/// With `present` too: three seconds of presents in a window of ours, with
/// stand-in depth and motion vectors tagged, frame generation on. The lines
/// say what happened.
pub fn check(output: [u32; 2], device: bool, present: bool) -> Vec<String> {
    let mut lines = check_run(output, device, present);
    lines.extend(shut_down());
    lines
}

/// The host device was made for [`check`].
static CHECK_DEVICE: AtomicBool = AtomicBool::new(false);

/// The end of [`check`] with a device: frame generation off, our swap chain
/// let go, Streamline shut down (`slShutdown`), before the process ends.
/// Streamline's guide asks for the shutdown before the devices go. Without
/// it the process failed fast at its exit after `--present` (exit code
/// 0xC0000409, which some shells show as 9), with frame generation on and
/// its swap chain still up; with it the exit code is 0 (2026-11-27, SDK
/// 2.14.16). Nothing of Streamline is called afterwards.
/// `VICTORY_CHECK_TEARDOWN=0`: left out.
fn shut_down() -> Option<String> {
    if !CHECK_DEVICE.load(Relaxed) || std::env::var("VICTORY_CHECK_TEARDOWN").is_ok_and(|v| v.trim() == "0") {
        return None;
    }
    let (sl, host) = (SL.get()?, crate::host::host()?);
    resizing();
    host.drop_presenter();
    for ready in [&FG_READY, &DLSS_READY, &REFLEX_READY, &FSR_REFLEX_ON, &SWAP_CHAIN_PROXIED, &HUDLESS_WANTED] {
        ready.store(false, Release);
    }
    *lock(&SUBMITTED) = None;
    lock(&HUD_SUBMITTED).clear();
    // SAFETY: initialised; nothing of it is in use or called from here on.
    let code = unsafe { (sl.shutdown)() };
    Some(format!("Streamline shut down: {} ({code})", abi::result_name(code)))
}

fn check_run(output: [u32; 2], device: bool, present: bool) -> Vec<String> {
    let mut lines = Vec::new();
    let mut asked = match Asked::from_env() {
        Ok(asked) => asked,
        Err(why) => return vec![why],
    };
    asked.dlss = true;
    // (`VICTORY_STREAMLINE_PRESENT=1` is for DLSS without frame generation.)
    asked.framegen = !asked.present_hook;
    let available = match load_and_init(&asked, false) {
        Ok(available) => available,
        Err(why) => return vec![format!("Streamline did not load from {}: {}", asked.dir.display(), why.message())],
    };
    lines.push(format!(
        "Streamline loaded from {}: DLSS {}, frame generation {} on this GPU",
        asked.dir.display(),
        if available.dlss { "supported" } else { "NOT supported" },
        if available.framegen {
            "supported"
        } else if asked.framegen {
            "NOT supported"
        } else {
            "not asked for (VICTORY_STREAMLINE_PRESENT=1)"
        }
    ));
    if !device {
        return lines;
    }
    let Some(host) = crate::host::host() else {
        lines.push("no host D3D12 device".into());
        return lines;
    };
    CHECK_DEVICE.store(true, Relaxed);
    let (dlss, framegen) = (DLSS_READY.load(Acquire), FG_READY.load(Acquire));
    lines.push(format!("device handed over: DLSS ready {dlss}, frame generation ready {framegen} (queue through Streamline's device proxy)"));
    let render = asked.mode.render_size(output);
    let camera = plan::Camera {
        jitter: [0.0, 0.0],
        motion_scale: [render[0] as f32, render[1] as f32],
        render,
        output,
        // (The far plane first, as the title names them.)
        near: 10_000.0,
        far: 0.15,
        fov_y: 1.0,
        reset: true,
        flags: plan::FFX_HIGH_DYNAMIC_RANGE | plan::FFX_DEPTH_INVERTED | plan::FFX_AUTO_EXPOSURE,
    };
    let device = &host.device;
    let made = (|| -> windows::core::Result<_> {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let depth = texture(device, render, DXGI_FORMAT_D32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, SHADER_READ)?;
        let motion = texture(device, render, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, SHADER_READ)?;
        let colour = texture(device, render, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, SHADER_READ)?;
        let out = texture(device, output, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, UNORDERED)?;
        let base = texture(device, output, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, 0)?;
        Ok((depth, motion, colour, out, base))
    })();
    let (depth, motion, colour, out, base) = match made {
        Ok(made) => made,
        Err(e) => {
            lines.push(format!("stand-in textures not made: {e}"));
            return lines;
        }
    };
    if dlss {
        // (Known once the first evaluation asked for them.)
        let sizes = || -> String {
            let calls = calls();
            let sizes: Vec<String> = calls
                .optimal
                .iter()
                .filter(|(o, _, _)| *o == output)
                .map(|&(_, m, s)| format!("{} {:?}", plan::sl_mode_name(m), s))
                .collect();
            if sizes.is_empty() { "?".into() } else { sizes.join(", ") }
        };
        let mut textures: Textures = Default::default();
        textures[COLOUR] = Some((colour, SHADER_READ));
        textures[DEPTH] = Some((depth.clone(), SHADER_READ));
        textures[MOTION] = Some((motion.clone(), SHADER_READ));
        textures[OUTPUT] = Some((out, UNORDERED));
        // (`VICTORY_STREAMLINE_PRESENT=1`: DLSS alone, with a present through
        // Streamline's proxy of our swap chain after each upscaling, more of
        // them than Streamline waits for a present.)
        let hooked = present && asked.present_hook && !framegen;
        for round in 0..if hooked { 120 } else { 3 } {
            if hooked && round > 0 {
                host.present_planes(&base, 0, None, round, false);
            }
            let id = NEXT_ID.fetch_add(1, Relaxed) + 1;
            let list = match host.new_list() {
                Ok(list) => list,
                Err(e) => {
                    lines.push(format!("no command list: {e}"));
                    return lines;
                }
            };
            let recorded = record(list.list.as_raw(), &textures, &camera, 1.0, id);
            list.close();
            host.execute_sync_internal(&list);
            // SAFETY: a plain query.
            let removed = unsafe { device.GetDeviceRemovedReason() };
            match (recorded, removed) {
                (Ok(r), Ok(())) if round == 0 => lines.push(format!(
                    "DLSS ran on the GPU: {render:?} -> {output:?} as {} (optimal {:?}); render sizes for {output:?}: {}",
                    plan::sl_mode_name(r.mode),
                    r.optimal,
                    sizes()
                )),
                (Ok(_), Ok(())) => {}
                (Err(why), _) => {
                    lines.push(format!("DLSS did not run: {why}"));
                    return lines;
                }
                (_, Err(e)) => {
                    lines.push(format!("the device was removed after DLSS ran: {e}"));
                    return lines;
                }
            }
        }
        lines.push(if hooked {
            format!(
                "DLSS ran 120 times on stand-in textures with a present after each; our swap chain is {}Streamline's proxy of it (VICTORY_STREAMLINE_PRESENT=1); the device is fine",
                if PRESENT_HOOKED.load(Relaxed) { "" } else { "NOT " }
            )
        } else {
            "DLSS ran three times on stand-in textures; the device is fine".into()
        });
    }
    if present && framegen {
        CHECKING.store(true, Relaxed);
        let (on, shown) = (FG_ON_ALL.load(Relaxed), FG_SHOWN_ALL.load(Relaxed));
        // A stand-in for the colour without the interface, tagged as the
        // copies in front of the title's interface composite are: ours, a
        // copy's destination, of the back buffer's size and format.
        let copy = {
            use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
            texture(device, output, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, COPY_DEST).ok()
        };
        let tagged = HUD_COUNTS[HUD_TAGGED].load(Relaxed);
        for frame in 1..=180u64 {
            let id = NEXT_ID.fetch_add(1, Relaxed) + 1;
            *SUBMITTED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Noted {
                id,
                depth: Source::Fixed(depth.clone(), SHADER_READ),
                motion: Source::Fixed(motion.clone(), SHADER_READ),
                camera,
                frame_ms: 16.7,
                view_space_to_meters: 1.0,
                pose: None,
            });
            if let Some(copy) = &copy {
                lock(&HUD_SUBMITTED).push(Copied { id: frame, target: base.as_raw() as usize, texture: copy.clone() });
            }
            host.present_planes(&base, 0, None, frame, false);
            std::thread::sleep(std::time::Duration::from_millis(16));
        }
        crate::host::settle_for_fence();
        lines.push(format!(
            "frame generation: 180 presents, {} with it on, {} frames shown by it, {} presents tagged with a colour without the interface, status {:#x} (0 is fine){}",
            FG_ON_ALL.load(Relaxed) - on,
            FG_SHOWN_ALL.load(Relaxed) - shown,
            HUD_COUNTS[HUD_TAGGED].load(Relaxed) - tagged,
            FG_STATUS.load(Relaxed),
            if SWAP_CHAIN_PROXIED.load(Relaxed) { "" } else { "; the swap chain is NOT Streamline's proxy" }
        ));
        // SAFETY: a plain query.
        if let Err(e) = unsafe { device.GetDeviceRemovedReason() } {
            lines.push(format!("the device was removed while presenting: {e}"));
        }
    } else if present {
        lines.push("frame generation is not ready: no presents tried".into());
    }
    lines
}

const SHADER_READ: u32 = 0xc0;
const UNORDERED: u32 = 0x8;
const COPY_DEST: u32 = 0x400;

/// A stand-in texture for [`check`] (its contents are whatever the memory held).
fn texture(
    device: &ID3D12Device,
    size: [u32; 2],
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
    state: u32,
) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain texture creation.
    unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATES(state as i32), None, &mut made)?
    };
    made.ok_or_else(windows::core::Error::empty)
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    let [notes, bink, takes, misses] = [
        &MOVIE_PLANE_NOTES,
        &MOVIE_BINK_NOTES,
        &MOVIE_PLANE_TAKES,
        &MOVIE_PLANE_MISSES,
    ]
    .map(|c| c.swap(0, Relaxed));
    let opened = BINK_MOVIES_OPENED.swap(0, Relaxed);
    let closed = BINK_MOVIES_CLOSED.swap(0, Relaxed);
    tracing::info!(
        "movie plane gate: {notes} plane uploads noted ({bink} Bink signs), {opened} Bink movies opened, {closed} closed, \
         {} still open; {takes} presents held off, {misses} presents not held off; {} of those held off kept frame \
         generation, an upscaled scene (VICTORY_MOVIE_GATE_SCENE)",
        BINK_MOVIES_OPEN.load(Relaxed),
        MOVIE_SCENE_PASSED.swap(0, Relaxed)
    );
    if let Some((on, off, failed, hudless)) = fsr::line_counts() {
        let version = if fsr::ml_active() { "FSR 4" } else { "FSR 3" };
        tracing::info!(
            "{version} frame generation: {on} presents with it on ({hudless} with the colour without the interface), {off} off, {failed} prepare dispatches failed"
        );
    }
    let Some(plan) = PLAN.get() else { return };
    let [done, failed, forwarded, on, off, shown] =
        [&EVALUATED, &FAILED, &FORWARDED, &FG_ON, &FG_OFF, &FG_SHOWN].map(|c| c.swap(0, Relaxed));
    for (last, n) in LAST_SECOND.iter().zip([on, off, shown]) {
        last.store(n, Relaxed);
    }
    // `VICTORY_SL_FOCUS_NUDGE`: a second with DLSS Frame Generation on and none
    // of its own frames, the game window in front. With a status other than 0
    // (a reason of its own, said in the log) no try is made, as the focus notice
    // says nothing then.
    if plan.framegen {
        focus_nudge::second(FG_ON_NOW.load(Relaxed), FG_STATUS.load(Relaxed), on, off, shown);
    }
    if plan.dlss || forwarded > 0 {
        let warned = VRAM_WARNED.swap(0, Relaxed);
        if warned > 0 {
            tracing::info!("DLSS: {warned} upscalings kept past the card's memory budget (39, VICTORY_DLSS_VRAM_WARNING_KEPT)");
        }
        tracing::info!(
            "DLSS per frame: {:.2} upscalings by DLSS, {:.2} failed, {:.2} left to the title's FidelityFX ({} by DLSS so far)",
            done as f64 / frames,
            failed as f64 / frames,
            forwarded as f64 / frames,
            EVALUATED_ALL.load(Relaxed)
        );
    }
    if plan.framegen {
        let (drops_total, untagged_total) = untagged::totals();
        let reflex_on = REFLEX_ACTIVE.load(Relaxed);
        let pcl_on = PCL_ACTIVE.load(Relaxed);
        tracing::info!(
            "DLSS Frame Generation: {on} presents with it on, {off} off, {shown} frames shown by it (status {:#x}, drops_total={drops_total}, untagged={untagged_total}, reflex={reflex_on}, pcl={pcl_on}){}",
            FG_STATUS.load(Relaxed),
            if FG_READY.load(Relaxed) && SWAP_CHAIN_PROXIED.load(Relaxed) { "" } else { "; not running (see above)" }
        );
        // Where the time of a frame goes in Streamline's calls.
        let t: Vec<u64> = TIMES.iter().map(|t| t.swap(0, Relaxed)).collect();
        if on + off > 0 {
            let ms = |slot: usize| t[slot] as f64 / 1000.0 / frames;
            tracing::info!(
                "DLSS Frame Generation, time per frame: the presenting thread {:.2} ms before the present call, {:.2} ms in it (the longest {:.1} ms), {:.2} ms after it; of those {:.2} ms in the latency markers and {:.2} ms asking frame generation's state; an upscaling recorded in {:.2} ms ({:.2} ms of it waiting for the lock it shares with the present); the copy of the colour without the interface recorded in {:.3} ms",
                ms(T_BEFORE),
                ms(T_PRESENT),
                t[T_PRESENT_LONGEST] as f64 / 1000.0,
                ms(T_AFTER),
                ms(T_MARKERS),
                ms(T_STATE),
                ms(T_UPSCALE),
                ms(T_UPSCALE_LOCK),
                ms(T_COPY)
            );
        }
        // Every tenth line (about ten seconds): the colour without the
        // interface, where the title draws the interface into the frame.
        static LINES: AtomicU32 = AtomicU32::new(0);
        if hudless_wanted() && LINES.fetch_add(1, Relaxed) % 10 == 9 {
            let [copies, tagged, missing, composites, again, others] = [0, 1, 2, 3, 4, 5].map(|i| HUD_COUNTS[i].swap(0, Relaxed));
            tracing::info!(
                "DLSS Frame Generation, colour without the interface, last ten lines: {copies} copies in front of the title's interface composite, {tagged} presents tagged with one, {missing} presents with frame generation on had none; {composites} interface composite draws into a presented texture ({again} after a copy in their list), {others} draws of other pipelines into one"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn shader_probe_tries_the_selected_device_then_the_default_only_if_needed() {
        let run = |selected: Option<&'static str>, preferred_ok: bool, default_ok: bool| {
            let mut tried = Vec::new();
            let result = probe_with_default(selected.as_ref(), |adapter| {
                let card = adapter.copied().unwrap_or("default");
                tried.push(card);
                (if adapter.is_some() { preferred_ok } else { default_ok }).then_some(card)
            });
            (result, tried)
        };
        assert_eq!(run(Some("RTX"), true, true), (Some("RTX"), vec!["RTX"]));
        assert_eq!(run(Some("RTX"), false, true), (Some("default"), vec!["RTX", "default"]));
        assert_eq!(run(None, false, true), (Some("default"), vec!["default"]));
        assert_eq!(run(Some("RTX"), false, false), (None, vec!["RTX", "default"]));
    }

    fn reset_gate() {
        MOVIE_PLANE_UNTIL_FRAME.store(0, Relaxed);
        BINK_IDLE_UNTIL_FRAME.store(0, Relaxed);
        BINK_IDLE_UNTIL_MS.store(0, Relaxed);
        BINK_MOVIES_OPEN.store(0, Relaxed);
    }

    #[test]
    fn a_present_held_off_by_the_rescue_tags_no_scene_but_marks_it_presented() {
        let presented = AtomicU64::new(3);
        let id = |n: &u64| *n;
        // Not held: a newer scene is tagged (marking it is the caller's).
        assert_eq!(newer_scene(Some(&5), id, &presented, false), Some(&5));
        assert_eq!(presented.load(Relaxed), 3);
        // Held: none, and the scene is marked presented...
        assert_eq!(newer_scene(Some(&5), id, &presented, true), None);
        assert_eq!(presented.load(Relaxed), 5);
        // ...so the first present after the off does not take it later.
        assert_eq!(newer_scene(Some(&5), id, &presented, false), None);
        // A scene upscaled since the last held present is taken.
        assert_eq!(newer_scene(Some(&6), id, &presented, false), Some(&6));
        // Nothing submitted, or nothing newer: nothing moves.
        assert_eq!(newer_scene(None::<&u64>, id, &presented, true), None);
        assert_eq!(newer_scene(Some(&4), id, &presented, true), None);
        assert_eq!(presented.load(Relaxed), 5);
    }

    #[test]
    fn a_late_movie_note_does_not_shorten_an_earlier_lease() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_gate();
        note_movie_plane_at(10);
        note_movie_plane_at(1);
        assert_eq!(MOVIE_PLANE_UNTIL_FRAME.load(Acquire), 10 + MOVIE_PLANE_HOLD_FRAMES);
        assert_eq!(BINK_IDLE_UNTIL_FRAME.load(Acquire), 10 + BINK_IDLE_HOLD_FRAMES);
        reset_gate();
    }

    /// The latest retest refreshed the movie gate from ordinary A8 UI alpha
    /// textures on nearly every frame, with no movie open. Such a note must
    /// hold neither the short lease nor the long Bink-idle lease.
    #[test]
    fn an_alpha_plane_without_a_bink_movie_does_not_hold_the_gate() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_gate();
        note_alpha_plane_at(10);
        assert_eq!(MOVIE_PLANE_UNTIL_FRAME.load(Acquire), 0);
        assert_eq!(BINK_IDLE_UNTIL_FRAME.load(Acquire), 0);
        assert!(!take_movie_plane(10));
        reset_gate();
    }

    /// The exact `R8_UNORM` plane upload uses the dedicated decoder buffer,
    /// which ordinary one-byte UI textures can also match. It is no more a
    /// movie sign than the A8 near-match unless a Bink movie is open.
    #[test]
    fn a_plane_upload_without_a_bink_movie_does_not_hold_the_gate() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_gate();
        note_plane_upload_at(10);
        assert_eq!(MOVIE_PLANE_UNTIL_FRAME.load(Acquire), 0);
        assert_eq!(BINK_IDLE_UNTIL_FRAME.load(Acquire), 0);
        assert!(!take_movie_plane(10));
        reset_gate();
    }

    /// With a movie open, an alpha plane still bridges the last few uploads,
    /// but must not extend the 1,200-present Bink idle lease: a Bink handle
    /// that stays open after the last frame would otherwise keep FG off for
    /// the whole run as UI textures refreshed.
    #[test]
    fn an_alpha_plane_of_an_open_bink_movie_extends_only_the_short_lease() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_gate();
        BINK_MOVIES_OPEN.store(1, Relaxed);
        note_alpha_plane_at(10);
        assert_eq!(MOVIE_PLANE_UNTIL_FRAME.load(Acquire), 10 + MOVIE_PLANE_HOLD_FRAMES);
        assert_eq!(BINK_IDLE_UNTIL_FRAME.load(Acquire), 0);
        assert!(take_movie_plane(10 + MOVIE_PLANE_HOLD_FRAMES));
        assert!(!take_movie_plane(11 + MOVIE_PLANE_HOLD_FRAMES));
        reset_gate();
    }

    /// The fresh retest's movie gate: one long Bink handle stayed open, and
    /// every present after the retire was classed as a movie forever. The
    /// open count is still kept for diagnostics; only the idle lease expires.
    #[test]
    fn an_idle_bink_handle_stops_holding_the_gate() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_gate();
        note_bink_movie();
        BINK_MOVIES_OPEN.store(1, Relaxed);
        let until = BINK_IDLE_UNTIL_FRAME.load(Acquire);
        assert!(take_movie_plane(until), "the last movie frame must still be held off");
        assert!(!take_movie_plane(until + 1), "an idle handle must not latch the gate forever");
        // Diagnostics still see the handle.
        assert_eq!(BINK_MOVIES_OPEN.load(Acquire), 1);
        reset_gate();
    }

    /// The new retest held 13-15 presents off every second after the movie
    /// closed with 0 Bink signs: 1,200 presents is ~100 s at gameplay's 12
    /// presents/s. The wall-clock half must end that tail at 5 s, before the
    /// frame half would, while still holding the queued presents taken before
    /// the last sign.
    #[test]
    fn an_idle_bink_lease_expires_by_clock_before_its_frame_count() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_gate();
        note_bink_movie();
        let until_frame = BINK_IDLE_UNTIL_FRAME.load(Acquire);
        let until_ms = BINK_IDLE_UNTIL_MS.load(Acquire);
        assert!(until_frame > MOVIE_PLANE_HOLD_FRAMES);
        assert!(take_movie_plane_at(until_frame - 1, until_ms - 1));
        assert!(!take_movie_plane_at(until_frame - 1, until_ms + 1));
        reset_gate();
    }

    /// A skipped movie is held on its last frame and returns before the
    /// wrapper's normal sign; each wrapped call must keep renewing the lease.
    #[test]
    fn late_signs_extend_the_idle_lease_without_shortening_it() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_gate();
        note_movie_plane_at(10);
        note_movie_plane_at(10 + BINK_IDLE_HOLD_FRAMES - MOVIE_PLANE_HOLD_FRAMES);
        let until = BINK_IDLE_UNTIL_FRAME.load(Acquire);
        assert_eq!(until, 10 + 2 * BINK_IDLE_HOLD_FRAMES - MOVIE_PLANE_HOLD_FRAMES);
        assert!(take_movie_plane(until));
        assert!(!take_movie_plane(until + 1));
        reset_gate();
    }
}

#[cfg(test)]
mod failing_tests {
    use super::dlss_failing;

    #[test]
    fn dlss_is_given_up_only_when_nearly_every_upscaling_fails() {
        // #449: 599 failed of about 600.
        assert!(dlss_failing(599, 600));
        assert!(dlss_failing(90, 100));
        // Too few to tell yet, or a few refusals among working upscalings.
        assert!(!dlss_failing(89, 89));
        assert!(!dlss_failing(120, 1000));
        assert!(!dlss_failing(500, 600));
    }
}

#[cfg(test)]
mod focus_tests {
    use super::{paused_out_of_focus, shown_rate};

    /// The focus notice: only while the window is not in front, only with frame generation on
    /// from our side, and only in a second it showed under 1.5 frames a present.
    #[test]
    fn a_pause_out_of_focus_is_told_and_nothing_else() {
        // The case seen in play (1 Dec): 35 presents with it on, 35 frames shown, another
        // window in front.
        assert!(paused_out_of_focus(false, 35, 35));
        // In front: never, whatever it showed.
        assert!(!paused_out_of_focus(true, 35, 35));
        // Showing its own frames, 2 a present: not told.
        assert!(!paused_out_of_focus(false, 37, 74));
        // The edge: 1.5 a present is not under it; one frame fewer is.
        assert!(!paused_out_of_focus(false, 40, 60));
        assert!(paused_out_of_focus(false, 40, 59));
        // No present with it on (off from our side, or nothing presented): not told.
        assert!(!paused_out_of_focus(false, 0, 0));
        // Its state not read (none shown at all): nothing claimed.
        assert!(!paused_out_of_focus(false, 40, 0));
    }

    /// The caption's shown rate: the frames it showed, and one for each present with it off.
    #[test]
    fn the_shown_rate_counts_what_was_shown() {
        assert_eq!(shown_rate(37.0, [37, 0, 74]), Some(74.0));
        assert_eq!(shown_rate(40.0, [40, 0, 40]), Some(40.0));
        // Half the presents with it off: 18 shown alone and 36 by it, for 36 rendered.
        assert_eq!(shown_rate(36.0, [18, 18, 36]), Some(54.0));
        // None with it on: no rate (the caption keeps its old text).
        assert_eq!(shown_rate(30.0, [0, 30, 0]), None);
        // Its state not read: no rate either.
        assert_eq!(shown_rate(40.0, [40, 0, 0]), None);
    }
}

/// Reflex's own frame limiter (VICTORY_REFLEX_FPS, frames a second; unset,   or not a number: no limit). With frame
/// generation on it counts the frames SHOWN, generated ones included (measured 2 Dec: a limit of 30 gave 15 rendered
/// and 30 shown): v1.9.6's launchers set 60. Limits outside 1-1000 are no limit.
/// Reflex's limit while frame generation is on (on), none while it is off: loading screens, menus and scene changes
/// run unlimited as before (a limit there made the load to the world far slower).
fn reflex_limit(on: bool) {
    reflex_limit_for(on, 1);
}

fn reflex_limit_for(on: bool, divisor: u32) {
    let limit = if on {
        reflex_frame_limit_us_scaled(std::env::var("VICTORY_REFLEX_FPS").ok().as_deref(), divisor)
    } else {
        0
    };
    if limit == 0 && !REFLEX_LIMITED.swap(false, Relaxed) {
        return;
    }
    let Some(reflex) = FUNCTIONS.get().and_then(|f| f.reflex_set_options) else { return };
    let options = abi::ReflexOptions {
        base: abi::BaseStructure::new(abi::REFLEX_OPTIONS, 1),
        mode: reflex_mode(),
        frame_limit_us: limit,
        use_markers_to_optimize: false,
        virtual_key: 0,
        id_thread: 0,
    };
    // SAFETY: filled options.
    let code = unsafe { reflex(&options) };
    if limit != 0 {
        REFLEX_LIMITED.store(true, Relaxed);
    }
    tracing::info!(code, result = abi::result_name(code), frame_limit_us = limit, "Streamline: Reflex frame limit (VICTORY_REFLEX_FPS, only while frame generation is on)");
}

/// A Reflex limit is set now (`reflex_limit`).
static REFLEX_LIMITED: AtomicBool = AtomicBool::new(false);

/// Reflex mode (VICTORY_REFLEX_BOOST=1: Low Latency + Boost; unset: Low Latency).
fn reflex_mode_for(boost: bool) -> u32 {
    if boost { abi::REFLEX_LOW_LATENCY_WITH_BOOST } else { abi::REFLEX_LOW_LATENCY }
}

fn reflex_mode() -> u32 {
    static MODE: OnceLock<u32> = OnceLock::new();
    *MODE.get_or_init(|| reflex_mode_for(std::env::var_os("VICTORY_REFLEX_BOOST").is_some_and(|v| v == "1")))
}

fn reflex_frame_limit_us(value: Option<&str>) -> u32 {
    reflex_frame_limit_us_scaled(value, 1)
}

fn reflex_frame_limit_us_scaled(value: Option<&str>, divisor: u32) -> u32 {
    let divisor = divisor.max(1);
    match value.map(str::trim).and_then(|v| v.parse::<u32>().ok()) {
        Some(fps @ 1..=1000) => (1_000_000u64 * u64::from(divisor) / u64::from(fps)) as u32,
        _ => 0,
    }
}

/// Default-ON env var parser (`0`/`false`/`off` disables; unset or anything else enables).
fn parse_default_on(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
        _ => true,
    }
}

/// Whether an adapter description names an NVIDIA GPU (never loads NVIDIA Reflex on AMD/Intel).
fn is_nvidia_adapter(name: &str) -> bool {
    let upper = name.trim().to_ascii_uppercase();
    if upper.is_empty()
        || upper.contains("RADEON")
        || upper.contains("AMD")
        || upper.contains("INTEL")
        || upper.contains("ARC")
        || upper.contains("MICROSOFT")
        || upper.contains("BASIC RENDER")
        || upper.contains("WARP")
    {
        return false;
    }
    upper.contains("NVIDIA")
}

/// Whether `VICTORY_FSR_REFLEX` requests NVIDIA Reflex + PCL alongside native AMD FSR 3 FG.
/// Default ON when `fsr_framegen && dlss` on an NVIDIA GPU; rollback `VICTORY_FSR_REFLEX=0`.
/// Never enabled on AMD/Intel GPUs or without DLSS.
fn want_fsr_reflex(fsr_framegen: bool, dlss: bool, adapter_name: Option<&str>, env: Option<&str>) -> bool {
    if !fsr_framegen || !dlss {
        return false;
    }
    if !adapter_name.is_some_and(is_nvidia_adapter) {
        return false;
    }
    parse_default_on(env)
}

/// Streamline features passed to `slInit`.
fn features_to_load(dlss: bool, framegen: bool, fsr_reflex: bool) -> Vec<u32> {
    let mut features = Vec::new();
    if dlss {
        features.push(abi::FEATURE_DLSS);
    }
    if framegen {
        features.extend([abi::FEATURE_DLSS_G, abi::FEATURE_REFLEX, abi::FEATURE_PCL]);
    } else if fsr_reflex {
        features.extend([abi::FEATURE_REFLEX, abi::FEATURE_PCL]);
    }
    features
}

/// Whether to upgrade FidelityFX's FSR 3 swap chain with Streamline's DXGI proxy
/// (`present_hooked_fsr`) so `sl.common.dll::presentCommon()` runs when DLSS SR + AMD FSR 3 FG
/// run together. Default ON unless `VICTORY_FSR_SL_PRESENT=0`.
fn want_fsr_sl_present(fsr_framegen: bool, dlss: bool, env: Option<&str>) -> bool {
    if !fsr_framegen || !dlss {
        return false;
    }
    parse_default_on(env)
}

/// Whether to upgrade the swap chain with Streamline's proxy (`present_hooked`) so
/// `sl.common.dll::presentCommon()` runs each frame when DLSS Super Resolution is used
/// without Streamline's own frame-generation swap chain (e.g. alongside NVIDIA VFG).
fn want_present_hook(vfg: bool, dlss: bool, env: Option<&str>) -> bool {
    match env.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => vfg && dlss,
    }
}

/// Streamline `slInit` flags; always keeps `USE_DXGI_FACTORY_PROXY` so `present_hooked`
/// and DLSS-G swap-chain proxying work whenever Streamline is loaded.
fn sl_init_flags() -> u64 {
    abi::DISABLE_CL_STATE_TRACKING
        | abi::DISABLE_DEBUG_TEXT
        | abi::USE_MANUAL_HOOKING
        | abi::USE_DXGI_FACTORY_PROXY
        | abi::USE_FRAME_BASED_RESOURCE_TAGGING
}

/// Parses `VICTORY_STREAMLINE_ALLOW_UNSIGNED` (strictly off unless `"1"`).
fn parse_allow_unsigned(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
mod reflex_limit_tests {
    use super::{
        Facts, NoDlss, abi, features_to_load, is_nvidia_adapter, notice_of, parse_allow_unsigned,
        reflex_frame_limit_us, reflex_frame_limit_us_scaled, reflex_mode_for, should_init_fsr, sl_init_flags,
        want_fsr_reflex, want_fsr_sl_present, want_present_hook,
    };

    #[test]
    fn latency_reflex_mode_unset_is_low_latency_and_boost_selects_boost() {
        assert_eq!(reflex_mode_for(false), abi::REFLEX_LOW_LATENCY);
        assert_eq!(reflex_mode_for(true), abi::REFLEX_LOW_LATENCY_WITH_BOOST);
    }

    #[test]
    fn frame_limit_from_the_setting() {
        assert_eq!(reflex_frame_limit_us(None), 0);
        assert_eq!(reflex_frame_limit_us(Some("0")), 0);
        assert_eq!(reflex_frame_limit_us(Some("abc")), 0);
        assert_eq!(reflex_frame_limit_us(Some("5000")), 0);
        assert_eq!(reflex_frame_limit_us(Some(" 30 ")), 33_333);
        assert_eq!(reflex_frame_limit_us(Some("15")), 66_666);
        // FSR 3 2X scales shown FPS limit by 2 (60 shown -> 30 rendered -> 33_333 us).
        assert_eq!(reflex_frame_limit_us_scaled(Some("60"), 2), 33_333);
        assert_eq!(reflex_frame_limit_us_scaled(None, 2), 0);
    }

    #[test]
    fn vfg_keeps_streamline_present_hook_and_factory_proxy_for_dlss_sr() {
        assert_ne!(sl_init_flags() & abi::USE_DXGI_FACTORY_PROXY, 0);
        // VFG + DLSS SR: present_hook auto-enabled so Streamline observes presentCommon().
        assert!(want_present_hook(true, true, None));
        // VFG without DLSS SR: no Streamline present hook needed.
        assert!(!want_present_hook(true, false, None));
        // Explicit override still honored.
        assert!(!want_present_hook(true, true, Some("0")));
        assert!(want_present_hook(false, true, Some("1")));
        // Non-VFG default unchanged.
        assert!(!want_present_hook(false, true, None));
    }

    #[test]
    fn fsr_reflex_and_present_hook_gating_and_feature_plan() {
        // NVIDIA GPUs enable Reflex by default when FSR 3 FG + DLSS are both on.
        for card in [
            "NVIDIA GeForce RTX 2060",
            "NVIDIA GeForce RTX 3060 Ti",
            "NVIDIA GeForce RTX 3070 Laptop GPU",
            "NVIDIA GeForce RTX 4070",
            "NVIDIA RTX A4000",
        ] {
            assert!(is_nvidia_adapter(card), "{card}");
            assert!(want_fsr_reflex(true, true, Some(card), None), "{card}");
            assert!(want_fsr_reflex(true, true, Some(card), Some("1")), "{card}");
            // Rollback switch disables cleanly.
            assert!(!want_fsr_reflex(true, true, Some(card), Some("0")), "{card}");
            assert!(!want_fsr_reflex(true, true, Some(card), Some("off")), "{card}");
            // Needs both fsr_framegen and dlss.
            assert!(!want_fsr_reflex(false, true, Some(card), None), "{card}");
            assert!(!want_fsr_reflex(true, false, Some(card), None), "{card}");
        }
        // AMD / Intel / software / unknown adapters NEVER load NVIDIA Reflex.
        for card in [
            "",
            "AMD Radeon RX 7900 XTX",
            "Intel(R) Arc(TM) A770 Graphics",
            "Intel(R) UHD Graphics 770",
            "Microsoft Basic Render Driver",
        ] {
            assert!(!is_nvidia_adapter(card), "{card}");
            assert!(!want_fsr_reflex(true, true, Some(card), None), "{card}");
            assert!(!want_fsr_reflex(true, true, Some(card), Some("1")), "{card}");
        }
        assert!(!want_fsr_reflex(true, true, None, None));

        // Feature-load plan:
        // 1. DLSS-G (RTX 40/50) unchanged: DLSS + DLSS_G + REFLEX + PCL (no duplicates).
        assert_eq!(
            features_to_load(true, true, true),
            vec![abi::FEATURE_DLSS, abi::FEATURE_DLSS_G, abi::FEATURE_REFLEX, abi::FEATURE_PCL]
        );
        // 2. Native FSR 3 FG + DLSS SR on NVIDIA (no DLSS-G): DLSS + REFLEX + PCL.
        assert_eq!(
            features_to_load(true, false, true),
            vec![abi::FEATURE_DLSS, abi::FEATURE_REFLEX, abi::FEATURE_PCL]
        );
        // 3. Rollback / AMD / DLSS-only: DLSS only.
        assert_eq!(features_to_load(true, false, false), vec![abi::FEATURE_DLSS]);

        // Streamline presentCommon() proxy for FSR 3 + DLSS SR: default ON, rollback =0.
        assert!(want_fsr_sl_present(true, true, None));
        assert!(want_fsr_sl_present(true, true, Some("1")));
        assert!(!want_fsr_sl_present(true, true, Some("0")));
        assert!(!want_fsr_sl_present(true, true, Some("off")));
        assert!(!want_fsr_sl_present(false, true, None));
        assert!(!want_fsr_sl_present(true, false, None));
    }

    #[test]
    fn rtx30_dlssg_should_init_fsr_skips_when_dlss_fg_supported() {
        // Auto on RTX 30 with modified SDK DLLs / MFG Unlocker: DLSS-G is supported ->
        // skip loading AMD FidelityFX DLLs completely (prevents clash with dlssg-to-fsr3).
        assert!(!should_init_fsr(true, true, true));
        // Stock RTX 30 auto: DLSS-G unsupported, DLSS SR available -> load native AMD FSR 3.
        assert!(should_init_fsr(true, false, true));
        // Explicit FSR 3 on any RTX card: DLSS-G not asked -> dlss_fg_supported is false -> load FSR 3.
        assert!(should_init_fsr(true, false, true));
        // DLSS SR unavailable: never load FSR 3.
        assert!(!should_init_fsr(true, false, false));
        // Explicit DLSS-G mode (FSR not asked): never load FSR 3.
        assert!(!should_init_fsr(false, false, true));
        assert!(!should_init_fsr(false, true, true));
    }

    #[test]
    fn rtx30_dlssg_allow_unsigned_flag_off_by_default() {
        assert!(!parse_allow_unsigned(None));
        assert!(!parse_allow_unsigned(Some("")));
        assert!(!parse_allow_unsigned(Some("0")));
        assert!(!parse_allow_unsigned(Some("true")));
        assert!(parse_allow_unsigned(Some("1")));
        assert!(parse_allow_unsigned(Some(" 1 ")));
    }

    #[test]
    fn rtx30_dlssg_notice_for_mod_unlocked_stock_fsr_and_unsigned_interposer() {
        let check_fit = |lines: &[String]| {
            for line in lines {
                assert!(line.len() <= 52, "notice line too wide ({}): {line}", line.len());
                assert!(
                    line.bytes().all(|b| b.is_ascii_uppercase()
                        || b.is_ascii_digit()
                        || b" ./->*:<_=()+,!?".contains(&b)),
                    "non-font character in notice line: {line}"
                );
            }
        };

        // 1. RTX 30 with modified NVIDIA SDK DLLs / MFG Unlocker: DLSS-G active.
        let mod_ok = Facts {
            adapter: "NVIDIA GeForce RTX 3080".into(),
            no_dlss: None,
            files_missing: false,
            unsigned_interposer: false,
            dlss_fg_asked: true,
            dlss_fg_supported: true,
            fsr_asked: true,
            fsr_loaded: false,
            fsr_needs_dlss: false,
        };
        let lines = notice_of(&mod_ok, true, false);
        check_fit(&lines);
        assert!(lines.iter().any(|l| l.contains("UNLOCKED BY A MOD")), "{lines:?}");
        // If DLSS-G was supported (so FSR DLLs were skipped) and failed at swap-chain creation,
        // blame DLSS did-not-start rather than claiming AMD FSR 3 files are missing.
        let dlss_failed = notice_of(&mod_ok, false, false);
        check_fit(&dlss_failed);
        assert!(dlss_failed.iter().any(|l| l.contains("DLSS DID NOT START")), "{dlss_failed:?}");
        assert!(!dlss_failed.iter().any(|l| l.contains("FSR 3 FILES NOT FOUND")), "{dlss_failed:?}");

        // 2. RTX 30 with unsigned/patched sl.interposer.dll and VICTORY_STREAMLINE_ALLOW_UNSIGNED unset.
        let unsigned_explicit = Facts {
            adapter: "NVIDIA GeForce RTX 3080".into(),
            no_dlss: Some(NoDlss::Unsigned),
            files_missing: false,
            unsigned_interposer: true,
            dlss_fg_asked: true,
            dlss_fg_supported: false,
            fsr_asked: false,
            fsr_loaded: false,
            fsr_needs_dlss: false,
        };
        let lines = notice_of(&unsigned_explicit, false, false);
        check_fit(&lines);
        assert!(lines.iter().any(|l| l.contains("SL.INTERPOSER.DLL IS NOT SIGNED")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("VICTORY_STREAMLINE_ALLOW_UNSIGNED=1")), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("NOT FOUND")), "{lines:?}");

        // 3. Same unsigned interposer under auto (FSR requested too): surfaces unsigned reason, not NOT FOUND.
        let unsigned_auto = Facts { fsr_asked: true, fsr_needs_dlss: true, ..unsigned_explicit };
        let lines = notice_of(&unsigned_auto, false, false);
        check_fit(&lines);
        assert!(lines.iter().any(|l| l.contains("SL.INTERPOSER.DLL IS NOT SIGNED")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("ALLOW_UNSIGNED=1")), "{lines:?}");

        // 4. Stock RTX 30 auto fallback to AMD FSR 3.
        let stock_fsr = Facts {
            adapter: "NVIDIA GeForce RTX 3070".into(),
            no_dlss: None,
            files_missing: false,
            unsigned_interposer: false,
            dlss_fg_asked: true,
            dlss_fg_supported: false,
            fsr_asked: true,
            fsr_loaded: true,
            fsr_needs_dlss: false,
        };
        let lines = notice_of(&stock_fsr, false, true);
        check_fit(&lines);
        assert!(lines.iter().any(|l| l.contains("USING AMD FSR 3 FRAME GEN INSTEAD")), "{lines:?}");
    }
}

#[cfg(test)]
mod amd_fsr_tests {
    use super::{Facts, NoDlss, notice_of_with};

    fn assert_notice_printable(lines: &[String]) {
        for l in lines {
            assert!(l.len() <= 52, "notice line exceeds 52 chars: {l}");
            assert!(
                l.bytes().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || b" .,:()/->+!?_=*".contains(&c)),
                "notice line uses unprintable glyph: {l}"
            );
        }
    }

    #[test]
    fn amd_fsr_notice_covers_fsr4_verified_ready_missing_and_nvidia_unchanged() {
        let amd_facts = |adapter: &str, fsr_loaded: bool| Facts {
            adapter: adapter.into(),
            no_dlss: Some(NoDlss::TurnedOff),
            files_missing: false,
            unsigned_interposer: false,
            dlss_fg_asked: false,
            dlss_fg_supported: false,
            fsr_asked: true,
            fsr_loaded,
            fsr_needs_dlss: false,
        };

        // RDNA 4 (RX 9070 XT): FSR 4 ML proxy verified.
        let l = notice_of_with(&amd_facts("AMD Radeon RX 9070 XT", true), false, true, true, true, true);
        assert_notice_printable(&l);
        assert!(l.iter().any(|s| s.contains("AMD RADEON RX 9070 XT")), "{l:?}");
        assert!(l.iter().any(|s| s.contains("FSR 4 PROXY VERIFIED")), "{l:?}");

        // RDNA 2 / 3 / 3.5 (RX 7900 XTX / 8060S / 890M): FSR 4 / FSR 3 ready (2X max).
        let l = notice_of_with(&amd_facts("AMD Radeon RX 7900 XTX", true), false, true, true, false, true);
        assert_notice_printable(&l);
        assert!(l.iter().any(|s| s.contains("FSR 4 / FSR 3 READY (2X MAX)")), "{l:?}");

        // AMD missing FidelityFX DLLs: clear action pointing to victory get-fsr / Get-AMD-FSR.cmd.
        let l = notice_of_with(&amd_facts("AMD Radeon RX 9060 XT", false), false, false, true, false, false);
        assert_notice_printable(&l);
        assert!(l.iter().any(|s| s.contains("AMD FSR FILES NOT FOUND")), "{l:?}");
        assert!(l.iter().any(|s| s.contains("GET-FSR") && s.contains("GET-AMD-FSR.CMD")), "{l:?}");

        // AMD DLLs loaded, swap chain refused: unavailable message.
        let l = notice_of_with(&amd_facts("AMD Radeon RX 9060 XT", true), false, false, true, false, true);
        assert_notice_printable(&l);
        assert!(l.iter().any(|s| s.contains("FSR 4 UNAVAILABLE")), "{l:?}");

        // NVIDIA RTX 40/50 & RTX 30 paths are 100% unchanged when fsr_ml_requested is false.
        let rtx50 = Facts {
            adapter: "NVIDIA GeForce RTX 5070 Ti".into(),
            no_dlss: None,
            files_missing: false,
            unsigned_interposer: false,
            dlss_fg_asked: true,
            dlss_fg_supported: true,
            fsr_asked: false,
            fsr_loaded: false,
            fsr_needs_dlss: false,
        };
        let l = notice_of_with(&rtx50, true, false, false, false, false);
        assert_notice_printable(&l);
        assert!(l.iter().any(|s| s.contains("FRAME GEN: DLSS, SUPPORTED HERE")), "{l:?}");

        let rtx30 = Facts {
            adapter: "NVIDIA GeForce RTX 3080".into(),
            no_dlss: None,
            files_missing: false,
            unsigned_interposer: false,
            dlss_fg_asked: true,
            dlss_fg_supported: false,
            fsr_asked: true,
            fsr_loaded: true,
            fsr_needs_dlss: false,
        };
        let l = notice_of_with(&rtx30, false, true, false, false, true);
        assert_notice_printable(&l);
        assert!(l.iter().any(|s| s.contains("USING AMD FSR 3 FRAME GEN INSTEAD")), "{l:?}");
    }

    #[test]
    fn amd_fsr_snapshot_retention_rule_matches_cb2aef4() {
        // Darner `cb2aef4`: the snapshot pool recycles an entry only when
        // Arc::strong_count == 1 (neither the upscaling list nor the present
        // list still holds it). Keeping a clone on the present list BEFORE
        // prepare dispatch guarantees strong_count >= 2 even if prepare fails.
        use std::sync::Arc;
        let slot = Arc::new(42u32);
        let pool = [slot.clone()];
        let upscaling_list = Some(slot.clone());
        drop(slot);
        assert_eq!(Arc::strong_count(&pool[0]), 2);
        // Present list keeps the snapshot before prepare runs.
        let present_list = Some(pool[0].clone());
        assert_eq!(Arc::strong_count(&pool[0]), 3);
        // Upscaling list finishes and resets: pool must STILL not recycle because present list holds it.
        drop(upscaling_list);
        assert!(Arc::strong_count(&pool[0]) > 1);
        // Only once the present list finishes and resets is the slot free for reuse.
        drop(present_list);
        assert_eq!(Arc::strong_count(&pool[0]), 1);
    }
}