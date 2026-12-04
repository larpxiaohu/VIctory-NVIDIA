//! The F1 settings menu. F1 shows and hides it while our window has the
//! focus; Up/Down pick a setting, Left/Right change it, Enter runs the line
//! picked (save, save and restart, preload shaders, reset, close), Esc
//! closes. Preloading saves, ends this run and has the launcher make every
//! shader before the title starts again (`VICTORY_PRELOAD=1`, `victory
//! preload`); it asks for a second Enter first. While it is
//! shown the title sees no keyboard (`crate::SETTINGS_MENU_OPEN`, read by the
//! input module); a pad still works.
//!
//! The settings are read once at start, so a change is saved at once (as well as by the save
//! lines) to the file
//! `VICTORY_MENU_FILE` names (`scripts\play-foxhound.ps1` sets it to
//! `victory-settings.txt` in the repository's folder and applies it at every
//! start) and takes effect at the next start; "SAVE AND RESTART" starts the
//! launcher again (`VICTORY_MENU_PLAY`, with `VICTORY_MENU_ARGS`) and ends
//! this run. The `VICTORY_MENU_...` settings are the launcher's own choices
//! (DLSS mode, frame generation, frame rate, console, picture size), which it
//! turns into the layer's switches; the others are the switches themselves.
//!
//! In every build, as the stats panel is. Drawn as
//! that panel is: white text on a black box, copied onto the swap chain's
//! buffer, in the middle of the picture.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_DELETE, VK_DOWN, VK_ESCAPE, VK_F1, VK_F2, VK_F4, VK_LEFT, VK_RETURN, VK_RIGHT, VK_UP,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use super::font::{colours, glyph};
use super::{Host, HostList, transition};

const GLYPH: (u32, u32) = (5, 7);
const CELL: (u32, u32) = (6, 9);
const COLUMNS: u32 = 60;
/// Lines of the box: a title, a help line, a blank, the settings shown, a
/// blank, what the line picked does (`ABOUT`, else blank), a note and the
/// repository's link.
const ROWS: usize = 20;
const LINES: u32 = ROWS as u32 + 9;
/// The action that preloads shaders, and what is said of it while it is picked.
const PRELOAD: usize = 2;
const ABOUT_PRELOAD: [&str; 3] = [
    "MAKES EVERY SHADER AHEAD, THEN STARTS THE GAME AGAIN.",
    "TAKES A WHILE: MAYBE A LONG TIME, DEPENDING ON HARDWARE.",
    "A LATER UPDATE OF THIS BUILD MAY NEED A NEW PRELOAD.",
];
/// The actions that export and import the game's save (`crate::save_share`), and what is said
/// of them while they are picked.
const EXPORT: usize = 4;
const IMPORT: usize = 5;
const ABOUT_EXPORT: [&str; 3] = [
    "MAKES A ZIP OF YOUR SAVE IN SAVES, IN THE FOLDER OF",
    "GAME_SCARLETT_MASTER.EXE. SEND THAT ZIP TO SHARE IT.",
    "YOUR SAVE STAYS AS IT IS. GAME SETTINGS ARE LEFT OUT.",
];
const ABOUT_IMPORT: [&str; 3] = [
    "PUT A SAVE ZIP INTO SAVES, IN THE FOLDER OF",
    "GAME_SCARLETT_MASTER.EXE, THEN PRESS ENTER HERE AND",
    "PICK IT FROM THE LIST. YOUR GAME SETTINGS ARE KEPT.",
];
/// The list IMPORT SAVE opens: the saves in `Saves`, then a line back to the settings.
const PICK_TITLE: &str = "IMPORT SAVE                       ESC GOES BACK";
const PICK_HELP: &str = "UP/DOWN PICK  ENTER TWICE IMPORTS IT";
const PICK_NONE: &str = "  NONE YET: PUT A SAVE ZIP INTO SAVES IN THE GAME FOLDER";
const PICK_BACK: &str = "BACK TO THE SETTINGS";
const ABOUT_PICK: [&str; 3] = [
    "THE SAVE ZIPS IN SAVES, IN THE GAME FOLDER, NEWEST FIRST.",
    "ENTER TWICE: THE GAME RESTARTS WITH THE SAVE PICKED.",
    "YOUR OLD SAVE IS ZIPPED INTO SAVES FIRST, SO IT IS KEPT.",
];
/// The note after the first Enter on a save in the list: the second one imports it.
const CONFIRM_IMPORT: &str = "ENTER AGAIN: IMPORT IT AND RESTART THE GAME";
/// The longest save name shown in the list.
const IMPORT_NAME: usize = 56;

/// A save's file name as the menu's letters can show it.
fn shown_name(name: &str) -> String {
    name.chars()
        .map(|c| c.to_ascii_uppercase())
        .map(|c| if c.is_ascii() && glyph(c as u8) != glyph(b'#') { c } else { '-' })
        .take(IMPORT_NAME)
        .collect()
}

/// The setting that turns MFG Unlocker on, and what is said of it while it is picked.
const MFG: &str = "VICTORY_MFG_UNLOCKER";
const ABOUT_MFG: [&str; 3] = [
    "A MOD, NOT OURS: DLSS FRAME GEN ON RTX 20 AND 30 CARDS.",
    "ON: DOWNLOADED FROM ITS GITHUB AT THE NEXT START, THEN RUN.",
    "NVIDIA DOES NOT SUPPORT IT. IF THE GAME FAILS, TURN IT OFF.",
];
/// The DLSS setting, and what is said while it is picked on in a start without NVIDIA's files.
const DLSS: &str = "VICTORY_MENU_DLSS";
const ABOUT_NO_DLSS: [&str; 3] = [
    "THE NVIDIA DLSS FILES ARE NOT ON THIS PC YET: THEY ARE",
    "DOWNLOADED FROM NVIDIA ON GITHUB AT THE NEXT START",
    "(ABOUT 70 MB, ONCE). SAVE AND RESTART NOW DOES IT.",
];
/// Frame generation that this run did not start with: it is made ready only at a start with it
/// on (a start with it ready but off held some PCs at 14 fps, #515, #574), so turning it on takes
/// a restart; a run started with it on changes it, or turns it off, live.
const ABOUT_FRAMEGEN_RESTART: [&str; 3] = [
    "RESTART REQUIRED TO ENABLE FRAME GENERATION: THIS RUN",
    "STARTED WITHOUT IT. SAVE AND RESTART NOW TURNS IT ON.",
    "AFTER THAT IT CHANGES, OR TURNS OFF, LIVE.",
];
const FRAMEGEN: &str = "VICTORY_MENU_FRAMEGEN";
const FG_TYPE: &str = "VICTORY_MENU_FG_TYPE";
const VFG_QUALITY: &str = "VICTORY_VFG_QUALITY";
const ABOUT_NO_VFG: [&str; 3] = [
    "NVIDIA VFG FILES NOT FOUND YET.",
    "RUN GET-NVIDIA-VFG.CMD OR VICTORY GET-VFG ONCE",
    "(OFFICIAL NVIDIA-VFX RUNTIME, ABOUT 210 MB).",
];
/// Shown when FSR 3 is selected or active: FidelityFX generates one frame per rendered frame (2X max).
const ABOUT_FSR_MAX: [&str; 3] = [
    "FSR: 2X MAX. AMD FIDELITYFX GENERATES ONE FRAME PER",
    "RENDERED FRAME (2X AT MOST). 3X-6X MULTI FRAME GEN",
    "REQUIRES DLSS FRAME GEN (RTX 50 CARDS).",
];
/// The console, and the picture row of each: only the one of the console picked is shown.
const CONSOLE: &str = "VICTORY_MENU_CONSOLE";
const X_RES: &str = "VICTORY_MENU_RES";
const S_RES: &str = "VICTORY_MENU_S_RES";
/// The Series S scene sizes and the DLSS mode of each (the picture is 1920x1080). Only DLSS
/// changes it: the title's own FidelityFX path from 540 stopped it at the start (0xc0000094,
/// a division by zero in the title, 2026-11-28), so with DLSS off the scene stays at 720.
/// No 1080 and no DLAA: with its scene at 1920x1080 the Series S title stops during the boot
/// screens (`streamline::Mode::on_console`, #707, #710).
const S_MODES: [(&str, &str); 4] = [("720", "quality"), ("626", "balanced"), ("540", "performance"), ("360", "ultraperformance")];
const ABOUT_S_RES: [&str; 3] = [
    "THE SIZE THE GAME RENDERS AT. THE PICTURE IS 1920X1080.",
    "OTHER THAN 720 NEEDS DLSS: 720 QUALITY, 626 BALANCED, 540",
    "PERFORMANCE, 360 ULTRA PERF. NO DLAA: IT STOPS THE GAME.",
];
/// The note after the first Enter on it: the second one does it.
const CONFIRM_PRELOAD: &str = "ENTER AGAIN: SAVE, CLOSE THE GAME AND PRELOAD";
/// The last line of the box: where this build comes from.
const REPO: &str = "VICTORY-NVIDIA";
const RIM: u32 = 4;
const UPLOADS: usize = 4;

/// A setting: the variable, its name in the menu, the values it takes
/// (`""`: not set, the build's own default), and whether a change applies at once.
struct Item {
    var: &'static str,
    label: &'static str,
    values: &'static [(&'static str, &'static str)],
    live: bool,
}

const ON_UNSET: &[(&str, &str)] = &[("1", "ON"), ("", "OFF")];
const UNSET_ON: &[(&str, &str)] = &[("", "OFF"), ("1", "ON")];
const STAGES: &[(&str, &str)] = &[("2", "2"), ("1", "1"), ("0", "0 OFF")];

/// The first value of each is what the launcher starts with.
#[rustfmt::skip]
const ITEMS: &[Item] = &[
    // The launcher's own choices.
    Item { var: "VICTORY_MENU_DLSS", label: "DLSS", values: &[("quality", "QUALITY"), ("balanced", "BALANCED"), ("performance", "PERFORMANCE"), ("ultraperformance", "ULTRA PERFORMANCE"), ("dlaa", "DLAA (NATIVE)"), ("off", "OFF")], live: false },
    Item { var: "VICTORY_MENU_FRAMEGEN", label: "FRAME GENERATION", values: &[("0", "OFF"), ("2", "2X"), ("3", "3X"), ("4", "4X"), ("5", "5X"), ("6", "6X (MOST)")], live: false },
    // DLSS Frame Generation where it runs (RTX 40 and later), else AMD's FSR 3 (2X only),
    // or optional NVIDIA VFG (shown only where GPU/driver supports NVIDIA RTX + CUDA 12).
    Item { var: FG_TYPE, label: "FRAME GEN TYPE", values: &[("auto", "AUTO"), ("dlss", "DLSS"), ("fsr", "FSR 3 (OLDER CARDS)"), ("vfg", "NVIDIA VFG")], live: false },
    Item { var: VFG_QUALITY, label: "NVIDIA VFG QUALITY", values: &[("1", "MEDIUM"), ("0", "LOW (FASTEST)"), ("2", "HIGH (HEAVIEST)"), ("3", "HIGH / MEDIUM (3X+)"), ("4", "HIGH / LOW (3X+)"), ("5", "MEDIUM / LOW (3X+)")], live: true },
    // Someone else's mod (apps\victory\src\play.rs): downloaded at the next start, then loaded.
    Item { var: MFG, label: "MFG UNLOCKER (MOD, RTX 20/30)", values: UNSET_ON, live: false },
    Item { var: "VICTORY_MENU_FPS", label: "FRAME RATE CAP", values: &[("1000", "NONE"), ("120", "120"), ("60", "60"), ("30", "30 (THE GAME)")], live: false },
    // v1.9.6: 60 shown with frame generation, paced by NVIDIA's Reflex limiter, no tearing (streamline.rs, host.rs).
    Item { var: "VICTORY_REFLEX_FPS", label: "SMOOTH 60 (FRAME GEN)", values: &[("", "OFF"), ("60", "ON")], live: false },
    Item { var: "VICTORY_FPS_LINE", label: "FPS AT THE TOP", values: &[("1", "ON"), ("0", "OFF")], live: true },
    Item { var: "VICTORY_PANEL", label: "STATS PANEL (F3)", values: &[("0", "OFF"), ("1", "ON")], live: true },
    Item { var: "VICTORY_FULLSCREEN", label: "FULLSCREEN (NO BORDER)", values: UNSET_ON, live: false },
    Item { var: "VICTORY_MOUSE_CAPTURE", label: "MOUSE CAPTURE", values: UNSET_ON, live: false },
    // Keys and sensitivity in bindings.ini in %LOCALAPPDATA%\victory (apps\victory\src\play.rs).
    Item { var: "VICTORY_MNK", label: "MOUSE AND KEYBOARD", values: &[("", "OFF"), ("1", "ON"), ("foxhound", "FOXHOUND"), ("mapper", "MAPPER")], live: false },
    Item { var: "VICTORY_KBM_MODES", label: "ON FOOT / DRIVING CONTROLS", values: UNSET_ON, live: false },
    Item { var: "VICTORY_KBM_AUTO_MODE", label: "AUTO ON FOOT / IN VEHICLE", values: UNSET_ON, live: false },
    Item { var: BINDS, label: "KEY BINDINGS", values: &[("", "ENTER OPENS")], live: false },
    Item { var: "VICTORY_IME_ENGLISH", label: "ENGLISH KEYBOARD", values: UNSET_ON, live: false },
    Item { var: "VICTORY_MENU_CONSOLE", label: "CONSOLE", values: &[("series-x", "SERIES X"), ("series-s", "SERIES S (FASTER)")], live: false },
    Item { var: X_RES, label: "SERIES X PICTURE", values: &[("1440", "2560X1440"), ("1080to1440", "1080P TO 1440P"), ("4k", "3840X2160")], live: false },
    // In place of SERIES X PICTURE when CONSOLE is Series S.
    Item { var: S_RES, label: "SERIES S PICTURE", values: &[("720", "1280X720 (THE GAME)"), ("626", "1113X626"), ("540", "960X540"), ("360", "640X360 (FASTEST)")], live: false },
    // The layer's switches.
    Item { var: "VICTORY_DLSS_PRESET", label: "DLSS MODEL", values: &[("", "DEFAULT"), ("k", "K"), ("j", "J"), ("m", "M"), ("l", "L")], live: false },
    Item { var: "VICTORY_AMBIENT", label: "LIGHT ESTIMATE", values: &[("0.8", "0.8"), ("1", "1"), ("0.5", "0.5"), ("", "OFF")], live: false },
    Item { var: "VICTORY_PROBE_NEUTRAL", label: "NEUTRAL PROBE LIGHT", values: &[("0.3", "ON"), ("0", "OFF")], live: false },
    Item { var: "VICTORY_AMBIENT_SPECULAR", label: "REFLECTION ESTIMATE", values: ON_UNSET, live: false },
    Item { var: "VICTORY_AMBIENT_AIR", label: "FOG CAP", values: &[("1.5", "1.5"), ("1", "1"), ("2", "2"), ("", "NONE")], live: false },
    Item { var: "VICTORY_BVH_BUILDER", label: "RAY TRACING (SLOW, BROKEN)", values: UNSET_ON, live: false },
    // On unless "0": a file saved by an earlier version holds an empty value (its OFF) or "1",
    // and both start it on, so nobody keeps it off from before by accident (2026-11-27).
    Item { var: "VICTORY_WATER_LIGHT", label: "WATER LIGHT", values: &[("", "ON"), ("0", "OFF")], live: false },
    // "ABOVE WATER": true with and without VICTORY_SCATTER_UNDER_WATER=1, which runs the heat haze (in-scattering)
    // pass under water only (`crate::pipeline::scatter`); face relocation stays left out everywhere.
    Item { var: "VICTORY_LEAVE_OUT", label: "FACE RELOCATION AND HEAT HAZE", values: &[("02384a60fda6f2d0,731a39171b568298", "LEFT OUT ABOVE WATER"), ("", "RUN (SLOWER, SMEARS)")], live: false },
    Item { var: "VICTORY_LIBRARY_STATIC_SAMPLERS", label: "CACHE STATIC SAMPLER PIPELINES", values: UNSET_ON, live: false },
    Item { var: "VICTORY_BAKE_SETTLE", label: "FACE FLICKER FIX", values: &[("", "OFF"), ("1", "ON")], live: false },
    // A mesh's vertex block read past its window's end reads zeros: a van or truck drawn as one flat,
    // unlit colour (`crate::shadow::reach`). ON makes every root view's window 8 MiB instead of 6.
    Item { var: "VICTORY_MESHLET_FOLDED", label: "INDOOR LIGHT BLOCKS FIX (TEST)", values: &[("", "OFF"), ("1", "ON")], live: false },
    Item { var: "VICTORY_WINDOW_REACH_KB", label: "WHOLE VEHICLE MESHES", values: &[("", "OFF"), ("4096", "ON (MORE MEMORY)")], live: false },
    // 32-lane cards refuse projected decal tile classification unless the last-resort rule in victory_shader::emit::lds is on.
    // Switching selects a different cache key. The first start with a fresh key translates every shader once.
    Item { var: "VICTORY_LDS_COMMUTE", label: "PROJECTED DECALS", values: UNSET_ON, live: false },
    Item { var: "VICTORY_EARLY_DEPTH", label: "EARLY DEPTH TEST", values: ON_UNSET, live: false },
    Item { var: "VICTORY_WC_NO_BACK", label: "SKIP BIG COPY-BACKS", values: ON_UNSET, live: false },
    Item { var: "VICTORY_SOFT_VIEWS", label: "SOFT VIEWS (NO CUT FREEZES)", values: &[("copies", "ON"), ("", "OFF")], live: false },
    Item { var: "VICTORY_TEXTURE_NO_WAIT", label: "TEXTURE NO WAIT", values: ON_UNSET, live: false },
    Item { var: "VICTORY_RELAY", label: "RELAY (SPEED, TRIANGLES)", values: STAGES, live: false },
    Item { var: "VICTORY_CARD_STEPS", label: "CARD STEPS", values: STAGES, live: false },
    Item { var: "VICTORY_PLACED_FILLS", label: "CONSTANTS AFTER PLACED COPIES", values: UNSET_ON, live: false },
    Item { var: "VICTORY_INDIRECT_BATCH", label: "INDIRECT BATCH", values: STAGES, live: false },
    Item { var: "VICTORY_CARD_BUFFERS_MIN_KB", label: "CARD COMPARES FROM (KB)", values: &[("64", "64"), ("1024", "1024")], live: false },
    Item { var: "VICTORY_PORT_CONSTANTS", label: "CONSTANTS HEAP IN PLACE", values: UNSET_ON, live: false },
    // THIN records the title's list calls on our threads: switches for it and for what goes with it.
    // Faces without skin come from the first start, before the pipelines are made, with THIN on or off
    // (PR 66: RTX 5070, 5070 Ti and 5080); on a Ryzen 5 9600X with an RTX 5080 THIN was the faster
    // (23.6 frames a second against 21.1, warm cache). Frame generation needs the line of submissions:
    // without THIN, ASYNC SUBMIT gives it.
    Item { var: "VICTORY_THIN", label: "THIN LISTS", values: ON_UNSET, live: false },
    Item { var: "VICTORY_JOIN_PARTS", label: "JOIN PARTS", values: &[("8", "8"), ("", "1 (OFF)")], live: false },
    Item { var: "VICTORY_ASYNC_SUBMIT", label: "ASYNC SUBMIT (FRAME GEN WITHOUT THIN)", values: UNSET_ON, live: false },
];
/// The lines after the settings.
const ACTIONS: [&str; 7] = [
    "SAVE AND RESTART NOW",
    "SAVE FOR NEXT START",
    "PRELOAD SHADERS (RESTARTS THE GAME)",
    "RESET ALL TO PLAY DEFAULTS",
    "EXPORT SAVE (TO SAVES IN THE GAME FOLDER)",
    "IMPORT SAVE (PICK FROM SAVES)",
    "CLOSE",
];
/// The line under MOUSE AND KEYBOARD that opens the list of key bindings ([`binds`]):
/// a setting of one value, never saved.
const ABOUT_KBM: [&str; 3] = [
    "F1 ON FOOT   F2 DRIVING   F11 CAPTURE",
    "SHIFT F2 EDITS THE CURRENT LAYOUT",
    "CTRL F1 OPENS SETTINGS   F12 RELEASES",
];
/// Shown under MOUSE AND KEYBOARD when FOXHOUND is selected.
const ABOUT_FOXHOUND: [&str; 3] = [
    "F2 OPENS FOXHOUND CONTROLS (KEYS AND MOUSE SPEED).",
    "TWO KEYS PER PAD BUTTON, RAW MOUSE LOOK AND CURVE.",
    "SAVED LIVE TO CONTROLS.TXT. GAMEPAD WORKS BESIDE IT.",
];
const ABOUT_MAPPER: [&str; 3] = [
    "F4 OR SHIFT+F2 MAPPER MENU  F11 CAPTURE  F12 PANIC",
    "F5-F10 AND PAGEUP PROFILES  RCTRL RAW  RALT PRECISION",
    "F1 SETTINGS AND F3 STATS KEEP THEIR NORMAL KEYS.",
];
const BINDS: &str = "VICTORY_MENU_KEY_BINDINGS";
const BINDS_TITLE: &str = "KEY BINDINGS                      ESC GOES BACK";
const BINDS_HELP: &str = "UP/DOWN PICK  ENTER, THEN A KEY OR MOUSE BUTTON";
const BINDS_BACK: &str = "BACK TO THE SETTINGS";
const BINDS_OFF: &str = "TURN ON MOUSE AND KEYBOARD AND RESTART FIRST";
const ABOUT_BINDS: [&str; 3] = [
    "THE KEY OR MOUSE BUTTON PRESSED REPLACES THE LINE KEYS.",
    "ESC CANCELS. LEFT/RIGHT CHANGES THE SENSITIVITY.",
    "SAVED TO BINDINGS.INI AND USED AT ONCE.",
];
/// FoxHound's F2 controls menu (ported from readmet3xt-lab/foxhound 95031b8, 80a880a).
const FOX_TITLE_F2: &str = "FOXHOUND CONTROLS             F2 OR ESC CLOSES";
const FOX_TITLE_F1: &str = "FOXHOUND CONTROLS                ESC GOES BACK";
const FOX_HELP: &str = "UP/DOWN PICK  ENTER BINDS  LEFT/RIGHT MOUSE";
const FOX_STATUS: &str = "SAVED AT ONCE TO CONTROLS.TXT   GAMEPAD ALSO WORKS";
const FOX_CLOSE: &str = "CLOSE";
const FOX_RESET: &str = "RESET TO DEFAULTS";
const ABOUT_FOX_CONTROLS: [&str; 3] = [
    "ENTER SETS A KEY OR MOUSE BUTTON. ESC CANCELS.",
    "DELETE OR LEFT CLEARS A KEY. LEFT/RIGHT TUNES MOUSE.",
    "CURVE 1 AND 1200 COUNTS/S = DEFAULT LINEAR RESPONSE.",
];

fn get(var: &str) -> String {
    let value = std::env::var(var).unwrap_or_default();
    if var == VFG_QUALITY {
        return super::vfg::parse_quality(&value).unwrap_or(super::vfg::DEFAULT_QUALITY).to_string();
    }
    value
}

/// Where the menu saves: the file `VICTORY_MENU_FILE` names (`victory play` sets it); else,
/// however the game was started (a script, another launcher), the one `victory play` reads at
/// every start, `victory-settings.txt` in `VICTORY_HOME` or `%LOCALAPPDATA%\victory`.
fn settings_file() -> Option<std::path::PathBuf> {
    let set = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    set("VICTORY_MENU_FILE")
        .or_else(|| set("VICTORY_HOME").map(|home| home.join("victory-settings.txt")))
        .or_else(|| set("LOCALAPPDATA").map(|base| base.join("victory").join("victory-settings.txt")))
}

/// The first start of a new victory.exe: the seconds it plays before it starts
/// again by itself (`VICTORY_WARMUP_RESTART`, set by the launcher while the exe
/// has no mark under `%LOCALAPPDATA%\victory\warmed`). On the RTX 5070, every
/// new build's first run stayed at a flat 14 fps (Present ~40 ms) for as long as
/// it ran, and every later run was normal (27-29 fps), even after a first run of
/// 45 seconds; a copy of an exe already run was fast at once (2026-11-27). Likely
/// the driver's cache of the program; not ours to fix, so it is run through once.
/// Draws in a frame from which the warm-up's time counts: the game's scenes
/// (loading into the world: about 300, in the world: thousands), not its
/// title screen and menus (about 10).
const SCENE_DRAWS: u64 = 100;

pub(crate) fn warmup_seconds() -> Option<u64> {
    get("VICTORY_WARMUP_RESTART").parse().ok().filter(|s| *s > 0)
}

/// Marks this victory.exe as warmed up, whether it went down. Only a
/// written mark can end the warm-up: the launcher arms a new one whenever
/// none exists (`apps/victory/src/play.rs`, `warmup_mark`), so the write's
/// result is what decides whether the restart is safe to do.
fn mark_written(mark: &std::path::Path) -> bool {
    if let Some(dir) = mark.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    std::fs::write(mark, "this victory.exe was warmed up (its first start, then a restart)\r\n").is_ok()
}

/// The start's notice lines for the warm-up start ([`warmup_seconds`]).
pub(crate) fn warmup_notice(seconds: u64) -> Vec<String> {
    vec![
        "FIRST START OF THIS VERSION: A ONE-TIME WARM-UP".to_owned(),
        format!("THE GAME RESTARTS BY ITSELF {seconds} SECONDS AFTER IT"),
        "LOADS INTO THE GAME (PRESS A AT THE TITLE SCREEN)".to_owned(),
        "THIS HAPPENS ONCE PER NEW VERSION, AND IS NEEDED:".to_owned(),
        "WITHOUT IT THE FIRST RUN STAYS AT ABOUT 14 FPS".to_owned(),
        String::new(),
    ]
}

/// How a restart's launcher is started.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Restart {
    /// No window at all (SAVE AND RESTART, the warm-up's and the save import's restarts): a
    /// console that is never shown (`CREATE_NO_WINDOW`), its output in a restart file beside the
    /// logs, a message box only when the start fails. A visible console took the front during the
    /// restart (Windows Terminal hosts it on this PC) and the game came up behind it, where frame
    /// generation shows no generated frames until it is clicked: it won the front in 1 start of 6.
    Quiet,
    /// A console window of its own, kept until Enter when the start fails (the preload: minutes
    /// of progress lines meant to be watched).
    Console,
}

impl Restart {
    fn of(preload: bool) -> Self {
        if preload { Restart::Console } else { Restart::Quiet }
    }

    /// CreateProcessW's creation flags. `CREATE_NO_WINDOW` gives the new process a console with
    /// no window (a headless conhost): Windows' "default terminal" handoff to Windows Terminal is
    /// only made for a console that is to be shown, so nothing opens, not even for a moment
    /// (`-WindowStyle Hidden` still showed a terminal for half a second: that console is made
    /// visible first, then hidden). The launcher, victory.exe and the game's console programs
    /// share that windowless console (none of them asks for a new one).
    fn flags(self) -> u32 {
        use windows_sys::Win32::System::Threading::{CREATE_NEW_CONSOLE, CREATE_NO_WINDOW, EXTENDED_STARTUPINFO_PRESENT};
        match self {
            Restart::Quiet => CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT,
            Restart::Console => CREATE_NEW_CONSOLE,
        }
    }
}

/// A PowerShell single-quoted word holding `text` as it is.
fn ps_quoted(text: &str) -> String {
    format!("'{}'", text.replace('\'', "''"))
}

/// Where a quiet restart's output goes: the folder of this run's log (`VICTORY_LOG_FILE`, set by
/// `victory play`), else `%LOCALAPPDATA%\victory\logs`, where play-foxhound.ps1 writes its
/// `victory-nvidia-*.log`.
fn restart_logs() -> std::path::PathBuf {
    std::env::var_os("VICTORY_LOG_FILE")
        .filter(|p| !p.is_empty())
        .and_then(|p| std::path::PathBuf::from(p).parent().map(std::path::Path::to_path_buf))
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(|b| std::path::PathBuf::from(b).join("victory").join("logs")))
        .unwrap_or_else(std::env::temp_dir)
}

/// The file the game writes just before it ends itself for a restart: PLAY_FRAMEGEN.cmd, which
/// started it, then closes its window instead of waiting at `pause` (that window would be the top
/// one when the new game opens). The .cmd deletes any it finds at its start, and this one at its
/// end. A fixed place the .cmd knows without reading anything: `%LOCALAPPDATA%\victory`.
const RESTARTED_MARKER: &str = "menu-restarted.txt";

fn restarted_marker() -> Option<std::path::PathBuf> {
    std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()).map(|b| std::path::PathBuf::from(b).join("victory").join(RESTARTED_MARKER))
}

/// Writes [`RESTARTED_MARKER`] at `marker` (its folder made); a failure only keeps the `pause`.
fn write_restarted_marker(marker: &std::path::Path) -> bool {
    if let Some(dir) = marker.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    std::fs::write(marker, "the F1 menu restarted the game; PLAY_FRAMEGEN.cmd closes without pause\r\n").is_ok()
}

/// The game's log line once its window has a swap chain to present to (host.rs, `Presenter`
/// creation, info level, every build): a restart whose new log has it showed the game window, and
/// a nonzero end after that is not a failed restart (no box).
const WINDOW_LINE: &str = "presenting to a window";

/// How a restart was asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Asked {
    /// A menu item pressed (SAVE AND RESTART, PRELOAD SHADERS, a save import).
    Press,
    /// By itself (the warm-up).
    Automatic,
}

/// VICTORY_MENU_RESTART for a restart asked `asked` at `tick` (GetTickCount): a press always
/// carries its tick; an automatic restart only while this game's own window is the foreground
/// window (`in_front`, asked only then), else none: the player may be in another window, which
/// the new game's focus hand-over must not take the front from.
fn restart_tick(asked: Asked, tick: u32, in_front: impl FnOnce() -> bool) -> Option<u32> {
    match asked {
        Asked::Press => Some(tick),
        Asked::Automatic => in_front().then_some(tick),
    }
}

/// Waits, 10 ms at a time and 1 s at most, until no key or mouse button is held down (the high bit
/// of GetAsyncKeyState over the virtual keys). The menu acts as Enter goes down: its release came
/// after the restart's tick and counted as input since it, so the new game's focus hand-over
/// (VICTORY_MENU_RESTART: no keyboard or mouse input since that tick) never took the front after a
/// restart asked from the keyboard. Nothing held (an automatic restart): no wait.
fn keys_let_go() {
    let until = std::time::Instant::now() + Duration::from_secs(1);
    // SAFETY: plain queries.
    while (1..=0xFE).any(|vk| unsafe { GetAsyncKeyState(vk) } < 0) && std::time::Instant::now() < until {
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Whether the foreground window is this process's (the game's window), as the menu's keys check.
fn ours_in_front() -> bool {
    let mut process = 0;
    // SAFETY: plain queries; room for the answer.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    process == std::process::id()
}

/// The line the preload restart's console shows once the preload is done.
const CLICK_THE_GAME: &str = "When the game window opens, click it once so frame generation runs.";

/// The restart files kept in the logs folder (the oldest go when a new one is made).
const RESTART_FILES_KEPT: usize = 10;

/// The command line that starts the launcher again (`play`, with `args`, PowerShell words), as
/// [`Restart::of`]`(preload)` starts it. Quiet: everything the launcher prints (its PC check
/// lines, `Log: ...`, the game's own lines) goes to `restart-<stamp>.txt` in `logs` (in %TEMP% when
/// `logs` cannot be written); a nonzero exit code at the end (a failed start, or a session that
/// ended with one: the stall watchdog, a crash) or an error before it ran is written at the end of
/// that file and shown in a message box naming it (on top of other windows: the game that started
/// it is gone). A box that cannot be shown is written in the file.
/// The text has no `"` of its own: only the paths and `args` could bring one, written `\"`.
fn restart_command(play: &str, args: &str, preload: bool, logs: &std::path::Path, marker: Option<&std::path::Path>, tick: Option<u32>) -> String {
    let play = ps_quoted(play);
    // After the three seconds, PLAY_FRAMEGEN.cmd (if it started the game that restarts) has seen
    // the marker and closed; it is removed then, as a later restart has no .cmd left to read it
    // (a slow .cmd that misses it pauses, as before). VICTORY_MENU_RESTART=<tick>: the old process's
    // GetTickCount (u32 ms, decimal) when the restart was asked for; the launcher, victory.exe
    // and the new game know this start is a menu restart (both launchers carry it to the game;
    // PLAY_FRAMEGEN.cmd clears it for an ordinary start).
    let unmark = marker.map(|m| format!("Remove-Item -LiteralPath {} -ErrorAction SilentlyContinue; ", ps_quoted(&m.to_string_lossy()))).unwrap_or_default();
    // None ([`restart_tick`]): unset, so a value this process inherited does not go on.
    let mark = match tick {
        Some(tick) => format!("$env:VICTORY_MENU_RESTART='{tick}'; "),
        None => "Remove-Item Env:VICTORY_MENU_RESTART -ErrorAction SilentlyContinue; ".to_owned(),
    };
    let head = format!("Start-Sleep 3; {unmark}{mark}");
    let command = match Restart::of(preload) {
        // The preload is asked by VICTORY_PRELOAD=1, which both launchers read (victory.exe's is
        // `--preload`, the script's `-Preload`: the script's flag given to victory.exe was refused,
        // and the window closed before it could be read, 2026-11-27). A launcher that fails keeps
        // its window until Enter.
        // Once the preload is done, both launchers show VICTORY_PRELOAD_THEN in that console: the
        // game can open behind it, where frame generation shows no generated frames until clicked.
        Restart::Console => format!(
            "{head}$env:VICTORY_PRELOAD='1'; $env:VICTORY_PRELOAD_THEN={}; & {play} {args}; if ($LASTEXITCODE) {{ Read-Host 'The start failed (see above). Press Enter to close this window' }}",
            ps_quoted(CLICK_THE_GAME)
        ),
        Restart::Quiet => {
            let logs = ps_quoted(&logs.to_string_lossy());
            let older = RESTART_FILES_KEPT - 1;
            format!(
                "{head}$why = $null; \
                 try {{ $null = New-Item -ItemType Directory -Force -Path {logs}; \
                 Get-ChildItem -LiteralPath {logs} -Filter 'restart-*.txt' | Sort-Object LastWriteTime -Descending | Select-Object -Skip {older} | Remove-Item -Force }} catch {{ }}; \
                 $f = Join-Path {logs} ('restart-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.txt'); \
                 try {{ [IO.File]::AppendAllText($f, '') }} catch {{ $f = Join-Path $env:TEMP (Split-Path -Leaf $f) }}; \
                 $t0 = (Get-Date).AddSeconds(-1); $said = $null; \
                 try {{ $global:LASTEXITCODE = 0; & {play} {args} *>&1 | Out-File -LiteralPath $f -Append -Encoding utf8 -Width 1000; \
                 if ($LASTEXITCODE) {{ $code = $LASTEXITCODE; \
                 $shown = @(Get-ChildItem -LiteralPath {logs} -Filter 'victory-nvidia-*.log' -ErrorAction SilentlyContinue | Where-Object {{ $_.Name -like 'victory-nvidia-*.log' -and $_.CreationTime -ge $t0 }} | \
                 Select-String -SimpleMatch -List -Pattern '{WINDOW_LINE}' -ErrorAction SilentlyContinue).Count -gt 0; \
                 if ($shown) {{ $said = 'The game ended with code ' + $code + ' (its window had opened: no box).' }} \
                 else {{ $why = 'The restart failed: the game or its launcher ended with code ' + $code + ' before the game window opened.' }} }} }} \
                 catch {{ $why = 'The restart did not run: ' + $_ }}; \
                 if ($said) {{ try {{ $said | Out-File -LiteralPath $f -Append -Encoding utf8 }} catch {{ }} }}; \
                 if ($why) {{ try {{ $why | Out-File -LiteralPath $f -Append -Encoding utf8 }} catch {{ }}; \
                 try {{ $null = (New-Object -ComObject WScript.Shell).Popup($why + ' Details: ' + $f, 0, 'VIctory', 4112) }} \
                 catch {{ try {{ ('The box could not be shown: ' + $_) | Out-File -LiteralPath $f -Append -Encoding utf8 }} catch {{ }} }} }}"
            )
        }
    };
    let quiet = if Restart::of(preload) == Restart::Quiet { "-NonInteractive " } else { "" };
    format!("powershell.exe -NoProfile {quiet}-ExecutionPolicy Bypass -Command \"{}\"", command.replace('"', "\\\""))
}

/// Starts `command_line` as `how` says ([`Restart`]). `Console`: a console window of its own, with
/// that console's input and output. `Quiet`: a console without a window; its standard input,
/// output and error are NUL, so a question a launcher asks only at a terminal (victory.exe's
/// offers to fetch NVIDIA's or AMD's files) is not asked of a window nobody sees, and that NUL
/// handle is the only one it inherits.
/// (`std::process::Command` hands its child every inheritable handle of this process, among them
/// the old launcher's pipe: the restarted launcher then wrote into that pipe and log, not its own
/// window, and kept the old launcher waiting on it.)
fn new_console(command_line: &str, how: Restart) -> std::io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE_FLAG_INHERIT, SetHandleInformation};
    use windows_sys::Win32::System::Threading::{
        CreateProcessW, DeleteProcThreadAttributeList, InitializeProcThreadAttributeList, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
        PROCESS_INFORMATION, STARTF_USESTDHANDLES, STARTUPINFOEXW, UpdateProcThreadAttribute,
    };
    let mut line: Vec<u16> = command_line.encode_utf16().chain(Some(0)).collect();
    // SAFETY: plain structs, zero is their empty value.
    let mut startup: STARTUPINFOEXW = unsafe { std::mem::zeroed() };
    startup.StartupInfo.cb = if how == Restart::Quiet {
        std::mem::size_of::<STARTUPINFOEXW>()
    } else {
        std::mem::size_of::<windows_sys::Win32::System::Threading::STARTUPINFOW>()
    } as u32;
    let mut process: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
    // Quiet: NUL, inheritable, as the only handle in the attribute list (kept alive to the call).
    let nul;
    let mut list = Vec::<usize>::new();
    let mut handles = [std::ptr::null_mut(); 1];
    if how == Restart::Quiet {
        nul = std::fs::OpenOptions::new().read(true).write(true).open("NUL")?;
        let h = nul.as_raw_handle();
        // SAFETY: `h` is `nul`'s open handle.
        if unsafe { SetHandleInformation(h, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
        handles[0] = h;
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        (startup.StartupInfo.hStdInput, startup.StartupInfo.hStdOutput, startup.StartupInfo.hStdError) = (h, h, h);
        let mut size = 0usize;
        // SAFETY: the first call only asks the size (it fails, as documented); the second
        // initialises `list`, of that size (rounded up to whole words), for one attribute.
        unsafe { InitializeProcThreadAttributeList(std::ptr::null_mut(), 1, 0, &mut size) };
        list.resize(size.div_ceil(std::mem::size_of::<usize>()), 0);
        let attributes = list.as_mut_ptr().cast();
        // SAFETY: as above; `handles` outlives the list's use (CreateProcessW, below).
        let ready = unsafe {
            InitializeProcThreadAttributeList(attributes, 1, 0, &mut size) != 0
                && UpdateProcThreadAttribute(
                    attributes,
                    0,
                    PROC_THREAD_ATTRIBUTE_HANDLE_LIST as usize,
                    handles.as_ptr().cast(),
                    std::mem::size_of_val(&handles),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                ) != 0
        };
        if !ready {
            return Err(std::io::Error::last_os_error());
        }
        startup.lpAttributeList = attributes;
    }
    // SAFETY: `line` is a writable, terminated UTF-16 string; `startup` is a STARTUPINFOEXW
    // (read as one only with EXTENDED_STARTUPINFO_PRESENT, which only `Quiet` sets, with its
    // list and handle alive here); handles are inherited only then, and only the list's one;
    // this process's environment and folder.
    let made = unsafe {
        CreateProcessW(
            std::ptr::null(),
            line.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            (how == Restart::Quiet).into(),
            how.flags(),
            std::ptr::null(),
            std::ptr::null(),
            &startup.StartupInfo,
            &mut process,
        )
    };
    let error = std::io::Error::last_os_error();
    if !startup.lpAttributeList.is_null() {
        // SAFETY: initialised above, deleted once.
        unsafe { DeleteProcThreadAttributeList(startup.lpAttributeList) };
    }
    if made == 0 {
        return Err(error);
    }
    // SAFETY: the two handles CreateProcessW gave, closed once.
    unsafe {
        CloseHandle(process.hThread);
        CloseHandle(process.hProcess);
    }
    Ok(())
}

/// Whether a change of `item` shows at once. Frame generation does when this run started with
/// it ready (the launcher asks for that whenever Streamline is there).
fn live(item: &Item) -> bool {
    item.live || (item.var == "VICTORY_MENU_FRAMEGEN" && crate::streamline::framegen_live())
}

/// Whether the frame-rate line is shown at the top while the menu is closed
/// (`VICTORY_FPS_LINE=0`: not; the menu changes it).
fn fps_line_on() -> &'static AtomicBool {
    static ON: OnceLock<AtomicBool> = OnceLock::new();
    ON.get_or_init(|| AtomicBool::new(std::env::var_os("VICTORY_FPS_LINE").is_none_or(|v| v != "0")))
}

/// That line: the frames rendered a second and, while frame generation shows more, those shown.
fn fps_line() -> Option<String> {
    if !fps_line_on().load(Ordering::Relaxed) {
        return None;
    }
    // The stats panel has that corner (F3), and says the same.
    if super::panel::shown().load(Ordering::Relaxed) {
        return None;
    }
    let fps = f64::from(super::METER_FPS_TENTHS.load(Ordering::Relaxed)) / 10.0;
    if fps <= 0.0 {
        return None;
    }
    let mut line = match crate::streamline::shown_per_frame() {
        1 => format!("FPS: {fps:.1}"),
        per => format!("FPS: {fps:.1}  FG: {:.1}", fps * f64::from(per)),
    };
    if crate::mapper::enabled() {
        let idx = crate::mapper::ACTIVE_PROFILE.load(Ordering::Relaxed) as usize;
        let profile = crate::mapper::config::PROFILES
            .get(idx)
            .copied()
            .unwrap_or("Base")
            .to_ascii_uppercase();
        let capture = if crate::mapper::CAPTURING.load(Ordering::Relaxed) { "ON" } else { "OFF" };
        line.push_str(&format!("  PAD: {profile} {capture}"));
    }
    Some(line)
}

/// The index of `value` among the item's values (an unknown value: shown as
/// itself, at the end).
fn index_of(item: &Item, value: &str) -> Option<usize> {
    item.values.iter().position(|(v, _)| *v == value)
}

/// What the menu shows for `value`: its label, an unknown value as itself,
/// and a value the launcher did not set (a start without play.ps1) as
/// "NOT SET" rather than a blank.
fn shown_value(item: &Item, value: &str) -> String {
    match index_of(item, value) {
        Some(i) => item.values[i].1.to_owned(),
        None if value.is_empty() => "NOT SET".to_owned(),
        None => value.to_ascii_uppercase(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KbmMode {
    /// VICTORY_MNK unset or "1" (and VICTORY_KBM_MODES != "1").
    Other,
    /// VICTORY_MNK=foxhound (and VICTORY_KBM_MODES != "1").
    Foxhound,
    /// VICTORY_KBM_MODES=1 (on-foot / driving mapper modes).
    Modes,
}

fn kbm_mode() -> KbmMode {
    if crate::foxhound::modes_enabled() {
        KbmMode::Modes
    } else if crate::foxhound::fox_controls_enabled() {
        KbmMode::Foxhound
    } else {
        KbmMode::Other
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeyRoute {
    Ignore,
    Queue(u16),
    ToggleCapture(bool),
    SelectProfile(crate::foxhound::Profile),
}

/// Decides how a newly pressed watched key is handled for the active keyboard mode.
fn route_key(mode: KbmMode, vk: u16, menu_open: bool, shift: bool, ctrl: bool, capturing: bool) -> KeyRoute {
    match mode {
        KbmMode::Modes => match vk {
            0x7a | 0x7b => {
                if !menu_open {
                    KeyRoute::ToggleCapture(vk == 0x7a && !capturing)
                } else {
                    KeyRoute::Ignore
                }
            }
            VK_F2 if shift => KeyRoute::Queue(VK_F2),
            VK_F2 if !menu_open => KeyRoute::SelectProfile(crate::foxhound::Profile::Driving),
            VK_F1 if !menu_open && !ctrl => KeyRoute::SelectProfile(crate::foxhound::Profile::OnFoot),
            VK_F2 | VK_F4 | VK_DELETE => KeyRoute::Ignore,
            _ => KeyRoute::Queue(vk),
        },
        KbmMode::Foxhound => match vk {
            0x7a | 0x7b | VK_F4 => KeyRoute::Ignore,
            VK_DELETE => {
                if menu_open {
                    KeyRoute::Queue(VK_DELETE)
                } else {
                    KeyRoute::Ignore
                }
            }
            _ => KeyRoute::Queue(vk),
        },
        KbmMode::Other => match vk {
            0x7a | 0x7b | VK_F2 | VK_F4 | VK_DELETE => KeyRoute::Ignore,
            _ => KeyRoute::Queue(vk),
        },
    }
}

/// Routes a menu-watcher key press when `VICTORY_MNK=mapper` is active.
///
/// Keeps `F1` strictly on the game settings menu, leaves plain `F2` untouched
/// (reserved for FoxHound when `VICTORY_MNK=foxhound`), leaves `F3` on the
/// stats panel, ignores `Alt+F4`, and routes plain `F4` or `Shift+F2` to the
/// mapper control menu (`VK_F4`).
fn route_mapper_menu_key(vk: u16, shift: bool, ctrl: bool, alt: bool) -> Option<u16> {
    match vk {
        VK_F1 => Some(VK_F1),
        VK_F4 if !shift && !ctrl && !alt => Some(VK_F4),
        0x71 if shift && !ctrl && !alt => Some(VK_F4),
        VK_UP | VK_DOWN | VK_LEFT | VK_RIGHT | VK_RETURN | VK_ESCAPE => Some(vk),
        _ => None,
    }
}

/// Keys pressed, gathered on a thread of their own every 10 ms: a frame
/// lasts 50 ms and more, and a short press would fall between two frames.
fn keys() -> &'static Mutex<Vec<u16>> {
    static KEYS: OnceLock<Mutex<Vec<u16>>> = OnceLock::new();
    KEYS.get_or_init(|| {
        let _ = std::thread::Builder::new().name("settings menu keys".into()).spawn(|| {
            const WATCHED: [u16; 12] = [0x7a, 0x7b, VK_F2, VK_F1, VK_F4, VK_UP, VK_DOWN, VK_LEFT, VK_RIGHT, VK_RETURN, VK_ESCAPE, VK_DELETE];
            let mut was = [false; WATCHED.len()];
            loop {
                std::thread::sleep(Duration::from_millis(10));
                let mut process = 0;
                // SAFETY: plain queries; room for the answer.
                unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
                let ours = process == std::process::id();
                for (i, &vk) in WATCHED.iter().enumerate() {
                    // SAFETY: a plain query.
                    let down = ours && unsafe { GetAsyncKeyState(i32::from(vk)) } < 0;
                    if down && !was[i] {
                        if crate::mapper::enabled() {
                            let shift = unsafe { GetAsyncKeyState(0x10) } < 0;
                            let ctrl = unsafe { GetAsyncKeyState(0x11) } < 0;
                            let alt = unsafe { GetAsyncKeyState(0x12) } < 0;
                            if let Some(routed) = route_mapper_menu_key(vk, shift, ctrl, alt) {
                                keys().lock().unwrap_or_else(|e| e.into_inner()).push(routed);
                            }
                        } else {
                            let mode = kbm_mode();
                            let menu_open = crate::SETTINGS_MENU_OPEN.load(Ordering::Relaxed);
                            let shift = unsafe { GetAsyncKeyState(0x10) } < 0;
                            let ctrl = unsafe { GetAsyncKeyState(0x11) } < 0;
                            match route_key(mode, vk, menu_open, shift, ctrl, crate::foxhound::capturing()) {
                                KeyRoute::Ignore => {}
                                KeyRoute::Queue(vk) => keys().lock().unwrap_or_else(|e| e.into_inner()).push(vk),
                                KeyRoute::ToggleCapture(on) => crate::foxhound::set_capture(on),
                                KeyRoute::SelectProfile(profile) => profile.select(),
                            }
                        }
                    }
                    was[i] = down;
                }
            }
        });
        Mutex::new(Vec::new())
    })
}

/// The box's size in pixels.
const fn size(scale: u32) -> (u32, u32) {
    ((COLUMNS * CELL.0 + 2 * RIM) * scale, (LINES * CELL.1 + 2 * RIM) * scale)
}

fn lit(lines: &[String], x: u32, y: u32) -> bool {
    let (Some(x), Some(y)) = (x.checked_sub(RIM), y.checked_sub(RIM)) else {
        return false;
    };
    if x % CELL.0 >= GLYPH.0 || y % CELL.1 >= GLYPH.1 || x / CELL.0 >= COLUMNS {
        return false;
    }
    let Some(&c) = lines.get((y / CELL.1) as usize).and_then(|l| l.as_bytes().get((x / CELL.0) as usize)) else {
        return false;
    };
    (glyph(c.to_ascii_uppercase())[(y % CELL.1) as usize] >> (GLYPH.0 - 1 - x % CELL.0)) & 1 != 0
}

fn painted(lines: &[String], scale: u32, colours: [&[u8]; 2], pitch: usize) -> Vec<u8> {
    let (width, height) = size(scale);
    let bytes = colours[0].len();
    let mut out = vec![0; pitch * height as usize];
    for y in 0..height / scale {
        let top = pitch * (y * scale) as usize;
        for x in 0..width / scale {
            let colour = colours[usize::from(lit(lines, x, y))];
            for i in 0..scale {
                let at = top + (x * scale + i) as usize * bytes;
                out[at..at + bytes].copy_from_slice(colour);
            }
        }
        for i in 1..scale as usize {
            out.copy_within(top..top + pitch, top + i * pitch);
        }
    }
    out
}

struct Buffers {
    format: DXGI_FORMAT,
    scale: u32,
    pitch: u32,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    card: ID3D12Resource,
    turn: usize,
    fresh: bool,
    /// The card's buffer was copied into before (it is in the copy-source state;
    /// at first it is in the common state, promoted by the first copy).
    used: bool,
}

// SAFETY: free-threaded resources, and memory only written under the presenter's lock.
unsafe impl Send for Buffers {}

impl Buffers {
    fn new(host: &Host, format: DXGI_FORMAT, scale: u32) -> Option<Buffers> {
        let (width, height) = size(scale);
        let pitch = (width * colours(format)?[0].len() as u32).next_multiple_of(256);
        let bytes = u64::from(pitch) * u64::from(height);
        let uploads = (0..UPLOADS).map(|_| host.upload_buffer(bytes)).collect::<Option<Vec<_>>>()?;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut card: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer.
        unsafe {
            host.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut card)
                .ok()?;
        }
        Some(Buffers { format, scale, pitch, uploads, card: card?, turn: 0, fresh: false, used: false })
    }

    fn write(&mut self, lines: &[String]) {
        let Some(colours) = colours(self.format) else { return };
        let picture = painted(lines, self.scale, colours, self.pitch as usize);
        self.turn = (self.turn + 1) % UPLOADS;
        // SAFETY: a mapped upload buffer of the picture's size, which the card read frames ago.
        unsafe { std::ptr::copy_nonoverlapping(picture.as_ptr(), self.uploads[self.turn].1, picture.len()) };
        self.fresh = true;
    }
}

/// The menu of a presenter.
pub(super) struct Menu {
    /// The values chosen, by item (as at start until changed).
    values: Vec<String>,
    /// The values at start.
    started: Vec<String>,
    /// The line picked: an item, or an action after them.
    at: usize,
    note: String,
    changed: bool,
    /// Whether this GPU and NVIDIA driver can run NVIDIA VFG (gates `"vfg"` in F1).
    vfg_supported: bool,
    vfg_shown: u32,
    /// What the buffer holds: the frame-rate line, or (none) the menu's lines.
    painted: Option<String>,
    buffers: Option<Buffers>,
    failed: bool,
    /// The saves in `Saves` that can be imported (read when the menu opens), and the line
    /// picked in their list (`imports.len()`: the line back), shown while `picking`.
    imports: Vec<String>,
    import_at: usize,
    picking: bool,
    /// The key bindings list, while it is shown.
    binds: Option<binds::Binds>,
    /// True when the bindings list was opened directly via F2 (Esc/Close returns straight to the game).
    binds_direct: bool,
    /// The full mapper control menu (`VICTORY_MNK=mapper`), while it is shown.
    mapper_menu: Option<crate::mapper::menu_ui::MapperMenu>,
}

impl Menu {
    pub(super) fn new() -> Menu {
        // Start the key thread now: F1 must be seen while the menu is closed.
        let _ = keys();
        // `VICTORY_MENU_OPEN=1`: shown from the start (to look at it in a run nobody presses keys in).
        if std::env::var_os("VICTORY_MENU_OPEN").is_some_and(|v| v == "1") {
            crate::SETTINGS_MENU_OPEN.store(true, Ordering::Relaxed);
        }
        let values: Vec<String> = ITEMS.iter().map(|i| get(i.var)).collect();
        let mut menu = Menu { started: values.clone(), values, at: 0, note: String::new(), changed: true, vfg_supported: super::vfg::supported(), vfg_shown: 1, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, binds_direct: false, mapper_menu: None };
        if menu.fsr_capped()
            && let Some(fg) = ITEMS.iter().position(|i| i.var == FRAMEGEN)
            && matches!(menu.values[fg].as_str(), "3" | "4" | "5" | "6")
        {
            "2".clone_into(&mut menu.values[fg]);
            "2".clone_into(&mut menu.started[fg]);
        }
        menu
    }

    /// Whether AMD FSR 3 is chosen or currently active on the swap chain (2X max).
    fn fsr_capped(&self) -> bool {
        let fg_type = self.value(FG_TYPE);
        fg_type == "fsr" || (fg_type != "dlss" && fg_type != "vfg" && crate::streamline::framegen_kind() == Some("FSR 3"))
    }

    fn open() -> bool {
        crate::SETTINGS_MENU_OPEN.load(Ordering::Relaxed)
    }

    /// The value of the setting `var` as the menu holds it now.
    fn value(&self, var: &str) -> &str {
        ITEMS.iter().position(|i| i.var == var).map_or("", |i| self.values[i].as_str())
    }

    /// Row `row` is left out: the picture row of the console not picked, or VFG quality
    /// when VFG is unsupported or not selected.
    fn hidden(&self, row: usize) -> bool {
        let series_s = self.value(CONSOLE) == "series-s";
        ITEMS.get(row).is_some_and(|i| match i.var {
            X_RES => series_s,
            S_RES => !series_s,
            VFG_QUALITY => !self.vfg_supported || self.value(FG_TYPE) != "vfg",
            _ => false,
        })
    }

    /// The rows shown, settings then actions.
    fn rows(&self) -> Vec<usize> {
        (0..ITEMS.len() + ACTIONS.len()).filter(|r| !self.hidden(*r)).collect()
    }

    /// The row shown `step` (+1 / -1) from the one picked, round the ends.
    fn step(&self, step: isize) -> usize {
        let rows = self.rows();
        let n = rows.len() as isize;
        match rows.iter().position(|r| *r == self.at) {
            Some(p) => rows[(p as isize + step).rem_euclid(n) as usize],
            None => rows.iter().copied().find(|r| *r > self.at).unwrap_or(rows[0]),
        }
    }

    fn lines(&self) -> Vec<String> {
        if let Some(m) = &self.mapper_menu {
            return m.lines();
        }
        if self.picking {
            return self.pick_lines();
        }
        if let Some(b) = &self.binds {
            return self.bind_lines(b);
        }
        let rows = self.rows();
        let total = rows.len();
        let at = rows.iter().position(|r| *r == self.at).unwrap_or(0);
        let first = at.saturating_sub(ROWS / 2).min(total.saturating_sub(ROWS));
        let mut out = vec![
            "SETTINGS                       F1 OR ESC CLOSES".to_owned(),
            "UP/DOWN PICK  LEFT/RIGHT CHANGE  ENTER DOES IT".to_owned(),
            String::new(),
        ];
        if crate::foxhound::modes_enabled() {
            let profile = match crate::foxhound::Profile::current() {
                crate::foxhound::Profile::OnFoot => "ON FOOT",
                crate::foxhound::Profile::Driving => "DRIVING",
            };
            let capture = if crate::foxhound::capturing() { "ON" } else { "OFF" };
            out[2] = format!("{profile}   CAPTURE {capture}");
        }
        for &row in &rows[first..(first + ROWS).min(total)] {
            let cursor = if row == self.at { '>' } else { ' ' };
            let line = if let Some(item) = ITEMS.get(row) {
                let value = &self.values[row];
                let shown = if item.var == FRAMEGEN && self.fsr_capped() {
                    if matches!(value.as_str(), "" | "0") {
                        "OFF (FSR: 2X MAX)".to_owned()
                    } else {
                        "2X (FSR: 2X MAX)".to_owned()
                    }
                } else {
                    shown_value(item, value)
                };
                let mark = if *value != self.started[row] { if live(item) { " *LIVE" } else { " *" } } else if live(item) { " LIVE" } else { "" };
                if item.var == FRAMEGEN && super::vfg::selected() {
                    format!("{cursor} {:<27} < {shown} > {}X OUT", item.label, self.vfg_shown)
                } else {
                    format!("{cursor} {:<27} < {shown} >{mark}", item.label)
                }
            } else {
                format!("{cursor} {}", ACTIONS[row - ITEMS.len()])
            };
            out.push(line.chars().take(COLUMNS as usize).collect());
        }
        while out.len() < 3 + ROWS {
            out.push(String::new());
        }
        out.push(String::new());
        let about = if self.at == ITEMS.len() + PRELOAD {
            ABOUT_PRELOAD
        } else if self.at == ITEMS.len() + EXPORT {
            ABOUT_EXPORT
        } else if self.at == ITEMS.len() + IMPORT {
            ABOUT_IMPORT
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == "VICTORY_MNK")
            && self.values[self.at] == "foxhound"
        {
            ABOUT_FOXHOUND
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == "VICTORY_MNK")
            && self.values[self.at] == "mapper"
        {
            ABOUT_MAPPER
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == "VICTORY_KBM_MODES") {
            ABOUT_KBM
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == MFG) {
            ABOUT_MFG
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == S_RES) {
            ABOUT_S_RES
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == DLSS)
            && !matches!(self.values[self.at].as_str(), "" | "off")
            && std::env::var_os("VICTORY_STREAMLINE_DIR").is_none()
        {
            ABOUT_NO_DLSS
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == FG_TYPE)
            && self.vfg_supported
            && self.values[self.at] == "vfg"
            && super::vfg::runtime_dir().is_none()
        {
            ABOUT_NO_VFG
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == FRAMEGEN && !live(i))
            && !matches!(self.values[self.at].as_str(), "" | "0")
        {
            ABOUT_FRAMEGEN_RESTART
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == FRAMEGEN || i.var == FG_TYPE)
            && self.fsr_capped()
        {
            ABOUT_FSR_MAX
        } else {
            [""; 3]
        };
        out.extend(about.iter().map(|l| (*l).to_owned()));
        out.push(if self.note.is_empty() { "* = CHANGED: APPLIES AT THE NEXT START UNLESS LIVE".to_owned() } else { self.note.clone() });
        out.push(REPO.to_owned());
        out
    }

    /// The list KEY BINDINGS (or F2 in FoxHound mode) opens, in the box's lines.
    fn bind_lines(&self, b: &binds::Binds) -> Vec<String> {
        let pure_fox = b.is_pure_fox();
        let mut out = if pure_fox {
            vec![
                if self.binds_direct { FOX_TITLE_F2 } else { FOX_TITLE_F1 }.to_owned(),
                FOX_HELP.to_owned(),
                FOX_STATUS.to_owned(),
            ]
        } else {
            vec![BINDS_TITLE.to_owned(), BINDS_HELP.to_owned(), String::new()]
        };
        if !pure_fox && crate::foxhound::modes_enabled() {
            out[0] = match b.profile.unwrap_or_default() {
                crate::foxhound::Profile::OnFoot => "ON FOOT KEY BINDINGS",
                crate::foxhound::Profile::Driving => "DRIVING KEY BINDINGS",
            }.into();
        }
        let total = b.rows() + 1;
        let first =
            b.at.saturating_sub(ROWS / 2)
                .min(total.saturating_sub(ROWS));
        let back_label = if pure_fox && self.binds_direct { FOX_CLOSE } else { BINDS_BACK };
        for row in first..(first + ROWS).min(total) {
            let cursor = if row == b.at { '>' } else { ' ' };
            let line = if let Some((label, value)) = b.fox_row(row) {
                format!("{cursor} {label:<27} {value}")
            } else if b.fox.is_some() {
                format!("{cursor} {back_label}")
            } else {
                match binds::ROWS.get(row) {
                    Some((name, label)) => {
                        let value = b.value(name);
                        format!(
                            "{cursor} {label:<27} {}",
                            if value.is_empty() { "NONE" } else { &value }
                        )
                    }
                    None => format!("{cursor} {BINDS_BACK}"),
                }
            };
            out.push(line.chars().take(COLUMNS as usize).collect());
        }
        while out.len() < 3 + ROWS {
            out.push(String::new());
        }
        out.push(String::new());
        if pure_fox {
            out.extend(ABOUT_FOX_CONTROLS.iter().map(|l| (*l).to_owned()));
        } else if b.fox.is_some() {
            out.extend(
                [
                    "LEFT/RIGHT CHANGE MOUSE SETTINGS",
                    "ENTER ASSIGNS A KEY OR MOUSE BUTTON",
                    "LEFT CLEARS THE SELECTED KEY SLOT",
                ]
                .map(str::to_owned),
            );
        } else {
            out.extend(ABOUT_BINDS.iter().map(|l| (*l).to_owned()));
        }
        out.push(if self.note.is_empty() {
            if pure_fox {
                "SAVED AT ONCE (CONTROLS.TXT)".to_owned()
            } else {
                "* = CHANGED: APPLIES AT THE NEXT START UNLESS LIVE".to_owned()
            }
        } else {
            self.note.clone()
        });
        out.push(REPO.to_owned());
        out
    }

    /// While a binding waits for its key: the key or button pressed is written.
    fn hear_binding(&mut self) {
        let Some(b) = self.binds.as_mut() else { return };
        let Some(vk) = b.heard() else { return };
        if b.fox.is_some() {
            self.note = b.fox_edit(Some(vk),0);
            self.changed = true;
            return;
        }
        let (name, label) = binds::ROWS[b.at];
        let key = binds::name(vk);
        self.note = if b.set(name, &key) { format!("{label}: {}", key.to_ascii_uppercase()) } else { "COULD NOT SAVE BINDINGS.INI".to_owned() };
        self.note = self.note.chars().take(COLUMNS as usize).collect();
        self.changed = true;
    }

    /// The list IMPORT SAVE opens, in the box's lines.
    fn pick_lines(&self) -> Vec<String> {
        let mut out = vec![PICK_TITLE.to_owned(), PICK_HELP.to_owned(), String::new()];
        if self.imports.is_empty() {
            out.push(PICK_NONE.to_owned());
        }
        let rows = ROWS - (out.len() - 3);
        let total = self.imports.len() + 1;
        let first = self.import_at.saturating_sub(rows / 2).min(total.saturating_sub(rows));
        for row in first..(first + rows).min(total) {
            let cursor = if row == self.import_at { '>' } else { ' ' };
            let name = self.imports.get(row).map_or_else(|| PICK_BACK.to_owned(), |n| shown_name(n));
            out.push(format!("{cursor} {name}").chars().take(COLUMNS as usize).collect());
        }
        while out.len() < 3 + ROWS {
            out.push(String::new());
        }
        out.push(String::new());
        out.extend(ABOUT_PICK.iter().map(|l| (*l).to_owned()));
        out.push(if self.note.is_empty() { format!("{} IN SAVES", self.imports.len()) } else { self.note.clone() });
        out.push(REPO.to_owned());
        out
    }

    /// Changes item `i` by `step` (+1 / -1) through its values.
    fn change(&mut self, i: usize, step: isize) {
        let item = &ITEMS[i];
        if item.var == FRAMEGEN && self.fsr_capped() {
            // FSR 3 frame generation is 2X max: cycle only between OFF and 2X.
            let next_val = if matches!(self.values[i].as_str(), "" | "0") { "2" } else { "0" };
            next_val.clone_into(&mut self.values[i]);
        } else {
            let n = item.values.len() as isize;
            let now = index_of(item, &self.values[i]).map_or(-1, |x| x as isize);
            let mut next = if now < 0 { if step > 0 { 0 } else { n - 1 } } else { (now + step).rem_euclid(n) };
            // No DLAA on Series S (`S_MODES`): the DLSS line goes past it.
            if item.var == DLSS && item.values[next as usize].0 == "dlaa" && self.value(CONSOLE) == "series-s" {
                next = (next + step.signum()).rem_euclid(n);
            }
            // NVIDIA VFG is offered only where the GPU and NVIDIA driver support it.
            if item.var == FG_TYPE && item.values[next as usize].0 == "vfg" && !self.vfg_supported {
                next = (next + step.signum()).rem_euclid(n);
            }
            self.values[i] = item.values[next as usize].0.to_owned();
        }
        if live(item) {
            self.apply_live(i);
        }
        self.note.clear();
        if item.var == FRAMEGEN && !live(item) && !matches!(self.values[i].as_str(), "" | "0") {
            "RESTART REQUIRED TO ENABLE FRAME GENERATION".clone_into(&mut self.note);
        }
        self.match_series_s(item.var);
        self.match_fsr_cap(item.var);
    }

    /// When FSR 3 is chosen, clamp any 3X-6X frame generation choice to 2X honestly.
    fn match_fsr_cap(&mut self, changed: &str) {
        if changed != FG_TYPE || !self.fsr_capped() {
            return;
        }
        let Some(fg) = ITEMS.iter().position(|i| i.var == FRAMEGEN) else {
            return;
        };
        if matches!(self.values[fg].as_str(), "3" | "4" | "5" | "6") {
            "2".clone_into(&mut self.values[fg]);
            if live(&ITEMS[fg]) {
                self.apply_live(fg);
            }
            "FSR: 2X MAX (FRAME GENERATION CAPPED AT 2X)".clone_into(&mut self.note);
        }
    }

    /// On Series S the scene's size and DLSS's mode are one choice: a change of either
    /// (`changed`) sets the other. DLSS off is the game's 720, and 720 picked leaves it off.
    fn match_series_s(&mut self, changed: &str) {
        let (Some(dlss), Some(res)) = (ITEMS.iter().position(|i| i.var == DLSS), ITEMS.iter().position(|i| i.var == S_RES)) else {
            return;
        };
        if self.value(CONSOLE) != "series-s" {
            return;
        }
        // DLAA, picked on Series X before the console changed: the game's 720 at quality.
        if self.values[dlss] == "dlaa" {
            "quality".clone_into(&mut self.values[dlss]);
            "720".clone_into(&mut self.values[res]);
            return;
        }
        let off = matches!(self.values[dlss].as_str(), "" | "off");
        if changed == DLSS {
            let size = S_MODES.iter().find(|(_, m)| *m == self.values[dlss]).map_or("720", |(s, _)| *s);
            size.clone_into(&mut self.values[res]);
        } else if changed == S_RES
            && !(off && self.values[res] == "720")
            && let Some((_, mode)) = S_MODES.iter().find(|(s, _)| *s == self.values[res])
        {
            (*mode).clone_into(&mut self.values[dlss]);
        }
    }

    /// A setting the build reads at each use: changed in this run's environment at once.
    fn apply_live(&self, i: usize) {
        let (var, value) = (ITEMS[i].var, &self.values[i]);
        // SAFETY: the variables changed here are read by this build with
        // std::env::var at each use; Windows' environment block is locked by
        // the process heap's routines, and std holds its own lock.
        unsafe {
            if value.is_empty() {
                std::env::remove_var(var);
            } else {
                std::env::set_var(var, value);
            }
        }
        match var {
            // Off (0) or the frames shown for each one rendered, from the next present on.
            "VICTORY_MENU_FRAMEGEN" => crate::streamline::set_framegen(value.parse().unwrap_or(0)),
            VFG_QUALITY => super::vfg::set_quality(value),
            "VICTORY_FPS_LINE" => fps_line_on().store(value != "0", Ordering::Relaxed),
            "VICTORY_PANEL" => super::panel::shown().store(value == "1", Ordering::Relaxed),
            _ => {}
        }
    }

    /// Writes the changed values over those in the settings file.
    fn save(&mut self) -> bool {
        let Some(path) = settings_file() else {
            self.note = "NO FOLDER FOR THE SETTINGS FILE".to_owned();
            return false;
        };
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let old = std::fs::read_to_string(&path).unwrap_or_default();
        // A file saved by hand with a byte-order mark: its first line kept (with the mark its
        // name did not start with VICTORY_ and the line was dropped from the file).
        let mut kept: Vec<(String, String)> = old
            .strip_prefix('\u{FEFF}')
            .unwrap_or(&old)
            .lines()
            .filter_map(|l| l.split_once('=').map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned())))
            .filter(|(k, _)| k.starts_with("VICTORY_"))
            .collect();
        for (i, item) in ITEMS.iter().enumerate() {
            if self.values[i] == self.started[i] {
                continue;
            }
            kept.retain(|(k, _)| k != item.var);
            kept.push((item.var.to_owned(), self.values[i].clone()));
        }
        let mut text = String::from("# Saved by the F1 menu; applied over the play settings at every start (an empty value: unset).\r\n");
        for (k, v) in &kept {
            text.push_str(&format!("{k}={v}\r\n"));
        }
        match std::fs::write(&path, text) {
            Ok(()) => {
                tracing::info!(path = %path.display(), "settings menu: saved");
                self.started = self.values.clone();
                self.note = if std::env::var_os("VICTORY_MENU_FILE").is_some() {
                    "SAVED. APPLIES AT THE NEXT START"
                } else {
                    // Started some other way (a script, another launcher): the file `victory play`
                    // reads at every start, which this start did not.
                    "SAVED. APPLIES WHEN VICTORY.EXE STARTS THE GAME"
                }
                .to_owned();
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "settings menu: not saved");
                self.note = "COULD NOT SAVE THE SETTINGS FILE".to_owned();
                false
            }
        }
    }

    /// Starts the launcher again a few seconds on, without a window ([`Restart`]), and ends this run.
    /// `preload`: the launcher makes every shader first (`VICTORY_PRELOAD=1`, for that start alone),
    /// in a console window of its own, to be watched.
    fn restart(&mut self, preload: bool, asked: Asked) {
        // When the restart was asked for (the menu item pressed, the import's Enter, the warm-up's
        // decision): GetTickCount, for the new game's focus hand-over (VICTORY_MENU_RESTART),
        // taken once the keys are let go (`keys_let_go`).
        keys_let_go();
        // SAFETY: no arguments.
        let tick = restart_tick(asked, unsafe { windows_sys::Win32::System::SystemInformation::GetTickCount() }, ours_in_front);
        let Some(play) = std::env::var_os("VICTORY_MENU_PLAY") else {
            self.note = "SAVED. START THE LAUNCHER AGAIN YOURSELF".to_owned();
            return;
        };
        let command = restart_command(&play.to_string_lossy(), &get("VICTORY_MENU_ARGS"), preload, &restart_logs(), restarted_marker().as_deref(), tick);
        match new_console(&command, Restart::of(preload)) {
            Ok(()) => {
                tracing::info!(command, preload, "settings menu: restarting");
                // PLAY_FRAMEGEN.cmd's window then closes instead of waiting at `pause` (where it
                // would be the top window when the new game opens).
                if let Some(marker) = restarted_marker() {
                    write_restarted_marker(&marker);
                }
                // Ended at once: std::process::exit runs the DLLs' unloading, which with
                // Streamline loaded did not come back (a windowless leftover process).
                // SAFETY: this process, with nothing of its own left to save.
                unsafe {
                    use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
                    TerminateProcess(GetCurrentProcess(), 0);
                }
                std::process::exit(0);
            }
            Err(e) => {
                tracing::warn!(error = %e, "settings menu: restart failed");
                self.note = "SAVED, BUT THE RESTART FAILED".to_owned();
            }
        }
    }

    /// The warm-up start ([`warmup_seconds`]): once the game has drawn whole
    /// scenes for that long, this exe is marked as warmed up
    /// (`VICTORY_WARMUP_MARK`) and the game starts again. The time counts
    /// from the first frame of [`SCENE_DRAWS`] draws or more, not from the
    /// start: a player who waited on the title screen ("press A", about ten
    /// draws a frame) was restarted after 20 seconds and still had the 14 fps
    /// first run after it (2026-11-27).
    fn warmup(&mut self) {
        static BEGAN: OnceLock<std::time::Instant> = OnceLock::new();
        static DONE: AtomicBool = AtomicBool::new(false);
        static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let Some(seconds) = warmup_seconds() else { return };
        if DONE.load(Ordering::Relaxed) {
            return;
        }
        let ever = crate::list::draws_ever();
        let this_frame = ever.saturating_sub(LAST.swap(ever, Ordering::Relaxed));
        if BEGAN.get().is_none() && this_frame < SCENE_DRAWS {
            return;
        }
        if BEGAN.get_or_init(std::time::Instant::now).elapsed() < Duration::from_secs(seconds) {
            return;
        }
        DONE.store(true, Ordering::Relaxed);
        let mark = std::path::PathBuf::from(get("VICTORY_WARMUP_MARK"));
        let marked = mark.as_os_str().is_empty() || mark_written(&mark);
        if marked {
            tracing::info!(seconds, mark = %mark.display(), "first start of this victory.exe: warmed up; the game starts again");
            self.restart(false, Asked::Automatic);
        } else {
            // The launcher arms a warm-up whenever no mark exists: one the
            // host could not write would have the game come back here for
            // ever, so this start goes on at its slow pace instead.
            tracing::warn!(mark = %mark.display(), "first start: the warmed mark could not be written; the game goes on, no restart");
            self.note = "WARMED UP, BUT THE MARK WOULD NOT WRITE: THIS RUN GOES ON".to_owned();
        }
    }

    /// Reads which saves `Saves` holds, keeping the one picked if it is still there.
    fn read_imports(&mut self) {
        let picked = self.imports.get(self.import_at).cloned();
        self.imports = crate::save_share::share().map(|s| crate::save_share::exports(&s)).unwrap_or_default();
        self.import_at = picked.and_then(|p| self.imports.iter().position(|n| *n == p)).unwrap_or(0);
    }

    /// Writes the game's save into a new zip in `Saves`.
    fn export_save(&mut self) {
        let (Some(data), Some(share)) = (crate::save_share::data(), crate::save_share::share()) else {
            self.note = "SAVE FOLDERS NOT KNOWN IN THIS START".to_owned();
            return;
        };
        let name = format!("save {}", crate::save_share::stamp());
        match crate::save_share::export(&data, &share, &name) {
            Ok(to) => {
                tracing::info!(to = %to.display(), "settings menu: save exported");
                self.note = format!("EXPORTED TO SAVES: {}.ZIP", shown_name(&name));
                self.read_imports();
            }
            Err(e) => {
                tracing::warn!(error = %e, share = %share.display(), "settings menu: save not exported");
                self.note = if e.kind() == std::io::ErrorKind::NotFound {
                    "NOTHING TO EXPORT: THE GAME HAS NOT SAVED YET"
                } else {
                    "EXPORT FAILED: THE GAME FOLDER CANNOT BE WRITTEN"
                }
                .to_owned();
            }
        }
    }

    /// Stages the save picked to be put in place at the next start, and starts the game again.
    fn import_save(&mut self) {
        let (Some(data), Some(share)) = (crate::save_share::data(), crate::save_share::share()) else {
            self.note = "SAVE FOLDERS NOT KNOWN IN THIS START".to_owned();
            return;
        };
        let Some(name) = self.imports.get(self.import_at).cloned() else {
            self.note = "NO SAVE TO IMPORT: PUT ONE IN SAVES FIRST".to_owned();
            return;
        };
        if let Err(e) = crate::save_share::stage(&data, &share, &name) {
            tracing::warn!(error = %e, name, "settings menu: save import not staged");
            self.note = if e.kind() == std::io::ErrorKind::NotFound {
                "IMPORT FAILED: NO SAVE IN THAT ZIP"
            } else {
                "IMPORT FAILED: THAT ZIP IS DAMAGED OR NOT A SAVE"
            }
            .to_owned();
            return;
        }
        tracing::info!(name, "settings menu: save import staged; put in place at the next start");
        if std::env::var_os("VICTORY_MENU_PLAY").is_some() {
            self.restart(false, Asked::Press);
        } else {
            self.note = "IMPORTED: CLOSE THE GAME AND START IT AGAIN".to_owned();
        }
    }

    /// Removes the settings file: the launcher's own settings at the next start.
    fn reset(&mut self) {
        if let Some(path) = settings_file() {
            let _ = std::fs::remove_file(path);
        }
        self.note = "RESET. PLAY DEFAULTS AT THE NEXT START".to_owned();
    }

    /// Changes a setting and saves it at once: many players changed settings and closed the
    /// menu without the save lines, and lost them. The save lines stay (and restart, preload).
    fn change_and_save(&mut self, i: usize, step: isize) {
        self.change(i, step);
        if self.save() && live(&ITEMS[i]) {
            self.note = "SAVED. ON NOW".to_owned();
        }
    }

    /// Handles one queued key press (`open` tracks `SETTINGS_MENU_OPEN`).
    fn handle_key(
        &mut self,
        mode: KbmMode,
        vk: u16,
        open: &mut bool,
        open_binds: impl FnOnce() -> Option<binds::Binds>,
    ) {
        if vk == VK_F4 && crate::mapper::enabled() {
            if self.mapper_menu.is_some() {
                self.mapper_menu = None;
                *open = false;
            } else {
                self.picking = false;
                self.binds = None;
                self.binds_direct = false;
                match crate::mapper::menu_ui::MapperMenu::open() {
                    Ok(m) => {
                        self.mapper_menu = Some(m);
                        *open = true;
                    }
                    Err(err) => {
                        self.note = crate::mapper::menu_ui::sanitize(&err);
                        *open = true;
                    }
                }
            }
            self.changed = true;
            return;
        }
        if *open && self.mapper_menu.is_some() {
            if vk == VK_F1 {
                // F1 switches cleanly from mapper controls to game settings.
                self.mapper_menu = None;
                self.note.clear();
                self.changed = true;
                return;
            }
            if let Some(m) = self.mapper_menu.as_mut()
                && m.on_key(vk) == crate::mapper::menu_ui::MenuAction::Close
            {
                self.mapper_menu = None;
                *open = false;
            }
            self.changed = true;
            return;
        }
        if vk == VK_F2 && mode == KbmMode::Modes {
            crate::foxhound::rearm();
            *open = true;
            self.picking = false;
            self.binds = open_binds();
            self.binds_direct = false;
            self.note = if self.binds.is_none() { "COULD NOT READ MAPPER SETTINGS".into() } else { String::new() };
            self.changed = true;
            return;
        }
        if vk == VK_F2 && mode == KbmMode::Foxhound {
            if *open && let Some(b) = self.binds.as_ref() {
                if b.waiting.is_some() {
                    self.note = "F1 AND F2 OPEN THE MENUS".into();
                    self.changed = true;
                    return;
                }
                *open = false;
                self.binds = None;
                self.binds_direct = false;
                self.picking = false;
                self.note.clear();
                self.changed = true;
                return;
            }
            let was_open = *open;
            self.picking = false;
            self.binds = open_binds();
            *open = true;
            if self.binds.is_some() {
                self.binds_direct = !was_open;
                self.note.clear();
            } else {
                self.binds_direct = false;
                self.note = "COULD NOT READ CONTROLS FILE".into();
            }
            self.changed = true;
            return;
        }
        if *open && vk == VK_DELETE && mode == KbmMode::Foxhound && let Some(b) = self.binds.as_mut() && b.is_pure_fox() {
            if b.waiting.take().is_some() || matches!(b.fox_row_kind(b.at), Some(binds::FoxRow::Key(_))) {
                self.note = b.fox_edit(Some(0), 0);
                self.changed = true;
                return;
            }
        }
        // Esc in the key bindings: a wait for a key ends, else back to the settings (or closes if opened directly by F2).
        if *open && vk == VK_ESCAPE && let Some(b) = self.binds.as_mut() {
            if b.is_pure_fox() {
                if b.waiting.take().is_some() {
                    self.note = "CANCELLED".into();
                    self.changed = true;
                    return;
                }
                if self.binds_direct {
                    *open = false;
                    self.binds_direct = false;
                }
                self.binds = None;
                self.note.clear();
                self.changed = true;
                return;
            }
            if b.fox.is_some() && b.waiting.take().is_some() {
                self.note = b.fox_edit(Some(VK_ESCAPE as u8), 0);
                self.changed = true;
                return;
            }
            if b.waiting.take().is_none() {
                self.binds = None;
            }
            self.note.clear();
            self.changed = true;
            return;
        }
        // Esc in the list of saves goes back to the settings.
        if *open && self.picking && vk == VK_ESCAPE {
            self.picking = false;
            self.note.clear();
            self.changed = true;
            return;
        }
        if vk == VK_F1 || (*open && vk == VK_ESCAPE) {
            if mode == KbmMode::Modes { crate::foxhound::rearm(); }
            let was_open = *open;
            *open = !was_open && vk == VK_F1;
            self.note.clear();
            self.picking = false;
            self.binds = None;
            self.binds_direct = false;
            if !was_open {
                self.read_imports();
            }
            self.changed = true;
            return;
        }
        if !*open {
            return;
        }
        // Only an Enter right after the first one starts a preload or an import.
        let confirmed = self.note == CONFIRM_PRELOAD || self.note == CONFIRM_IMPORT;
        if confirmed {
            self.note.clear();
        }
        if self.picking {
            let (n, back) = (self.imports.len() + 1, self.import_at >= self.imports.len());
            match vk {
                VK_UP => self.import_at = (self.import_at + n - 1) % n,
                VK_DOWN => self.import_at = (self.import_at + 1) % n,
                VK_RETURN if back => self.picking = false,
                VK_RETURN if !confirmed => self.note = CONFIRM_IMPORT.to_owned(),
                VK_RETURN => self.import_save(),
                _ => {}
            }
            self.changed = true;
            return;
        }
        if let Some(b) = self.binds.as_mut() {
            let n = b.rows() + 1;
            let sensitivity = binds::ROWS.get(b.at).is_some_and(|(name, _)| *name == binds::SENSITIVITY);
            if b.waiting.is_none() {
                match vk {
                    VK_UP => b.at = (b.at + n - 1) % n,
                    VK_DOWN => b.at = (b.at + 1) % n,
                    VK_RETURN if b.at + 1 == n => {
                        if self.binds_direct {
                            *open = false;
                            self.binds_direct = false;
                        }
                        self.binds = None;
                        self.note.clear();
                    }
                    VK_LEFT | VK_RIGHT | VK_RETURN if b.fox.is_some() && b.at + 1 < n => {
                        match b.fox_row_kind(b.at) {
                            Some(binds::FoxRow::Key(_)) if vk == VK_RETURN => {
                                b.listen();
                                self.note = if b.is_pure_fox() {
                                    "PRESS A KEY OR MOUSE BUTTON (ESC CANCELS)".into()
                                } else {
                                    "PRESS A KEY OR MOUSE BUTTON".into()
                                };
                            }
                            Some(binds::FoxRow::Key(_)) if vk == VK_LEFT => {
                                self.note = b.fox_edit(Some(0), 0);
                            }
                            Some(binds::FoxRow::Option(_) | binds::FoxRow::ProfileOption(_)) => {
                                self.note = b.fox_edit(None, if vk == VK_LEFT { -1 } else { 1 });
                            }
                            Some(binds::FoxRow::Reset) if vk == VK_RETURN => {
                                self.note = b.fox_reset();
                            }
                            _ => {}
                        }
                    }
                    VK_LEFT | VK_RIGHT if sensitivity => {
                        self.note = match b.sensitivity(if vk == VK_LEFT { -1 } else { 1 }) {
                            Some(v) => format!("MOUSE SENSITIVITY: {v}"),
                            None => "COULD NOT SAVE BINDINGS.INI".to_owned(),
                        };
                    }
                    VK_RETURN if !sensitivity => {
                        let label = binds::ROWS[b.at].1;
                        b.listen();
                        self.note = format!("PRESS A KEY OR MOUSE BUTTON: {label}").chars().take(COLUMNS as usize).collect();
                    }
                    _ => {}
                }
            }
            self.changed = true;
            return;
        }
        match vk {
            VK_UP => self.at = self.step(-1),
            VK_DOWN => self.at = self.step(1),
            VK_LEFT if self.at < ITEMS.len() => self.change_and_save(self.at, -1),
            VK_RIGHT if self.at < ITEMS.len() => self.change_and_save(self.at, 1),
            VK_RETURN if ITEMS.get(self.at).is_some_and(|i| i.var == BINDS) => {
                if crate::mapper::enabled() {
                    match crate::mapper::menu_ui::MapperMenu::open() {
                        Ok(m) => {
                            self.mapper_menu = Some(m);
                            self.note.clear();
                        }
                        Err(err) => self.note = crate::mapper::menu_ui::sanitize(&err),
                    }
                } else {
                    match open_binds() {
                        Some(b) => {
                            self.binds = Some(b);
                            self.binds_direct = false;
                            self.note.clear();
                        }
                        None => BINDS_OFF.clone_into(&mut self.note),
                    }
                }
            }
            VK_RETURN if self.at < ITEMS.len() => self.change_and_save(self.at, 1),
            VK_RETURN => match self.at - ITEMS.len() {
                0 => {
                    if self.save() {
                        self.restart(false, Asked::Press);
                    }
                }
                1 => {
                    self.save();
                }
                PRELOAD if !confirmed => self.note = CONFIRM_PRELOAD.to_owned(),
                PRELOAD => {
                    if self.save() {
                        self.restart(true, Asked::Press);
                    }
                }
                3 => self.reset(),
                EXPORT => self.export_save(),
                IMPORT => {
                    self.read_imports();
                    self.import_at = 0;
                    self.picking = true;
                }
                _ => *open = false,
            },
            _ => {}
        }
        self.changed = true;
    }

    /// A frame was presented: the keys pressed since the last one.
    pub(super) fn frame(&mut self) {
        let shown = super::vfg::shown();
        if self.vfg_shown != shown {
            self.vfg_shown = shown;
            self.changed = true;
        }
        self.warmup();
        let pressed = std::mem::take(&mut *keys().lock().unwrap_or_else(|e| e.into_inner()));
        if pressed.is_empty() {
            if let Some(m) = self.mapper_menu.as_mut() {
                if m.tick() {
                    self.changed = true;
                }
            } else {
                self.hear_binding();
            }
            return;
        }
        let mode = kbm_mode();
        for vk in pressed {
            let mut open = Self::open();
            self.handle_key(mode, vk, &mut open, binds::Binds::open);
            crate::SETTINGS_MENU_OPEN.store(open, Ordering::Relaxed);
        }
        if let Some(m) = self.mapper_menu.as_mut() {
            if m.tick() {
                self.changed = true;
            }
        } else {
            self.hear_binding();
        }
    }

    /// Records the copy of the box onto `back` (in the copy-destination state).
    pub(super) fn draw(&mut self, host: &Host, list: &HostList, back: &ID3D12Resource, (width, height): (u32, u32), format: DXGI_FORMAT) {
        if self.failed {
            return;
        }
        // Closed: the frame-rate line in the top left corner, if it is wanted and there is a rate.
        let open = Self::open();
        let line = if open { None } else { fps_line() };
        if !open && line.is_none() {
            return;
        }
        // Our own copies are not part of a recorded frame (the recorder is in diagnostics builds).
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        let scale = (height / 540).max(1);
        if self.buffers.as_ref().is_none_or(|b| (b.format, b.scale) != (format, scale)) {
            std::mem::forget(self.buffers.take());
            self.buffers = Buffers::new(host, format, scale);
            self.failed = self.buffers.is_none();
            self.changed = true;
        }
        if self.painted != line {
            self.painted = line.clone();
            self.changed = true;
        }
        let lines = if self.changed { Some(line.as_ref().map_or_else(|| self.lines(), |l| vec![l.clone()])) } else { None };
        let Some(buffers) = &mut self.buffers else { return };
        if let Some(lines) = lines {
            self.changed = false;
            buffers.write(&lines);
        }
        // The whole box in the middle, or of it the first line's part in the corner.
        let (w, h) = match &line {
            Some(l) => ((l.len() as u32 * CELL.0 + 2 * RIM) * scale, (CELL.1 + 2 * RIM) * scale),
            None => size(scale),
        };
        let (w, h) = (w.min(width), h.min(height));
        let (x, y) = if line.is_some() { (0, 0) } else { ((width - w) / 2, (height - h) / 2) };
        let list = &list.list;
        // SAFETY: an open list and live resources; the box lies within both.
        unsafe {
            if std::mem::take(&mut buffers.fresh) {
                if std::mem::replace(&mut buffers.used, true) {
                    list.ResourceBarrier(&[transition(&buffers.card, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
                }
                list.CopyResource(&buffers.card, &buffers.uploads[buffers.turn].0);
                list.ResourceBarrier(&[transition(&buffers.card, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            }
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffers.card),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: size(scale).0, Height: size(scale).1, Depth: 1, RowPitch: buffers.pitch },
                    },
                },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(back),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let part = D3D12_BOX { left: 0, top: 0, front: 0, right: w, bottom: h, back: 1 };
            list.CopyTextureRegion(&to, x, y, 0, &from, Some(&part));
        }
    }
}

/// The mouse and keyboard bindings (`bindings.ini`, F1's MOUSE AND KEYBOARD) as KEY BINDINGS
/// edits them: a line's keys replaced by the one pressed, written at once.
mod binds {
    use std::path::PathBuf;
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;

    pub(super) const SENSITIVITY: &str = "Sensitivity";
    /// The name in the file, and on the line.
    pub(super) const ROWS: [(&str, &str); 21] = [
        ("MoveUp", "MOVE FORWARD"),
        ("MoveDown", "MOVE BACK"),
        ("MoveLeft", "MOVE LEFT"),
        ("MoveRight", "MOVE RIGHT"),
        ("RT", "RT (SHOOT, ACCELERATE)"),
        ("LT", "LT (AIM, BRAKE)"),
        ("A", "A (CONFIRM)"),
        ("B", "B (BACK)"),
        ("X", "X"),
        ("Y", "Y (CAR IN OR OUT)"),
        ("LB", "LB"),
        ("RB", "RB"),
        ("LS", "LEFT STICK CLICK"),
        ("RS", "RIGHT STICK CLICK"),
        ("Menu", "MENU"),
        ("View", "VIEW"),
        ("DpadUp", "D-PAD UP"),
        ("DpadDown", "D-PAD DOWN"),
        ("DpadLeft", "D-PAD LEFT"),
        ("DpadRight", "D-PAD RIGHT"),
        (SENSITIVITY, "MOUSE SENSITIVITY"),
    ];

    use crate::foxhound::{self, Controls, FUNCTIONS};
    pub(super) const FOX_KEYS: usize = FUNCTIONS.len() * 2;
    const OPTIONS: [&str; 6] = [
        "MOUSE LOOK",
        "SENSITIVITY",
        "INVERT Y",
        "DEADZONE",
        "RESPONSE CURVE",
        "FULL SPEED POINT",
    ];
    const FOX_OPTIONS: [&str; 6] = [
        "MOUSE LOOK",
        "MOUSE SENSITIVITY",
        "INVERT VERTICAL",
        "MOUSE DEADZONE",
        "RESPONSE CURVE",
        "FULL SPEED (COUNTS/S)",
    ];

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum FoxRow {
        Option(usize),
        Key(usize),
        Reset,
        ProfileOption(usize),
    }

    pub(super) struct Binds {
        pub(super) fox: Option<Controls>,
        pub(super) profile: Option<foxhound::Profile>,
        file: PathBuf,
        text: String,
        pub(super) at: usize,
        /// Waiting for a key: what was held when the wait began (it must be let go first).
        pub(super) waiting: Option<[bool; 256]>,
    }

    impl Binds {
        /// The file the game was started with (VICTORY_MNK_BINDINGS), if any.
        pub(super) fn open() -> Option<Binds> {
            if foxhound::enabled() {
                let mut b = Self::read(foxhound::file().ok()?)?;
                b.profile = foxhound::modes_enabled().then(foxhound::Profile::current);
                b.fox = Some(if let Some(profile) = b.profile { profile.parse(&b.text).ok()? } else { Controls::parse(&b.text) });
                return Some(b);
            }
            Self::read(PathBuf::from(std::env::var_os("VICTORY_MNK_BINDINGS")?))
        }

        /// True for FoxHound's own controls (`VICTORY_MNK=foxhound` without `VICTORY_KBM_MODES=1`).
        pub(super) fn is_pure_fox(&self) -> bool {
            self.fox.is_some() && self.profile.is_none()
        }

        pub(super) fn fox_row_kind(&self, row: usize) -> Option<FoxRow> {
            self.fox.as_ref()?;
            if self.profile.is_some() {
                if row < FOX_KEYS {
                    Some(FoxRow::Key(row))
                } else if row < FOX_KEYS + OPTIONS.len() {
                    Some(FoxRow::Option(row - FOX_KEYS))
                } else if row < FOX_KEYS + OPTIONS.len() + foxhound::options::COUNT {
                    Some(FoxRow::ProfileOption(row - FOX_KEYS - OPTIONS.len()))
                } else {
                    None
                }
            } else if row < FOX_OPTIONS.len() {
                Some(FoxRow::Option(row))
            } else if row < FOX_OPTIONS.len() + FOX_KEYS {
                Some(FoxRow::Key(row - FOX_OPTIONS.len()))
            } else if row == FOX_OPTIONS.len() + FOX_KEYS {
                Some(FoxRow::Reset)
            } else {
                None
            }
        }

        /// `file` as KEY BINDINGS shows it. A leading byte-order mark (a file saved by Windows
        /// PowerShell 5.1's `Set-Content -Encoding utf8`) is left out, as the input module
        /// leaves it out: with it, the first line's name did not match and was shown empty.
        pub(super) fn read(file: PathBuf) -> Option<Binds> {
            let text = std::fs::read_to_string(&file).ok()?;
            let text = text.strip_prefix('\u{FEFF}').map(str::to_owned).unwrap_or(text);
            Some(Binds { profile: None, fox: None, file, text, at: 0, waiting: None })
        }

        #[cfg(test)]
        pub(super) fn of(text: &str) -> Binds {
            Binds { profile: None, fox: None, file: PathBuf::new(), text: text.to_owned(), at: 0, waiting: None }
        }

        /// What the file sets `name` to, upper case ("" if nothing).
        pub(super) fn value(&self, name: &str) -> String {
            self.text.lines().find_map(|l| setting(l, name)).map(|v| v.trim().to_ascii_uppercase()).unwrap_or_default()
        }

        /// `name` set to `value` (its first line replaced, others of it dropped), written.
        pub(super) fn set(&mut self, name: &str, value: &str) -> bool {
            self.text = with(&self.text, name, value);
            let written = std::fs::write(&self.file, &self.text).is_ok();
            if written {
                crate::MNK_BINDINGS_CHANGED.fetch_add(1, Relaxed);
            }
            written
        }

        /// The sensitivity a step up or down (0.015 each), written; the new value.
        pub(super) fn sensitivity(&mut self, step: isize) -> Option<String> {
            let now = self.value(SENSITIVITY).parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0).unwrap_or(0.135);
            let next = format!("{:.3}", (now + 0.015 * step as f32).clamp(0.015, 1.5));
            self.set(SENSITIVITY, &next).then_some(next)
        }

        pub(super) fn rows(&self) -> usize {
            if self.is_pure_fox() {
                FOX_OPTIONS.len() + FOX_KEYS + 1
            } else if self.fox.is_some() {
                FOX_KEYS + OPTIONS.len() + self.profile.map_or(0, |_| foxhound::options::COUNT)
            } else {
                ROWS.len()
            }
        }

        pub(super) fn fox_row(&self, row: usize) -> Option<(String, String)> {
            let c = self.fox.as_ref()?;
            let toggle = |v| if v { "ON".to_owned() } else { "OFF".to_owned() };
            if self.is_pure_fox() {
                return match self.fox_row_kind(row)? {
                    FoxRow::Option(index) => {
                        let value = match index {
                            0 => format!("< {} >", toggle(c.mouse)),
                            1 => format!("< {:.2} >", c.sensitivity),
                            2 => format!("< {} >", toggle(c.invert_y)),
                            3 => format!("< {:.2} >", c.deadzone),
                            4 => format!("< {:.2} >", c.curve),
                            5 => format!("< {:.0} >", c.full_at),
                            _ => return None,
                        };
                        Some((FOX_OPTIONS[index].into(), value))
                    }
                    FoxRow::Key(slot) => {
                        let key = c.keys[slot / 2][slot % 2];
                        let label = format!("{} {}", foxhound::FUNCTION_LABELS[slot / 2], slot % 2 + 1);
                        let value = if self.waiting.is_some() && self.at == row {
                            "PRESS A KEY...".into()
                        } else {
                            foxhound::key_name(key)
                        };
                        Some((label, value))
                    }
                    FoxRow::Reset => Some((super::FOX_RESET.into(), "ENTER RESETS".into())),
                    FoxRow::ProfileOption(_) => None,
                };
            }
            if row < FOX_KEYS {
                let key = c.keys[row / 2][row % 2];
                let label = FUNCTIONS[row / 2].0.replace('_', " ").to_ascii_uppercase();
                return Some((
                    format!("{label} KEY {}", row % 2 + 1),
                    if key == 0 {
                        "NONE".into()
                    } else {
                        name(key).to_ascii_uppercase()
                    },
                ));
            }
            let index = row - FOX_KEYS;
            if let Some(profile) = self.profile && index >= OPTIONS.len() {
                return foxhound::options::row(profile, &self.text, index - OPTIONS.len());
            }
            let value = match index {
                0 => toggle(c.mouse),
                1 => format!("{:.2}", c.sensitivity),
                2 => toggle(c.invert_y),
                3 => format!("{:.2}", c.deadzone),
                4 => format!("{:.2}", c.curve),
                5 => format!("{:.0} COUNTS/S", c.full_at),
                _ => return None,
            };
            Some((OPTIONS[index].into(), value))
        }

        fn write_file(&self, updated: &str) -> bool {
            let temp = self.file.with_extension(format!("{}.tmp", std::process::id()));
            std::fs::write(&temp, updated)
                .and_then(|_| std::fs::rename(&temp, &self.file))
                .or_else(|_| {
                    let _ = std::fs::remove_file(&temp);
                    std::fs::write(&self.file, updated)
                })
                .is_ok()
        }

        pub(super) fn fox_reset(&mut self) -> String {
            let c = Controls::default();
            let updated = c.text();
            if !self.write_file(&updated) {
                return "COULD NOT SAVE CONTROLS FILE".into();
            }
            self.text = updated;
            self.fox = Some(c);
            crate::MNK_BINDINGS_CHANGED.fetch_add(1, Relaxed);
            "RESET TO FOXHOUND DEFAULTS. SAVED".into()
        }

        pub(super) fn fox_edit(&mut self, key: Option<u8>, step: i32) -> String {
            let Ok(text) = std::fs::read_to_string(&self.file) else {
                return "COULD NOT READ CONTROLS FILE".into();
            };
            let profile = self.profile;
            let kind = self.fox_row_kind(self.at);
            let mut c = if let Some(profile) = profile {
                let Ok(c) = profile.parse(&text) else { return "INVALID PROFILE FILE".into(); };
                c
            } else { Controls::parse(&text) };
            let mut note = "SAVED. ON NOW".to_owned();
            if let Some(key) = key {
                let Some(FoxRow::Key(slot)) = kind else { return String::new(); };
                c.keys[slot / 2][slot % 2] = key;
                if profile.is_none() {
                    if key == 0 {
                        note = "CLEARED. SAVED".into();
                    } else {
                        let dups = c.duplicate_labels(slot, key);
                        if !dups.is_empty() {
                            note = format!("{} ALSO: {}", foxhound::key_name(key), dups.join(", "))
                                .chars()
                                .take(super::COLUMNS as usize)
                                .collect();
                        }
                    }
                }
            } else {
                let adjust = |v: f32, by: f32, min: f32, max: f32| {
                    (((v + step as f32 * by) * 100.).round() / 100.).clamp(min, max)
                };
                match kind {
                    Some(FoxRow::Option(0)) => c.mouse = !c.mouse,
                    Some(FoxRow::Option(1)) => c.sensitivity = adjust(c.sensitivity, 0.05, 0.05, 20.),
                    Some(FoxRow::Option(2)) => c.invert_y = !c.invert_y,
                    Some(FoxRow::Option(3)) => c.deadzone = adjust(c.deadzone, 0.01, 0., 0.9),
                    Some(FoxRow::Option(4)) => c.curve = adjust(c.curve, 0.1, 0.3, 3.),
                    Some(FoxRow::Option(5)) => c.full_at = adjust(c.full_at, 100., 200., 20000.),
                    Some(FoxRow::ProfileOption(_)) if profile.is_some() => {}
                    _ => return String::new(),
                }
            }
            let updated = if let Some(profile) = profile {
                let updated = if self.at >= FOX_KEYS + OPTIONS.len() {
                    foxhound::options::adjust(profile, &text, self.at - FOX_KEYS - OPTIONS.len(), step)
                } else { foxhound::profiles::edit(profile, &text, self.at, &c) };
                let Ok(updated) = updated else { return "INVALID BINDING".into(); };
                if std::fs::write(self.file.with_extension("ini.bak"), &text).is_err() { return "COULD NOT BACK UP BINDINGS".into(); }
                let Ok(saved) = profile.parse(&updated) else { return "INVALID BINDING".into(); };
                c = saved;
                updated
            } else { c.text() };
            if !self.write_file(&updated) {
                return "COULD NOT SAVE CONTROLS FILE".into();
            }
            self.text = updated;
            self.fox = Some(c);
            crate::MNK_BINDINGS_CHANGED.fetch_add(1, Relaxed);
            note
        }

        pub(super) fn listen(&mut self) {
            self.waiting = Some(held());
        }

        /// While waiting: a key or mouse button pressed since (not Esc, which cancels, nor F1;
        /// in FoxHound mode F2 and Delete are also handled by the menu itself).
        pub(super) fn heard(&mut self) -> Option<u8> {
            let pure_fox = self.is_pure_fox();
            let was = self.waiting.as_mut()?;
            let now = held();
            let key = (1..255)
                .find(|&vk| {
                    now[vk]
                        && !was[vk]
                        && !matches!(vk, 0x1B | 0x70)
                        && (!pure_fox || !matches!(vk, 0x71 | 0x2E))
                })
                .map(|vk| vk as u8);
            *was = now;
            if key.is_some() {
                self.waiting = None;
            }
            key
        }
    }

    fn held() -> [bool; 256] {
        let mut down = [false; 256];
        for (vk, d) in down.iter_mut().enumerate().skip(1).take(254) {
            // SAFETY: a plain query.
            *d = unsafe { GetAsyncKeyState(vk as i32) } < 0;
        }
        down
    }

    /// The value of a `name = value` line (case aside), comments cut.
    fn setting<'a>(line: &'a str, name: &str) -> Option<&'a str> {
        let (k, v) = line.split('#').next()?.split_once('=')?;
        k.trim().eq_ignore_ascii_case(name).then_some(v)
    }

    fn with(text: &str, name: &str, value: &str) -> String {
        let end = if text.contains("\r\n") { "\r\n" } else { "\n" };
        let mut out: Vec<String> = Vec::new();
        let mut done = false;
        for line in text.lines() {
            if setting(line, name).is_some() {
                if !done {
                    out.push(format!("{name} = {value}"));
                    done = true;
                }
                continue;
            }
            out.push(line.to_owned());
        }
        if !done {
            out.push(format!("{name} = {value}"));
        }
        out.join(end) + end
    }

    /// A key as the bindings file names it (what the input module reads).
    pub(super) fn name(vk: u8) -> String {
        match vk {
            b'A'..=b'Z' | b'0'..=b'9' => (vk as char).to_string(),
            1 => "Mouse1".into(),
            2 => "Mouse2".into(),
            4 => "Mouse3".into(),
            5 => "Mouse4".into(),
            6 => "Mouse5".into(),
            8 => "Backspace".into(),
            9 => "Tab".into(),
            13 => "Enter".into(),
            16 => "Shift".into(),
            17 => "Ctrl".into(),
            18 => "Alt".into(),
            32 => "Space".into(),
            37 => "Left".into(),
            38 => "Up".into(),
            39 => "Right".into(),
            40 => "Down".into(),
            _ => format!("0x{vk:02X}"),
        }
    }

    #[cfg(test)]
    #[test]
    fn fox_editor_changes_one_slot_and_preserves_external_edits() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("controls.txt");
        std::fs::write(&path, "a 20 0D\ncurve 2\n").unwrap();
        let mut b = Binds::read(path.clone()).unwrap();
        b.fox = Some(Controls::parse(&b.text));
        // Pure FoxHound mode places the 6 mouse options first, then 48 key slots.
        b.at = FOX_OPTIONS.len() + 5; // A, second slot
        // Mouse left (0x01) is also RT slot 2 by default -> duplicate warning shown.
        assert_eq!(b.fox_edit(Some(1), 0), "MOUSE LEFT ALSO: RIGHT TRIGGER (RT)");
        let updated = Controls::parse(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(updated.keys[2], [32, 1]);
        assert_eq!(updated.curve, 2.0);
        // Non-duplicate key shows SAVED. ON NOW.
        assert_eq!(b.fox_edit(Some(b'P'), 0), "SAVED. ON NOW");
        assert_eq!(Controls::parse(&std::fs::read_to_string(&path).unwrap()).keys[2], [32, b'P']);
        std::fs::write(&path, "a 20 01\ncurve 2.5").unwrap();
        b.at = 4; // RESPONSE CURVE
        b.fox_edit(None, 1);
        assert_eq!(b.fox_row(b.at).unwrap().1, "< 2.60 >");
        assert_eq!(Controls::parse(&std::fs::read_to_string(&path).unwrap()).curve, 2.6);
        // Reset restores defaults and writes immediately.
        assert_eq!(b.fox_reset(), "RESET TO FOXHOUND DEFAULTS. SAVED");
        assert_eq!(Controls::parse(&std::fs::read_to_string(&path).unwrap()), Controls::default());
    }

    #[cfg(test)]
    pub(super) fn edited(text: &str, name: &str, value: &str) -> String {
        with(text, name, value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mark that lands ends the warm-up; one that cannot (here, beside a
    /// file of the same name) does not: the launcher arms a new warm-up
    /// whenever no mark exists, and a restart without one would come back
    /// here for ever.
    #[test]
    fn a_mark_that_cannot_be_written_does_not_end_the_warm_up() {
        let dir = tempfile::tempdir().unwrap();
        let blocked = dir.path().join("a file");
        std::fs::write(&blocked, b"not a folder").unwrap();
        assert!(mark_written(&dir.path().join("warmed").join("mark")));
        assert!(!mark_written(&blocked.join("mark")));
    }

    #[test]
    fn a_change_is_saved_at_once_however_the_game_was_started() {
        let home = std::env::temp_dir().join(format!("victory-menu-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        // SAFETY: no other test in this crate reads these two.
        unsafe {
            std::env::remove_var("VICTORY_MENU_FILE");
            std::env::set_var("VICTORY_HOME", &home);
        }
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, binds_direct: false, mapper_menu: None };
        menu.started = menu.values.clone();
        // A file saved by hand with a byte-order mark: its first line is kept over the save.
        std::fs::create_dir_all(&home).unwrap();
        std::fs::write(home.join("victory-settings.txt"), b"\xEF\xBB\xBFVICTORY_HAND=1\r\nVICTORY_OTHER=2\r\n").unwrap();
        let dlss = ITEMS.iter().position(|i| i.var == "VICTORY_MENU_DLSS").expect("in the menu");
        menu.change_and_save(dlss, 1);
        let text = std::fs::read_to_string(home.join("victory-settings.txt")).expect("saved without a save line");
        assert!(text.contains("VICTORY_MENU_DLSS=quality"), "{text}");
        assert!(text.contains("\r\nVICTORY_HAND=1\r\nVICTORY_OTHER=2\r\n") && !text.contains('\u{FEFF}'), "{text}");
        assert_eq!(menu.note, "SAVED. APPLIES WHEN VICTORY.EXE STARTS THE GAME");
        // Every note fits the box and has its letters.
        for note in [menu.note.as_str(), "SAVED. ON NOW", "SAVED. APPLIES AT THE NEXT START", "NO FOLDER FOR THE SETTINGS FILE"] {
            assert!(note.len() <= COLUMNS as usize, "{note}");
            assert!(note.bytes().all(|c| glyph(c) != glyph(b'#')), "{note}");
        }
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn every_line_fits_and_every_character_has_a_picture() {
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, binds_direct: false, mapper_menu: None };
        menu.started = menu.values.clone();
        for at in 0..ITEMS.len() + ACTIONS.len() {
            menu.at = at;
            for line in menu.lines() {
                assert!(line.len() <= COLUMNS as usize, "{line}");
                for c in line.bytes() {
                    assert_ne!(glyph(c.to_ascii_uppercase()), glyph(b'#'), "{line}: {}", c as char);
                }
            }
        }
    }

    #[test]
    fn the_link_is_always_right_under_the_note() {
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, binds_direct: false, mapper_menu: None };
        menu.started = menu.values.clone();
        for note in ["", "SAVED"] {
            menu.note = note.to_owned();
            for at in 0..ITEMS.len() + ACTIONS.len() {
                menu.at = at;
                let lines = menu.lines();
                assert_eq!(lines.len(), LINES as usize);
                let n = lines.len();
                assert!(lines[n - 2].starts_with("* = CHANGED") || lines[n - 2] == note, "{}", lines[n - 2]);
                assert_eq!(lines[n - 1], REPO);
                // What a preload costs, and what MFG Unlocker is, is said while it is picked, and only then.
                let about = &lines[n - 5..n - 2];
                if at == ITEMS.len() + PRELOAD {
                    assert_eq!(about, ABOUT_PRELOAD);
                } else if at == ITEMS.len() + EXPORT {
                    assert_eq!(about, ABOUT_EXPORT);
                } else if at == ITEMS.len() + IMPORT {
                    assert_eq!(about, ABOUT_IMPORT);
                } else if at < ITEMS.len() && ITEMS[at].var == "VICTORY_KBM_MODES" {
                    assert_eq!(about, ABOUT_KBM);
                } else if at < ITEMS.len() && ITEMS[at].var == MFG {
                    assert_eq!(about, ABOUT_MFG);
                } else if at < ITEMS.len() && ITEMS[at].var == S_RES {
                    assert_eq!(about, ABOUT_S_RES);
                } else {
                    assert!(about.iter().all(String::is_empty), "{about:?}");
                }
            }
        }
        assert_eq!(ACTIONS[PRELOAD], "PRELOAD SHADERS (RESTARTS THE GAME)");
        assert!(CONFIRM_PRELOAD.len() <= COLUMNS as usize);
        assert_eq!(ACTIONS[EXPORT], "EXPORT SAVE (TO SAVES IN THE GAME FOLDER)");
        assert_eq!(ACTIONS[IMPORT], "IMPORT SAVE (PICK FROM SAVES)");
        let pick = [PICK_TITLE, PICK_HELP, PICK_NONE, PICK_BACK, CONFIRM_IMPORT, "IMPORT FAILED: THAT ZIP IS DAMAGED OR NOT A SAVE"];
        for line in ABOUT_EXPORT.iter().chain(&ABOUT_IMPORT).chain(&ABOUT_PICK).chain(&pick) {
            assert!(line.len() <= COLUMNS as usize, "{line}");
            assert!(line.bytes().all(|c| glyph(c) != glyph(b'#')), "{line}");
        }
        assert!(ABOUT_MFG.iter().all(|l| l.len() <= COLUMNS as usize));
        for line in ABOUT_NO_DLSS {
            assert!(line.len() <= COLUMNS as usize && line.bytes().all(|c| glyph(c) != glyph(b'#')), "{line}");
        }
        // DLSS picked on where NVIDIA's files are missing (no VICTORY_STREAMLINE_DIR in tests): said so.
        let dlss = ITEMS.iter().position(|i| i.var == DLSS).expect("in the menu");
        menu.at = dlss;
        menu.values[dlss] = "quality".to_owned();
        let lines = menu.lines();
        assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_NO_DLSS);
        menu.values[dlss] = "off".to_owned();
        let lines = menu.lines();
        assert!(lines[lines.len() - 5..lines.len() - 2].iter().all(String::is_empty));
        assert_eq!(ITEMS.iter().filter(|i| i.var == MFG).count(), 1);
        // Frame generation turned on in a run started without it (no Streamline in tests): a
        // restart is required, and the menu says so; OFF needs no word.
        for line in ABOUT_FRAMEGEN_RESTART {
            assert!(line.len() <= COLUMNS as usize && line.bytes().all(|c| glyph(c) != glyph(b'#')), "{line}");
        }
        let fg = ITEMS.iter().position(|i| i.var == FRAMEGEN).expect("in the menu");
        menu.at = fg;
        menu.values[fg] = "0".to_owned();
        menu.change(fg, 1);
        assert_eq!(menu.values[fg], "2");
        assert_eq!(menu.note, "RESTART REQUIRED TO ENABLE FRAME GENERATION");
        let lines = menu.lines();
        assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_FRAMEGEN_RESTART);
        menu.change(fg, -1);
        assert!(menu.note.is_empty());
        let lines = menu.lines();
        assert!(lines[lines.len() - 5..lines.len() - 2].iter().all(String::is_empty));
    }

    #[test]
    fn fsr_caps_frame_generation_at_2x_and_shows_2x_max() {
        for line in ABOUT_FSR_MAX {
            assert!(line.len() <= COLUMNS as usize, "{line}");
            assert!(line.bytes().all(|c| glyph(c) != glyph(b'#')), "{line}");
        }
        let mut menu = Menu { values: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, binds_direct: false, mapper_menu: None };
        menu.started = menu.values.clone();
        let fg = ITEMS.iter().position(|i| i.var == FRAMEGEN).expect("in the menu");
        let fg_type = ITEMS.iter().position(|i| i.var == FG_TYPE).expect("in the menu");
        // Pick 4X under auto/dlss, then switch FRAME GEN TYPE to fsr: capped at 2X honestly.
        "4".clone_into(&mut menu.values[fg]);
        "dlss".clone_into(&mut menu.values[fg_type]);
        menu.change(fg_type, 1);
        assert_eq!(menu.values[fg_type], "fsr");
        assert_eq!(menu.values[fg], "2");
        assert_eq!(menu.note, "FSR: 2X MAX (FRAME GENERATION CAPPED AT 2X)");
        assert!(menu.note.len() <= COLUMNS as usize && menu.note.bytes().all(|c| glyph(c) != glyph(b'#')));
        // Highlighting FG_TYPE shows ABOUT_FSR_MAX and the FRAME GENERATION row shows FSR: 2X MAX.
        menu.at = fg_type;
        let lines = menu.lines();
        assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_FSR_MAX);
        assert!(lines.iter().any(|l| l.contains("< 2X (FSR: 2X MAX) >")), "{lines:?}");
        for line in &lines {
            assert!(line.len() <= COLUMNS as usize, "{line}");
            assert!(line.bytes().all(|c| glyph(c.to_ascii_uppercase()) != glyph(b'#')), "{line}");
        }
        // Cycling FRAME GENERATION under FSR only toggles OFF <-> 2X (never 3X-6X).
        menu.at = fg;
        menu.change(fg, 1);
        assert_eq!(menu.values[fg], "0");
        let lines = menu.lines();
        assert!(lines.iter().any(|l| l.contains("< OFF (FSR: 2X MAX) >")), "{lines:?}");
        assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_FSR_MAX);
        menu.change(fg, 1);
        assert_eq!(menu.values[fg], "2");
        menu.change(fg, -1);
        assert_eq!(menu.values[fg], "0");
        // Switching back to dlss unlocks 3X-6X again.
        "dlss".clone_into(&mut menu.values[fg_type]);
        menu.values[fg] = "2".to_owned();
        menu.change(fg, 1);
        assert_eq!(menu.values[fg], "3");
    }

    #[test]
    fn the_picture_line_is_the_consoles() {
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, binds_direct: false, mapper_menu: None };
        menu.started = menu.values.clone();
        let at = |var: &str| ITEMS.iter().position(|i| i.var == var).expect("in the menu");
        let (console, x, s, dlss) = (at(CONSOLE), at(X_RES), at(S_RES), at(DLSS));
        let shown = |menu: &Menu, label: &str| menu.lines().iter().any(|l| l.contains(label));
        "series-x".clone_into(&mut menu.values[console]);
        assert!(shown(&menu, "SERIES X PICTURE") && !shown(&menu, "SERIES S PICTURE"));
        // down from the console: the Series X line, never the hidden one
        menu.at = console;
        assert_eq!(menu.step(1), x);
        assert!(!menu.rows().contains(&s));
        "series-s".clone_into(&mut menu.values[console]);
        assert!(shown(&menu, "SERIES S PICTURE") && !shown(&menu, "SERIES X PICTURE"));
        assert_eq!(menu.step(1), s);
        assert_eq!(menu.step(-1), console - 1);
        // the size and DLSS's mode follow each other on Series S
        "quality".clone_into(&mut menu.values[dlss]);
        "720".clone_into(&mut menu.values[s]);
        menu.change(s, 1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("626", "balanced"));
        menu.change(s, 1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("540", "performance"));
        menu.change(dlss, -2);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("720", "quality"));
        // DLSS off is 720, and 720 leaves it off; another size turns DLSS on at its mode
        menu.change(dlss, -1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("720", "off"));
        menu.change(s, -1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("360", "ultraperformance"));
        // no DLAA on Series S: no 1080, and the DLSS line goes past DLAA both ways
        assert!(ITEMS[s].values.iter().all(|(v, _)| *v != "1080"));
        menu.change(dlss, 1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("720", "off"));
        menu.change(dlss, -1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("360", "ultraperformance"));
        // Series X keeps DLAA; picked there, it is 720 at quality once the console is Series S
        "series-x".clone_into(&mut menu.values[console]);
        menu.change(dlss, 1);
        assert_eq!(menu.values[dlss], "dlaa");
        menu.change(console, 1);
        assert_eq!(menu.values[console], "series-s");
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("720", "quality"));
        "off".clone_into(&mut menu.values[dlss]);
        "626".clone_into(&mut menu.values[s]);
        menu.change(s, -1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("720", "off"));
        menu.change(s, 2);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("540", "performance"));
        menu.at = s;
        assert_eq!(&menu.lines()[menu.lines().len() - 5..menu.lines().len() - 2], ABOUT_S_RES);
        for line in ABOUT_S_RES {
            assert!(line.len() <= COLUMNS as usize && line.bytes().all(|b| glyph(b) != glyph(b'#') || b == b'#'), "{line}");
        }
    }

    #[test]
    fn key_bindings_are_shown_and_written() {
        let text = "# keys\r\nSensitivity = 0.135\r\nRT = Mouse1\r\nY = F # car\r\nY = G\r\n";
        let edited = binds::edited(text, "Y", "E");
        assert_eq!(edited, "# keys\r\nSensitivity = 0.135\r\nRT = Mouse1\r\nY = E\r\n");
        assert!(binds::edited("A = Shift\n", "LB", "Tab").ends_with("LB = Tab\n"));
        // A file with a byte-order mark (EF BB BF): its first line is read.
        let marked = std::env::temp_dir().join(format!("victory-binds-bom-{}.txt", std::process::id()));
        std::fs::write(&marked, [b"\xEF\xBB\xBF".as_slice(), b"RT = Mouse1\r\nY = F\r\n"].concat()).unwrap();
        let read = binds::Binds::read(marked.clone());
        let _ = std::fs::remove_file(&marked);
        let read = read.expect("read");
        assert_eq!((read.value("RT").as_str(), read.value("Y").as_str()), ("MOUSE1", "F"));
        let b = binds::Binds::of(&edited);
        assert_eq!((b.value("rt").as_str(), b.value("Y").as_str(), b.value("LB").as_str()), ("MOUSE1", "E", ""));
        assert_eq!((binds::name(b'W'), binds::name(1), binds::name(0xA2)), ("W".to_owned(), "Mouse1".to_owned(), "0xA2".to_owned()));
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: Some(b), binds_direct: false, mapper_menu: None };
        menu.started = menu.values.clone();
        let mut fixed = [BINDS_TITLE, BINDS_HELP, BINDS_BACK, BINDS_OFF, "COULD NOT SAVE BINDINGS.INI", "MOUSE SENSITIVITY: 0.150"].map(str::to_owned).to_vec();
        fixed.extend(binds::ROWS.iter().map(|(_, l)| format!("PRESS A KEY OR MOUSE BUTTON: {l}")));
        for at in 0..=binds::ROWS.len() {
            menu.binds.as_mut().expect("shown").at = at;
            let lines = menu.lines();
            assert_eq!(lines.len(), 3 + ROWS + 1 + 3 + 2);
            assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_BINDS);
            assert!(lines.iter().any(|l| l.starts_with('>')));
            fixed.extend(lines);
        }
        for line in fixed.iter().map(String::as_str).chain(ABOUT_BINDS) {
            assert!(line.len() <= COLUMNS as usize, "{line}");
            for c in line.bytes() {
                assert_ne!(glyph(c.to_ascii_uppercase()), glyph(b'#'), "{line}: {}", c as char);
            }
        }
    }

    #[test]
    fn values_cycle_both_ways() {
        let mut menu = Menu { values: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, binds_direct: false, mapper_menu: None };
        menu.started = menu.values.clone();
        let n = ITEMS[0].values.len();
        for _ in 0..n {
            menu.change(0, 1);
        }
        assert_eq!(menu.values[0], ITEMS[0].values[0].0);
        menu.change(0, -1);
        assert_eq!(menu.values[0], ITEMS[0].values[n - 1].0);
    }

    #[test]
    fn a_shared_save_name_is_shown_in_letters_the_menu_has() {
        let names = vec!["save 2026-11-27 23-45-10.zip".to_owned(), "Jason's boat ~ 100% [\u{e9}] and a very long name that goes on and on.zip".to_owned()];
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: ITEMS.len() + IMPORT, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, painted: None, buffers: None, failed: false, imports: names, import_at: 0, picking: true, binds: None, binds_direct: false, mapper_menu: None };
        menu.started = menu.values.clone();
        let check = |menu: &Menu| {
            let lines = menu.lines();
            assert_eq!(lines.len(), LINES as usize);
            assert_eq!(lines[lines.len() - 1], REPO);
            assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_PICK);
            for line in &lines {
                assert!(line.len() <= COLUMNS as usize, "{line}");
                assert!(line.bytes().all(|c| glyph(c.to_ascii_uppercase()) != glyph(b'#')), "{line}");
            }
            lines
        };
        let lines = check(&menu);
        assert!(lines.iter().any(|l| l == "> SAVE 2026-11-27 23-45-10.ZIP"), "{lines:?}");
        assert!(lines.iter().any(|l| l == &format!("  {PICK_BACK}")), "{lines:?}");
        menu.import_at = 1;
        check(&menu);
        menu.import_at = 2;
        assert!(check(&menu).iter().any(|l| l == &format!("> {PICK_BACK}")));
        // Many saves: the list scrolls and the box keeps its size.
        menu.imports = (0..50).map(|i| format!("save {i}.zip")).collect();
        for at in [0, 25, 49, 50] {
            menu.import_at = at;
            let lines = check(&menu);
            let picked = if at == 50 { format!("> {PICK_BACK}") } else { format!("> SAVE {at}.ZIP") };
            assert!(lines.contains(&picked), "{at}: {lines:?}");
        }
        menu.imports.clear();
        menu.import_at = 0;
        let lines = check(&menu);
        assert!(lines.iter().any(|l| l == PICK_NONE));
        assert!(lines.iter().any(|l| l == &format!("> {PICK_BACK}")));
    }

    const POPUP: &str = "$null = (New-Object -ComObject WScript.Shell).Popup(";

    /// SAVE AND RESTART (and the warm-up's, the import's) starts without a window; the preload
    /// keeps its console, as it was.
    #[test]
    fn a_restart_is_quiet_and_the_preload_keeps_its_console() {
        use windows_sys::Win32::System::Threading::{CREATE_NEW_CONSOLE, CREATE_NO_WINDOW, EXTENDED_STARTUPINFO_PRESENT};
        assert_eq!(Restart::of(false), Restart::Quiet);
        assert_eq!(Restart::of(true), Restart::Console);
        assert_eq!(Restart::Quiet.flags(), CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT);
        assert_eq!(Restart::Quiet.flags() & CREATE_NEW_CONSOLE, 0);
        assert_eq!(Restart::Console.flags(), CREATE_NEW_CONSOLE);
        let logs = std::path::Path::new(r"C:\Users\A B\AppData\Local\victory\logs");
        let play = r"C:\Games\it's here\scripts\play-foxhound.ps1";
        let args = r"-Exe 'C:\Games\GTA VI''s\game_scarlett_master.exe' -Build release";
        let marker = std::path::Path::new(r"C:\Users\A B\AppData\Local\victory\menu-restarted.txt");
        let quiet = restart_command(play, args, false, logs, Some(marker), Some(4_000_000_123));
        let head = "Start-Sleep 3; Remove-Item -LiteralPath 'C:\\Users\\A B\\AppData\\Local\\victory\\menu-restarted.txt' -ErrorAction SilentlyContinue; $env:VICTORY_MENU_RESTART='4000000123'; ";
        let prefix = format!("powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command \"{head}");
        assert!(quiet.starts_with(&prefix) && quiet.ends_with("} } }\""), "{quiet}");
        // One pair of `"` only: the -Command string's own.
        assert_eq!(quiet.matches('"').count(), 2, "{quiet}");
        for part in [
            r"& 'C:\Games\it''s here\scripts\play-foxhound.ps1' -Exe 'C:\Games\GTA VI''s\game_scarlett_master.exe' -Build release *>&1 | Out-File -LiteralPath $f -Append",
            r"$f = Join-Path 'C:\Users\A B\AppData\Local\victory\logs' ('restart-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.txt')",
            "else { $why = 'The restart failed: the game or its launcher ended with code ' + $code + ' before the game window opened.' }",
            "Select-String -SimpleMatch -List -Pattern 'presenting to a window'",
            "Get-ChildItem -LiteralPath 'C:\\Users\\A B\\AppData\\Local\\victory\\logs' -Filter 'victory-nvidia-*.log'",
            "catch { $why = 'The restart did not run: ' + $_ }",
            "Select-Object -Skip 9 | Remove-Item -Force",
            POPUP,
        ] {
            assert!(quiet.contains(part), "{part}\n{quiet}");
        }
        assert!(!quiet.contains("Read-Host") && !quiet.contains("VICTORY_PRELOAD") && !quiet.contains(CLICK_THE_GAME), "{quiet}");
        assert!(!restart_command(play, args, false, logs, None, Some(1)).contains("Remove-Item -LiteralPath"));
        let preload = restart_command(play, args, true, logs, Some(marker), Some(77));
        assert_eq!(
            preload,
            "powershell.exe -NoProfile -ExecutionPolicy Bypass -Command \"Start-Sleep 3; \
             Remove-Item -LiteralPath 'C:\\Users\\A B\\AppData\\Local\\victory\\menu-restarted.txt' -ErrorAction SilentlyContinue; \
             $env:VICTORY_MENU_RESTART='77'; $env:VICTORY_PRELOAD='1'; \
             $env:VICTORY_PRELOAD_THEN='When the game window opens, click it once so frame generation runs.'; \
             & 'C:\\Games\\it''s here\\scripts\\play-foxhound.ps1' -Exe 'C:\\Games\\GTA VI''s\\game_scarlett_master.exe' -Build release; \
             if ($LASTEXITCODE) { Read-Host 'The start failed (see above). Press Enter to close this window' }\""
        );
    }

    /// A press carries its tick; an automatic restart only with the game's window in front, else
    /// the command unsets the variable (an inherited value does not go on).
    #[test]
    fn an_automatic_restart_carries_the_tick_only_from_the_front() {
        assert_eq!(restart_tick(Asked::Press, 42, || panic!("not asked for a press")), Some(42));
        assert_eq!(restart_tick(Asked::Automatic, 42, || true), Some(42));
        assert_eq!(restart_tick(Asked::Automatic, 42, || false), None);
        let logs = std::path::Path::new(r"C:\logs");
        for preload in [false, true] {
            let unset = restart_command("p.ps1", "", preload, logs, None, None);
            assert!(unset.contains("Start-Sleep 3; Remove-Item Env:VICTORY_MENU_RESTART -ErrorAction SilentlyContinue; "), "{unset}");
            assert!(!unset.contains("$env:VICTORY_MENU_RESTART="), "{unset}");
            let set = restart_command("p.ps1", "", preload, logs, None, Some(42));
            assert!(set.contains("Start-Sleep 3; $env:VICTORY_MENU_RESTART='42'; ") && !set.contains("Remove-Item Env:"), "{set}");
        }
    }

    /// The quiet restart's command, run by Windows PowerShell as CreateProcessW gives it (without
    /// its three seconds, and its message box written out instead of shown); a launcher of
    /// `code` lines and exit code, in folders with spaces and apostrophes. Its stdout.
    fn quiet_restart(dir: &std::path::Path, launcher: Option<&str>) -> String {
        quiet_restart_in(dir, launcher, &dir.join("lo'gs x"))
    }

    /// As [`quiet_restart`], with the logs folder `logs` and %TEMP% `dir\temp`.
    fn quiet_restart_in(dir: &std::path::Path, launcher: Option<&str>, logs: &std::path::Path) -> String {
        use std::os::windows::process::CommandExt;
        let play = dir.join("launcher's probe.ps1");
        if let Some(body) = launcher {
            std::fs::write(&play, body).unwrap();
        }
        std::fs::create_dir_all(dir.join("temp")).unwrap();
        let line = restart_command(&play.to_string_lossy(), "-Code 0", false, logs, Some(&dir.join("menu-restarted.txt")), Some(u32::MAX));
        assert!(line.contains("Start-Sleep 3; ") && line.contains(POPUP));
        let line = line.replace("Start-Sleep 3; ", "").replace(POPUP, "Write-Output (");
        let out = std::process::Command::new("powershell.exe")
            .raw_arg(line.strip_prefix("powershell.exe ").unwrap())
            .creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW)
            .env("TEMP", dir.join("temp"))
            .output()
            .expect("powershell.exe");
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    fn restart_files(dir: &std::path::Path) -> Vec<String> {
        let mut files: Vec<_> = std::fs::read_dir(dir.join("lo'gs x"))
            .map(|d| d.map(|e| std::fs::read_to_string(e.unwrap().path()).unwrap()).collect())
            .unwrap_or_default();
        files.sort();
        files
    }

    #[test]
    fn a_quiet_restart_writes_what_it_printed_and_shows_a_failure() {
        let dir = std::env::temp_dir().join(format!("victory menu's restart {}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let launcher = |code: i32| {
            format!(
                "param([int]$Code)\r\nWrite-Host 'host line'\r\n'menu restart=' + $env:VICTORY_MENU_RESTART\r\n'output line'\r\ncmd.exe /c echo native line\r\nWrite-Error 'error line'\r\nexit {code}\r\n"
            )
        };
        // Started well: its lines in the restart file, nothing shown; the marker gone, the
        // launcher told it is a menu restart.
        std::fs::write(dir.join("menu-restarted.txt"), "x").unwrap();
        let shown = quiet_restart(&dir, Some(&launcher(0)));
        assert!(!dir.join("menu-restarted.txt").exists());
        assert_eq!(shown.trim(), "", "{shown}");
        let files = restart_files(&dir);
        assert_eq!(files.len(), 1, "{files:?}");
        for line in ["host line", "menu restart=4294967295", "output line", "native line", "error line"] {
            assert!(files[0].contains(line), "{line}: {}", files[0]);
        }
        assert!(!files[0].contains("ended with code") && !files[0].contains("Details"), "{}", files[0]);
        std::fs::remove_dir_all(dir.join("lo'gs x")).unwrap();
        // A launcher that failed: written at the end of the file, and shown, naming the file.
        let shown = quiet_restart(&dir, Some(&launcher(7)));
        assert!(shown.starts_with("The restart failed: the game or its launcher ended with code 7 before the game window opened. Details: "), "{shown}");
        assert!(shown.contains("lo'gs x\\restart-") && shown.contains(".txt"), "{shown}");
        let files = restart_files(&dir);
        assert_eq!(files.len(), 1, "{files:?}");
        assert!(files[0].contains("output line") && files[0].trim_end().ends_with("The restart failed: the game or its launcher ended with code 7 before the game window opened."), "{}", files[0]);
        std::fs::remove_dir_all(dir.join("lo'gs x")).unwrap();
        // The game's window opened (its new log has the window line), then it ended with a nonzero
        // code: written, NOT shown.
        let game = |log: &str, code: i32| {
            format!("'output line'\r\nNew-Item -ItemType Directory -Force (Join-Path $PSScriptRoot 'lo''gs x') | Out-Null\r\nSet-Content -LiteralPath (Join-Path $PSScriptRoot 'lo''gs x\\victory-nvidia-t.log') '{log}'\r\nexit {code}\r\n")
        };
        let ran = game("2026-12-02T06:00:00Z  INFO victory_gpu::host: presenting to a window width=2560 height=1440", 1);
        let shown = quiet_restart(&dir, Some(&ran));
        assert_eq!(shown.trim(), "", "{shown}");
        let files = restart_files(&dir);
        assert!(files.len() == 2 && files.iter().any(|f| f.trim_end().ends_with("The game ended with code 1 (its window had opened: no box).")), "{files:?}");
        std::fs::remove_dir_all(dir.join("lo'gs x")).unwrap();
        // A log made, but the game ended before its window (no shader model 6.6, exit 3): shown.
        let shown = quiet_restart(&dir, Some(&game("# console=series-x build=release switches: A=1", 3)));
        assert!(shown.starts_with("The restart failed: the game or its launcher ended with code 3 before the game window opened."), "{shown}");
        std::fs::remove_dir_all(dir.join("lo'gs x")).unwrap();
        // No launcher there at all: shown too.
        std::fs::remove_file(dir.join("launcher's probe.ps1")).unwrap();
        let shown = quiet_restart(&dir, None);
        assert!(shown.starts_with("The restart did not run: "), "{shown}");
        let files = restart_files(&dir);
        assert!(files.len() == 1 && files[0].contains("The restart did not run: "), "{files:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A logs folder that cannot be written (here a file of that name): the restart file goes to
    /// %TEMP%, and the restart still runs.
    #[test]
    fn a_restart_file_that_cannot_be_written_goes_to_temp() {
        let dir = std::env::temp_dir().join(format!("victory menu's restart temp {}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("temp")).unwrap();
        let logs = dir.join("lo'gs file");
        std::fs::write(&logs, "not a folder").unwrap();
        let shown = quiet_restart_in(&dir, Some("'output line'\r\nexit 5\r\n"), &logs);
        assert!(shown.starts_with("The restart failed: the game or its launcher ended with code 5 before the game window opened. Details: "), "{shown}");
        assert!(shown.contains(&format!("{}\\restart-", dir.join("temp").display())), "{shown}");
        let files: Vec<String> =
            std::fs::read_dir(dir.join("temp")).unwrap().map(|e| std::fs::read_to_string(e.unwrap().path()).unwrap()).collect();
        assert!(files.len() == 1 && files[0].contains("output line") && files[0].contains("ended with code 5 before the game window opened."), "{files:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The marker PLAY_FRAMEGEN.cmd reads: written where the .cmd looks (its folder made), and
    /// the .cmd deletes a stale one at its start and skips `pause` only when it is there.
    #[test]
    fn the_restart_marker_is_where_play_framegen_looks() {
        let dir = std::env::temp_dir().join(format!("victory menu's marker {}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let marker = dir.join("victory").join(RESTARTED_MARKER);
        assert!(write_restarted_marker(&marker) && marker.is_file());
        assert!(!write_restarted_marker(&dir.join("victory").join(RESTARTED_MARKER).join("x")));
        let cmd = include_str!("../../../../PLAY_FRAMEGEN.cmd");
        assert!(cmd.contains(&format!("set \"RESTARTED=%LOCALAPPDATA%\\victory\\{RESTARTED_MARKER}\"")), "{cmd}");
        let start = cmd.find("if exist \"%RESTARTED%\" del \"%RESTARTED%\" 2>nul").expect("deleted at the start");
        assert!(start < cmd.find(":run").unwrap());
        let end = cmd.find(":end").unwrap();
        let skip = cmd[end..].find("if exist \"%RESTARTED%\" (").expect("checked at the end");
        assert!(cmd[end + skip..].find("exit /b 0").unwrap() < cmd[end + skip..].find("pause").unwrap());
        assert!(cmd.trim_end().ends_with("pause"), "the pause after a normal end stays");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Ten restart files at most: the oldest go.
    #[test]
    fn old_restart_files_go() {
        let dir = std::env::temp_dir().join(format!("victory menu's restart files {}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let logs = dir.join("lo'gs x");
        std::fs::create_dir_all(&logs).unwrap();
        let old = std::time::SystemTime::now() - Duration::from_secs(3600);
        for i in 0..12 {
            let f = logs.join(format!("restart-old-{i:02}.txt"));
            std::fs::write(&f, "old").unwrap();
            std::fs::File::options()
                .write(true)
                .open(&f)
                .unwrap()
                .set_modified(old + Duration::from_secs(i))
                .unwrap();
        }
        std::fs::write(logs.join("victory-nvidia-1.log"), "a game's log").unwrap();
        quiet_restart(&dir, Some("exit 0\r\n"));
        let mut left: Vec<String> = std::fs::read_dir(&logs).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        left.sort();
        assert_eq!(left.len(), RESTART_FILES_KEPT + 1, "{left:?}");
        assert!(left.contains(&"victory-nvidia-1.log".to_owned()), "{left:?}");
        assert!(!left.contains(&"restart-old-02.txt".to_owned()) && left.contains(&"restart-old-03.txt".to_owned()), "{left:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn foxhound_key_routing_has_no_clashes_across_modes() {
        use crate::foxhound::Profile;
        // Other (unset or VICTORY_MNK=1): F2, F11, F12, Delete are untouched; F1 opens settings.
        for open in [false, true] {
            assert_eq!(route_key(KbmMode::Other, VK_F2, open, false, false, false), KeyRoute::Ignore);
            assert_eq!(route_key(KbmMode::Other, VK_F2, open, true, false, false), KeyRoute::Ignore);
            assert_eq!(route_key(KbmMode::Other, 0x7a, open, false, false, false), KeyRoute::Ignore);
            assert_eq!(route_key(KbmMode::Other, 0x7b, open, false, false, false), KeyRoute::Ignore);
            assert_eq!(route_key(KbmMode::Other, VK_DELETE, open, false, false, false), KeyRoute::Ignore);
            assert_eq!(route_key(KbmMode::Other, VK_F1, open, false, false, false), KeyRoute::Queue(VK_F1));
        }

        // FoxHound (VICTORY_MNK=foxhound, no VICTORY_KBM_MODES): F2 opens/closes FoxHound controls,
        // F1 opens/closes settings, F11/F12 are never hijacked, Delete only active while menu open.
        assert_eq!(route_key(KbmMode::Foxhound, VK_F2, false, false, false, false), KeyRoute::Queue(VK_F2));
        assert_eq!(route_key(KbmMode::Foxhound, VK_F2, true, false, false, false), KeyRoute::Queue(VK_F2));
        assert_eq!(route_key(KbmMode::Foxhound, VK_F1, false, false, false, false), KeyRoute::Queue(VK_F1));
        assert_eq!(route_key(KbmMode::Foxhound, 0x7a, false, false, false, false), KeyRoute::Ignore);
        assert_eq!(route_key(KbmMode::Foxhound, 0x7b, false, false, false, false), KeyRoute::Ignore);
        assert_eq!(route_key(KbmMode::Foxhound, VK_DELETE, false, false, false, false), KeyRoute::Ignore);
        assert_eq!(route_key(KbmMode::Foxhound, VK_DELETE, true, false, false, false), KeyRoute::Queue(VK_DELETE));

        // KBM_MODES (VICTORY_KBM_MODES=1): all mapper keys keep today's exact behaviour.
        assert_eq!(route_key(KbmMode::Modes, 0x7a, false, false, false, false), KeyRoute::ToggleCapture(true));
        assert_eq!(route_key(KbmMode::Modes, 0x7a, false, false, false, true), KeyRoute::ToggleCapture(false));
        assert_eq!(route_key(KbmMode::Modes, 0x7b, false, false, false, true), KeyRoute::ToggleCapture(false));
        assert_eq!(route_key(KbmMode::Modes, 0x7a, true, false, false, false), KeyRoute::Ignore);
        assert_eq!(route_key(KbmMode::Modes, VK_F1, false, false, false, false), KeyRoute::SelectProfile(Profile::OnFoot));
        assert_eq!(route_key(KbmMode::Modes, VK_F1, false, false, true, false), KeyRoute::Queue(VK_F1));
        assert_eq!(route_key(KbmMode::Modes, VK_F1, true, false, false, false), KeyRoute::Queue(VK_F1));
        assert_eq!(route_key(KbmMode::Modes, VK_F2, false, false, false, false), KeyRoute::SelectProfile(Profile::Driving));
        assert_eq!(route_key(KbmMode::Modes, VK_F2, true, false, false, false), KeyRoute::Ignore);
        assert_eq!(route_key(KbmMode::Modes, VK_F2, false, true, false, false), KeyRoute::Queue(VK_F2));
        assert_eq!(route_key(KbmMode::Modes, VK_F2, true, true, false, false), KeyRoute::Queue(VK_F2));
        assert_eq!(route_key(KbmMode::Modes, VK_DELETE, true, false, false, false), KeyRoute::Ignore);
    }

    #[test]
    fn foxhound_f2_menu_opens_edits_clears_resets_and_closes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("controls.txt");
        std::fs::write(&path, crate::foxhound::Controls::default().text()).unwrap();
        let open_fox = || {
            let mut b = binds::Binds::read(path.clone())?;
            b.fox = Some(crate::foxhound::Controls::parse(&std::fs::read_to_string(&path).ok()?));
            Some(b)
        };
        let mut menu = Menu {
            values: ITEMS.iter().map(|_| String::new()).collect(),
            started: ITEMS.iter().map(|_| String::new()).collect(),
            at: 0,
            note: String::new(),
            changed: false,
            vfg_supported: false,
            vfg_shown: 1,
            painted: None,
            buffers: None,
            failed: false,
            imports: Vec::new(),
            import_at: 0,
            picking: false,
            binds: None,
            binds_direct: false,
            mapper_menu: None,
        };
        let mut open = false;

        // Other mode: F2 does nothing.
        menu.handle_key(KbmMode::Other, VK_F2, &mut open, open_fox);
        assert!(!open && menu.binds.is_none());

        // FoxHound mode: F2 opens FoxHound controls directly.
        menu.handle_key(KbmMode::Foxhound, VK_F2, &mut open, open_fox);
        assert!(open && menu.binds.is_some() && menu.binds_direct);

        // Down to MOUSE SENSITIVITY (row 1), Right bumps 1.00 -> 1.05 and saves.
        menu.handle_key(KbmMode::Foxhound, VK_DOWN, &mut open, open_fox);
        menu.handle_key(KbmMode::Foxhound, VK_RIGHT, &mut open, open_fox);
        assert_eq!(menu.note, "SAVED. ON NOW");
        let saved = crate::foxhound::Controls::parse(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(saved.sensitivity, 1.05);

        // Jump to A slot 1 (6 mouse options + 2*2 = row 10): Enter starts listening.
        menu.binds.as_mut().unwrap().at = 10;
        menu.handle_key(KbmMode::Foxhound, VK_RETURN, &mut open, open_fox);
        assert!(menu.binds.as_ref().unwrap().waiting.is_some());
        assert_eq!(menu.note, "PRESS A KEY OR MOUSE BUTTON (ESC CANCELS)");

        // F2 while listening is refused without closing or binding.
        menu.handle_key(KbmMode::Foxhound, VK_F2, &mut open, open_fox);
        assert!(open && menu.binds.as_ref().unwrap().waiting.is_some());
        assert_eq!(menu.note, "F1 AND F2 OPEN THE MENUS");

        // Esc while listening cancels without overwriting A slot 1 (0x0D).
        menu.handle_key(KbmMode::Foxhound, VK_ESCAPE, &mut open, open_fox);
        assert!(open && menu.binds.as_ref().unwrap().waiting.is_none());
        assert_eq!(menu.note, "CANCELLED");
        assert_eq!(crate::foxhound::Controls::parse(&std::fs::read_to_string(&path).unwrap()).keys[2][0], 0x0D);

        // Delete clears the highlighted key slot immediately.
        menu.handle_key(KbmMode::Foxhound, VK_DELETE, &mut open, open_fox);
        assert_eq!(menu.note, "CLEARED. SAVED");
        assert_eq!(crate::foxhound::Controls::parse(&std::fs::read_to_string(&path).unwrap()).keys[2][0], 0);

        // Reset to defaults (row 54 = 6 options + 48 keys) restores sensitivity and A slot 1.
        menu.binds.as_mut().unwrap().at = 54;
        menu.handle_key(KbmMode::Foxhound, VK_RETURN, &mut open, open_fox);
        assert_eq!(menu.note, "RESET TO FOXHOUND DEFAULTS. SAVED");
        let reset = crate::foxhound::Controls::parse(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(reset, crate::foxhound::Controls::default());

        // F2 closes FoxHound controls back to the game.
        menu.handle_key(KbmMode::Foxhound, VK_F2, &mut open, open_fox);
        assert!(!open && menu.binds.is_none() && !menu.binds_direct);

        // Direct F2 open -> Esc closes straight back to the game.
        menu.handle_key(KbmMode::Foxhound, VK_F2, &mut open, open_fox);
        assert!(open && menu.binds_direct);
        menu.handle_key(KbmMode::Foxhound, VK_ESCAPE, &mut open, open_fox);
        assert!(!open && menu.binds.is_none());

        // Direct F2 open -> CLOSE row (row 55) + Enter closes straight back to the game.
        menu.handle_key(KbmMode::Foxhound, VK_F2, &mut open, open_fox);
        menu.binds.as_mut().unwrap().at = 55;
        menu.handle_key(KbmMode::Foxhound, VK_RETURN, &mut open, open_fox);
        assert!(!open && menu.binds.is_none());

        // F1 settings -> F2 switches to FoxHound controls (non-direct) -> Esc returns to F1 settings.
        menu.handle_key(KbmMode::Foxhound, VK_F1, &mut open, open_fox);
        assert!(open && menu.binds.is_none());
        menu.handle_key(KbmMode::Foxhound, VK_F2, &mut open, open_fox);
        assert!(open && menu.binds.is_some() && !menu.binds_direct);
        menu.handle_key(KbmMode::Foxhound, VK_ESCAPE, &mut open, open_fox);
        assert!(open && menu.binds.is_none());
    }

    #[test]
    fn foxhound_f2_menu_lines_fit_and_have_valid_glyphs() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("controls.txt");
        std::fs::write(&path, crate::foxhound::Controls::default().text()).unwrap();
        let mut b = binds::Binds::read(path).unwrap();
        b.fox = Some(crate::foxhound::Controls::default());
        let mut menu = Menu {
            values: ITEMS.iter().map(|_| String::new()).collect(),
            started: ITEMS.iter().map(|_| String::new()).collect(),
            at: ITEMS.iter().position(|i| i.var == "VICTORY_MNK").unwrap(),
            note: String::new(),
            changed: false,
            vfg_supported: false,
            vfg_shown: 1,
            painted: None,
            buffers: None,
            failed: false,
            imports: Vec::new(),
            import_at: 0,
            picking: false,
            binds: None,
            binds_direct: false,
            mapper_menu: None,
        };
        // F1 settings shows ABOUT_FOXHOUND when MOUSE AND KEYBOARD = FOXHOUND.
        menu.values[menu.at] = "foxhound".to_owned();
        let lines = menu.lines();
        assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_FOXHOUND);
        for line in ABOUT_FOXHOUND {
            assert!(line.len() <= COLUMNS as usize, "{line}");
            assert!(line.bytes().all(|c| glyph(c.to_ascii_uppercase()) != glyph(b'#')), "{line}");
        }

        // Every row of FoxHound's F2 controls menu fits and uses only valid font glyphs.
        let total = b.rows();
        menu.binds = Some(b);
        for direct in [true, false] {
            menu.binds_direct = direct;
            for at in 0..=total {
                menu.binds.as_mut().unwrap().at = at;
                let lines = menu.lines();
                assert_eq!(lines.len(), LINES as usize);
                assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_FOX_CONTROLS);
                assert!(lines.iter().any(|l| l.starts_with('>')));
                for line in &lines {
                    assert!(line.len() <= COLUMNS as usize, "{line}");
                    for c in line.bytes() {
                        assert_ne!(glyph(c.to_ascii_uppercase()), glyph(b'#'), "{line}: {}", c as char);
                    }
                }
            }
        }
        // Listening state + every note string fits and has valid glyphs.
        menu.binds.as_mut().unwrap().at = 6;
        menu.binds.as_mut().unwrap().waiting = Some([false; 256]);
        let waiting_lines = menu.lines();
        assert!(waiting_lines.iter().any(|l| l.contains("PRESS A KEY...")));
        for note in [
            "PRESS A KEY OR MOUSE BUTTON (ESC CANCELS)",
            "F1 AND F2 OPEN THE MENUS",
            "CANCELLED",
            "CLEARED. SAVED",
            "RESET TO FOXHOUND DEFAULTS. SAVED",
            "COULD NOT READ CONTROLS FILE",
            "MOUSE LEFT ALSO: RIGHT TRIGGER (RT)",
            "SAVED AT ONCE (CONTROLS.TXT)",
        ] {
            assert!(note.len() <= COLUMNS as usize, "{note}");
            assert!(note.bytes().all(|c| glyph(c.to_ascii_uppercase()) != glyph(b'#')), "{note}");
        }
    }

    #[test]
    fn vfg_option_is_gated_by_gpu_and_driver_support() {
        for line in ABOUT_NO_VFG {
            assert!(line.len() <= COLUMNS as usize, "{line}");
            assert!(line.bytes().all(|c| glyph(c) != glyph(b'#')), "{line}");
        }
        let fg_type = ITEMS.iter().position(|i| i.var == FG_TYPE).expect("FG_TYPE in menu");
        let vfg_q = ITEMS.iter().position(|i| i.var == VFG_QUALITY).expect("VFG_QUALITY in menu");

        // Unsupported GPU/driver: cycling forward or backward never selects "vfg", and quality stays hidden.
        let mut menu = Menu { values: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(), started: Vec::new(), at: fg_type, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: fg_type, picking: false, binds: None, binds_direct: false, mapper_menu: None };
        menu.started = menu.values.clone();
        assert_eq!(menu.values[fg_type], "auto");
        assert!(menu.hidden(vfg_q));
        let mut seen = Vec::new();
        for _ in 0..6 {
            menu.change(fg_type, 1);
            seen.push(menu.values[fg_type].clone());
            assert!(menu.hidden(vfg_q));
        }
        assert_eq!(seen, ["dlss", "fsr", "auto", "dlss", "fsr", "auto"]);
        menu.change(fg_type, -1);
        assert_eq!(menu.values[fg_type], "fsr");

        // Supported GPU/driver: "vfg" is offered, quality row appears only when "vfg" is chosen.
        menu.vfg_supported = true;
        menu.values[fg_type] = "auto".to_owned();
        assert!(menu.hidden(vfg_q));
        let mut seen = Vec::new();
        for _ in 0..4 {
            menu.change(fg_type, 1);
            seen.push(menu.values[fg_type].clone());
            assert_eq!(menu.hidden(vfg_q), menu.values[fg_type] != "vfg");
        }
        assert_eq!(seen, ["dlss", "fsr", "vfg", "auto"]);
        menu.change(fg_type, -1);
        assert_eq!(menu.values[fg_type], "vfg");
        assert!(!menu.hidden(vfg_q));
    }

    #[test]
    fn mapper_menu_key_routing_never_clashes_with_f1_f2_f3_or_alt_f4() {
        // F1 always opens game settings.
        assert_eq!(route_mapper_menu_key(VK_F1, false, false, false), Some(VK_F1));
        assert_eq!(route_mapper_menu_key(VK_F1, false, true, false), Some(VK_F1));
        // Plain F2 is reserved for FoxHound (not stolen in mapper mode).
        assert_eq!(route_mapper_menu_key(0x71, false, false, false), None);
        // Shift+F2 opens the mapper control menu (routed to VK_F4).
        assert_eq!(route_mapper_menu_key(0x71, true, false, false), Some(VK_F4));
        // Plain F4 opens the mapper control menu; Alt+F4 is never intercepted.
        assert_eq!(route_mapper_menu_key(VK_F4, false, false, false), Some(VK_F4));
        assert_eq!(route_mapper_menu_key(VK_F4, false, false, true), None);
        assert_eq!(route_mapper_menu_key(VK_F4, true, false, false), None);
        // F3 (stats panel) and F11/F12 (capture/panic handled by Mapper) pass through untouched.
        assert_eq!(route_mapper_menu_key(0x72, false, false, false), None);
        assert_eq!(route_mapper_menu_key(0x7a, false, false, false), None);
        assert_eq!(route_mapper_menu_key(0x7b, false, false, false), None);
        // Navigation keys pass through cleanly.
        for nav in [VK_UP, VK_DOWN, VK_LEFT, VK_RIGHT, VK_RETURN, VK_ESCAPE] {
            assert_eq!(route_mapper_menu_key(nav, false, false, false), Some(nav));
        }
    }

    #[test]
    fn mapper_option_and_menu_glyphs_all_render() {
        let mnk = ITEMS.iter().position(|i| i.var == "VICTORY_MNK").expect("VICTORY_MNK item");
        assert!(ITEMS[mnk].values.contains(&("mapper", "MAPPER")));
        let mut menu = Menu {
            values: ITEMS.iter().map(|_| String::new()).collect(),
            started: ITEMS.iter().map(|_| String::new()).collect(),
            at: mnk,
            note: String::new(),
            changed: false,
            vfg_supported: false,
            vfg_shown: 1,
            painted: None,
            buffers: None,
            failed: false,
            imports: Vec::new(),
            import_at: 0,
            picking: false,
            binds: None,
            binds_direct: false,
            mapper_menu: None,
        };
        menu.values[mnk] = "mapper".to_owned();
        let lines = menu.lines();
        assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_MAPPER);
        for line in &lines {
            assert!(line.len() <= COLUMNS as usize, "{line}");
            for c in line.bytes() {
                assert_ne!(glyph(c.to_ascii_uppercase()), glyph(b'#'), "{line}: {}", c as char);
            }
        }
        // Also verify every screen of MapperMenu renders strictly supported glyphs.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mapper-controls.ini");
        std::fs::write(&path, crate::mapper::config::DEFAULTS).unwrap();
        let mut mm = crate::mapper::menu_ui::MapperMenu::from_text_for_test(
            path,
            crate::mapper::config::DEFAULTS.to_owned(),
        );
        let verify = |ls: &[String]| {
            assert_eq!(ls.len(), LINES as usize);
            for line in ls {
                assert!(line.len() <= COLUMNS as usize, "{line}");
                for c in line.bytes() {
                    assert_ne!(glyph(c.to_ascii_uppercase()), glyph(b'#'), "{line}: {}", c as char);
                }
            }
        };
        verify(&mm.lines());
        for row in 2..=7 {
            let mut m = crate::mapper::menu_ui::MapperMenu::from_text_for_test(
                dir.path().join("mapper-controls.ini"),
                crate::mapper::config::DEFAULTS.to_owned(),
            );
            for _ in 0..row {
                m.on_key(VK_DOWN);
            }
            m.on_key(VK_RETURN);
            verify(&m.lines());
        }
        let _ = mm.on_key(VK_ESCAPE);
    }
}
