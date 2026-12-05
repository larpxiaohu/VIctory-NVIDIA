//! The F1 settings menu. F1 shows and hides it while our window has the
//! focus; Up/Down (or gamepad D-pad Up/Down) pick a setting, Left/Right
//! (or D-pad Left/Right) change it, Enter (or gamepad A) runs the line
//! picked (save and restart, exit game, preload shaders, reset,
//! export/import save, close), Esc (or gamepad B) cancels a prompt or
//! closes. Preloading saves, ends this run and has the launcher make every
//! shader before the title starts again (`VICTORY_PRELOAD=1`, `victory
//! preload`); it asks for a second Enter first. Exit game asks for a second
//! Enter/A and then posts `WM_SYSCOMMAND(SC_CLOSE)` to the game window so
//! the title suspends, saves, and flushes `host-pipelines.bin` cleanly
//! without restarting. While it is shown the title sees no keyboard
//! (`crate::SETTINGS_MENU_OPEN`, read by the input module) and gamepad
//! navigation buttons (`D-pad`/`A`/`B`) drive the menu instead of the title.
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

use super::font::glyph;
use super::{Host, HostList, transition};

const COLUMNS: u32 = 60;
/// Lines of the box: a title, a sub-header/help line, a status/blank line, the
/// settings shown, a divider, what the line picked does (`ABOUT`, else blank),
/// a note and the keybind footer bar.
const ROWS: usize = 20;
#[cfg(test)]
const LINES: u32 = ROWS as u32 + 9;
/// The action indices after `ITEMS` (`ACTIONS`).
const RESTART_ACTION: usize = 0;
/// The clean-exit action (two-press confirm -> `WM_SYSCOMMAND(SC_CLOSE)`), and what is said of it.
const EXIT: usize = 1;
/// The action that preloads shaders, and what is said of it while it is picked.
const PRELOAD: usize = 2;
const RESET_ACTION: usize = 3;
const ABOUT_EXIT: [&str; 3] = [
    "CLOSES THE GAME CLEANLY WITHOUT RESTARTING.",
    "FLUSHES SAVES AND THE PIPELINE CACHE BEFORE EXIT.",
    "PRESS ENTER OR A TWICE TO EXIT TO DESKTOP.",
];
/// The row text and note after the first Enter/A on EXIT GAME: the second press closes cleanly.
const CONFIRM_EXIT_ROW: &str = "CONFIRM EXIT GAME? (ENTER / A)";
const CONFIRM_EXIT: &str = "CONFIRM EXIT GAME? PRESS ENTER OR A AGAIN";
const EXITING_NOTE: &str = "EXITING GAME...";
const EXIT_FAILED_NOTE: &str = "COULD NOT FIND GAME WINDOW TO CLOSE";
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
const PICK_TITLE: &str = "XIAOHU  //  IMPORT SAVE                     ESC BACK";
const PICK_HELP: &str = "UP/DOWN PICK   ENTER TWICE IMPORTS SAVE";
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

/// Opt-in hardware DXR 1.1 ray tracing (`VICTORY_HW_RT=1`), off by default.
const HW_RT: &str = "VICTORY_HW_RT";
const ABOUT_HW_RT: [&str; 3] = [
    "HARDWARE DXR 1.1 RAY TRACING (OPT-IN, OFF BY DEFAULT).",
    "REQUIRES A DXR 1.1 GPU. FIRST START REBUILDS RT SHADERS.",
    "RESTART TO APPLY. TURN OFF IF STABLE NON-RT IS PREFERRED.",
];
/// PlayStation button prompts (`VICTORY_DS5_ICONS`) and DualSense adaptive triggers (`VICTORY_DS5_TRIGGERS`).
const DS5_ICONS: &str = "VICTORY_DS5_ICONS";
const ABOUT_DS5_ICONS: [&str; 3] = [
    "PLAYSTATION BUTTON PROMPTS INSTEAD OF XBOX ONES.",
    "ON: ALWAYS SHOW PS ICONS. AUTO: WHEN A PS PAD IS PLUGGED.",
    "RESTART TO APPLY. DRAWN IN MEMORY, NO GAME FILES CHANGED.",
];
const DS5_TRIGGERS: &str = "VICTORY_DS5_TRIGGERS";
const ABOUT_DS5_TRIGGERS: [&str; 3] = [
    "PS5 DUALSENSE ADAPTIVE TRIGGERS OVER USB OR BLUETOOTH.",
    "ON: GAME EFFECTS AND TRIGGER RUMBLE. TEST/DEMO: FIXED.",
    "RESTART TO APPLY. OFF ON EXIT. XBOX AND DS4 UNCHANGED.",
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
/// Compact bottom keybind footer bar of the Xiaohu F1 overlay.
const FOOTER: &str = "UP/DN MOVE   L/R CHANGE   ENTER APPLY   F1 CLOSE";
const UPLOADS: usize = 4;

/// A setting: the variable, its name in the menu, the values it takes
/// (`""`: not set, the build's own default), and whether a change applies at once.
struct Item {
    var: &'static str,
    label: &'static str,
    values: &'static [(&'static str, &'static str)],
    live: bool,
}

const UNSET_ON: &[(&str, &str)] = &[("", "OFF"), ("1", "ON")];

/// Player-facing F1 menu settings (16 visible rows normally; 17 when NVIDIA VFG is active).
/// Low-level developer/debug switches remain supported via `VICTORY_*` env vars and
/// `victory-settings.txt` (preserved verbatim by [`Menu::save`]), without cluttering the F1 UI.
/// The first value of each is what the launcher starts with.
/// Grouped into logical sections (`section_before`) for clean visual hierarchy.
#[rustfmt::skip]
const ITEMS: &[Item] = &[
    // Visual / Upscaling
    Item { var: "VICTORY_MENU_DLSS", label: "DLSS", values: &[("quality", "QUALITY"), ("balanced", "BALANCED"), ("performance", "PERFORMANCE"), ("ultraperformance", "ULTRA PERFORMANCE"), ("dlaa", "DLAA (NATIVE)"), ("off", "OFF")], live: false },
    Item { var: "VICTORY_DLSS_PRESET", label: "DLSS MODEL", values: &[("", "DEFAULT"), ("k", "K"), ("j", "J"), ("m", "M"), ("l", "L")], live: false },
    Item { var: "VICTORY_MENU_CONSOLE", label: "CONSOLE", values: &[("series-x", "SERIES X"), ("series-s", "SERIES S (FASTER)")], live: false },
    Item { var: X_RES, label: "SERIES X PICTURE", values: &[("1440", "2560X1440"), ("1080to1440", "1080P TO 1440P"), ("4k", "3840X2160")], live: false },
    // In place of SERIES X PICTURE when CONSOLE is Series S.
    Item { var: S_RES, label: "SERIES S PICTURE", values: &[("720", "1280X720 (THE GAME)"), ("626", "1113X626"), ("540", "960X540"), ("360", "640X360 (FASTEST)")], live: false },
    Item { var: HW_RT, label: "RAY TRACING (HW DXR)", values: UNSET_ON, live: false },

    // Frame Gen / Performance
    Item { var: "VICTORY_MENU_FRAMEGEN", label: "FRAME GENERATION", values: &[("0", "OFF"), ("2", "2X"), ("3", "3X"), ("4", "4X"), ("5", "5X"), ("6", "6X (MOST)")], live: false },
    // DLSS Frame Generation where it runs (RTX 40 and later), else AMD's FSR 3 (2X only),
    // or optional NVIDIA VFG (shown only where GPU/driver supports NVIDIA RTX + CUDA 12).
    Item { var: FG_TYPE, label: "FRAME GEN TYPE", values: &[("auto", "AUTO"), ("dlss", "DLSS"), ("fsr", "FSR 3 (OLDER CARDS)"), ("vfg", "NVIDIA VFG")], live: false },
    Item { var: VFG_QUALITY, label: "NVIDIA VFG QUALITY", values: &[("1", "MEDIUM"), ("0", "LOW (FASTEST)"), ("2", "HIGH (HEAVIEST)"), ("3", "HIGH / MEDIUM (3X+)"), ("4", "HIGH / LOW (3X+)"), ("5", "MEDIUM / LOW (3X+)")], live: true },
    Item { var: "VICTORY_MENU_FPS", label: "FRAME RATE CAP", values: &[("1000", "NONE"), ("120", "120"), ("60", "60"), ("30", "30 (THE GAME)")], live: false },
    // v1.9.6: 60 shown with frame generation, paced by NVIDIA's Reflex limiter, no tearing (streamline.rs, host.rs).
    Item { var: "VICTORY_REFLEX_FPS", label: "SMOOTH 60 (FRAME GEN)", values: &[("", "OFF"), ("60", "ON")], live: false },
    // Display / Overlays
    Item { var: "VICTORY_FULLSCREEN", label: "FULLSCREEN (NO BORDER)", values: UNSET_ON, live: false },
    Item { var: "VICTORY_FPS_LINE", label: "FPS AT THE TOP", values: &[("1", "ON"), ("0", "OFF")], live: true },
    Item { var: "VICTORY_PANEL", label: "STATS PANEL (F3)", values: &[("0", "OFF"), ("1", "ON")], live: true },

    // Controls / Input (keys and sensitivity in bindings.ini / controls.txt / mapper-controls.ini).
    Item { var: "VICTORY_MNK", label: "MOUSE AND KEYBOARD", values: &[("", "OFF"), ("1", "ON"), ("foxhound", "FOXHOUND"), ("mapper", "MAPPER")], live: false },
    Item { var: BINDS, label: "KEY BINDINGS", values: &[("", "ENTER OPENS")], live: false },
    Item { var: DS5_ICONS, label: "DUALSENSE BUTTON ICONS", values: &[("", "OFF"), ("1", "ON"), ("auto", "AUTO")], live: false },
    Item { var: DS5_TRIGGERS, label: "DUALSENSE ADAPTIVE TRIGGERS", values: &[("", "OFF"), ("1", "ON"), ("2", "TEST (FIXED)"), ("3", "DEMO (PRESETS)")], live: false },
];

/// Section header shown directly above `row` in the F1 settings list.
fn section_before(row: usize) -> Option<&'static str> {
    if row == ITEMS.len() {
        return Some("ACTIONS");
    }
    match ITEMS.get(row)?.var {
        "VICTORY_MENU_DLSS" => Some("VISUAL / UPSCALING"),
        "VICTORY_MENU_FRAMEGEN" => Some("FRAME GEN / PERFORMANCE"),
        "VICTORY_FULLSCREEN" => Some("DISPLAY / OVERLAYS"),
        "VICTORY_MNK" => Some("CONTROLS / INPUT"),
        _ => None,
    }
}
/// The lines after the settings.
const ACTIONS: [&str; 7] = [
    "SAVE AND RESTART NOW",
    "EXIT GAME",
    "PRELOAD SHADERS (RESTARTS THE GAME)",
    "RESET ALL TO PLAY DEFAULTS",
    "EXPORT SAVE (TO SAVES IN THE GAME FOLDER)",
    "IMPORT SAVE (PICK FROM SAVES)",
    "CLOSE",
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
const BINDS_TITLE: &str = "XIAOHU  //  KEY BINDINGS                    ESC BACK";
const BINDS_HELP: &str = "UP/DOWN PICK  ENTER, THEN A KEY OR MOUSE BUTTON";
const BINDS_BACK: &str = "BACK TO THE SETTINGS";
const BINDS_OFF: &str = "TURN ON MOUSE AND KEYBOARD AND RESTART FIRST";
const ABOUT_BINDS: [&str; 3] = [
    "THE KEY OR MOUSE BUTTON PRESSED REPLACES THE LINE KEYS.",
    "ESC CANCELS. LEFT/RIGHT CHANGES THE SENSITIVITY.",
    "SAVED TO BINDINGS.INI AND USED AT ONCE.",
];
/// FoxHound's F2 controls menu (ported from readmet3xt-lab/foxhound 95031b8, 80a880a).
const FOX_TITLE_F2: &str = "XIAOHU  //  FOXHOUND CONTROLS           F2/ESC CLOSE";
const FOX_TITLE_F1: &str = "XIAOHU  //  FOXHOUND CONTROLS               ESC BACK";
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
    if var == HW_RT && value == "0" {
        return String::new();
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
                 try {{ $null = (New-Object -ComObject WScript.Shell).Popup($why + ' Details: ' + $f, 0, 'Xiaohu', 4112) }} \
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

/// Gamepad navigation buttons forwarded to the F1 menu while it is open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuPadButton {
    Up,
    Down,
    Left,
    Right,
    Confirm,
    Back,
}

fn pad_button_vk(button: MenuPadButton) -> u16 {
    match button {
        MenuPadButton::Up => VK_UP,
        MenuPadButton::Down => VK_DOWN,
        MenuPadButton::Left => VK_LEFT,
        MenuPadButton::Right => VK_RIGHT,
        MenuPadButton::Confirm => VK_RETURN,
        MenuPadButton::Back => VK_ESCAPE,
    }
}

/// Queues a gamepad navigation press for the F1 menu (only while the menu is open).
pub fn push_pad_button(button: MenuPadButton) {
    if !crate::SETTINGS_MENU_OPEN.load(Ordering::Relaxed) {
        return;
    }
    keys().lock().unwrap_or_else(|e| e.into_inner()).push(pad_button_vk(button));
}

/// Requests a clean shutdown of the game window by posting `WM_SYSCOMMAND(SC_CLOSE)` to the
/// title window. `victory_hle::modules::lifecycle::window_proc` intercepts `SC_CLOSE` and runs
/// `end_title("window closed")`, which suspends the title (flushing game saves), stops pad
/// rumble, saves `host-pipelines.bin`, and ends the process cleanly without launching a restart.
fn request_clean_exit() -> bool {
    let Some(hwnd) = super::title_window() else {
        tracing::warn!("settings menu: no game window found for clean exit");
        return false;
    };
    post_clean_close(hwnd.0)
}

fn post_clean_close(hwnd: windows_sys::Win32::Foundation::HWND) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging::{PostMessageW, SC_CLOSE, WM_SYSCOMMAND};
    if hwnd.is_null() {
        return false;
    }
    // SAFETY: `hwnd` is the game's top-level window; `PostMessageW` is non-blocking so it never
    // deadlocks the presenting thread against the window thread's message pump.
    let posted = unsafe { PostMessageW(hwnd, WM_SYSCOMMAND, SC_CLOSE as usize, 0) } != 0;
    if posted {
        tracing::info!(
            hwnd = format_args!("{:#x}", hwnd as usize),
            "settings menu: clean exit requested (WM_SYSCOMMAND SC_CLOSE)"
        );
    } else {
        tracing::warn!(
            hwnd = format_args!("{:#x}", hwnd as usize),
            error = %std::io::Error::last_os_error(),
            "settings menu: PostMessageW(SC_CLOSE) failed"
        );
    }
    posted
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

/// Base logical dimensions of the modern Xiaohu F1 glass overlay (`scale = 1` -> 720p,
/// `scale = 2` -> 1080p/1440p at 1152x816, `scale = 4` -> 4K at 2304x1632).
const BASE_W: u32 = 576;
const BASE_H: u32 = 408;
/// Base height of the 1-line corner FPS strip (`scale = 2` -> 28 px; pitch 4608 * 28 = 126 KiB <= 128 KiB).
const STRIP_BASE_H: u32 = 14;

/// The box's size in pixels.
const fn size(scale: u32) -> (u32, u32) {
    (BASE_W * scale, BASE_H * scale)
}

/// Height in pixels of the 1-line corner FPS strip at `scale`.
const fn strip_height(scale: u32) -> u32 {
    STRIP_BASE_H * scale
}

/// Opt-in fast corner FPS-strip upload (`VICTORY_MENU_FAST_STRIP=1`): when the F1
/// menu is closed and only the 1-line FPS counter updates once a second, rasterize
/// and copy only the top FPS-strip rows (`126 KiB` at 1080p/1440p) instead of the
/// entire full-menu bitmap (`~3.59 MiB`). Off when unset (exact baseline).
fn fast_strip_from_env(val: Option<&std::ffi::OsStr>) -> bool {
    val.is_some_and(|v| v == "1")
}

fn fast_strip_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| fast_strip_from_env(std::env::var_os("VICTORY_MENU_FAST_STRIP").as_deref()))
}

/// Pixel rows to rasterize and upload for a frame: only the top corner FPS strip
/// when the menu is closed (`strip_only`) and `VICTORY_MENU_FAST_STRIP=1`, else
/// the full menu box height.
const fn upload_rows(scale: u32, strip_only: bool, fast_strip: bool) -> u32 {
    if strip_only && fast_strip {
        strip_height(scale)
    } else {
        size(scale).1
    }
}

/// Cached anti-aliased TrueType glyph atlas built ONCE per UI scale via Windows GDI
/// (`gdi32.dll`, `"Segoe UI"` / `"Segoe UI Semibold"`). Falls back transparently to the
/// 5x7 dot font if GDI ever fails, with zero external crates and zero per-frame allocations.
mod gdi_font {
    use std::ffi::c_void;
    use std::sync::{Mutex, OnceLock};

    use super::super::font::glyph as fallback_glyph;

    const FIRST_CH: usize = 32;
    const LAST_CH: usize = 126;
    const GLYPH_COUNT: usize = LAST_CH - FIRST_CH + 1;
    const GGO_GRAY8_BITMAP: u32 = 6;
    const GDI_ERROR: u32 = 0xFFFF_FFFF;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct GlyphMetrics {
        black_box_x: u32,
        black_box_y: u32,
        glyph_origin: Point,
        cell_inc_x: i16,
        cell_inc_y: i16,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Fixed {
        fract: u16,
        value: i16,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Mat2 {
        e_m11: Fixed,
        e_m12: Fixed,
        e_m21: Fixed,
        e_m22: Fixed,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct TextMetricW {
        tm_height: i32,
        tm_ascent: i32,
        tm_descent: i32,
        tm_internal_leading: i32,
        tm_external_leading: i32,
        tm_ave_char_width: i32,
        tm_max_char_width: i32,
        tm_weight: i32,
        tm_overhang: i32,
        tm_digitized_aspect_x: i32,
        tm_digitized_aspect_y: i32,
        tm_first_char: u16,
        tm_last_char: u16,
        tm_default_char: u16,
        tm_break_char: u16,
        tm_italic: u8,
        tm_underlined: u8,
        tm_struck_out: u8,
        tm_pitch_and_family: u8,
        tm_char_set: u8,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct KerningPair {
        first: u16,
        second: u16,
        kern_amount: i32,
    }

    const _: () = assert!(std::mem::size_of::<GlyphMetrics>() == 20);
    const _: () = assert!(std::mem::size_of::<Mat2>() == 16);
    const _: () = assert!(std::mem::size_of::<TextMetricW>() == 60);
    const _: () = assert!(std::mem::size_of::<KerningPair>() == 8);

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn CreateCompatibleDC(hdc: *mut c_void) -> *mut c_void;
        fn DeleteDC(hdc: *mut c_void) -> i32;
        fn SelectObject(hdc: *mut c_void, h: *mut c_void) -> *mut c_void;
        fn DeleteObject(ho: *mut c_void) -> i32;
        fn CreateFontW(
            height: i32,
            width: i32,
            escapement: i32,
            orientation: i32,
            weight: i32,
            italic: u32,
            underline: u32,
            strikeout: u32,
            charset: u32,
            out_precision: u32,
            clip_precision: u32,
            quality: u32,
            pitch_and_family: u32,
            face_name: *const u16,
        ) -> *mut c_void;
        fn GetTextMetricsW(hdc: *mut c_void, lptm: *mut TextMetricW) -> i32;
        fn GetGlyphOutlineW(
            hdc: *mut c_void,
            u_char: u32,
            fu_format: u32,
            lpgm: *mut GlyphMetrics,
            cj_buffer: u32,
            pv_buffer: *mut c_void,
            lpmat2: *const Mat2,
        ) -> u32;
        fn GetKerningPairsW(hdc: *mut c_void, n_pairs: u32, lp_kern_pair: *mut KerningPair) -> u32;
    }

    #[derive(Clone)]
    pub(super) struct CachedGlyph {
        pub(super) width: u32,
        pub(super) height: u32,
        pub(super) origin_x: i32,
        pub(super) origin_y: i32,
        pub(super) advance: i32,
        /// Packed `width * height` 8-bit anti-aliased alpha coverage (`0..=255`).
        pub(super) alpha: Vec<u8>,
    }

    impl CachedGlyph {
        fn empty(advance: i32) -> Self {
            Self { width: 0, height: 0, origin_x: 0, origin_y: 0, advance, alpha: Vec::new() }
        }
    }

    pub(super) struct FontFace {
        pub(super) cap_height: i32,
        #[cfg(test)]
        pub(super) gdi_loaded: bool,
        glyphs: Vec<CachedGlyph>,
        kerning: Vec<(u16, i16)>,
    }

    /// Gamma-aware light-on-dark alpha lift LUT so anti-aliased Segoe UI strokes stay
    /// crisp and weight-accurate on deep obsidian glass.
    fn text_gamma_lut() -> &'static [u8; 256] {
        static LUT: OnceLock<[u8; 256]> = OnceLock::new();
        LUT.get_or_init(|| {
            let mut lut = [0u8; 256];
            for (i, slot) in lut.iter_mut().enumerate() {
                let t = i as f32 / 255.0;
                *slot = (t.powf(0.88) * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            lut[0] = 0;
            lut[255] = 255;
            lut
        })
    }

    impl FontFace {
        fn load(family: &str, px_height: i32, weight: i32) -> Self {
            Self::try_load_gdi(family, px_height, weight).unwrap_or_else(|| Self::fallback(px_height))
        }

        fn try_load_gdi(family: &str, px_height: i32, weight: i32) -> Option<Self> {
            let face_wide: Vec<u16> = family.encode_utf16().chain(Some(0)).collect();
            let lut = text_gamma_lut();
            // SAFETY: pure Windows GDI offscreen memory DC + font outline queries; all handles freed below.
            unsafe {
                let hdc = CreateCompatibleDC(std::ptr::null_mut());
                if hdc.is_null() {
                    return None;
                }
                let hfont = CreateFontW(
                    -px_height.max(8),
                    0,
                    0,
                    0,
                    weight,
                    0,
                    0,
                    0,
                    1, // DEFAULT_CHARSET
                    4, // OUT_TT_PRECIS
                    0, // CLIP_DEFAULT_PRECIS
                    4, // ANTIALIASED_QUALITY
                    0, // DEFAULT_PITCH | FF_DONTCARE
                    face_wide.as_ptr(),
                );
                if hfont.is_null() {
                    DeleteDC(hdc);
                    return None;
                }
                let old = SelectObject(hdc, hfont);
                let mut tm: TextMetricW = std::mem::zeroed();
                if GetTextMetricsW(hdc, &mut tm) == 0 {
                    SelectObject(hdc, old);
                    DeleteObject(hfont);
                    DeleteDC(hdc);
                    return None;
                }

                let mat = Mat2 {
                    e_m11: Fixed { fract: 0, value: 1 },
                    e_m12: Fixed { fract: 0, value: 0 },
                    e_m21: Fixed { fract: 0, value: 0 },
                    e_m22: Fixed { fract: 0, value: 1 },
                };
                let mut glyphs = Vec::with_capacity(GLYPH_COUNT);
                let mut scratch = Vec::<u8>::new();
                let mut any_rendered = false;

                for ch in FIRST_CH..=LAST_CH {
                    let mut gm = GlyphMetrics::default();
                    let need = GetGlyphOutlineW(hdc, ch as u32, GGO_GRAY8_BITMAP, &mut gm, 0, std::ptr::null_mut(), &mat);
                    if need == GDI_ERROR {
                        glyphs.push(CachedGlyph::empty((px_height / 2).max(4)));
                        continue;
                    }
                    if need == 0 || gm.black_box_x == 0 || gm.black_box_y == 0 {
                        glyphs.push(CachedGlyph::empty(i32::from(gm.cell_inc_x).max(2)));
                        continue;
                    }
                    scratch.clear();
                    scratch.resize(need as usize, 0);
                    let got = GetGlyphOutlineW(
                        hdc,
                        ch as u32,
                        GGO_GRAY8_BITMAP,
                        &mut gm,
                        need,
                        scratch.as_mut_ptr().cast(),
                        &mat,
                    );
                    if got == GDI_ERROR {
                        glyphs.push(CachedGlyph::empty(i32::from(gm.cell_inc_x).max(2)));
                        continue;
                    }
                    let w = gm.black_box_x as usize;
                    let h = gm.black_box_y as usize;
                    let stride = (w + 3) & !3;
                    let mut alpha = vec![0u8; w * h];
                    for row in 0..h {
                        let src_off = row * stride;
                        let dst_off = row * w;
                        if src_off + w <= scratch.len() {
                            for col in 0..w {
                                let v64 = u32::from(scratch[src_off + col].min(64));
                                let a = ((v64 * 255 + 32) / 64) as usize;
                                alpha[dst_off + col] = lut[a];
                            }
                        }
                    }
                    any_rendered = true;
                    glyphs.push(CachedGlyph {
                        width: gm.black_box_x,
                        height: gm.black_box_y,
                        origin_x: gm.glyph_origin.x,
                        origin_y: gm.glyph_origin.y,
                        advance: i32::from(gm.cell_inc_x),
                        alpha,
                    });
                }

                // Read ASCII kerning pairs once for typographic precision.
                let mut kerning = Vec::new();
                let n_pairs = GetKerningPairsW(hdc, 0, std::ptr::null_mut());
                if n_pairs > 0 && n_pairs < 65_536 {
                    let mut pairs = vec![KerningPair::default(); n_pairs as usize];
                    let got = GetKerningPairsW(hdc, n_pairs, pairs.as_mut_ptr());
                    for kp in &pairs[..got.min(n_pairs) as usize] {
                        if (FIRST_CH as u16..=LAST_CH as u16).contains(&kp.first)
                            && (FIRST_CH as u16..=LAST_CH as u16).contains(&kp.second)
                            && kp.kern_amount != 0
                        {
                            let key = ((kp.first as u8 as u16) << 8) | (kp.second as u8 as u16);
                            kerning.push((key, kp.kern_amount.clamp(-32, 32) as i16));
                        }
                    }
                    kerning.sort_unstable_by_key(|&(k, _)| k);
                    kerning.dedup_by_key(|(k, _)| *k);
                }

                SelectObject(hdc, old);
                DeleteObject(hfont);
                DeleteDC(hdc);

                if !any_rendered {
                    return None;
                }
                let cap_h = glyphs
                    .get(b'H' as usize - FIRST_CH)
                    .map(|g| g.origin_y)
                    .filter(|&h| h > 0)
                    .unwrap_or((tm.tm_ascent - tm.tm_internal_leading).max(px_height * 7 / 10));
                Some(Self {
                    cap_height: cap_h,
                    #[cfg(test)]
                    gdi_loaded: true,
                    glyphs,
                    kerning,
                })
            }
        }

        /// Fallback built from the existing 5x7 dot glyphs if GDI is ever unavailable.
        fn fallback(px_height: i32) -> Self {
            let s = ((px_height + 3) / 9).max(1) as u32;
            let gw = 5 * s;
            let gh = 7 * s;
            let adv = (6 * s) as i32;
            let mut glyphs = Vec::with_capacity(GLYPH_COUNT);
            for ch in FIRST_CH..=LAST_CH {
                if ch == b' ' as usize {
                    glyphs.push(CachedGlyph::empty(adv));
                    continue;
                }
                let bits = fallback_glyph((ch as u8).to_ascii_uppercase());
                let mut alpha = vec![0u8; (gw * gh) as usize];
                for gy in 0..7u32 {
                    let row = bits[gy as usize];
                    for gx in 0..5u32 {
                        if (row >> (4 - gx)) & 1 != 0 {
                            for dy in 0..s {
                                for dx in 0..s {
                                    let px = gx * s + dx;
                                    let py = gy * s + dy;
                                    alpha[(py * gw + px) as usize] = 255;
                                }
                            }
                        }
                    }
                }
                glyphs.push(CachedGlyph {
                    width: gw,
                    height: gh,
                    origin_x: 0,
                    origin_y: gh as i32,
                    advance: adv,
                    alpha,
                });
            }
            Self {
                cap_height: gh as i32,
                #[cfg(test)]
                gdi_loaded: false,
                glyphs,
                kerning: Vec::new(),
            }
        }

        #[inline]
        pub(super) fn glyph(&self, b: u8) -> &CachedGlyph {
            let idx = if (FIRST_CH..=LAST_CH).contains(&(b as usize)) {
                b as usize - FIRST_CH
            } else {
                b'?' as usize - FIRST_CH
            };
            &self.glyphs[idx]
        }

        #[inline]
        pub(super) fn kern(&self, prev: u8, next: u8) -> i32 {
            if self.kerning.is_empty() {
                return 0;
            }
            let key = (u16::from(prev) << 8) | u16::from(next);
            match self.kerning.binary_search_by_key(&key, |&(k, _)| k) {
                Ok(i) => i32::from(self.kerning[i].1),
                Err(_) => 0,
            }
        }

        pub(super) fn measure(&self, text: &str, tracking: i32) -> i32 {
            let mut w = 0i32;
            let mut prev = 0u8;
            for (idx, &b) in text.as_bytes().iter().enumerate() {
                if idx > 0 {
                    w += self.kern(prev, b) + tracking;
                }
                w += self.glyph(b).advance;
                prev = b;
            }
            w
        }
    }

    pub(super) struct FontSet {
        pub(super) brand_bold: FontFace,
        pub(super) brand_reg: FontFace,
        pub(super) section: FontFace,
        pub(super) body_bold: FontFace,
        pub(super) body: FontFace,
        pub(super) small_bold: FontFace,
        pub(super) small: FontFace,
        pub(super) tiny_bold: FontFace,
    }

    impl FontSet {
        fn build(scale: u32) -> Self {
            let sz = |base_at_2: i32| ((base_at_2 * scale as i32 + 1) / 2).max(9);
            Self {
                brand_bold: FontFace::load("Segoe UI", sz(25), 700),
                brand_reg: FontFace::load("Segoe UI", sz(24), 400),
                section: FontFace::load("Segoe UI Semibold", sz(15), 600),
                body_bold: FontFace::load("Segoe UI Semibold", sz(17), 600),
                body: FontFace::load("Segoe UI", sz(17), 400),
                small_bold: FontFace::load("Segoe UI Semibold", sz(14), 600),
                small: FontFace::load("Segoe UI", sz(14), 400),
                tiny_bold: FontFace::load("Segoe UI Semibold", sz(12), 600),
            }
        }
    }

    /// Returns the cached anti-aliased font atlas for `scale` (lock-free fast path at `scale == 2`).
    pub(super) fn fonts_for_scale(scale: u32) -> &'static FontSet {
        if scale == 2 {
            static SCALE2: OnceLock<FontSet> = OnceLock::new();
            return SCALE2.get_or_init(|| FontSet::build(2));
        }
        static OTHER: OnceLock<Mutex<Vec<(u32, &'static FontSet)>>> = OnceLock::new();
        let cache = OTHER.get_or_init(|| Mutex::new(Vec::new()));
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(_, fs)) = guard.iter().find(|&&(s, _)| s == scale) {
            return fs;
        }
        let leaked: &'static FontSet = Box::leak(Box::new(FontSet::build(scale)));
        guard.push((scale, leaked));
        leaked
    }
}

/// Width in pixels of the sleek corner FPS pill (`!open`), staying strictly
/// within the menu box width and top `strip_height(scale)` strip.
fn fps_strip_width(text: &str, scale: u32) -> u32 {
    let fonts = gdi_font::fonts_for_scale(scale);
    let s = scale as f32 / 2.0;
    let bar_w = (4.0 * s).round().max(2.0) as i32;
    let pad_l = (12.0 * s).round() as i32;
    let pad_r = (14.0 * s).round() as i32;
    let tok_gap = (6.0 * s).round().max(2.0) as i32;
    let sep_gap = (16.0 * s).round().max(6.0) as i32;

    let mut x = bar_w + pad_l;
    let mut after_fps = false;
    let mut after_fg = false;
    let mut seen_any = false;
    for tok in text.split_ascii_whitespace() {
        if seen_any {
            if tok == "FG:" || tok == "PAD:" {
                x += sep_gap;
            } else {
                x += tok_gap;
            }
        }
        let face = if matches!(tok, "FPS:" | "FG:" | "PAD:") {
            after_fps = tok == "FPS:";
            after_fg = tok == "FG:";
            &fonts.small_bold
        } else if after_fps || after_fg || matches!(tok, "ON" | "OFF") {
            after_fps = false;
            after_fg = false;
            &fonts.body_bold
        } else {
            &fonts.small_bold
        };
        x += face.measure(tok, 0);
        seen_any = true;
    }
    ((x + pad_r).max(1) as u32).min(size(scale).0)
}

fn srgb_u8_to_linear(c: u8) -> f32 {
    let s = f32::from(c) / 255.0;
    if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let frac = bits & 0x007F_FFFF;
    if exp <= -15 {
        if exp < -24 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> ((-14 - exp) + 13);
        return sign | (mant as u16);
    }
    if exp >= 16 {
        return sign | 0x7C00;
    }
    sign | (((exp + 15) as u16) << 10) | ((frac >> 13) as u16)
}

fn format_bpp(format: DXGI_FORMAT) -> Option<usize> {
    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_R10G10B10A2_UNORM => Some(4),
        DXGI_FORMAT_R16G16B16A16_FLOAT => Some(8),
        _ => None,
    }
}

fn f16_luts() -> &'static ([u16; 256], [u16; 256]) {
    static LUTS: OnceLock<([u16; 256], [u16; 256])> = OnceLock::new();
    LUTS.get_or_init(|| {
        let mut srgb = [0u16; 256];
        let mut lin = [0u16; 256];
        for i in 0..256 {
            srgb[i] = f32_to_f16(srgb_u8_to_linear(i as u8));
            lin[i] = f32_to_f16(i as f32 / 255.0);
        }
        (srgb, lin)
    })
}

/// Encodes an RGBA8 canvas (`rgba`, row pitch `rgba_pitch`) into the active swap-chain
/// DXGI format (`RGBA8`, `BGRA8`, `R10G10B10A2`, or `RGBA16F`) inside `out` with `dst_pitch`.
fn encode_rgba_surface(
    rgba: &[u8],
    rgba_pitch: usize,
    width: u32,
    rows: u32,
    format: DXGI_FORMAT,
    dst_pitch: usize,
    out: &mut Vec<u8>,
) {
    let total = dst_pitch * rows as usize;
    out.clear();
    out.resize(total, 0);
    let w = width as usize;
    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM => {
            let row_bytes = w * 4;
            for y in 0..rows as usize {
                let s0 = y * rgba_pitch;
                let d0 = y * dst_pitch;
                out[d0..d0 + row_bytes].copy_from_slice(&rgba[s0..s0 + row_bytes]);
            }
        }
        DXGI_FORMAT_B8G8R8A8_UNORM => {
            for y in 0..rows as usize {
                let s0 = y * rgba_pitch;
                let d0 = y * dst_pitch;
                for x in 0..w {
                    let s = s0 + x * 4;
                    let d = d0 + x * 4;
                    out[d] = rgba[s + 2];
                    out[d + 1] = rgba[s + 1];
                    out[d + 2] = rgba[s];
                    out[d + 3] = rgba[s + 3];
                }
            }
        }
        DXGI_FORMAT_R10G10B10A2_UNORM => {
            for y in 0..rows as usize {
                let s0 = y * rgba_pitch;
                let d0 = y * dst_pitch;
                for x in 0..w {
                    let s = s0 + x * 4;
                    let r10 = (u32::from(rgba[s]) * 1023 + 127) / 255;
                    let g10 = (u32::from(rgba[s + 1]) * 1023 + 127) / 255;
                    let b10 = (u32::from(rgba[s + 2]) * 1023 + 127) / 255;
                    let a2 = (u32::from(rgba[s + 3]) * 3 + 127) / 255;
                    let packed = r10 | (g10 << 10) | (b10 << 20) | (a2 << 30);
                    let d = d0 + x * 4;
                    out[d..d + 4].copy_from_slice(&packed.to_le_bytes());
                }
            }
        }
        DXGI_FORMAT_R16G16B16A16_FLOAT => {
            let (srgb_lut, lin_lut) = f16_luts();
            for y in 0..rows as usize {
                let s0 = y * rgba_pitch;
                let d0 = y * dst_pitch;
                for x in 0..w {
                    let s = s0 + x * 4;
                    let d = d0 + x * 8;
                    out[d..d + 2].copy_from_slice(&srgb_lut[rgba[s] as usize].to_le_bytes());
                    out[d + 2..d + 4].copy_from_slice(&srgb_lut[rgba[s + 1] as usize].to_le_bytes());
                    out[d + 4..d + 6].copy_from_slice(&srgb_lut[rgba[s + 2] as usize].to_le_bytes());
                    out[d + 6..d + 8].copy_from_slice(&lin_lut[rgba[s + 3] as usize].to_le_bytes());
                }
            }
        }
        _ => {}
    }
}

/// Semantic style of each of the 20 scrollable body rows (stack-allocated, zero alloc).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum BodyRowKind {
    #[default]
    Normal,
    Selected,
    Section,
    PrimaryAction,
    PrimaryActionSelected,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum SidebarSection {
    #[default]
    Visual,
    FrameGen,
    Display,
    Controls,
    Actions,
}

impl SidebarSection {
    const ALL: [Self; 5] = [
        Self::Visual,
        Self::FrameGen,
        Self::Display,
        Self::Controls,
        Self::Actions,
    ];

    fn lines(self) -> (&'static str, &'static str) {
        match self {
            Self::Visual => ("Visual /", "Upscaling"),
            Self::FrameGen => ("Frame Gen /", "Performance"),
            Self::Display => ("Display /", "Overlays"),
            Self::Controls => ("Controls /", "Input"),
            Self::Actions => ("Actions", ""),
        }
    }

    fn icon(self) -> RowIcon {
        match self {
            Self::Visual => RowIcon::Monitor,
            Self::FrameGen => RowIcon::Gauge,
            Self::Display => RowIcon::Fullscreen,
            Self::Controls => RowIcon::Mouse,
            Self::Actions => RowIcon::Gear,
        }
    }

    fn for_row(row: usize) -> Self {
        if row >= ITEMS.len() {
            return Self::Actions;
        }
        let mut sec = Self::Visual;
        for i in 0..=row {
            match section_before(i) {
                Some("VISUAL / UPSCALING") => sec = Self::Visual,
                Some("FRAME GEN / PERFORMANCE") => sec = Self::FrameGen,
                Some("DISPLAY / OVERLAYS") => sec = Self::Display,
                Some("CONTROLS / INPUT") => sec = Self::Controls,
                Some("ACTIONS") => sec = Self::Actions,
                _ => {}
            }
        }
        sec
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum RowIcon {
    #[default]
    None,
    Monitor,
    Eye,
    Cube,
    Gamepad,
    Fullscreen,
    Bolt,
    Layers,
    Gear,
    Gauge,
    Wave,
    FpsBadge,
    Bars,
    Mouse,
    Keyboard,
    Swap,
    KeyBinds,
    Sun,
    Power,
    ActionSave,
}

fn icon_for_item(var: &str) -> RowIcon {
    match var {
        "VICTORY_MENU_DLSS" => RowIcon::Eye,
        "VICTORY_DLSS_PRESET" => RowIcon::Cube,
        "VICTORY_MENU_CONSOLE" | DS5_ICONS | DS5_TRIGGERS => RowIcon::Gamepad,
        X_RES | S_RES => RowIcon::Monitor,
        HW_RT => RowIcon::Sun,
        "VICTORY_FULLSCREEN" => RowIcon::Fullscreen,
        "VICTORY_MENU_FRAMEGEN" => RowIcon::Layers,
        FG_TYPE | VFG_QUALITY => RowIcon::Gear,
        "VICTORY_MENU_FPS" => RowIcon::Gauge,
        "VICTORY_REFLEX_FPS" => RowIcon::Wave,
        "VICTORY_FPS_LINE" => RowIcon::FpsBadge,
        "VICTORY_PANEL" => RowIcon::Bars,
        "VICTORY_MNK" => RowIcon::Keyboard,
        BINDS => RowIcon::KeyBinds,
        _ => RowIcon::Gear,
    }
}

fn icon_for_section_title(title: &str) -> RowIcon {
    match title {
        "VISUAL / UPSCALING" => RowIcon::Monitor,
        "FRAME GEN / PERFORMANCE" => RowIcon::Bolt,
        "DISPLAY / OVERLAYS" => RowIcon::Fullscreen,
        "CONTROLS / INPUT" => RowIcon::Mouse,
        "ACTIONS" => RowIcon::Gear,
        _ => RowIcon::Gear,
    }
}

fn icon_for_action(action_idx: usize) -> RowIcon {
    match action_idx {
        EXIT => RowIcon::Power,
        PRELOAD => RowIcon::Bolt,
        RESET_ACTION => RowIcon::Swap,
        _ => RowIcon::ActionSave,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ControlKind {
    #[default]
    None,
    Toggle { on: bool },
    Dropdown,
    ActionOpen,
    ActionRow,
}

#[derive(Clone, Copy, Debug, Default)]
struct BodyRowMeta {
    kind: BodyRowKind,
    icon: RowIcon,
    control: ControlKind,
    is_live: bool,
    is_modified: bool,
}

#[derive(Clone, Copy, Debug)]
struct MenuRenderMeta {
    body: [BodyRowMeta; ROWS],
    active_section: SidebarSection,
    scroll_total: usize,
    scroll_first: usize,
    sel_index: usize,
    total_items: usize,
    note_active: bool,
    is_subscreen: bool,
}

impl Default for MenuRenderMeta {
    fn default() -> Self {
        Self {
            body: [BodyRowMeta::default(); ROWS],
            active_section: SidebarSection::Visual,
            scroll_total: ROWS,
            scroll_first: 0,
            sel_index: 0,
            total_items: ROWS,
            note_active: false,
            is_subscreen: false,
        }
    }
}

fn is_toggle_item(item: &Item) -> bool {
    if item.values.len() != 2 {
        return false;
    }
    let a = item.values[0].1;
    let b = item.values[1].1;
    let is_on = |s: &str| s == "ON" || s.starts_with("ON (");
    let is_off = |s: &str| s == "OFF" || s.starts_with("OFF (");
    (is_on(a) && is_off(b)) || (is_off(a) && is_on(b))
}

fn meta_from_cursor_lines(lines: &[String], note_active: bool, section: SidebarSection) -> MenuRenderMeta {
    let mut meta = MenuRenderMeta {
        note_active,
        active_section: section,
        is_subscreen: true,
        ..MenuRenderMeta::default()
    };
    for i in 0..ROWS {
        if let Some(l) = lines.get(3 + i) {
            let selected = l.starts_with('>');
            meta.body[i].kind = if selected { BodyRowKind::Selected } else { BodyRowKind::Normal };
            meta.body[i].icon = if section == SidebarSection::Controls { RowIcon::KeyBinds } else { RowIcon::ActionSave };
            if l.contains('<') && l.contains('>') {
                if let (Some(lt), Some(gt)) = (l.find('<'), l.rfind('>')) {
                    let inner = l[lt + 1..gt].trim();
                    if inner == "ON" || inner == "OFF" {
                        meta.body[i].control = ControlKind::Toggle { on: inner == "ON" };
                    } else {
                        meta.body[i].control = ControlKind::Dropdown;
                    }
                }
            }
        }
    }
    meta
}

fn is_off_value(v: &str) -> bool {
    let t = v.trim();
    matches!(t, "OFF" | "NONE" | "NOT SET" | "0 OFF" | "1 (OFF)") || t.starts_with("OFF (")
}

fn is_on_value(v: &str) -> bool {
    let t = v.trim();
    t == "ON" || t.starts_with("ON (")
}

/// Converts uppercase menu labels/values to crisp title case matching the Xiaohu mockup
/// while preserving technical acronyms (`DLSS`, `RTX`, `MFG`, `FPS`, `FSR`, `VFG`, `2X`, `1280x720`).
fn format_title_case(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(trimmed.len());
    let mut word = String::new();
    let mut word_idx = 0usize;
    let mut after_open = true;

    let flush = |w: &mut String, out: &mut String, w_idx: &mut usize, after_open: bool| {
        if w.is_empty() {
            return;
        }
        let upper = w.as_str();
        let formatted: Option<&str> = match upper {
            "DLSS" | "DLAA" | "MFG" | "RTX" | "FPS" | "FSR" | "VFG" | "HDR" | "GPU" | "CPU" | "PC" | "KB" | "MB" | "GB"
            | "AMD" | "NVIDIA" | "UI" | "HUD" | "ESC" | "F1" | "F2" | "F3" | "F4" | "F5" | "F6" | "F7" | "F8" | "F9" | "F10"
            | "F11" | "F12" | "RT" | "LT" | "LB" | "RB" | "LS" | "RS" | "X" | "S" | "K" | "J" | "M" | "L" | "A" | "B" | "Y"
            | "HW" | "DXR" | "PS" | "PS5" | "DS4" | "DS5" | "USB" | "ERR"
            | "1X" | "2X" | "3X" | "4X" | "5X" | "6X" | "3X+" | "4K" | "ON" | "OFF" | "OUT" => None,
            "DUALSENSE" => Some("DualSense"),
            "PLAYSTATION" => Some("PlayStation"),
            "XBOX" => Some("Xbox"),
            "1080P" => Some("1080p"),
            "1440P" => Some("1440p"),
            "AND" | "OR" | "TO" | "OF" | "FOR" | "FROM" if *w_idx > 0 && !after_open => Some(match upper {
                "AND" => "and",
                "OR" => "or",
                "TO" => "to",
                "OF" => "of",
                "FOR" => "for",
                _ => "from",
            }),
            _ => None,
        };
        if let Some(exact) = formatted {
            out.push_str(exact);
        } else if matches!(
            upper,
            "DLSS" | "DLAA" | "MFG" | "RTX" | "FPS" | "FSR" | "VFG" | "HDR" | "GPU" | "CPU" | "PC" | "KB" | "MB" | "GB"
                | "AMD" | "NVIDIA" | "UI" | "HUD" | "ESC" | "F1" | "F2" | "F3" | "F4" | "F5" | "F6" | "F7" | "F8" | "F9" | "F10"
                | "F11" | "F12" | "RT" | "LT" | "LB" | "RB" | "LS" | "RS" | "X" | "S" | "K" | "J" | "M" | "L" | "A" | "B" | "Y"
                | "HW" | "DXR" | "PS" | "PS5" | "DS4" | "DS5" | "USB" | "ERR"
                | "1X" | "2X" | "3X" | "4X" | "5X" | "6X" | "3X+" | "4K" | "OUT"
        ) {
            out.push_str(upper);
        } else if upper.contains('X') && upper.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
            // Resolutions like 1280X720 -> 1280x720, 2560X1440 -> 2560x1440.
            for ch in upper.chars() {
                out.push(if ch == 'X' { 'x' } else { ch });
            }
        } else {
            let mut chars = upper.chars();
            if let Some(first) = chars.next() {
                out.push(first.to_ascii_uppercase());
                for ch in chars {
                    out.push(ch.to_ascii_lowercase());
                }
            }
        }
        w.clear();
        *w_idx += 1;
    };

    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() || ch == '+' {
            word.push(ch.to_ascii_uppercase());
        } else {
            flush(&mut word, &mut out, &mut word_idx, after_open);
            out.push(ch);
            after_open = matches!(ch, '(' | '/' | ':' | '-');
        }
    }
    flush(&mut word, &mut out, &mut word_idx, after_open);
    out
}

/// Converts uppercase notice/about prose into crisp readable sentence case while keeping
/// product names and technical acronyms properly capitalized.
fn format_sentence_case(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(trimmed.len());
    let mut word = String::new();
    let mut cap_next = true;
    let mut prev_word = String::new();

    let flush = |w: &mut String, prev: &mut String, out: &mut String, cap: &mut bool| {
        if w.is_empty() {
            return;
        }
        let u = w.as_str();
        let special: Option<&str> = match u {
            "DLSS" | "DLAA" | "MFG" | "RTX" | "FPS" | "FSR" | "VFG" | "AMD" | "NVIDIA" | "PC" | "KB" | "MB" | "GB"
            | "HW" | "DXR" | "RT" | "GPU" | "PS" | "PS5" | "DS4" | "DS5" | "USB" | "ERR"
            | "F1" | "F2" | "F3" | "F4" | "F5" | "F10" | "F11" | "F12" | "1X" | "2X" | "3X" | "4X" | "5X" | "6X" => Some(u),
            "ESC" => Some("Esc"),
            "GITHUB" => Some("GitHub"),
            "FOXHOUND" => Some("FoxHound"),
            "XIAOHU" => Some("Xiaohu"),
            "FIDELITYFX" => Some("FidelityFX"),
            "DUALSENSE" => Some("DualSense"),
            "PLAYSTATION" => Some("PlayStation"),
            "XBOX" => Some("Xbox"),
            "BLUETOOTH" => Some("Bluetooth"),
            "SHIFT" => Some("Shift"),
            "CTRL" => Some("Ctrl"),
            "RCTRL" => Some("RCtrl"),
            "RALT" => Some("RAlt"),
            "PAGEUP" => Some("PageUp"),
            "A" if prev == "OR" || prev == "PRESS" => Some("A"),
            "LIVE" if prev.is_empty() => Some("Live"),
            "GENERATION" if prev == "FRAME" => Some("Generation"),
            "FRAME" => None,
            "S" if prev == "SERIES" => Some("S"),
            "X" if prev == "SERIES" => Some("X"),
            "CONTROLS" if out.ends_with('.') => Some("controls"),
            "TXT" if out.ends_with('.') => Some("txt"),
            "INI" if out.ends_with('.') => Some("ini"),
            "EXE" if out.ends_with('.') => Some("exe"),
            "ZIP" if out.ends_with('.') => Some("zip"),
            _ => None,
        };
        if let Some(s) = special {
            out.push_str(s);
        } else if u == "FRAME" && !*cap {
            // Capitalize "Frame" when paired with "Generation" (common in our notices).
            out.push_str("Frame");
        } else if u.contains('X') && u.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
            for ch in u.chars() {
                out.push(if ch == 'X' { 'x' } else { ch });
            }
        } else if *cap {
            let mut chars = u.chars();
            if let Some(first) = chars.next() {
                out.push(first.to_ascii_uppercase());
                for ch in chars {
                    out.push(ch.to_ascii_lowercase());
                }
            }
        } else {
            for ch in u.chars() {
                out.push(ch.to_ascii_lowercase());
            }
        }
        prev.clear();
        prev.push_str(u);
        w.clear();
        *cap = false;
    };

    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() {
            word.push(ch.to_ascii_uppercase());
        } else {
            flush(&mut word, &mut prev_word, &mut out, &mut cap_next);
            out.push(ch);
            if matches!(ch, '.' | '!' | '?' | ':') {
                cap_next = true;
            }
        }
    }
    flush(&mut word, &mut prev_word, &mut out, &mut cap_next);
    out
}

/// Word-wraps `text` cleanly to fit within `max_w` pixels using `face`.
fn wrap_text(face: &gdi_font::FontFace, text: &str, max_w: i32, max_lines: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut cur = String::new();
    for word in text.split_whitespace() {
        if cur.is_empty() {
            cur.push_str(word);
        } else {
            let candidate_w = face.measure(&cur, 0) + face.measure(" ", 0) + face.measure(word, 0);
            if candidate_w <= max_w {
                cur.push(' ');
                cur.push_str(word);
            } else {
                lines.push(std::mem::take(&mut cur));
                if lines.len() >= max_lines {
                    return lines;
                }
                cur.push_str(word);
            }
        }
    }
    if !cur.is_empty() && lines.len() < max_lines {
        lines.push(cur);
    }
    lines
}

/// Exact rounded-rectangle signed distance (`< 0` inside, `0` on boundary, `> 0` outside).
#[inline]
fn sd_round_rect(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let qx = (px - cx).abs() - (hx - r).max(0.0);
    let qy = (py - cy).abs() - (hy - r).max(0.0);
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - r
}

/// Exact capsule/segment signed distance.
#[inline]
fn sd_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let pax = px - ax;
    let pay = py - ay;
    let bax = bx - ax;
    let bay = by - ay;
    let denom = bax * bax + bay * bay;
    let h = if denom > 1e-6 { ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0) } else { 0.0 };
    let dx = pax - bax * h;
    let dy = pay - bay * h;
    (dx * dx + dy * dy).sqrt()
}

/// Exact triangle signed distance (any winding).
#[inline]
fn sd_triangle(px: f32, py: f32, p0: (f32, f32), p1: (f32, f32), p2: (f32, f32)) -> f32 {
    let (e0x, e0y) = (p1.0 - p0.0, p1.1 - p0.1);
    let (e1x, e1y) = (p2.0 - p1.0, p2.1 - p1.1);
    let (e2x, e2y) = (p0.0 - p2.0, p0.1 - p2.1);
    let (v0x, v0y) = (px - p0.0, py - p0.1);
    let (v1x, v1y) = (px - p1.0, py - p1.1);
    let (v2x, v2y) = (px - p2.0, py - p2.1);

    let t0 = ((v0x * e0x + v0y * e0y) / (e0x * e0x + e0y * e0y).max(1e-6)).clamp(0.0, 1.0);
    let t1 = ((v1x * e1x + v1y * e1y) / (e1x * e1x + e1y * e1y).max(1e-6)).clamp(0.0, 1.0);
    let t2 = ((v2x * e2x + v2y * e2y) / (e2x * e2x + e2y * e2y).max(1e-6)).clamp(0.0, 1.0);

    let (pq0x, pq0y) = (v0x - e0x * t0, v0y - e0y * t0);
    let (pq1x, pq1y) = (v1x - e1x * t1, v1y - e1y * t1);
    let (pq2x, pq2y) = (v2x - e2x * t2, v2y - e2y * t2);

    let s = (e0x * e2y - e0y * e2x).signum();
    let d0 = pq0x * pq0x + pq0y * pq0y;
    let d1 = pq1x * pq1x + pq1y * pq1y;
    let d2 = pq2x * pq2x + pq2y * pq2y;
    let min_d = d0.min(d1).min(d2);

    let c0 = s * (v0x * e0y - v0y * e0x);
    let c1 = s * (v1x * e1y - v1y * e1x);
    let c2 = s * (v2x * e2y - v2y * e2x);
    let min_c = c0.min(c1).min(c2);
    if min_c > 0.0 { -min_d.sqrt() } else { min_d.sqrt() }
}

#[inline]
fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    (f32::from(a) + (f32::from(b) - f32::from(a)) * t).round().clamp(0.0, 255.0) as u8
}

#[inline]
fn lerp_rgba(a: [u8; 4], b: [u8; 4], t: f32) -> [u8; 4] {
    [lerp_u8(a[0], b[0], t), lerp_u8(a[1], b[1], t), lerp_u8(a[2], b[2], t), lerp_u8(a[3], b[3], t)]
}

/// Pure-Rust anti-aliased RGBA8 software rasterizer operating directly on a reused
/// pixel buffer (zero heap allocations per repaint).
struct RgbaCanvas<'a> {
    buf: &'a mut [u8],
    pitch: usize,
    width: i32,
    height: i32,
}

impl<'a> RgbaCanvas<'a> {
    /// Exact Porter-Duff straight-alpha source-over compositing.
    #[inline]
    fn blend_px(&mut self, x: i32, y: i32, src: [u8; 4]) {
        if x < 0 || y < 0 || x >= self.width || y >= self.height || src[3] == 0 {
            return;
        }
        let off = y as usize * self.pitch + x as usize * 4;
        let sa = u32::from(src[3]);
        if sa == 255 {
            self.buf[off..off + 4].copy_from_slice(&src);
            return;
        }
        let da = u32::from(self.buf[off + 3]);
        if da == 0 {
            self.buf[off..off + 4].copy_from_slice(&src);
            return;
        }
        if da == 255 {
            let inv = 255 - sa;
            self.buf[off] = ((u32::from(src[0]) * sa + u32::from(self.buf[off]) * inv + 127) / 255) as u8;
            self.buf[off + 1] = ((u32::from(src[1]) * sa + u32::from(self.buf[off + 1]) * inv + 127) / 255) as u8;
            self.buf[off + 2] = ((u32::from(src[2]) * sa + u32::from(self.buf[off + 2]) * inv + 127) / 255) as u8;
            return;
        }
        let da_rem = (da * (255 - sa) + 127) / 255;
        let out_a = sa + da_rem;
        if out_a == 0 {
            return;
        }
        let half = out_a / 2;
        self.buf[off] = ((u32::from(src[0]) * sa + u32::from(self.buf[off]) * da_rem + half) / out_a) as u8;
        self.buf[off + 1] = ((u32::from(src[1]) * sa + u32::from(self.buf[off + 1]) * da_rem + half) / out_a) as u8;
        self.buf[off + 2] = ((u32::from(src[2]) * sa + u32::from(self.buf[off + 2]) * da_rem + half) / out_a) as u8;
        self.buf[off + 3] = out_a.min(255) as u8;
    }

    #[inline]
    fn blend_cov(&mut self, x: i32, y: i32, col: [u8; 4], cov: f32) {
        if cov <= 0.002 {
            return;
        }
        let a = (f32::from(col[3]) * cov.clamp(0.0, 1.0)).round() as u8;
        if a > 0 {
            self.blend_px(x, y, [col[0], col[1], col[2], a]);
        }
    }

    fn fill_rect_solid(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, col: [u8; 4]) {
        let x0 = x0.max(0).min(self.width);
        let x1 = x1.max(0).min(self.width);
        let y0 = y0.max(0).min(self.height);
        let y1 = y1.max(0).min(self.height);
        if x0 >= x1 || y0 >= y1 || col[3] == 0 {
            return;
        }
        if col[3] == 255 {
            let row0 = y0 as usize * self.pitch + x0 as usize * 4;
            let span = (x1 - x0) as usize * 4;
            for px in self.buf[row0..row0 + span].chunks_exact_mut(4) {
                px.copy_from_slice(&col);
            }
            for y in (y0 + 1)..y1 {
                let dst = y as usize * self.pitch + x0 as usize * 4;
                self.buf.copy_within(row0..row0 + span, dst);
            }
            return;
        }
        for y in y0..y1 {
            for x in x0..x1 {
                self.blend_px(x, y, col);
            }
        }
    }

    fn draw_hline(&mut self, x0: i32, x1: i32, y: i32, thickness: i32, col: [u8; 4]) {
        self.fill_rect_solid(x0, y, x1, y + thickness.max(1), col);
    }

    fn draw_vline(&mut self, x: i32, y0: i32, y1: i32, thickness: i32, col: [u8; 4]) {
        self.fill_rect_solid(x, y0, x + thickness.max(1), y1, col);
    }

    /// Anti-aliased SDF rounded rectangle fill with optional border.
    /// Fast path skips SDF evaluation inside the non-corner interior box.
    fn round_rect(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        radius: f32,
        fill: [u8; 4],
        border_w: f32,
        border_col: [u8; 4],
    ) {
        let w = x1 - x0;
        let h = y1 - y0;
        if w <= 0.0 || h <= 0.0 {
            return;
        }
        let r = radius.min(w * 0.5).min(h * 0.5).max(0.0);
        let cx = (x0 + x1) * 0.5;
        let cy = (y0 + y1) * 0.5;
        let hx = w * 0.5;
        let hy = h * 0.5;

        let ix0 = (x0 - 1.0).floor().max(0.0) as i32;
        let iy0 = (y0 - 1.0).floor().max(0.0) as i32;
        let ix1 = (x1 + 1.0).ceil().min(self.width as f32) as i32;
        let iy1 = (y1 + 1.0).ceil().min(self.height as f32) as i32;

        let inset = r.max(border_w) + 2.0;
        let core_x0 = (x0 + inset).ceil() as i32;
        let core_x1 = (x1 - inset).floor() as i32;
        let core_y0 = (y0 + inset).ceil() as i32;
        let core_y1 = (y1 - inset).floor() as i32;
        let has_core = core_x0 < core_x1 && core_y0 < core_y1;

        for y in iy0..iy1 {
            let py = y as f32 + 0.5;
            let in_core_y = has_core && y >= core_y0 && y < core_y1;
            let mut x = ix0;
            while x < ix1 {
                if in_core_y && x == core_x0 {
                    if fill[3] > 0 {
                        self.fill_rect_solid(core_x0, y, core_x1, y + 1, fill);
                    }
                    x = core_x1;
                    continue;
                }
                let px = x as f32 + 0.5;
                let d = sd_round_rect(px, py, cx, cy, hx, hy, r);
                if d < 0.5 {
                    let c_out = (0.5 - d).clamp(0.0, 1.0);
                    if border_w > 0.0 && border_col[3] > 0 {
                        let c_in = (0.5 - (d + border_w)).clamp(0.0, 1.0);
                        if fill[3] > 0 && c_in > 0.002 {
                            self.blend_cov(x, y, fill, c_in);
                        }
                        let c_bd = (c_out - c_in).max(0.0);
                        if c_bd > 0.002 {
                            self.blend_cov(x, y, border_col, c_bd);
                        }
                    } else if fill[3] > 0 {
                        self.blend_cov(x, y, fill, c_out);
                    }
                }
                x += 1;
            }
        }
    }

    /// Anti-aliased SDF rounded rectangle with horizontal gradient fill + glowing border.
    fn round_rect_hgrad(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        radius: f32,
        left_fill: [u8; 4],
        right_fill: [u8; 4],
        border_w: f32,
        border_col: [u8; 4],
    ) {
        let w = x1 - x0;
        let h = y1 - y0;
        if w <= 0.0 || h <= 0.0 {
            return;
        }
        let r = radius.min(w * 0.5).min(h * 0.5).max(0.0);
        let cx = (x0 + x1) * 0.5;
        let cy = (y0 + y1) * 0.5;
        let hx = w * 0.5;
        let hy = h * 0.5;

        let ix0 = (x0 - 1.0).floor().max(0.0) as i32;
        let iy0 = (y0 - 1.0).floor().max(0.0) as i32;
        let ix1 = (x1 + 1.0).ceil().min(self.width as f32) as i32;
        let iy1 = (y1 + 1.0).ceil().min(self.height as f32) as i32;

        let inset = r.max(border_w) + 2.0;
        let core_x0 = (x0 + inset).ceil() as i32;
        let core_x1 = (x1 - inset).floor() as i32;
        let core_y0 = (y0 + inset).ceil() as i32;
        let core_y1 = (y1 - inset).floor() as i32;
        let has_core = core_x0 < core_x1 && core_y0 < core_y1;

        for y in iy0..iy1 {
            let py = y as f32 + 0.5;
            let in_core_y = has_core && y >= core_y0 && y < core_y1;
            for x in ix0..ix1 {
                let px = x as f32 + 0.5;
                let t = ((px - x0) / w).clamp(0.0, 1.0);
                let fill = lerp_rgba(left_fill, right_fill, t);
                if in_core_y && x >= core_x0 && x < core_x1 {
                    self.blend_px(x, y, fill);
                    continue;
                }
                let d = sd_round_rect(px, py, cx, cy, hx, hy, r);
                if d < 0.5 {
                    let c_out = (0.5 - d).clamp(0.0, 1.0);
                    if border_w > 0.0 && border_col[3] > 0 {
                        let c_in = (0.5 - (d + border_w)).clamp(0.0, 1.0);
                        if c_in > 0.002 {
                            self.blend_cov(x, y, fill, c_in);
                        }
                        let c_bd = (c_out - c_in).max(0.0);
                        if c_bd > 0.002 {
                            self.blend_cov(x, y, border_col, c_bd);
                        }
                    } else {
                        self.blend_cov(x, y, fill, c_out);
                    }
                }
            }
        }
    }

    /// Draws the main Xiaohu obsidian glass panel: soft golden outer halo, translucent
    /// deep obsidian charcoal glass with warm radial/top-edge glow, and brushed gold border.
    fn draw_obsidian_glass_panel(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, r: f32, s: f32) {
        let w = x1 - x0;
        let h = y1 - y0;
        let cx = (x0 + x1) * 0.5;
        let cy = (y0 + y1) * 0.5;
        let hx = w * 0.5;
        let hy = h * 0.5;
        let border_w = (1.6 * s).max(1.0);
        let halo_r = (8.5 * s).max(4.0);

        let ix0 = (x0 - halo_r - 1.0).floor().max(0.0) as i32;
        let iy0 = (y0 - halo_r - 1.0).floor().max(0.0) as i32;
        let ix1 = (x1 + halo_r + 1.0).ceil().min(self.width as f32) as i32;
        let iy1 = (y1 + halo_r + 1.0).ceil().min(self.height as f32) as i32;

        let inset = r + border_w + 2.0;
        let core_x0 = (x0 + inset).ceil() as i32;
        let core_x1 = (x1 - inset).floor() as i32;
        let core_y0 = (y0 + inset).ceil() as i32;
        let core_y1 = (y1 - inset).floor() as i32;

        // Precompute interior obsidian glass color with warm Xiaohu top/emblem/bottom ambient sheen.
        let panel_fill = |px: f32, py: f32| -> [u8; 4] {
            let nx = ((px - x0) / w).clamp(0.0, 1.0);
            let ny = ((py - y0) / h).clamp(0.0, 1.0);
            // Warm glow behind Xiaohu brand emblem & top-center specular highlight.
            let top_glow = (1.0 - (ny * 5.5).min(1.0)).powi(2) * (0.45 + 0.55 * (1.0 - ((nx - 0.32).abs() * 2.2).min(1.0)));
            let emb_dx = (nx - 0.08) * 3.8;
            let emb_dy = (ny - 0.05) * 6.0;
            let emb_glow = (1.0 - (emb_dx * emb_dx + emb_dy * emb_dy).min(1.0)).powi(2) * 0.65;
            // Subtle warm edge tint along bottom corners.
            let bot_glow = ((ny - 0.84) / 0.16).clamp(0.0, 1.0).powi(2) * 0.30;
            let warm = (top_glow + emb_glow + bot_glow).min(1.0);

            let rr = (13.0 + warm * 24.0 + (1.0 - ny) * 3.0).min(255.0) as u8;
            let gg = (17.0 + warm * 15.0 + (1.0 - ny) * 3.0).min(255.0) as u8;
            let bb = (25.0 + warm * 4.0 + (1.0 - ny) * 4.0).min(255.0) as u8;
            [rr, gg, bb, 232]
        };

        let border_color = |px: f32, py: f32| -> [u8; 4] {
            let nx = ((px - x0) / w).clamp(0.0, 1.0);
            let ny = ((py - y0) / h).clamp(0.0, 1.0);
            // Metallic warm gold brightest at top-center & top-left/bottom edges, soft bronze along vertical sides.
            let top_edge = (1.0 - (ny * 8.0).min(1.0)).powi(2);
            let bot_edge = ((ny - 0.88) / 0.12).clamp(0.0, 1.0).powi(2);
            let top_spec = top_edge * (1.0 - ((nx - 0.50).abs() * 2.1).min(1.0)).powi(2);
            let shine = (top_edge * 0.72 + bot_edge * 0.52 + top_spec * 0.45).clamp(0.0, 1.0);
            [
                lerp_u8(172, 255, shine),
                lerp_u8(126, 214, shine),
                lerp_u8(62, 122, shine),
                lerp_u8(178, 248, shine),
            ]
        };

        for y in iy0..iy1 {
            let py = y as f32 + 0.5;
            let ny = ((py - y0) / h).clamp(0.0, 1.0);
            let in_core_y = y >= core_y0 && y < core_y1;
            let row_off = y as usize * self.pitch;
            // Fast path: middle band (`0.22..0.84`) has uniform obsidian glass fill (zero per-pixel float math).
            if in_core_y && ny > 0.22 && ny < 0.84 {
                let lift = (1.0 - ny) * 3.0;
                let flat = [(13.0 + lift) as u8, (17.0 + lift) as u8, (25.0 + (1.0 - ny) * 4.0) as u8, 232];
                let mut x = ix0;
                while x < ix1 {
                    if x == core_x0 {
                        let span = (core_x1 - core_x0) as usize * 4;
                        let start = row_off + core_x0 as usize * 4;
                        for px_slot in self.buf[start..start + span].chunks_exact_mut(4) {
                            px_slot.copy_from_slice(&flat);
                        }
                        x = core_x1;
                        continue;
                    }
                    let px = x as f32 + 0.5;
                    let d = sd_round_rect(px, py, cx, cy, hx, hy, r);
                    if d <= halo_r {
                        if d > 0.5 {
                            let t = (1.0 - d / halo_r).clamp(0.0, 1.0);
                            let a = (t * t * 20.0).round() as u8;
                            if a > 0 {
                                self.blend_px(x, y, [248, 174, 52, a]);
                            }
                        } else {
                            let c_out = (0.5 - d).clamp(0.0, 1.0);
                            let c_in = (0.5 - (d + border_w)).clamp(0.0, 1.0);
                            if c_in > 0.002 {
                                self.blend_cov(x, y, flat, c_in);
                            }
                            let c_bd = (c_out - c_in).max(0.0);
                            if c_bd > 0.002 {
                                self.blend_cov(x, y, border_color(px, py), c_bd);
                            }
                        }
                    }
                    x += 1;
                }
                continue;
            }

            for x in ix0..ix1 {
                let px = x as f32 + 0.5;
                if in_core_y && x >= core_x0 && x < core_x1 {
                    let fill = panel_fill(px, py);
                    let off = row_off + x as usize * 4;
                    self.buf[off..off + 4].copy_from_slice(&fill);
                    continue;
                }
                let d = sd_round_rect(px, py, cx, cy, hx, hy, r);
                if d > halo_r {
                    continue;
                }
                if d > 0.5 {
                    // Soft warm outer bloom strongest along top-center & bottom rim.
                    let t = (1.0 - d / halo_r).clamp(0.0, 1.0);
                    let nx = ((px - x0) / w).clamp(0.0, 1.0);
                    let boost = if ny < 0.10 {
                        0.85 + 0.70 * (1.0 - ((nx - 0.50).abs() * 2.1).min(1.0)).powi(2)
                    } else if ny > 0.90 {
                        0.75 + 0.45 * (1.0 - ((nx - 0.50).abs() * 2.0).min(1.0))
                    } else {
                        0.45
                    };
                    let a = (t * t * 48.0 * boost).round().clamp(0.0, 88.0) as u8;
                    if a > 0 {
                        self.blend_px(x, y, [252, 184, 62, a]);
                    }
                    continue;
                }
                let c_out = (0.5 - d).clamp(0.0, 1.0);
                let c_in = (0.5 - (d + border_w)).clamp(0.0, 1.0);
                let fill = panel_fill(px, py);
                if c_in > 0.002 {
                    self.blend_cov(x, y, fill, c_in);
                }
                let c_bd = (c_out - c_in).max(0.0);
                if c_bd > 0.002 {
                    self.blend_cov(x, y, border_color(px, py), c_bd);
                }
            }
        }
    }

    fn fill_circle(&mut self, cx: f32, cy: f32, r: f32, col: [u8; 4]) {
        let ix0 = (cx - r - 1.0).floor().max(0.0) as i32;
        let iy0 = (cy - r - 1.0).floor().max(0.0) as i32;
        let ix1 = (cx + r + 1.0).ceil().min(self.width as f32) as i32;
        let iy1 = (cy + r + 1.0).ceil().min(self.height as f32) as i32;
        for y in iy0..iy1 {
            let dy = (y as f32 + 0.5) - cy;
            for x in ix0..ix1 {
                let dx = (x as f32 + 0.5) - cx;
                let d = (dx * dx + dy * dy).sqrt() - r;
                if d < 0.5 {
                    self.blend_cov(x, y, col, 0.5 - d);
                }
            }
        }
    }

    fn stroke_circle(&mut self, cx: f32, cy: f32, r: f32, half_t: f32, col: [u8; 4]) {
        let pad = r + half_t + 1.5;
        let ix0 = (cx - pad).floor().max(0.0) as i32;
        let iy0 = (cy - pad).floor().max(0.0) as i32;
        let ix1 = (cx + pad).ceil().min(self.width as f32) as i32;
        let iy1 = (cy + pad).ceil().min(self.height as f32) as i32;
        for y in iy0..iy1 {
            let dy = (y as f32 + 0.5) - cy;
            for x in ix0..ix1 {
                let dx = (x as f32 + 0.5) - cx;
                let d = ((dx * dx + dy * dy).sqrt() - r).abs() - half_t;
                if d < 0.5 {
                    self.blend_cov(x, y, col, 0.5 - d);
                }
            }
        }
    }

    fn glow_dot(&mut self, cx: f32, cy: f32, r: f32, halo: f32, col: [u8; 4]) {
        let pad = r + halo + 1.0;
        let ix0 = (cx - pad).floor().max(0.0) as i32;
        let iy0 = (cy - pad).floor().max(0.0) as i32;
        let ix1 = (cx + pad).ceil().min(self.width as f32) as i32;
        let iy1 = (cy + pad).ceil().min(self.height as f32) as i32;
        for y in iy0..iy1 {
            let dy = (y as f32 + 0.5) - cy;
            for x in ix0..ix1 {
                let dx = (x as f32 + 0.5) - cx;
                let dist = (dx * dx + dy * dy).sqrt();
                let d = dist - r;
                if d < 0.5 {
                    self.blend_cov(x, y, col, 0.5 - d);
                } else if d < halo {
                    let t = (1.0 - d / halo).clamp(0.0, 1.0);
                    let a = (t * t * 115.0).round() as u8;
                    if a > 0 {
                        self.blend_px(x, y, [col[0], col[1], col[2], a]);
                    }
                }
            }
        }
    }

    fn draw_segment(&mut self, ax: f32, ay: f32, bx: f32, by: f32, half_w: f32, col: [u8; 4]) {
        let pad = half_w + 1.5;
        let ix0 = (ax.min(bx) - pad).floor().max(0.0) as i32;
        let iy0 = (ay.min(by) - pad).floor().max(0.0) as i32;
        let ix1 = (ax.max(bx) + pad).ceil().min(self.width as f32) as i32;
        let iy1 = (ay.max(by) + pad).ceil().min(self.height as f32) as i32;
        for y in iy0..iy1 {
            let py = y as f32 + 0.5;
            for x in ix0..ix1 {
                let px = x as f32 + 0.5;
                let d = sd_segment(px, py, ax, ay, bx, by) - half_w;
                if d < 0.5 {
                    self.blend_cov(x, y, col, 0.5 - d);
                }
            }
        }
    }

    fn fill_triangle(&mut self, p0: (f32, f32), p1: (f32, f32), p2: (f32, f32), col: [u8; 4]) {
        let ix0 = (p0.0.min(p1.0).min(p2.0) - 1.5).floor().max(0.0) as i32;
        let iy0 = (p0.1.min(p1.1).min(p2.1) - 1.5).floor().max(0.0) as i32;
        let ix1 = (p0.0.max(p1.0).max(p2.0) + 1.5).ceil().min(self.width as f32) as i32;
        let iy1 = (p0.1.max(p1.1).max(p2.1) + 1.5).ceil().min(self.height as f32) as i32;
        for y in iy0..iy1 {
            let py = y as f32 + 0.5;
            for x in ix0..ix1 {
                let px = x as f32 + 0.5;
                let d = sd_triangle(px, py, p0, p1, p2);
                if d < 0.5 {
                    self.blend_cov(x, y, col, 0.5 - d);
                }
            }
        }
    }

    /// Draws anti-aliased cached GDI text anchored at `(x, baseline_y)`. Returns final pen x.
    fn draw_text_baseline(&mut self, face: &gdi_font::FontFace, x: i32, baseline_y: i32, text: &str, col: [u8; 4], tracking: i32) -> i32 {
        let mut pen_x = x;
        let mut prev = 0u8;
        let base_a = u32::from(col[3]);
        for (idx, &b) in text.as_bytes().iter().enumerate() {
            if idx > 0 {
                pen_x += face.kern(prev, b) + tracking;
            }
            let g = face.glyph(b);
            if g.width > 0 && g.height > 0 {
                let gx0 = pen_x + g.origin_x;
                let gy0 = baseline_y - g.origin_y;
                let gw = g.width as i32;
                let gh = g.height as i32;
                for row in 0..gh {
                    let py = gy0 + row;
                    if py < 0 || py >= self.height {
                        continue;
                    }
                    let src_row = row as usize * g.width as usize;
                    for c in 0..gw {
                        let px = gx0 + c;
                        if px < 0 || px >= self.width {
                            continue;
                        }
                        let ga = u32::from(g.alpha[src_row + c as usize]);
                        if ga == 0 {
                            continue;
                        }
                        let a = ((ga * base_a + 127) / 255) as u8;
                        if a > 0 {
                            self.blend_px(px, py, [col[0], col[1], col[2], a]);
                        }
                    }
                }
            }
            pen_x += g.advance;
            prev = b;
        }
        pen_x
    }

    /// Draws text vertically centered on `cy` (exact visual cap-height centering).
    fn draw_text_vcenter(&mut self, face: &gdi_font::FontFace, x: i32, cy: i32, text: &str, col: [u8; 4], tracking: i32) -> i32 {
        let baseline_y = cy + face.cap_height / 2;
        self.draw_text_baseline(face, x, baseline_y, text, col, tracking)
    }

    /// Draws text clipped smoothly to `max_x` with ellipsis if ever needed.
    fn draw_text_vcenter_clipped(
        &mut self,
        face: &gdi_font::FontFace,
        x: i32,
        cy: i32,
        max_x: i32,
        text: &str,
        col: [u8; 4],
        tracking: i32,
    ) -> i32 {
        let avail = (max_x - x).max(0);
        if face.measure(text, tracking) <= avail {
            return self.draw_text_vcenter(face, x, cy, text, col, tracking);
        }
        let ell_w = face.measure("...", tracking);
        let mut end = 0usize;
        let mut acc = 0i32;
        let mut prev = 0u8;
        for (i, &b) in text.as_bytes().iter().enumerate() {
            let adv = face.glyph(b).advance + if i > 0 { face.kern(prev, b) + tracking } else { 0 };
            if acc + adv + ell_w > avail {
                break;
            }
            acc += adv;
            end = i + 1;
            prev = b;
        }
        let pen = self.draw_text_vcenter(face, x, cy, &text[..end], col, tracking);
        self.draw_text_vcenter(face, pen, cy, "...", col, tracking)
    }

    /// Bold geometric Xiaohu V-wing emblem matching the mockup header (seamless unified chevron-V).
    fn draw_xiaohu_emblem(&mut self, cx: f32, cy: f32, s: f32) {
        // Subtle warm golden aura behind the emblem.
        self.glow_dot(cx, cy, 4.0 * s, 20.0 * s, [248, 174, 36, 98]);
        let gold_hi = [255, 218, 104, 255];
        let gold_mid = [250, 176, 34, 255];
        let gold_deep = [234, 138, 18, 255];

        // Unified lower apex where both swept arms join cleanly without a split gap.
        let apex_l = (cx - 2.3 * s, cy + 9.2 * s);
        let apex_r = (cx + 2.3 * s, cy + 9.2 * s);
        let notch = (cx, cy + 2.0 * s);

        // Left swept wing arm (solid beveled quad built from two seamless triangles).
        let l_out = (cx - 14.0 * s, cy - 8.2 * s);
        let l_in = (cx - 6.8 * s, cy - 8.2 * s);
        self.fill_triangle(l_out, l_in, notch, gold_mid);
        self.fill_triangle(l_out, notch, apex_l, gold_deep);
        self.fill_triangle(apex_l, notch, apex_r, gold_mid);

        // Right swept wing arm (brighter lit metallic bevel).
        let r_out = (cx + 14.0 * s, cy - 8.2 * s);
        let r_in = (cx + 6.8 * s, cy - 8.2 * s);
        self.fill_triangle(r_out, r_in, notch, gold_hi);
        self.fill_triangle(r_out, notch, apex_r, gold_mid);

        // Subtle crisp diamond crest centered in the upper V-notch.
        self.fill_triangle((cx - 3.4 * s, cy - 8.2 * s), (cx + 3.4 * s, cy - 8.2 * s), (cx, cy - 3.4 * s), gold_hi);
    }

    /// Real rounded glowing emerald/slate toggle switch matching the owner's mockup.
    fn draw_toggle_switch(&mut self, x0: f32, cy: f32, s: f32, on: bool) {
        let w = 36.0 * s;
        let h = 18.0 * s;
        let r = h * 0.5;
        let y0 = cy - r;
        let y1 = cy + r;
        let x1 = x0 + w;

        if on {
            // Soft emerald glow behind active toggle.
            self.round_rect(x0 - 2.0 * s, y0 - 2.0 * s, x1 + 2.0 * s, y1 + 2.0 * s, r + 2.0 * s, [34, 212, 102, 55], 0.0, [0; 4]);
            self.round_rect_hgrad(
                x0,
                y0,
                x1,
                y1,
                r,
                [24, 178, 84, 255],
                [46, 224, 114, 255],
                (1.0 * s).max(1.0),
                [96, 242, 148, 210],
            );
            let knob_cx = x1 - r;
            let knob_r = r - 2.5 * s;
            self.fill_circle(knob_cx - 0.6 * s, cy + 0.6 * s, knob_r + 0.5 * s, [10, 82, 40, 120]);
            self.fill_circle(knob_cx, cy, knob_r, [252, 254, 255, 255]);
        } else {
            self.round_rect(
                x0,
                y0,
                x1,
                y1,
                r,
                [34, 42, 56, 232],
                (1.1 * s).max(1.0),
                [78, 90, 114, 215],
            );
            let knob_cx = x0 + r;
            let knob_r = r - 2.8 * s;
            self.fill_circle(knob_cx, cy, knob_r, [186, 196, 214, 255]);
        }
    }

    /// Minimal crisp anti-aliased SDF vector icons for sections, sidebar, and every setting row.
    fn draw_icon(&mut self, icon: RowIcon, cx: f32, cy: f32, s: f32, col: [u8; 4]) {
        let t = (0.85 * s).max(0.65);
        match icon {
            RowIcon::None => {}
            RowIcon::Monitor => {
                self.round_rect(cx - 7.0 * s, cy - 5.5 * s, cx + 7.0 * s, cy + 3.5 * s, 1.8 * s, [0; 4], (1.4 * s).max(1.0), col);
                self.draw_segment(cx, cy + 3.5 * s, cx, cy + 6.2 * s, t, col);
                self.draw_segment(cx - 3.5 * s, cy + 6.2 * s, cx + 3.5 * s, cy + 6.2 * s, t, col);
            }
            RowIcon::Eye => {
                self.draw_segment(cx - 6.5 * s, cy, cx - 2.0 * s, cy - 3.8 * s, t, col);
                self.draw_segment(cx - 2.0 * s, cy - 3.8 * s, cx + 2.0 * s, cy - 3.8 * s, t, col);
                self.draw_segment(cx + 2.0 * s, cy - 3.8 * s, cx + 6.5 * s, cy, t, col);
                self.draw_segment(cx - 6.5 * s, cy, cx - 2.0 * s, cy + 3.8 * s, t, col);
                self.draw_segment(cx - 2.0 * s, cy + 3.8 * s, cx + 2.0 * s, cy + 3.8 * s, t, col);
                self.draw_segment(cx + 2.0 * s, cy + 3.8 * s, cx + 6.5 * s, cy, t, col);
                self.fill_circle(cx, cy, 2.0 * s, col);
            }
            RowIcon::Cube => {
                let r = 6.2 * s;
                let h = 3.2 * s;
                let top = (cx, cy - r);
                let lt = (cx - r * 0.86, cy - h);
                let rt = (cx + r * 0.86, cy - h);
                let lb = (cx - r * 0.86, cy + h);
                let rb = (cx + r * 0.86, cy + h);
                let bot = (cx, cy + r);
                let mid = (cx, cy);
                for (a, b) in [(top, lt), (top, rt), (lt, lb), (rt, rb), (lb, bot), (rb, bot), (lt, mid), (rt, mid), (mid, bot)] {
                    self.draw_segment(a.0, a.1, b.0, b.1, t * 0.9, col);
                }
            }
            RowIcon::Gamepad => {
                self.round_rect(cx - 7.2 * s, cy - 4.0 * s, cx + 7.2 * s, cy + 4.2 * s, 3.6 * s, [0; 4], (1.3 * s).max(1.0), col);
                self.draw_segment(cx - 4.5 * s, cy, cx - 1.5 * s, cy, t * 0.8, col);
                self.draw_segment(cx - 3.0 * s, cy - 1.5 * s, cx - 3.0 * s, cy + 1.5 * s, t * 0.8, col);
                self.fill_circle(cx + 2.8 * s, cy - 1.1 * s, 1.0 * s, col);
                self.fill_circle(cx + 4.6 * s, cy + 1.0 * s, 1.0 * s, col);
            }
            RowIcon::Fullscreen => {
                let a = 6.0 * s;
                let k = 2.6 * s;
                for (sx, sy) in [(-1.0f32, -1.0f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                    self.draw_segment(cx + sx * a, cy + sy * a, cx + sx * (a - k), cy + sy * a, t, col);
                    self.draw_segment(cx + sx * a, cy + sy * a, cx + sx * a, cy + sy * (a - k), t, col);
                }
            }
            RowIcon::Bolt => {
                self.fill_triangle((cx + 1.2 * s, cy - 7.2 * s), (cx - 4.8 * s, cy + 0.8 * s), (cx + 0.4 * s, cy + 0.8 * s), col);
                self.fill_triangle((cx - 0.6 * s, cy - 0.8 * s), (cx + 4.8 * s, cy - 0.8 * s), (cx - 1.4 * s, cy + 7.2 * s), col);
            }
            RowIcon::Layers => {
                let w = 6.5 * s;
                for dy in [-3.4 * s, 0.2 * s, 3.8 * s] {
                    self.draw_segment(cx, cy + dy - 2.2 * s, cx + w, cy + dy, t * 0.9, col);
                    self.draw_segment(cx + w, cy + dy, cx, cy + dy + 2.2 * s, t * 0.9, col);
                    self.draw_segment(cx, cy + dy + 2.2 * s, cx - w, cy + dy, t * 0.9, col);
                    self.draw_segment(cx - w, cy + dy, cx, cy + dy - 2.2 * s, t * 0.9, col);
                }
            }
            RowIcon::Gear => {
                self.stroke_circle(cx, cy, 3.6 * s, t, col);
                for i in 0..8 {
                    let ang = (i as f32) * std::f32::consts::FRAC_PI_4;
                    let (ca, sa) = (ang.cos(), ang.sin());
                    self.draw_segment(cx + ca * 4.4 * s, cy + sa * 4.4 * s, cx + ca * 6.4 * s, cy + sa * 6.4 * s, t * 1.05, col);
                }
            }
            RowIcon::Gauge => {
                // Upper semicircle arc approximated with 6 crisp segments + needle.
                let r = 6.0 * s;
                let pts: [(f32, f32); 7] = [
                    (cx - r * 0.88, cy + r * 0.35),
                    (cx - r * 0.95, cy - r * 0.25),
                    (cx - r * 0.55, cy - r * 0.80),
                    (cx, cy - r),
                    (cx + r * 0.55, cy - r * 0.80),
                    (cx + r * 0.95, cy - r * 0.25),
                    (cx + r * 0.88, cy + r * 0.35),
                ];
                for pair in pts.windows(2) {
                    self.draw_segment(pair[0].0, pair[0].1, pair[1].0, pair[1].1, t, col);
                }
                self.draw_segment(cx, cy + 2.2 * s, cx + 3.6 * s, cy - 2.8 * s, t, col);
                self.fill_circle(cx, cy + 2.2 * s, 1.4 * s, col);
            }
            RowIcon::Wave => {
                let pts = [
                    (cx - 6.5 * s, cy + 1.0 * s),
                    (cx - 3.5 * s, cy - 4.0 * s),
                    (cx, cy + 0.5 * s),
                    (cx + 3.5 * s, cy + 4.0 * s),
                    (cx + 6.5 * s, cy - 1.0 * s),
                ];
                for pair in pts.windows(2) {
                    self.draw_segment(pair[0].0, pair[0].1, pair[1].0, pair[1].1, t, col);
                }
            }
            RowIcon::FpsBadge => {
                // Clean rounded HUD frame badge with crisp minimalist speed-lines inside.
                self.round_rect(cx - 7.4 * s, cy - 4.8 * s, cx + 7.4 * s, cy + 4.8 * s, 2.2 * s, [0; 4], (1.25 * s).max(1.0), col);
                self.draw_segment(cx - 4.2 * s, cy - 1.6 * s, cx - 1.4 * s, cy - 1.6 * s, t * 0.85, col);
                self.draw_segment(cx - 4.2 * s, cy + 1.6 * s, cx + 0.2 * s, cy + 1.6 * s, t * 0.85, col);
                self.fill_circle(cx + 3.6 * s, cy, 1.5 * s, col);
            }
            RowIcon::Bars => {
                self.fill_rect_solid((cx - 5.5 * s) as i32, (cy + 0.5 * s) as i32, (cx - 3.0 * s) as i32, (cy + 5.5 * s) as i32, col);
                self.fill_rect_solid((cx - 1.2 * s) as i32, (cy - 2.5 * s) as i32, (cx + 1.3 * s) as i32, (cy + 5.5 * s) as i32, col);
                self.fill_rect_solid((cx + 3.0 * s) as i32, (cy - 5.5 * s) as i32, (cx + 5.5 * s) as i32, (cy + 5.5 * s) as i32, col);
            }
            RowIcon::Mouse => {
                self.round_rect(cx - 4.6 * s, cy - 6.8 * s, cx + 4.6 * s, cy + 6.8 * s, 4.4 * s, [0; 4], (1.4 * s).max(1.0), col);
                self.draw_segment(cx, cy - 4.2 * s, cx, cy - 1.2 * s, t * 0.9, col);
            }
            RowIcon::Keyboard => {
                self.round_rect(cx - 7.5 * s, cy - 4.5 * s, cx + 7.5 * s, cy + 4.5 * s, 1.8 * s, [0; 4], (1.3 * s).max(1.0), col);
                for kx in [-4.5, -1.5, 1.5, 4.5] {
                    self.fill_circle(cx + kx * s, cy - 1.4 * s, 0.9 * s, col);
                }
                self.draw_segment(cx - 3.5 * s, cy + 1.8 * s, cx + 3.5 * s, cy + 1.8 * s, t * 0.8, col);
            }
            RowIcon::Swap => {
                self.draw_segment(cx - 5.5 * s, cy - 2.4 * s, cx + 5.5 * s, cy - 2.4 * s, t, col);
                self.draw_segment(cx + 2.8 * s, cy - 4.8 * s, cx + 5.5 * s, cy - 2.4 * s, t, col);
                self.draw_segment(cx + 2.8 * s, cy, cx + 5.5 * s, cy - 2.4 * s, t, col);
                self.draw_segment(cx - 5.5 * s, cy + 2.6 * s, cx + 5.5 * s, cy + 2.6 * s, t, col);
                self.draw_segment(cx - 2.8 * s, cy + 0.2 * s, cx - 5.5 * s, cy + 2.6 * s, t, col);
                self.draw_segment(cx - 2.8 * s, cy + 5.0 * s, cx - 5.5 * s, cy + 2.6 * s, t, col);
            }
            RowIcon::KeyBinds => {
                self.round_rect(cx - 6.8 * s, cy - 5.2 * s, cx + 6.8 * s, cy + 5.2 * s, 1.8 * s, [0; 4], (1.3 * s).max(1.0), col);
                self.draw_segment(cx - 3.6 * s, cy - 1.5 * s, cx + 3.6 * s, cy - 1.5 * s, t * 0.8, col);
                self.draw_segment(cx - 3.6 * s, cy + 1.8 * s, cx + 1.8 * s, cy + 1.8 * s, t * 0.8, col);
            }
            RowIcon::Sun => {
                self.stroke_circle(cx, cy, 3.2 * s, t, col);
                for i in 0..8 {
                    let ang = (i as f32) * std::f32::consts::FRAC_PI_4;
                    let (ca, sa) = (ang.cos(), ang.sin());
                    self.draw_segment(cx + ca * 4.6 * s, cy + sa * 4.6 * s, cx + ca * 6.4 * s, cy + sa * 6.4 * s, t * 0.85, col);
                }
            }
            RowIcon::Power => {
                let r = 5.4 * s;
                let steps = 10usize;
                let a0 = -50.0f32.to_radians();
                let a1 = 230.0f32.to_radians();
                for i in 0..steps {
                    let t0 = a0 + (a1 - a0) * (i as f32 / steps as f32);
                    let t1 = a0 + (a1 - a0) * ((i + 1) as f32 / steps as f32);
                    self.draw_segment(
                        cx + t0.cos() * r,
                        cy + 0.8 * s + t0.sin() * r,
                        cx + t1.cos() * r,
                        cy + 0.8 * s + t1.sin() * r,
                        t,
                        col,
                    );
                }
                self.draw_segment(cx, cy - 6.4 * s, cx, cy - 0.8 * s, t * 1.1, col);
            }
            RowIcon::ActionSave => {
                self.round_rect(cx - 5.8 * s, cy - 5.8 * s, cx + 5.8 * s, cy + 5.8 * s, 2.0 * s, [0; 4], (1.3 * s).max(1.0), col);
                self.draw_segment(cx - 2.6 * s, cy, cx + 2.6 * s, cy, t, col);
                self.draw_segment(cx + 0.4 * s, cy - 2.4 * s, cx + 2.8 * s, cy, t, col);
                self.draw_segment(cx + 0.4 * s, cy + 2.4 * s, cx + 2.8 * s, cy, t, col);
            }
        }
    }

    fn draw_chevron_down(&mut self, cx: f32, cy: f32, s: f32, col: [u8; 4]) {
        let t = (0.95 * s).max(0.7);
        self.draw_segment(cx - 3.8 * s, cy - 1.8 * s, cx, cy + 2.2 * s, t, col);
        self.draw_segment(cx, cy + 2.2 * s, cx + 3.8 * s, cy - 1.8 * s, t, col);
    }

    fn draw_chevron_left(&mut self, cx: f32, cy: f32, s: f32, col: [u8; 4]) {
        let t = (1.05 * s).max(0.75);
        self.draw_segment(cx + 2.2 * s, cy - 4.0 * s, cx - 2.2 * s, cy, t, col);
        self.draw_segment(cx - 2.2 * s, cy, cx + 2.2 * s, cy + 4.0 * s, t, col);
    }

    fn draw_chevron_right(&mut self, cx: f32, cy: f32, s: f32, col: [u8; 4]) {
        let t = (1.05 * s).max(0.75);
        self.draw_segment(cx - 2.2 * s, cy - 4.0 * s, cx + 2.2 * s, cy, t, col);
        self.draw_segment(cx + 2.2 * s, cy, cx - 2.2 * s, cy + 4.0 * s, t, col);
    }

    fn draw_external_open(&mut self, cx: f32, cy: f32, s: f32, col: [u8; 4]) {
        let t = (0.85 * s).max(0.65);
        let a = 4.6 * s;
        self.draw_segment(cx - a, cy - a * 0.2, cx - a, cy + a, t, col);
        self.draw_segment(cx - a, cy + a, cx + a * 0.8, cy + a, t, col);
        self.draw_segment(cx + a * 0.8, cy + a, cx + a * 0.8, cy + a * 0.1, t, col);
        self.draw_segment(cx - a, cy - a * 0.2, cx - a * 0.1, cy - a * 0.2, t, col);
        // Diagonal arrow top-right.
        self.draw_segment(cx - 0.8 * s, cy + 0.8 * s, cx + a, cy - a, t, col);
        self.draw_segment(cx + a * 0.15, cy - a, cx + a, cy - a, t, col);
        self.draw_segment(cx + a, cy - a, cx + a, cy - a * 0.15, t, col);
    }

    fn draw_info_icon(&mut self, cx: f32, cy: f32, s: f32, col: [u8; 4]) {
        let r = 10.5 * s;
        self.stroke_circle(cx, cy, r, (0.95 * s).max(0.75), col);
        self.fill_circle(cx, cy - 4.4 * s, (1.35 * s).max(1.0), col);
        self.draw_segment(cx, cy - 1.2 * s, cx, cy + 5.0 * s, (1.05 * s).max(0.8), col);
    }

    fn draw_arrows_vert(&mut self, cx: f32, cy: f32, s: f32, col: [u8; 4]) {
        let t = (0.9 * s).max(0.7);
        self.draw_segment(cx, cy - 6.0 * s, cx, cy + 6.0 * s, t, col);
        self.draw_segment(cx - 3.2 * s, cy - 3.0 * s, cx, cy - 6.2 * s, t, col);
        self.draw_segment(cx + 3.2 * s, cy - 3.0 * s, cx, cy - 6.2 * s, t, col);
        self.draw_segment(cx - 3.2 * s, cy + 3.0 * s, cx, cy + 6.2 * s, t, col);
        self.draw_segment(cx + 3.2 * s, cy + 3.0 * s, cx, cy + 6.2 * s, t, col);
    }

    fn draw_arrows_horiz(&mut self, cx: f32, cy: f32, s: f32, col: [u8; 4]) {
        let t = (0.9 * s).max(0.7);
        self.draw_segment(cx - 6.5 * s, cy, cx + 6.5 * s, cy, t, col);
        self.draw_segment(cx - 3.5 * s, cy - 3.2 * s, cx - 6.7 * s, cy, t, col);
        self.draw_segment(cx - 3.5 * s, cy + 3.2 * s, cx - 6.7 * s, cy, t, col);
        self.draw_segment(cx + 3.5 * s, cy - 3.2 * s, cx + 6.7 * s, cy, t, col);
        self.draw_segment(cx + 3.5 * s, cy + 3.2 * s, cx + 6.7 * s, cy, t, col);
    }
}

/// Helper: rasterize into RGBA8 directly in `out` when `format == R8G8B8A8_UNORM` (zero extra copy!),
/// or into reusable `rgba_tmp` and encode for `BGRA8`, `R10G10B10A2`, or `RGBA16F`.
fn with_rgba_surface(
    format: DXGI_FORMAT,
    width: u32,
    rows: u32,
    dst_pitch: usize,
    out: &mut Vec<u8>,
    rgba_tmp: &mut Vec<u8>,
    draw: impl FnOnce(&mut RgbaCanvas<'_>),
) {
    if format == DXGI_FORMAT_R8G8B8A8_UNORM {
        let total = dst_pitch * rows as usize;
        out.clear();
        out.resize(total, 0);
        let mut canvas = RgbaCanvas { buf: out.as_mut_slice(), pitch: dst_pitch, width: width as i32, height: rows as i32 };
        draw(&mut canvas);
    } else {
        let rgba_pitch = width as usize * 4;
        rgba_tmp.clear();
        rgba_tmp.resize(rgba_pitch * rows as usize, 0);
        {
            let mut canvas = RgbaCanvas { buf: rgba_tmp.as_mut_slice(), pitch: rgba_pitch, width: width as i32, height: rows as i32 };
            draw(&mut canvas);
        }
        encode_rgba_surface(rgba_tmp, rgba_pitch, width, rows, format, dst_pitch, out);
    }
}

/// Rasterizes the sleek Xiaohu corner FPS pill (`!open`) into `0..rows` of `out`.
/// When `VICTORY_MENU_FAST_STRIP=1`, `rows == strip_height(scale)` (`126 KiB <= 128 KiB` at 1440p).
/// When `VICTORY_MENU_FAST_STRIP` is unset, `rows == full_height`, and `0..strip_height(scale)`
/// is bit-for-bit identical to the fast-strip rasterization.
fn paint_fps_strip_into(text: &str, format: DXGI_FORMAT, scale: u32, pitch: usize, rows: u32, out: &mut Vec<u8>, rgba_tmp: &mut Vec<u8>) {
    if format_bpp(format).is_none() {
        return;
    }
    let (full_w, full_h) = size(scale);
    let rows = (rows.min(full_h) / scale) * scale;
    if rows == 0 {
        out.clear();
        return;
    }
    let pill_w = fps_strip_width(text, scale).min(full_w);
    let pill_h = strip_height(scale).min(rows);
    let fonts = gdi_font::fonts_for_scale(scale);
    let s = scale as f32 / 2.0;

    with_rgba_surface(format, full_w, rows, pitch, out, rgba_tmp, |c| {
        let pw = pill_w as i32;
        let ph = pill_h as i32;
        let border = (1.0 * s).round().max(1.0) as i32;
        let bar_w = (4.0 * s).round().max(2.0) as i32;

        // Deep obsidian glass pill backdrop with subtle vertical sheen (full bleed on top-left
        // viewport corner so CopyTextureRegion leaves zero black corner artifacts over bright sky).
        for y in 0..ph {
            let t = y as f32 / ph.max(1) as f32;
            let col = lerp_rgba([20, 25, 36, 238], [11, 15, 23, 238], t);
            c.fill_rect_solid(0, y, pw, y + 1, col);
        }
        // Subtle warm amber top-left inner sheen beside accent bar.
        let sheen_w = (44.0 * s).round() as i32;
        for x in bar_w..(bar_w + sheen_w).min(pw) {
            let t = 1.0 - (x - bar_w) as f32 / sheen_w.max(1) as f32;
            let a = (t * t * 34.0).round() as u8;
            if a > 0 {
                c.fill_rect_solid(x, 0, x + 1, ph, [245, 168, 36, a]);
            }
        }
        // Crisp outer hairline borders (top, bottom, right) + subtle amber top sheen + glowing amber left bar.
        c.draw_hline(bar_w, pw, 0, border, [62, 74, 96, 220]);
        for x in bar_w..(bar_w + (52.0 * s).round() as i32).min(pw) {
            let t = 1.0 - (x - bar_w) as f32 / (52.0 * s).max(1.0);
            let a = (t * 165.0).round() as u8;
            if a > 0 {
                c.fill_rect_solid(x, 0, x + 1, border, [252, 188, 56, a]);
            }
        }
        c.draw_hline(bar_w, pw, ph - border, border, [62, 74, 96, 225]);
        c.draw_vline(pw - border, 0, ph, border, [72, 84, 108, 225]);
        for y in 0..ph {
            let t = y as f32 / ph.max(1) as f32;
            let bar_col = lerp_rgba([255, 200, 68, 255], [238, 150, 14, 255], t);
            c.fill_rect_solid(0, y, bar_w, y + 1, bar_col);
        }

        // Baseline-align every token on the primary numeric baseline for crisp typographic unity.
        let baseline_y = ph / 2 + fonts.body_bold.cap_height / 2;
        let pad_l = (12.0 * s).round() as i32;
        let tok_gap = (6.0 * s).round().max(2.0) as i32;
        let sep_gap = (16.0 * s).round().max(6.0) as i32;
        let mut x = bar_w + pad_l;
        let mut after_fps = false;
        let mut after_fg = false;
        let mut seen_any = false;

        for tok in text.split_ascii_whitespace() {
            if seen_any {
                if tok == "FG:" || tok == "PAD:" {
                    let sep_x = x + sep_gap / 2;
                    let sep_pad = (6.0 * s).round().max(3.0) as i32;
                    c.draw_vline(sep_x, sep_pad, (ph - sep_pad).max(sep_pad + 1), border, [76, 90, 114, 210]);
                    x += sep_gap;
                } else {
                    x += tok_gap;
                }
            }
            let (face, col) = match tok {
                "FPS:" | "PAD:" => {
                    after_fps = tok == "FPS:";
                    after_fg = false;
                    (&fonts.small_bold, [156, 168, 190, 255])
                }
                "FG:" => {
                    after_fps = false;
                    after_fg = true;
                    (&fonts.small_bold, [246, 174, 42, 255])
                }
                "ON" => {
                    after_fps = false;
                    after_fg = false;
                    (&fonts.body_bold, [64, 226, 128, 255])
                }
                "OFF" => {
                    after_fps = false;
                    after_fg = false;
                    (&fonts.body_bold, [132, 144, 166, 255])
                }
                _ if after_fps => {
                    after_fps = false;
                    (&fonts.body_bold, [252, 254, 255, 255])
                }
                _ if after_fg => {
                    after_fg = false;
                    (&fonts.body_bold, [255, 214, 88, 255])
                }
                _ => (&fonts.small_bold, [206, 214, 228, 255]),
            };
            x = c.draw_text_baseline(face, x, baseline_y, tok, col, 0);
            seen_any = true;
        }
    });
}

/// Splits a formatted setting line `"> LABEL < VALUE > LIVE"` into `(label, value, tail)`.
fn parse_setting_line(line: &str) -> (&str, Option<(&str, &str)>) {
    let content = line
        .strip_prefix("> ")
        .or_else(|| line.strip_prefix("  "))
        .or_else(|| line.strip_prefix('>'))
        .unwrap_or(line.trim_start());
    if let Some(lt) = content.find('<')
        && let Some(gt_rel) = content[lt..].find('>')
    {
        let gt = lt + gt_rel;
        let lbl = content[..lt].trim_end();
        let val = content[lt + 1..gt].trim();
        let tail = content[gt + 1..].trim();
        return (lbl, Some((val, tail)));
    }
    (content.trim(), None)
}

/// Rasterizes the full modern Xiaohu glass F1 overlay menu into `out` (zero per-frame
/// allocations once `out`/`rgba_tmp` are sized). Runs ONLY when `dirty == true` on keypress.
fn paint_menu_into(
    lines: &[String],
    meta: &MenuRenderMeta,
    format: DXGI_FORMAT,
    scale: u32,
    pitch: usize,
    rows: u32,
    out: &mut Vec<u8>,
    rgba_tmp: &mut Vec<u8>,
) {
    if format_bpp(format).is_none() {
        return;
    }
    let (width, full_h) = size(scale);
    let rows = (rows.min(full_h) / scale) * scale;
    if rows == 0 {
        out.clear();
        return;
    }
    let fonts = gdi_font::fonts_for_scale(scale);
    let s = scale as f32 / 2.0;
    let px = |v: f32| (v * s).round() as i32;
    let hairline = (1.0 * s).round().max(1.0) as i32;

    with_rgba_surface(format, width, rows, pitch, out, rgba_tmp, |c| {
        // 1. Main translucent obsidian glass panel with warm Xiaohu golden rim & outer bloom.
        let margin = 10.0 * s;
        let p_x0 = margin;
        let p_y0 = margin;
        let p_x1 = width as f32 - margin;
        let p_y1 = full_h as f32 - margin;
        let panel_r = 15.0 * s;
        c.draw_obsidian_glass_panel(p_x0, p_y0, p_x1, p_y1, panel_r, s);

        let inner_l = px(10.0);
        let inner_r = width as i32 - px(10.0);

        // 2. Header Bar (y = 10..66 at scale=2): Xiaohu geometric emblem + XIAOHU // SETTINGS + F1/ESC CLOSE pill.
        let hdr_top = px(10.0);
        let hdr_bot = px(66.0);
        let hdr_cy = (hdr_top + hdr_bot) / 2;
        c.draw_hline(inner_l + px(1.0), inner_r - px(1.0), hdr_bot, hairline, [64, 74, 94, 155]);

        if let Some(title_line) = lines.first() {
            let trimmed = title_line.trim();
            let (left_part, right_part) = if let Some(pos) = trimmed.rfind("   ") {
                (trimmed[..pos].trim_end(), trimmed[pos..].trim_start())
            } else {
                (trimmed, "")
            };
            // Geometric Xiaohu amber wing emblem on left.
            c.draw_xiaohu_emblem(44.0 * s, hdr_cy as f32, s);
            let mut tx = px(72.0);
            if let Some(rest) = left_part.strip_prefix("XIAOHU") {
                tx = c.draw_text_vcenter(&fonts.brand_bold, tx, hdr_cy, "XIAOHU", [252, 186, 46, 255], px(1.0));
                if let Some(after) = rest.strip_prefix("  //  ") {
                    tx += px(10.0);
                    tx = c.draw_text_vcenter(&fonts.brand_reg, tx, hdr_cy, "//", [122, 136, 160, 255], 0);
                    tx += px(10.0);
                    c.draw_text_vcenter(&fonts.brand_reg, tx, hdr_cy, after, [244, 248, 255, 255], px(0.5));
                } else {
                    c.draw_text_vcenter(&fonts.brand_reg, tx + px(8.0), hdr_cy, rest.trim(), [244, 248, 255, 255], 0);
                }
            } else {
                c.draw_text_vcenter(&fonts.brand_bold, tx, hdr_cy, left_part, [246, 249, 255, 255], 0);
            }

            // Sleek rounded "F1 / ESC  |  CLOSE" pill button on top-right.
            if !right_part.is_empty() {
                let (key_lbl, act_lbl) = if let Some((k, a)) = right_part.split_once(' ') {
                    let pretty_k = match k {
                        "F1/ESC/B" => "F1 / ESC / B",
                        "F1/ESC" => "F1 / ESC",
                        "F2/ESC" => "F2 / ESC",
                        _ => k,
                    };
                    (pretty_k, a.trim())
                } else {
                    (right_part, "")
                };
                let kw = fonts.small_bold.measure(key_lbl, 0);
                let aw = if act_lbl.is_empty() { 0 } else { fonts.small.measure(act_lbl, 0) };
                let pad_x = px(12.0);
                let div_gap = if act_lbl.is_empty() { 0 } else { px(16.0) };
                let pill_w = pad_x * 2 + kw + div_gap + aw;
                let pill_h = px(28.0);
                let px1 = inner_r - px(22.0);
                let px0 = px1 - pill_w;
                let py0 = hdr_cy - pill_h / 2;
                let py1 = py0 + pill_h;
                c.round_rect(
                    px0 as f32,
                    py0 as f32,
                    px1 as f32,
                    py1 as f32,
                    7.5 * s,
                    [22, 28, 39, 218],
                    (1.15 * s).max(1.0),
                    [84, 96, 120, 185],
                );
                let kx = c.draw_text_vcenter(&fonts.small_bold, px0 + pad_x, hdr_cy, key_lbl, [236, 242, 252, 255], 0);
                if !act_lbl.is_empty() {
                    c.draw_vline(kx + div_gap / 2, py0 + px(5.0), py1 - px(5.0), hairline, [68, 80, 102, 170]);
                    c.draw_text_vcenter(&fonts.small, kx + div_gap, hdr_cy, act_lbl, [178, 190, 210, 255], 0);
                }
            }
        }

        // 3. Sub-Header Status Strip (y = 66..104 at scale=2).
        let sub_top = hdr_bot + hairline;
        let sub_bot = px(104.0);
        let sub_cy = (sub_top + sub_bot) / 2;
        c.fill_rect_solid(inner_l + px(1.0), sub_top, inner_r - px(1.0), sub_bot, [18, 23, 34, 118]);
        c.draw_hline(inner_l + px(1.0), inner_r - px(1.0), sub_bot, hairline, [54, 64, 84, 155]);

        let line1 = lines.get(1).map(String::as_str).unwrap_or("").trim();
        let line2 = lines.get(2).map(String::as_str).unwrap_or("").trim();
        if !meta.is_subscreen {
            let mut sx = inner_l + px(22.0);
            sx = c.draw_text_vcenter(&fonts.small_bold, sx, sub_cy, "CHANGES AUTO-SAVE", [198, 208, 224, 255], 0);
            // Decorative mini auto-save indicator pill (matching mockup).
            sx += px(10.0);
            let mt_w = 24.0 * s;
            let mt_h = 12.0 * s;
            c.round_rect(
                sx as f32,
                sub_cy as f32 - mt_h * 0.5,
                sx as f32 + mt_w,
                sub_cy as f32 + mt_h * 0.5,
                mt_h * 0.5,
                [36, 44, 58, 220],
                (1.0 * s).max(1.0),
                [76, 88, 110, 195],
            );
            c.fill_circle(sx as f32 + mt_h * 0.5, sub_cy as f32, mt_h * 0.34, [184, 194, 210, 240]);
            sx += mt_w as i32 + px(16.0);
            c.draw_vline(sx, sub_top + px(10.0), sub_bot - px(10.0), hairline, [64, 76, 98, 165]);
            sx += px(18.0);
            c.glow_dot(sx as f32, sub_cy as f32, 3.8 * s, 7.0 * s, [46, 226, 122, 255]);
            sx += px(11.0);
            sx = c.draw_text_vcenter(&fonts.small_bold, sx, sub_cy, "LIVE", [58, 228, 128, 255], 0);
            sx = c.draw_text_vcenter(&fonts.small, sx, sub_cy, " = INSTANT", [186, 198, 216, 255], 0);

            if !line2.is_empty() {
                sx += px(24.0);
                c.draw_text_vcenter(&fonts.small_bold, sx, sub_cy, line2, [242, 186, 68, 255], 0);
            }
            let counter = format!("{:02} / {:02}", meta.sel_index + 1, meta.total_items);
            let cw = fonts.section.measure(&counter, 0);
            c.draw_text_vcenter(&fonts.section, inner_r - px(22.0) - cw, sub_cy, &counter, [248, 186, 58, 255], 0);
        } else {
            let sx = inner_l + px(22.0);
            let sx = c.draw_text_vcenter(&fonts.small, sx, sub_cy, &format_title_case(line1), [188, 200, 218, 255], 0);
            if !line2.is_empty() {
                c.draw_text_vcenter(&fonts.small_bold, sx + px(24.0), sub_cy, &format_title_case(line2), [245, 188, 66, 255], 0);
            }
        }

        // 4. Body Area (y = 104..678 at scale=2): Left Navigation Sidebar + Main Settings List.
        let body_top_band = sub_bot + hairline;
        let notice_top = px(684.0);
        let sidebar_r = inner_l + px(194.0);

        // Left Navigation Sidebar (vertical divider + 6 category items with glowing active pill).
        c.draw_vline(sidebar_r, body_top_band, notice_top - px(6.0), hairline, [50, 60, 78, 145]);
        let mut sy = body_top_band + px(18.0);
        for &sec in &SidebarSection::ALL {
            let active = sec == meta.active_section;
            let (l1, l2) = sec.lines();
            let item_h = if l2.is_empty() { px(42.0) } else { px(52.0) };
            let pill_x0 = inner_l + px(14.0);
            let pill_x1 = sidebar_r - px(14.0);
            let item_cy = sy + item_h / 2;

            if active {
                // Warm amber-bordered glowing active category pill matching the mockup.
                c.round_rect_hgrad(
                    pill_x0 as f32,
                    sy as f32,
                    pill_x1 as f32,
                    (sy + item_h) as f32,
                    8.0 * s,
                    [72, 50, 20, 224],
                    [34, 28, 22, 198],
                    (1.35 * s).max(1.0),
                    [248, 174, 44, 245],
                );
                // Crisp radiant amber vertical highlight bar inside left edge of active pill.
                c.round_rect(
                    (pill_x0 + px(1.0)) as f32,
                    (sy + px(6.0)) as f32,
                    (pill_x0 + px(4.0)) as f32,
                    (sy + item_h - px(6.0)) as f32,
                    1.5 * s,
                    [255, 194, 58, 255],
                    0.0,
                    [0; 4],
                );
            }
            let icon_col = if active { [252, 188, 52, 255] } else { [156, 170, 192, 255] };
            let text_col = if active { [252, 254, 255, 255] } else { [192, 204, 222, 255] };
            let text_face = if active { &fonts.body_bold } else { &fonts.body };
            c.draw_icon(sec.icon(), (pill_x0 + px(22.0)) as f32, item_cy as f32, s, icon_col);
            let tx = pill_x0 + px(40.0);
            if l2.is_empty() {
                c.draw_text_vcenter(text_face, tx, item_cy, l1, text_col, 0);
            } else {
                c.draw_text_vcenter(text_face, tx, item_cy - px(9.0), l1, text_col, 0);
                c.draw_text_vcenter(text_face, tx, item_cy + px(9.0), l2, text_col, 0);
            }
            sy += item_h + px(10.0);
        }

        // 5. Right Settings List Pane (ROWS = 20 rows, 28px per row at scale=2).
        let list_l = sidebar_r + px(20.0);
        let list_r = inner_r - px(28.0);
        let row_h = px(28.0);
        let list_y0 = body_top_band + px(8.0);
        let ctrl_x = list_l + px(548.0);
        let ctrl_r = list_r - px(10.0);
        let icon_cx = list_l + px(18.0);
        let label_x = list_l + px(44.0);

        for slot in 0..ROWS {
            let line = lines.get(3 + slot).map(String::as_str).unwrap_or("");
            if line.is_empty() {
                continue;
            }
            let ry0 = list_y0 + slot as i32 * row_h;
            let ry1 = ry0 + row_h;
            let rcy = (ry0 + ry1) / 2;
            let rm = meta.body[slot];
            let next_kind = if slot + 1 < ROWS { Some(meta.body[slot + 1].kind) } else { None };

            match rm.kind {
                BodyRowKind::Section => {
                    let title = line.trim().trim_start_matches('-').trim_end_matches('-').trim();
                    let sec_icon = icon_for_section_title(title);
                    c.draw_icon(sec_icon, (list_l + px(12.0)) as f32, rcy as f32, s, [248, 174, 42, 255]);
                    c.draw_text_vcenter(&fonts.section, list_l + px(32.0), rcy, title, [248, 178, 48, 255], px(0.5));
                    c.draw_hline(list_l + px(2.0), list_r, ry1 - px(1.0), hairline, [86, 68, 36, 155]);
                }
                BodyRowKind::Selected | BodyRowKind::PrimaryActionSelected => {
                    // Full-width rounded glowing amber highlight card matching the mockup!
                    c.round_rect_hgrad(
                        list_l as f32,
                        (ry0 + px(1.0)) as f32,
                        list_r as f32,
                        (ry1 - px(1.0)) as f32,
                        7.0 * s,
                        [62, 45, 22, 238],
                        [34, 28, 22, 228],
                        (1.45 * s).max(1.0),
                        [248, 174, 44, 255],
                    );

                    let (raw_lbl, val_opt) = parse_setting_line(line);
                    c.draw_icon(rm.icon, icon_cx as f32, rcy as f32, s, [252, 192, 68, 255]);
                    let disp_lbl = format_title_case(raw_lbl);
                    let lbl_max = if val_opt.is_some() { ctrl_x - px(16.0) } else { ctrl_r - px(80.0) };
                    let lx_end = c.draw_text_vcenter_clipped(&fonts.body_bold, label_x, rcy, lbl_max, &disp_lbl, [254, 254, 255, 255], 0);
                    if rm.is_modified {
                        c.fill_circle((lx_end + px(8.0)) as f32, rcy as f32, 3.0 * s, [248, 178, 46, 255]);
                    }

                    if let Some((raw_val, raw_tail)) = val_opt {
                        let disp_val = format_title_case(raw_val);
                        match rm.control {
                            ControlKind::Toggle { on } => {
                                c.draw_toggle_switch(ctrl_x as f32, rcy as f32, s, on);
                                let mut tx = ctrl_x + px(46.0);
                                let v_col = if on { [78, 234, 138, 255] } else { [220, 228, 240, 255] };
                                tx = c.draw_text_vcenter(&fonts.body_bold, tx, rcy, &disp_val, v_col, 0);
                                if rm.is_live {
                                    c.draw_text_vcenter(&fonts.small_bold, tx + px(8.0), rcy, "(Live)", [68, 228, 132, 255], 0);
                                }
                            }
                            ControlKind::ActionOpen => {
                                c.round_rect(
                                    ctrl_x as f32,
                                    (ry0 + px(3.0)) as f32,
                                    ctrl_r as f32,
                                    (ry1 - px(3.0)) as f32,
                                    5.5 * s,
                                    [48, 36, 18, 215],
                                    (1.2 * s).max(1.0),
                                    [248, 180, 56, 240],
                                );
                                let vw = fonts.body_bold.measure(&disp_val, 0);
                                let vcx = (ctrl_x + ctrl_r - px(22.0) - vw) / 2;
                                c.draw_text_vcenter(&fonts.body_bold, vcx.max(ctrl_x + px(12.0)), rcy, &disp_val, [255, 206, 84, 255], 0);
                                c.draw_external_open((ctrl_r - px(16.0)) as f32, rcy as f32, s, [252, 196, 72, 255]);
                            }
                            _ => {
                                // Selected `<  VALUE  >` pill selector matching `Frame Generation | < 2X >`!
                                c.round_rect(
                                    ctrl_x as f32,
                                    (ry0 + px(3.0)) as f32,
                                    ctrl_r as f32,
                                    (ry1 - px(3.0)) as f32,
                                    5.5 * s,
                                    [24, 20, 16, 218],
                                    (1.25 * s).max(1.0),
                                    [246, 174, 46, 238],
                                );
                                c.draw_chevron_left((ctrl_x + px(16.0)) as f32, rcy as f32, s, [248, 178, 48, 255]);
                                c.draw_chevron_right((ctrl_r - px(16.0)) as f32, rcy as f32, s, [248, 178, 48, 255]);
                                let full_val = if !raw_tail.is_empty() && !matches!(raw_tail, "LIVE" | "*LIVE" | "*") {
                                    format!("{disp_val}  {}", format_title_case(raw_tail))
                                } else {
                                    disp_val
                                };
                                let vw = fonts.body_bold.measure(&full_val, 0);
                                let inner_l_sel = ctrl_x + px(28.0);
                                let inner_r_sel = ctrl_r - px(28.0);
                                let vx = (inner_l_sel + inner_r_sel - vw) / 2;
                                c.draw_text_vcenter_clipped(
                                    &fonts.body_bold,
                                    vx.max(inner_l_sel),
                                    rcy,
                                    inner_r_sel,
                                    &full_val,
                                    [255, 204, 72, 255],
                                    0,
                                );
                            }
                        }
                    } else if rm.control == ControlKind::ActionRow || meta.is_subscreen {
                        let badge = if rm.kind == BodyRowKind::PrimaryActionSelected { "ENTER TO RUN" } else { "ENTER" };
                        let bw = fonts.tiny_bold.measure(badge, 0);
                        let bx0 = ctrl_r - bw - px(20.0);
                        c.round_rect(
                            bx0 as f32,
                            (ry0 + px(4.0)) as f32,
                            ctrl_r as f32,
                            (ry1 - px(4.0)) as f32,
                            5.0 * s,
                            [56, 40, 16, 225],
                            (1.0 * s).max(1.0),
                            [248, 178, 48, 235],
                        );
                        c.draw_text_vcenter(&fonts.tiny_bold, bx0 + px(10.0), rcy, badge, [255, 210, 88, 255], 0);
                    }
                }
                BodyRowKind::Normal | BodyRowKind::PrimaryAction => {
                    let (raw_lbl, val_opt) = parse_setting_line(line);
                    let is_pri = rm.kind == BodyRowKind::PrimaryAction;
                    let icon_col = if is_pri { [248, 180, 52, 255] } else { [176, 188, 208, 235] };
                    let lbl_col = if is_pri { [252, 204, 96, 255] } else { [224, 232, 244, 255] };
                    let lbl_face = if is_pri { &fonts.body_bold } else { &fonts.body };

                    c.draw_icon(rm.icon, icon_cx as f32, rcy as f32, s, icon_col);
                    let disp_lbl = format_title_case(raw_lbl);
                    let lbl_max = if val_opt.is_some() { ctrl_x - px(16.0) } else { ctrl_r - px(24.0) };
                    let lx_end = c.draw_text_vcenter_clipped(lbl_face, label_x, rcy, lbl_max, &disp_lbl, lbl_col, 0);
                    if rm.is_modified {
                        c.fill_circle((lx_end + px(8.0)) as f32, rcy as f32, 2.8 * s, [245, 174, 42, 245]);
                    }

                    if let Some((raw_val, raw_tail)) = val_opt {
                        let disp_val = format_title_case(raw_val);
                        match rm.control {
                            ControlKind::Toggle { on } => {
                                c.draw_toggle_switch(ctrl_x as f32, rcy as f32, s, on);
                                let mut tx = ctrl_x + px(46.0);
                                let v_col = if on { [74, 224, 130, 255] } else { [176, 188, 206, 255] };
                                let v_face = if on { &fonts.body_bold } else { &fonts.body };
                                tx = c.draw_text_vcenter(v_face, tx, rcy, &disp_val, v_col, 0);
                                if rm.is_live {
                                    c.draw_text_vcenter(&fonts.small, tx + px(8.0), rcy, "(Live)", [64, 218, 126, 255], 0);
                                }
                            }
                            ControlKind::ActionOpen => {
                                // Warm amber-bordered "Enter Opens  [↗]" button box matching the mockup!
                                c.round_rect(
                                    ctrl_x as f32,
                                    (ry0 + px(3.0)) as f32,
                                    ctrl_r as f32,
                                    (ry1 - px(3.0)) as f32,
                                    5.5 * s,
                                    [30, 26, 22, 210],
                                    (1.15 * s).max(1.0),
                                    [208, 152, 52, 215],
                                );
                                let vw = fonts.body.measure(&disp_val, 0);
                                let vx = (ctrl_x + ctrl_r - px(20.0) - vw) / 2;
                                c.draw_text_vcenter(&fonts.body, vx.max(ctrl_x + px(12.0)), rcy, &disp_val, [248, 194, 78, 255], 0);
                                c.draw_external_open((ctrl_r - px(16.0)) as f32, rcy as f32, s, [238, 178, 62, 240]);
                            }
                            _ => {
                                // Clean dark rounded dropdown box with right-aligned chevron `v`.
                                c.round_rect(
                                    ctrl_x as f32,
                                    (ry0 + px(3.0)) as f32,
                                    ctrl_r as f32,
                                    (ry1 - px(3.0)) as f32,
                                    5.0 * s,
                                    [20, 26, 37, 218],
                                    (1.05 * s).max(1.0),
                                    [68, 80, 102, 185],
                                );
                                let full_val = if !raw_tail.is_empty() && !matches!(raw_tail, "LIVE" | "*LIVE" | "*") {
                                    format!("{disp_val}  {}", format_title_case(raw_tail))
                                } else {
                                    disp_val
                                };
                                let val_col = if raw_tail.contains("ERR:") {
                                    [255, 138, 108, 255]
                                } else if is_off_value(raw_val) {
                                    [176, 188, 208, 255]
                                } else {
                                    [248, 194, 78, 255]
                                };
                                let live_pad = if rm.is_live { px(52.0) } else { px(26.0) };
                                c.draw_text_vcenter_clipped(
                                    &fonts.body,
                                    ctrl_x + px(14.0),
                                    rcy,
                                    ctrl_r - live_pad,
                                    &full_val,
                                    val_col,
                                    0,
                                );
                                if rm.is_live {
                                    let lw = fonts.small.measure("(Live)", 0);
                                    c.draw_text_vcenter(&fonts.small, ctrl_r - px(26.0) - lw, rcy, "(Live)", [64, 218, 126, 255], 0);
                                }
                                c.draw_chevron_down((ctrl_r - px(14.0)) as f32, rcy as f32, s, [224, 166, 58, 235]);
                            }
                        }
                    } else if is_pri {
                        c.draw_chevron_right((ctrl_r - px(12.0)) as f32, rcy as f32, s, [242, 178, 52, 230]);
                    }

                    // Subtle hairline row divider beneath non-selected rows (unless next row is selected or section).
                    if !matches!(next_kind, Some(BodyRowKind::Selected | BodyRowKind::PrimaryActionSelected | BodyRowKind::Section)) {
                        c.draw_hline(list_l + px(6.0), list_r, ry1 - px(1.0), hairline, [44, 54, 72, 108]);
                    }
                }
            }
        }

        // 6. Sleek rounded scrollbar on far right when scrollable.
        if meta.scroll_total > ROWS {
            let sb_x0 = (inner_r - px(14.0)) as f32;
            let sb_x1 = (inner_r - px(10.0)) as f32;
            let sb_y0 = (list_y0 + px(4.0)) as f32;
            let sb_y1 = (list_y0 + ROWS as i32 * row_h - px(4.0)) as f32;
            let track_h = (sb_y1 - sb_y0).max(1.0);
            c.round_rect(sb_x0, sb_y0, sb_x1, sb_y1, 2.0 * s, [30, 38, 52, 165], 0.0, [0; 4]);
            let thumb_h = ((track_h * ROWS as f32) / meta.scroll_total as f32).max(26.0 * s).min(track_h);
            let max_first = meta.scroll_total - ROWS;
            let clamped = meta.scroll_first.min(max_first);
            let thumb_off = if max_first > 0 { (track_h - thumb_h) * (clamped as f32 / max_first as f32) } else { 0.0 };
            c.round_rect(sb_x0, sb_y0 + thumb_off, sb_x1, sb_y0 + thumb_off + thumb_h, 2.0 * s, [246, 174, 44, 225], 0.0, [0; 4]);
        }

        // 7. Bottom Notice / Info Callout Box (y = 684..748 at scale=2).
        let box_x0 = (inner_l + px(22.0)) as f32;
        let box_x1 = (inner_r - px(22.0)) as f32;
        let box_y0 = notice_top as f32;
        let box_y1 = px(748.0) as f32;
        let box_cy = ((box_y0 + box_y1) * 0.5).round() as i32;

        let (box_fill, box_bd, icon_col, text_col) = if meta.note_active {
            ([44, 33, 18, 226], [242, 168, 44, 228], [255, 198, 66, 255], [255, 226, 148, 255])
        } else {
            ([21, 27, 38, 214], [74, 86, 108, 178], [248, 178, 46, 255], [220, 228, 240, 255])
        };
        c.round_rect(box_x0, box_y0, box_x1, box_y1, 10.0 * s, box_fill, (1.15 * s).max(1.0), box_bd);
        c.draw_info_icon(box_x0 + 28.0 * s, box_cy as f32, s, icon_col);

        // Assemble flowing wrapped notice prose from `about` (lines 24..27) and/or active `note` (line 27).
        let mut about_joined = String::new();
        for idx in 24..27 {
            if let Some(l) = lines.get(idx) {
                let t = l.trim();
                if !t.is_empty() {
                    if !about_joined.is_empty() {
                        about_joined.push(' ');
                    }
                    about_joined.push_str(t);
                }
            }
        }
        let raw_note = lines.get(27).map(String::as_str).unwrap_or("").trim();
        let notice_prose = if meta.note_active && !raw_note.is_empty() {
            if about_joined.is_empty() {
                format_sentence_case(raw_note)
            } else {
                format!("{} - {}", format_sentence_case(raw_note), format_sentence_case(&about_joined))
            }
        } else if !about_joined.is_empty() {
            format_sentence_case(&about_joined)
        } else {
            "Changes auto-save to victory-settings.txt. Items marked with an amber dot apply at next start unless tagged (Live).".to_owned()
        };

        let text_x = (box_x0 + 54.0 * s).round() as i32;
        // Keep notice lines cleanly balanced (~760px max line length at 1440p) for easy scanning.
        let text_max_w = (box_x1 - box_x0 - 74.0 * s).min(780.0 * s).round().max(60.0) as i32;
        let wrapped = wrap_text(&fonts.body, &notice_prose, text_max_w, 2);
        if wrapped.len() == 1 {
            c.draw_text_vcenter(&fonts.body, text_x, box_cy, &wrapped[0], text_col, 0);
        } else if wrapped.len() >= 2 {
            let gap = px(11.0);
            c.draw_text_vcenter(&fonts.body, text_x, box_cy - gap, &wrapped[0], text_col, 0);
            c.draw_text_vcenter(&fonts.body, text_x, box_cy + gap, &wrapped[1], text_col, 0);
        }

        // 8. Bottom Keybind Footer Bar (y = 754..806 at scale=2).
        let foot_top = px(754.0);
        let foot_cy = (foot_top + (full_h as i32 - px(10.0))) / 2;
        c.draw_hline(inner_l + px(18.0), inner_r - px(18.0), foot_top, hairline, [50, 60, 78, 128]);

        let close_cap = if meta.is_subscreen { "ESC" } else { "F1" };
        let close_act = if meta.is_subscreen { "BACK" } else { "CLOSE" };

        let cap_pad = px(8.0);
        let cap_h = px(20.0);
        let enter_cap_w = fonts.tiny_bold.measure("Enter", 0) + cap_pad * 2;
        let close_cap_w = fonts.tiny_bold.measure(close_cap, 0) + cap_pad * 2;

        let g1_w = px(20.0) + fonts.small_bold.measure("UP/DOWN", 0) + px(7.0) + fonts.small.measure("MOVE", 0);
        let g2_w = px(22.0) + fonts.small_bold.measure("L/R", 0) + px(7.0) + fonts.small.measure("CHANGE", 0);
        let g3_w = enter_cap_w + px(8.0) + fonts.small_bold.measure("ENTER", 0) + px(7.0) + fonts.small.measure("APPLY", 0);
        let g4_w = close_cap_w + px(8.0) + fonts.small.measure(close_act, 0);
        let group_gap = px(44.0);
        let total_w = g1_w + g2_w + g3_w + g4_w + group_gap * 3;
        let mut fx = (width as i32 - total_w) / 2;

        // Group 1: ↕ UP/DOWN MOVE
        c.draw_arrows_vert((fx + px(6.0)) as f32, foot_cy as f32, s, [224, 232, 244, 240]);
        fx += px(20.0);
        fx = c.draw_text_vcenter(&fonts.small_bold, fx, foot_cy, "UP/DOWN", [248, 178, 48, 255], 0);
        fx = c.draw_text_vcenter(&fonts.small, fx + px(7.0), foot_cy, "MOVE", [204, 214, 228, 255], 0);
        fx += group_gap;

        // Group 2: ↔ L/R CHANGE
        c.draw_arrows_horiz((fx + px(7.0)) as f32, foot_cy as f32, s, [224, 232, 244, 240]);
        fx += px(22.0);
        fx = c.draw_text_vcenter(&fonts.small_bold, fx, foot_cy, "L/R", [248, 178, 48, 255], 0);
        fx = c.draw_text_vcenter(&fonts.small, fx + px(7.0), foot_cy, "CHANGE", [204, 214, 228, 255], 0);
        fx += group_gap;

        // Group 3: [Enter] ENTER APPLY
        c.round_rect(
            fx as f32,
            (foot_cy - cap_h / 2) as f32,
            (fx + enter_cap_w) as f32,
            (foot_cy + cap_h / 2) as f32,
            4.5 * s,
            [24, 30, 42, 224],
            (1.1 * s).max(1.0),
            [118, 130, 154, 210],
        );
        c.draw_text_vcenter(&fonts.tiny_bold, fx + cap_pad, foot_cy, "Enter", [236, 242, 252, 255], 0);
        fx += enter_cap_w + px(8.0);
        fx = c.draw_text_vcenter(&fonts.small_bold, fx, foot_cy, "ENTER", [248, 178, 48, 255], 0);
        fx = c.draw_text_vcenter(&fonts.small, fx + px(7.0), foot_cy, "APPLY", [204, 214, 228, 255], 0);
        fx += group_gap;

        // Group 4: [F1] CLOSE (or [ESC] BACK)
        c.round_rect(
            fx as f32,
            (foot_cy - cap_h / 2) as f32,
            (fx + close_cap_w) as f32,
            (foot_cy + cap_h / 2) as f32,
            4.5 * s,
            [24, 30, 42, 224],
            (1.1 * s).max(1.0),
            [118, 130, 154, 210],
        );
        c.draw_text_vcenter(&fonts.tiny_bold, fx + cap_pad, foot_cy, close_cap, [236, 242, 252, 255], 0);
        fx += close_cap_w + px(8.0);
        c.draw_text_vcenter(&fonts.small, fx, foot_cy, close_act, [204, 214, 228, 255], 0);
    });
}

#[cfg(test)]
fn painted_fps_rows(text: &str, format: DXGI_FORMAT, scale: u32, pitch: usize, rows: u32) -> Vec<u8> {
    let mut out = Vec::new();
    let mut tmp = Vec::new();
    paint_fps_strip_into(text, format, scale, pitch, rows, &mut out, &mut tmp);
    out
}

#[cfg(test)]
fn painted_menu(lines: &[String], meta: &MenuRenderMeta, format: DXGI_FORMAT, scale: u32, pitch: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut tmp = Vec::new();
    paint_menu_into(lines, meta, format, scale, pitch, size(scale).1, &mut out, &mut tmp);
    out
}

/// Lazy alpha-blended 1-quad GPU blitter used ONLY while the F1 menu is open (`open == true`),
/// delivering true translucent obsidian glass, subpixel rounded corners, and golden bloom over
/// the live game viewport. Never created or invoked during closed gameplay (`0.000 ms` FPS cost).
const BLIT_HLSL: &str = r#"
#define RS "DescriptorTable(SRV(t0, numDescriptors=1), visibility=SHADER_VISIBILITY_PIXEL), RootConstants(num32BitConstants=2, b0, visibility=SHADER_VISIBILITY_PIXEL)"
Texture2D<float4> hud : register(t0);
cbuffer Params : register(b0) { float2 origin; };
struct V { float4 pos : SV_Position; };
[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    V v;
    float2 uv = float2((id << 1) & 2, id & 2);
    v.pos = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
[RootSignature(RS)]
float4 ps(V v) : SV_Target {
    int2 p = int2(v.pos.xy - origin);
    return hud.Load(int3(p, 0));
}
"#;

struct MenuBlitter {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    tex: ID3D12Resource,
    tex_used: bool,
}

// SAFETY: D3D12 interfaces are free-threaded; mutated only under the presenter's lock.
unsafe impl Send for MenuBlitter {}

impl MenuBlitter {
    fn new(host: &Host, format: DXGI_FORMAT, (width, height): (u32, u32)) -> windows::core::Result<Self> {
        use windows::core::s;
        let vs = super::compile(BLIT_HLSL, s!("vs"), s!("vs_5_1"))?;
        let ps = super::compile(BLIT_HLSL, s!("ps"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: live D3D12 device and valid compiled shader blobs / descriptors.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &ps)?;
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs),
                PS: code(&ps),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            desc.RTVFormats[0] = format;
            let rt = &mut desc.BlendState.RenderTarget[0];
            rt.BlendEnable = true.into();
            rt.SrcBlend = D3D12_BLEND_SRC_ALPHA;
            rt.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
            rt.BlendOp = D3D12_BLEND_OP_ADD;
            rt.SrcBlendAlpha = D3D12_BLEND_ONE;
            rt.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
            rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
            rt.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
            let pso: ID3D12PipelineState = host.device.CreateGraphicsPipelineState(&desc)?;

            let heap: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;

            let mut tex: Option<ID3D12Resource> = None;
            host.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(width),
                    Height: height,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut tex,
            )?;
            let tex = tex.ok_or_else(windows::core::Error::empty)?;
            let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            };
            host.device.CreateShaderResourceView(Some(&tex), Some(&srv_desc), heap.GetCPUDescriptorHandleForHeapStart());
            Ok(Self { root, pso, heap, tex, tex_used: false })
        }
    }

    fn draw(
        &mut self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        upload: &ID3D12Resource,
        format: DXGI_FORMAT,
        pitch: u32,
        full_size: (u32, u32),
        rect: (u32, u32, u32, u32),
        need_upload: bool,
    ) {
        let (x, y, w, h) = rect;
        // SAFETY: open command list, live resources, valid states (`back` arrives & leaves in COPY_DEST).
        unsafe {
            if need_upload || !self.tex_used {
                if self.tex_used {
                    list.ResourceBarrier(&[transition(
                        &self.tex,
                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                } else {
                    list.ResourceBarrier(&[transition(
                        &self.tex,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                }
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(upload),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: format,
                                Width: full_size.0,
                                Height: full_size.1,
                                Depth: 1,
                                RowPitch: pitch,
                            },
                        },
                    },
                };
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&self.tex),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                list.ResourceBarrier(&[transition(
                    &self.tex,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                )]);
                self.tex_used = true;
            }

            list.ResourceBarrier(&[transition(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
            let rtv = host.rtv(Some(back), None);
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            list.SetGraphicsRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            list.SetGraphicsRootDescriptorTable(0, self.heap.GetGPUDescriptorHandleForHeapStart());
            list.SetGraphicsRoot32BitConstant(1, (x as f32).to_bits(), 0);
            list.SetGraphicsRoot32BitConstant(1, (y as f32).to_bits(), 1);
            list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: x as f32,
                TopLeftY: y as f32,
                Width: w as f32,
                Height: h as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            list.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
                left: x as i32,
                top: y as i32,
                right: (x + w) as i32,
                bottom: (y + h) as i32,
            }]);
            list.DrawInstanced(3, 1, 0, 0);
            list.ResourceBarrier(&[transition(back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST)]);
        }
    }
}

/// Tracks what region of `Buffers::card` is currently valid so a strip-only
/// upload while the menu is closed always triggers a full-menu upload on open,
/// leaving zero stale pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct UploadState {
    fresh_bytes: u64,
    partial: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UploadDecision {
    upload: bool,
    rows: u32,
    bytes: u64,
    is_strip: bool,
}

impl UploadState {
    fn plan(
        &self,
        changed: bool,
        painted_matches: bool,
        strip_only: bool,
        fast_strip: bool,
        scale: u32,
        pitch: u32,
    ) -> UploadDecision {
        let need_full_refresh = !strip_only && self.partial;
        let upload = changed || !painted_matches || need_full_refresh;
        let rows = upload_rows(scale, strip_only, fast_strip);
        let full_rows = size(scale).1;
        let bytes = u64::from(pitch) * u64::from(rows);
        let is_strip = rows < full_rows;
        UploadDecision { upload, rows, bytes, is_strip }
    }

    fn record_write(&mut self, decision: UploadDecision) {
        self.fresh_bytes = decision.bytes;
        self.partial = decision.is_strip;
    }

    fn take_copy_bytes(&mut self) -> u64 {
        std::mem::take(&mut self.fresh_bytes)
    }
}

struct Buffers {
    format: DXGI_FORMAT,
    scale: u32,
    pitch: u32,
    total_bytes: u64,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    card: ID3D12Resource,
    blitter: Option<MenuBlitter>,
    blitter_failed: bool,
    turn: usize,
    state: UploadState,
    scratch: Vec<u8>,
    rgba_tmp: Vec<u8>,
    /// The card's buffer was copied into before (it is in the copy-source state;
    /// at first it is in the common state, promoted by the first copy).
    used: bool,
}

// SAFETY: free-threaded resources, and memory only written under the presenter's lock.
unsafe impl Send for Buffers {}

impl Buffers {
    fn new(host: &Host, format: DXGI_FORMAT, scale: u32) -> Option<Buffers> {
        let (width, height) = size(scale);
        let pitch = (width * format_bpp(format)? as u32).next_multiple_of(256);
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
        Some(Buffers {
            format,
            scale,
            pitch,
            total_bytes: bytes,
            uploads,
            card: card?,
            blitter: None,
            blitter_failed: false,
            turn: 0,
            state: UploadState::default(),
            scratch: Vec::new(),
            rgba_tmp: Vec::new(),
            used: false,
        })
    }

    fn write_fps_strip(&mut self, text: &str, decision: UploadDecision) {
        paint_fps_strip_into(text, self.format, self.scale, self.pitch as usize, decision.rows, &mut self.scratch, &mut self.rgba_tmp);
        debug_assert_eq!(self.scratch.len() as u64, decision.bytes);
        self.commit_scratch(decision);
    }

    fn write_menu(&mut self, lines: &[String], meta: &MenuRenderMeta, decision: UploadDecision) {
        paint_menu_into(lines, meta, self.format, self.scale, self.pitch as usize, decision.rows, &mut self.scratch, &mut self.rgba_tmp);
        debug_assert_eq!(self.scratch.len() as u64, decision.bytes);
        self.commit_scratch(decision);
    }

    fn commit_scratch(&mut self, decision: UploadDecision) {
        self.turn = (self.turn + 1) % UPLOADS;
        // SAFETY: `self.scratch.len() <= self.total_bytes` fits inside the mapped upload buffer,
        // which the card read frames ago (UPLOADS = 4 ring).
        unsafe { std::ptr::copy_nonoverlapping(self.scratch.as_ptr(), self.uploads[self.turn].1, self.scratch.len()) };
        self.state.record_write(decision);
    }
}

/// Formats the F1 `FRAME GENERATION` row when NVIDIA VFG is selected, surfacing
/// the compact failure tag (`1X OUT (ERR: ...)`) when VFG is inactive due to an error.
fn vfg_framegen_row(
    cursor: char,
    label: &str,
    shown: &str,
    vfg_shown: u32,
    vfg_error: Option<&str>,
) -> String {
    let Some(err) = vfg_error else {
        return format!("{cursor} {label:<27} < {shown} > {vfg_shown}X OUT");
    };
    let full_prefix = format!("{cursor} {label:<27} < {shown} > {vfg_shown}X OUT (ERR: ");
    if full_prefix.len() + 5 <= COLUMNS as usize {
        let room = (COLUMNS as usize).saturating_sub(full_prefix.len() + 1);
        format!("{full_prefix}{})", super::vfg::short_error_tag(err, room))
    } else {
        let compact_prefix = format!("{cursor} {label:<27} < {shown} > {vfg_shown}X ERR:");
        let room = (COLUMNS as usize).saturating_sub(compact_prefix.len());
        format!("{compact_prefix}{}", super::vfg::short_error_tag(err, room))
    }
}

/// Three-line F1 about-box showing the exact NVIDIA VFG failure reason.
fn vfg_error_about(reason: &str) -> [String; 3] {
    [
        "NVIDIA VFG FAILED (SHOWING 1X RENDERED FRAMES):".to_owned(),
        super::vfg::short_error(reason, COLUMNS as usize),
        "TRY F1 > FRAME GEN TYPE > FSR 3 (2X) OR CHECK LOG".to_owned(),
    ]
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
    /// Last NVIDIA VFG `WorkerSession` error when VFG is selected but not active.
    vfg_error: Option<String>,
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
    /// True once clean exit (`WM_SYSCOMMAND(SC_CLOSE)`) has been requested so repeated presses
    /// do not post duplicate close messages while suspend and pipeline cache save run.
    exiting: bool,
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
        let mut menu = Menu { started: values.clone(), values, at: 0, note: String::new(), changed: true, vfg_supported: super::vfg::supported(), vfg_shown: 1, vfg_error: None, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, binds_direct: false, mapper_menu: None, exiting: false };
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
        self.lines_with_meta().0
    }

    fn lines_with_meta(&self) -> (Vec<String>, MenuRenderMeta) {
        if let Some(m) = &self.mapper_menu {
            let lines = m.lines();
            let meta = meta_from_cursor_lines(&lines, false, SidebarSection::Controls);
            return (lines, meta);
        }
        if self.picking {
            let lines = self.pick_lines();
            let mut meta = meta_from_cursor_lines(&lines, !self.note.is_empty(), SidebarSection::Actions);
            let total = self.imports.len() + 1;
            let visible = ROWS.saturating_sub(usize::from(self.imports.is_empty()));
            meta.scroll_total = total;
            meta.scroll_first = self.import_at.saturating_sub(visible / 2).min(total.saturating_sub(visible));
            meta.sel_index = self.import_at;
            meta.total_items = total;
            return (lines, meta);
        }
        if let Some(b) = &self.binds {
            let lines = self.bind_lines(b);
            let mut meta = meta_from_cursor_lines(&lines, !self.note.is_empty(), SidebarSection::Controls);
            let total = b.rows() + 1;
            meta.scroll_total = total;
            meta.scroll_first = b.at.saturating_sub(ROWS / 2).min(total.saturating_sub(ROWS));
            meta.sel_index = b.at;
            meta.total_items = total;
            return (lines, meta);
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum DisplayRow {
            Section(&'static str),
            Row(usize),
        }

        let rows = self.rows();
        let total_items = rows.len();
        let sel_item = rows.iter().position(|r| *r == self.at).unwrap_or(0);
        let mut display = Vec::with_capacity(rows.len() + 6);
        for &r in &rows {
            if let Some(title) = section_before(r) {
                display.push(DisplayRow::Section(title));
            }
            display.push(DisplayRow::Row(r));
        }
        let total_display = display.len();
        let sel_disp = display.iter().position(|d| *d == DisplayRow::Row(self.at)).unwrap_or(0);
        let mut first = sel_disp.saturating_sub(ROWS / 2).min(total_display.saturating_sub(ROWS));
        if first > 0 && sel_disp == first && matches!(display[first - 1], DisplayRow::Section(_)) {
            first -= 1;
        }

        let mut out = vec![
            "XIAOHU  //  SETTINGS                 F1/ESC/B CLOSE".to_owned(),
            format!("CHANGES AUTO-SAVE   LIVE = INSTANT        {:02} / {:02}", sel_item + 1, total_items),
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

        let mut meta = MenuRenderMeta {
            body: [BodyRowMeta::default(); ROWS],
            active_section: SidebarSection::for_row(self.at),
            scroll_total: total_display,
            scroll_first: first,
            sel_index: sel_item,
            total_items,
            note_active: !self.note.is_empty(),
            is_subscreen: false,
        };
        for (slot, &entry) in display[first..(first + ROWS).min(total_display)].iter().enumerate() {
            match entry {
                DisplayRow::Section(title) => {
                    meta.body[slot] = BodyRowMeta {
                        kind: BodyRowKind::Section,
                        icon: icon_for_section_title(title),
                        control: ControlKind::None,
                        is_live: false,
                        is_modified: false,
                    };
                    out.push(format!("  -- {title} --").chars().take(COLUMNS as usize).collect());
                }
                DisplayRow::Row(row) => {
                    let selected = row == self.at;
                    let cursor = if selected { '>' } else { ' ' };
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
                        let is_live_row = live(item);
                        let is_mod = *value != self.started[row];
                        let control = if item.var == BINDS {
                            ControlKind::ActionOpen
                        } else if is_toggle_item(item) {
                            ControlKind::Toggle { on: is_on_value(&shown) }
                        } else {
                            ControlKind::Dropdown
                        };
                        meta.body[slot] = BodyRowMeta {
                            kind: if selected { BodyRowKind::Selected } else { BodyRowKind::Normal },
                            icon: icon_for_item(item.var),
                            control,
                            is_live: is_live_row,
                            is_modified: is_mod,
                        };
                        let mark = if is_mod { if is_live_row { " *LIVE" } else { " *" } } else if is_live_row { " LIVE" } else { "" };
                        if item.var == FRAMEGEN && (super::vfg::selected() || self.vfg_error.is_some()) {
                            vfg_framegen_row(cursor, item.label, &shown, self.vfg_shown, self.vfg_error.as_deref())
                        } else {
                            format!("{cursor} {:<28} < {shown} >{mark}", item.label)
                        }
                    } else {
                        let action_idx = row - ITEMS.len();
                        meta.body[slot] = BodyRowMeta {
                            kind: match (action_idx == RESTART_ACTION, selected) {
                                (true, true) => BodyRowKind::PrimaryActionSelected,
                                (true, false) => BodyRowKind::PrimaryAction,
                                (false, true) => BodyRowKind::Selected,
                                (false, false) => BodyRowKind::Normal,
                            },
                            icon: icon_for_action(action_idx),
                            control: ControlKind::ActionRow,
                            is_live: false,
                            is_modified: false,
                        };
                        if action_idx == EXIT && self.at == row && self.note == CONFIRM_EXIT {
                            format!("{cursor} {CONFIRM_EXIT_ROW}")
                        } else {
                            format!("{cursor} {}", ACTIONS[action_idx])
                        }
                    };
                    out.push(line.chars().take(COLUMNS as usize).collect());
                }
            }
        }
        while out.len() < 3 + ROWS {
            out.push(String::new());
        }
        out.push(String::new());
        let vfg_err_about = if ITEMS
            .get(self.at)
            .is_some_and(|i| i.var == FRAMEGEN || i.var == FG_TYPE || i.var == VFG_QUALITY)
        {
            self.vfg_error.as_deref().map(vfg_error_about)
        } else {
            None
        };
        let about: [String; 3] = if self.at == ITEMS.len() + EXIT {
            ABOUT_EXIT.map(str::to_owned)
        } else if self.at == ITEMS.len() + PRELOAD {
            ABOUT_PRELOAD.map(str::to_owned)
        } else if self.at == ITEMS.len() + EXPORT {
            ABOUT_EXPORT.map(str::to_owned)
        } else if self.at == ITEMS.len() + IMPORT {
            ABOUT_IMPORT.map(str::to_owned)
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == "VICTORY_MNK")
            && self.values[self.at] == "foxhound"
        {
            ABOUT_FOXHOUND.map(str::to_owned)
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == "VICTORY_MNK")
            && self.values[self.at] == "mapper"
        {
            ABOUT_MAPPER.map(str::to_owned)
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == HW_RT) {
            ABOUT_HW_RT.map(str::to_owned)
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == DS5_ICONS) {
            ABOUT_DS5_ICONS.map(str::to_owned)
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == DS5_TRIGGERS) {
            ABOUT_DS5_TRIGGERS.map(str::to_owned)
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == S_RES) {
            ABOUT_S_RES.map(str::to_owned)
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == DLSS)
            && !matches!(self.values[self.at].as_str(), "" | "off")
            && std::env::var_os("VICTORY_STREAMLINE_DIR").is_none()
        {
            ABOUT_NO_DLSS.map(str::to_owned)
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == FG_TYPE)
            && self.vfg_supported
            && self.values[self.at] == "vfg"
            && super::vfg::runtime_dir().is_none()
        {
            ABOUT_NO_VFG.map(str::to_owned)
        } else if let Some(lines) = vfg_err_about {
            lines
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == FRAMEGEN && !live(i))
            && !matches!(self.values[self.at].as_str(), "" | "0")
        {
            ABOUT_FRAMEGEN_RESTART.map(str::to_owned)
        } else if ITEMS.get(self.at).is_some_and(|i| i.var == FRAMEGEN || i.var == FG_TYPE)
            && self.fsr_capped()
        {
            ABOUT_FSR_MAX.map(str::to_owned)
        } else {
            [String::new(), String::new(), String::new()]
        };
        out.extend(about);
        out.push(if self.note.is_empty() { "* = CHANGED: APPLIES AT NEXT START UNLESS LIVE".to_owned() } else { self.note.clone() });
        out.push(FOOTER.to_owned());
        (out, meta)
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
                crate::foxhound::Profile::OnFoot => "XIAOHU  //  ON FOOT KEY BINDINGS            ESC BACK",
                crate::foxhound::Profile::Driving => "XIAOHU  //  DRIVING KEY BINDINGS            ESC BACK",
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
        out.push(FOOTER.to_owned());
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
        out.push(FOOTER.to_owned());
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
        self.save_to(&path)
    }

    fn save_to(&mut self, path: &std::path::Path) -> bool {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let old = std::fs::read_to_string(path).unwrap_or_default();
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
        match std::fs::write(path, text) {
            Ok(()) => {
                tracing::info!(path = %path.display(), "settings menu: saved");
                self.started = self.values.clone();
                self.note = if std::env::var_os("VICTORY_MENU_FILE").is_some() {
                    "SAVED. APPLIES AT THE NEXT START"
                } else {
                    // Started some other way (a script, another launcher): the file `victory play`
                    // reads at every start, which this start did not.
                    "SAVED. APPLIES WHEN XIAOHU (VICTORY.EXE) STARTS"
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
                // Stop pad motors and release DualSense adaptive triggers before ending the process.
                crate::run_on_menu_exit();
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

    /// Requests a clean window close (no restart process, no hard kill here) so lifecycle
    /// suspends the title, flushes saves, stops rumble, and writes `host-pipelines.bin`.
    fn exit_game(&mut self, close_game: impl FnOnce() -> bool) {
        if self.exiting {
            EXITING_NOTE.clone_into(&mut self.note);
            return;
        }
        if close_game() {
            self.exiting = true;
            EXITING_NOTE.clone_into(&mut self.note);
        } else {
            EXIT_FAILED_NOTE.clone_into(&mut self.note);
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
        self.handle_key_with(mode, vk, open, open_binds, request_clean_exit);
    }

    /// Handles one queued key press with an injectable clean-exit action for unit testing.
    fn handle_key_with(
        &mut self,
        mode: KbmMode,
        vk: u16,
        open: &mut bool,
        open_binds: impl FnOnce() -> Option<binds::Binds>,
        close_game: impl FnOnce() -> bool,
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
        // Esc/B while EXIT GAME confirmation is armed cancels the prompt without closing the menu.
        if *open && vk == VK_ESCAPE && self.note == CONFIRM_EXIT {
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
        // Only an Enter/A right after the first one starts a preload, an import, or exits the game.
        let confirmed_preload = self.note == CONFIRM_PRELOAD;
        let confirmed_import = self.note == CONFIRM_IMPORT;
        let confirmed_exit = self.note == CONFIRM_EXIT;
        if confirmed_preload || confirmed_import || confirmed_exit {
            self.note.clear();
        }
        if self.picking {
            let (n, back) = (self.imports.len() + 1, self.import_at >= self.imports.len());
            match vk {
                VK_UP => self.import_at = (self.import_at + n - 1) % n,
                VK_DOWN => self.import_at = (self.import_at + 1) % n,
                VK_RETURN if back => self.picking = false,
                VK_RETURN if !confirmed_import => self.note = CONFIRM_IMPORT.to_owned(),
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
                RESTART_ACTION => {
                    if self.save() {
                        self.restart(false, Asked::Press);
                    }
                }
                EXIT if self.exiting => EXITING_NOTE.clone_into(&mut self.note),
                EXIT if !confirmed_exit => self.note = CONFIRM_EXIT.to_owned(),
                EXIT => self.exit_game(close_game),
                PRELOAD if !confirmed_preload => self.note = CONFIRM_PRELOAD.to_owned(),
                PRELOAD => {
                    if self.save() {
                        self.restart(true, Asked::Press);
                    }
                }
                RESET_ACTION => self.reset(),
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
        let vfg_error = if super::vfg::selected() && !super::vfg::active() {
            super::vfg::last_error()
        } else {
            None
        };
        if self.vfg_shown != shown || self.vfg_error != vfg_error {
            self.vfg_shown = shown;
            self.vfg_error = vfg_error;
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
        let painted_matches = self.painted == line;
        if !painted_matches {
            self.painted = line.clone();
            self.changed = true;
        }
        let fast_strip = fast_strip_enabled();
        let strip_only = line.is_some();
        let decision = self
            .buffers
            .as_ref()
            .map(|b| b.state.plan(self.changed, painted_matches, strip_only, fast_strip, b.scale, b.pitch));
        let full_menu = match decision {
            Some(d) if d.upload && line.is_none() => Some(self.lines_with_meta()),
            _ => None,
        };
        let Some(buffers) = &mut self.buffers else { return };
        if let Some(decision) = decision
            && decision.upload
        {
            self.changed = false;
            if let Some(fps_text) = line.as_deref() {
                buffers.write_fps_strip(fps_text, decision);
            } else if let Some((lines, meta)) = &full_menu {
                buffers.write_menu(lines, meta, decision);
            }
        }
        // The whole box in the middle, or of it the first line's part in the corner.
        let (w, h) = match &line {
            Some(l) => (fps_strip_width(l, scale), strip_height(scale)),
            None => size(scale),
        };
        let (w, h) = (w.min(width), h.min(height));
        let (x, y) = if line.is_some() { (0, 0) } else { ((width - w) / 2, (height - h) / 2) };
        let list = &list.list;

        // While the F1 menu is open (`line.is_none()`), lazily initialize the 1-quad alpha-blended
        // GPU blitter for translucent obsidian glass + anti-aliased rounded corners over the game.
        // During gameplay (`!open`, `line.is_some()`), strictly use the zero-barrier CopyTextureRegion
        // path (`<= 128 KiB` strip via VICTORY_MENU_FAST_STRIP=1) for 0.000 ms gameplay cost.
        if line.is_none() && buffers.blitter.is_none() && !buffers.blitter_failed {
            match MenuBlitter::new(host, format, size(scale)) {
                Ok(blitter) => buffers.blitter = Some(blitter),
                Err(err) => {
                    tracing::warn!(error = %err, "settings menu: alpha blitter unavailable; falling back to CopyTextureRegion");
                    buffers.blitter_failed = true;
                }
            }
        }

        if line.is_none()
            && let Some(blitter) = buffers.blitter.as_mut()
        {
            let copy_bytes = buffers.state.take_copy_bytes();
            blitter.draw(
                host,
                list,
                back,
                &buffers.uploads[buffers.turn].0,
                format,
                buffers.pitch,
                size(scale),
                (x, y, w, h),
                copy_bytes > 0,
            );
            return;
        }

        // SAFETY: an open list and live resources; the box lies within both.
        unsafe {
            let copy_bytes = buffers.state.take_copy_bytes();
            if copy_bytes > 0 {
                if std::mem::replace(&mut buffers.used, true) {
                    list.ResourceBarrier(&[transition(&buffers.card, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
                }
                if copy_bytes < buffers.total_bytes {
                    list.CopyBufferRegion(&buffers.card, 0, &buffers.uploads[buffers.turn].0, 0, copy_bytes);
                } else {
                    list.CopyResource(&buffers.card, &buffers.uploads[buffers.turn].0);
                }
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
            let path = std::env::var_os("VICTORY_MNK_BINDINGS")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
                .or_else(|| {
                    if std::env::var("VICTORY_MNK").ok().as_deref().map(str::trim) != Some("1") {
                        return None;
                    }
                    let home = std::env::var_os("VICTORY_HOME")
                        .filter(|v| !v.is_empty())
                        .map(PathBuf::from)
                        .or_else(|| {
                            std::env::var_os("LOCALAPPDATA")
                                .filter(|v| !v.is_empty())
                                .map(|d| PathBuf::from(d).join("victory"))
                        })?;
                    Some(home.join("bindings.ini"))
                })?;
            Self::read(path)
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
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, vfg_error: None, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, binds_direct: false, mapper_menu: None, exiting: false };
        menu.started = menu.values.clone();
        // A file saved by hand with a byte-order mark: its first line is kept over the save.
        std::fs::create_dir_all(&home).unwrap();
        std::fs::write(home.join("victory-settings.txt"), b"\xEF\xBB\xBFVICTORY_HAND=1\r\nVICTORY_OTHER=2\r\n").unwrap();
        let dlss = ITEMS.iter().position(|i| i.var == "VICTORY_MENU_DLSS").expect("in the menu");
        menu.change_and_save(dlss, 1);
        let text = std::fs::read_to_string(home.join("victory-settings.txt")).expect("saved without a save line");
        assert!(text.contains("VICTORY_MENU_DLSS=quality"), "{text}");
        assert!(text.contains("\r\nVICTORY_HAND=1\r\nVICTORY_OTHER=2\r\n") && !text.contains('\u{FEFF}'), "{text}");
        assert_eq!(menu.note, "SAVED. APPLIES WHEN XIAOHU (VICTORY.EXE) STARTS");
        // Every note fits the box and has its letters.
        for note in [menu.note.as_str(), "SAVED. ON NOW", "SAVED. APPLIES AT THE NEXT START", "NO FOLDER FOR THE SETTINGS FILE"] {
            assert!(note.len() <= COLUMNS as usize, "{note}");
            assert!(note.bytes().all(|c| glyph(c) != glyph(b'#')), "{note}");
        }
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn every_line_fits_and_every_character_has_a_picture() {
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, vfg_error: None, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, binds_direct: false, mapper_menu: None, exiting: false };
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
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, vfg_error: None, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, binds_direct: false, mapper_menu: None, exiting: false };
        menu.started = menu.values.clone();
        for note in ["", "SAVED"] {
            menu.note = note.to_owned();
            for at in 0..ITEMS.len() + ACTIONS.len() {
                menu.at = at;
                let lines = menu.lines();
                assert_eq!(lines.len(), LINES as usize);
                let n = lines.len();
                assert!(lines[n - 2].starts_with("* = CHANGED") || lines[n - 2] == note, "{}", lines[n - 2]);
                assert_eq!(lines[n - 1], FOOTER);
                // Action and setting descriptions appear while picked, and only then.
                let about = &lines[n - 5..n - 2];
                if at == ITEMS.len() + EXIT {
                    assert_eq!(about, ABOUT_EXIT);
                } else if at == ITEMS.len() + PRELOAD {
                    assert_eq!(about, ABOUT_PRELOAD);
                } else if at == ITEMS.len() + EXPORT {
                    assert_eq!(about, ABOUT_EXPORT);
                } else if at == ITEMS.len() + IMPORT {
                    assert_eq!(about, ABOUT_IMPORT);
                } else if at < ITEMS.len() && ITEMS[at].var == HW_RT {
                    assert_eq!(about, ABOUT_HW_RT);
                } else if at < ITEMS.len() && ITEMS[at].var == DS5_ICONS {
                    assert_eq!(about, ABOUT_DS5_ICONS);
                } else if at < ITEMS.len() && ITEMS[at].var == DS5_TRIGGERS {
                    assert_eq!(about, ABOUT_DS5_TRIGGERS);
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
        let mut menu = Menu { values: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, vfg_error: None, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, binds_direct: false, mapper_menu: None, exiting: false };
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
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, vfg_error: None, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, binds_direct: false, mapper_menu: None, exiting: false };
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
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, vfg_error: None, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: Some(b), binds_direct: false, mapper_menu: None, exiting: false };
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
        let mut menu = Menu { values: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, vfg_error: None, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, binds_direct: false, mapper_menu: None, exiting: false };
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
        let mut menu = Menu { values: ITEMS.iter().map(|_| String::new()).collect(), started: Vec::new(), at: ITEMS.len() + IMPORT, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, vfg_error: None, painted: None, buffers: None, failed: false, imports: names, import_at: 0, picking: true, binds: None, binds_direct: false, mapper_menu: None, exiting: false };
        menu.started = menu.values.clone();
        let check = |menu: &Menu| {
            let lines = menu.lines();
            assert_eq!(lines.len(), LINES as usize);
            assert_eq!(lines[lines.len() - 1], FOOTER);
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
            "'Xiaohu', 4112",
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
            vfg_error: None,
            painted: None,
            buffers: None,
            failed: false,
            imports: Vec::new(),
            import_at: 0,
            picking: false,
            binds: None,
            binds_direct: false,
            mapper_menu: None,
            exiting: false,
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
            vfg_error: None,
            painted: None,
            buffers: None,
            failed: false,
            imports: Vec::new(),
            import_at: 0,
            picking: false,
            binds: None,
            binds_direct: false,
            mapper_menu: None,
            exiting: false,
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
        let mut menu = Menu { values: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(), started: Vec::new(), at: fg_type, note: String::new(), changed: false, vfg_supported: false, vfg_shown: 1, vfg_error: None, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: fg_type, picking: false, binds: None, binds_direct: false, mapper_menu: None, exiting: false };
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
            vfg_error: None,
            painted: None,
            buffers: None,
            failed: false,
            imports: Vec::new(),
            import_at: 0,
            picking: false,
            binds: None,
            binds_direct: false,
            mapper_menu: None,
            exiting: false,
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

    #[test]
    fn menu_fast_strip_env_defaults_off_and_opts_in() {
        use std::ffi::OsStr;
        assert!(!fast_strip_from_env(None));
        assert!(!fast_strip_from_env(Some(OsStr::new(""))));
        assert!(!fast_strip_from_env(Some(OsStr::new("0"))));
        assert!(!fast_strip_from_env(Some(OsStr::new("true"))));
        assert!(fast_strip_from_env(Some(OsStr::new("1"))));
    }

    #[test]
    fn menu_fast_strip_copies_under_128kb_and_over_10x_less_than_full() {
        let scale = 2; // 1080p and 1440p
        let bpp = format_bpp(DXGI_FORMAT_R8G8B8A8_UNORM).expect("RGBA8 bpp");
        let (full_w, full_h) = size(scale);
        let pitch = (full_w * bpp as u32).next_multiple_of(256);
        let full_bytes = u64::from(pitch) * u64::from(full_h);

        let state = UploadState::default();
        // Fast-strip opt-in while menu is closed (`strip_only = true`): <= 128 KB and >10x smaller.
        let strip = state.plan(true, false, true, true, scale, pitch);
        assert!(strip.upload);
        assert!(strip.is_strip);
        assert_eq!(strip.rows, strip_height(scale));
        assert!(strip.bytes <= 128 * 1024, "strip bytes {} exceeded 128 KB", strip.bytes);
        assert!(full_bytes > strip.bytes * 10, "full {} must be >10x strip {}", full_bytes, strip.bytes);

        // Baseline (unset / fast_strip = false): exact full-bitmap upload.
        let baseline = state.plan(true, false, true, false, scale, pitch);
        assert!(baseline.upload);
        assert!(!baseline.is_strip);
        assert_eq!(baseline.rows, full_h);
        assert_eq!(baseline.bytes, full_bytes);
    }

    #[test]
    fn menu_fast_strip_pixels_are_bit_identical_to_full_rasterization() {
        for format in [
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_B8G8R8A8_UNORM,
            DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ] {
            let bpp = format_bpp(format).expect("format bpp");
            for scale in [1u32, 2u32] {
                let (full_w, full_h) = size(scale);
                let pitch = (full_w * bpp as u32).next_multiple_of(256) as usize;
                let sh = strip_height(scale);
                for text in [
                    "FPS: 40.2",
                    "FPS: 41.2  FG: 82.4",
                    "FPS: 60.0  FG: 240.0  PAD: BASE ON",
                ] {
                    let full = painted_fps_rows(text, format, scale, pitch, full_h);
                    let strip = painted_fps_rows(text, format, scale, pitch, sh);
                    let strip_len = sh as usize * pitch;
                    assert_eq!(strip.len(), strip_len);
                    assert_eq!(strip.as_slice(), &full[..strip_len], "mismatch for {text} scale={scale} fmt={}", format.0);
                    // Confirm warm Xiaohu amber bar AND bright white FPS glyph pixels were rasterized.
                    if format == DXGI_FORMAT_R8G8B8A8_UNORM {
                        assert!(
                            strip.chunks_exact(4).any(|px| px[0] >= 235 && px[1] >= 145 && px[2] <= 80 && px[3] == 255),
                            "no amber accent bar for {text} scale={scale}"
                        );
                        assert!(
                            strip.chunks_exact(4).any(|px| px[0] >= 230 && px[1] >= 230 && px[2] >= 230 && px[3] == 255),
                            "no crisp white FPS text for {text} scale={scale}"
                        );
                    } else {
                        assert!(strip.iter().any(|&b| b != 0), "empty strip for fmt={} text={text}", format.0);
                    }
                }
            }
        }
    }

    #[test]
    fn menu_blitter_hlsl_compiles_cleanly() {
        use windows::core::s;
        let vs = super::super::compile(BLIT_HLSL, s!("vs"), s!("vs_5_1")).expect("blitter vs compiles");
        let ps = super::super::compile(BLIT_HLSL, s!("ps"), s!("ps_5_1")).expect("blitter ps compiles");
        assert!(!vs.is_empty() && !ps.is_empty());
    }

    #[test]
    fn menu_fast_strip_open_transition_forces_full_upload_with_zero_stale_pixels() {
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let scale = 2;
        let bpp = format_bpp(format).expect("RGBA8 bpp");
        let (full_w, full_h) = size(scale);
        let pitch = (full_w * bpp as u32).next_multiple_of(256);
        let full_bytes = (u64::from(pitch) * u64::from(full_h)) as usize;

        // Pre-fill simulated VRAM `card` buffer with a sentinel to detect any stale bytes.
        let mut card = vec![0xA5u8; full_bytes];
        let mut state = UploadState::default();

        // 1. Menu closed (!open): 1 Hz FPS update copies only the strip prefix.
        let fps1 = "FPS: 41.2  FG: 82.4";
        let d1 = state.plan(true, false, true, true, scale, pitch);
        assert!(d1.upload && d1.is_strip);
        let p1 = painted_fps_rows(fps1, format, scale, pitch as usize, d1.rows);
        assert_eq!(p1.len() as u64, d1.bytes);
        state.record_write(d1);
        let copy1 = state.take_copy_bytes() as usize;
        assert_eq!(copy1, p1.len());
        card[..copy1].copy_from_slice(&p1);
        assert!(state.partial);
        assert!(card[copy1..].iter().all(|&b| b == 0xA5), "strip copy must not touch rows below strip");

        // 2. Steady frame while !open with unchanged FPS: no upload needed.
        let d_idle = state.plan(false, true, true, true, scale, pitch);
        assert!(!d_idle.upload);
        assert_eq!(state.take_copy_bytes(), 0);

        // 3. Transition !open -> open: even if `changed == false && painted_matches == true`,
        // `state.partial == true` forces a full-menu upload overwriting every byte of `card`.
        let d_open = state.plan(false, true, false, true, scale, pitch);
        assert!(d_open.upload);
        assert!(!d_open.is_strip);
        assert_eq!(d_open.rows, full_h);
        assert_eq!(d_open.bytes as usize, full_bytes);
        let mut menu = Menu {
            values: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(),
            started: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(),
            at: 0,
            note: String::new(),
            changed: false,
            vfg_supported: false,
            vfg_shown: 1,
            vfg_error: None,
            painted: None,
            buffers: None,
            failed: false,
            imports: Vec::new(),
            import_at: 0,
            picking: false,
            binds: None,
            binds_direct: false,
            mapper_menu: None,
            exiting: false,
        };
        let (menu_lines, meta) = menu.lines_with_meta();
        let full_pic = painted_menu(&menu_lines, &meta, format, scale, pitch as usize);
        state.record_write(d_open);
        assert!(!state.partial);
        let copy_open = state.take_copy_bytes() as usize;
        assert_eq!(copy_open, full_bytes);
        card[..copy_open].copy_from_slice(&full_pic);

        let expected_full = painted_menu(&menu_lines, &meta, format, scale, pitch as usize);
        assert_eq!(card, expected_full);
        // Verify outer rounded corners remain transparent (alpha == 0) while interior glass is translucent (~232).
        assert_eq!(card[3], 0, "top-left corner outside rounded panel must be transparent");
        let center_off = (full_h / 2) as usize * pitch as usize + (full_w / 2) as usize * 4;
        assert!(card[center_off + 3] >= 220, "center panel must have obsidian glass alpha");
        // Verify warm amber accents, emerald green live/toggle pixels, and crisp white text all rendered.
        assert!(card.chunks_exact(4).any(|px| px[0] >= 240 && px[1] >= 165 && px[2] <= 70 && px[3] >= 220));
        assert!(card.chunks_exact(4).any(|px| px[1] >= 200 && px[0] <= 100 && px[3] >= 220));

        // Verify all 4 DXGI swap-chain formats encode cleanly without panic or empty output.
        for fmt in [DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT] {
            let bpp_f = format_bpp(fmt).unwrap();
            let p_f = (full_w * bpp_f as u32).next_multiple_of(256) as usize;
            let buf_f = painted_menu(&menu_lines, &meta, fmt, scale, p_f);
            assert_eq!(buf_f.len(), p_f * full_h as usize);
            assert!(buf_f.iter().any(|&b| b != 0));
        }

        // Verify active note callout renders distinct amber notice card.
        menu.note = "SAVED. ON NOW".to_owned();
        let (noted_lines, noted_meta) = menu.lines_with_meta();
        let noted_pic = painted_menu(&noted_lines, &noted_meta, format, scale, pitch as usize);
        assert_ne!(noted_pic, expected_full);
    }

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
            }
        }
        !crc
    }

    fn adler32(data: &[u8]) -> u32 {
        let (mut s1, mut s2) = (1u32, 0u32);
        for &b in data {
            s1 = (s1 + u32::from(b)) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        (s2 << 16) | s1
    }

    fn push_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], body: &[u8]) {
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(body);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    /// Minimal pure-Rust RGBA PNG encoder (zlib stored blocks, zero external crates).
    fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
        let row_bytes = width as usize * 4;
        assert_eq!(rgba.len(), row_bytes * height as usize);
        let mut raw = Vec::with_capacity((row_bytes + 1) * height as usize);
        for y in 0..height as usize {
            raw.push(0); // filter: None
            raw.extend_from_slice(&rgba[y * row_bytes..(y + 1) * row_bytes]);
        }
        let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
        zlib.extend_from_slice(&[0x78, 0x01]);
        let mut off = 0usize;
        while off < raw.len() {
            let chunk = (raw.len() - off).min(65535);
            let last = u8::from(off + chunk == raw.len());
            zlib.push(last);
            let len = chunk as u16;
            zlib.extend_from_slice(&len.to_le_bytes());
            zlib.extend_from_slice(&(!len).to_le_bytes());
            zlib.extend_from_slice(&raw[off..off + chunk]);
            off += chunk;
        }
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

        let mut png = Vec::with_capacity(zlib.len() + 64);
        png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&width.to_be_bytes());
        ihdr[4..8].copy_from_slice(&height.to_be_bytes());
        ihdr[8] = 8; // 8-bit
        ihdr[9] = 6; // RGBA
        push_png_chunk(&mut png, b"IHDR", &ihdr);
        push_png_chunk(&mut png, b"IDAT", &zlib);
        push_png_chunk(&mut png, b"IEND", &[]);
        png
    }

    /// Alpha-composites the RGBA glass overlay onto a warm coastal twilight sunset/ocean
    /// backdrop so translucency, rounded corners, golden outer bloom, and crisp Segoe UI
    /// typography can be inspected identically to the live D3D12 1-quad alpha blend.
    fn composite_scenic_preview(src: &[u8], pitch: usize, w: u32, h: u32, pad_x: u32, pad_y: u32) -> (u32, u32, Vec<u8>) {
        let out_w = w + pad_x * 2;
        let out_h = h + pad_y * 2;
        let mut img = vec![0u8; out_w as usize * out_h as usize * 4];
        for y in 0..out_h {
            let ny = y as f32 / out_h.max(1) as f32;
            for x in 0..out_w {
                let nx = x as f32 / out_w.max(1) as f32;
                // Smooth golden-hour coastal sky blending seamlessly through horizon haze into dusk ocean.
                let t_sky = (ny / 0.58).clamp(0.0, 1.0);
                let sky_r = 46.0 + t_sky * 148.0 + nx * 42.0;
                let sky_g = 72.0 + t_sky * 96.0 + nx * 18.0;
                let sky_b = 128.0 + (1.0 - t_sky) * 58.0;

                let t_sea = ((ny - 0.52) / 0.48).clamp(0.0, 1.0);
                let sea_r = (1.0 - t_sea) * 66.0 + t_sea * 28.0 + (1.0 - nx) * 28.0;
                let sea_g = (1.0 - t_sea) * 92.0 + t_sea * 44.0 + nx * 36.0;
                let sea_b = (1.0 - t_sea) * 124.0 + t_sea * 62.0 + nx * 42.0;

                let blend = ((ny - 0.50) / 0.12).clamp(0.0, 1.0);
                let s_blend = blend * blend * (3.0 - 2.0 * blend);
                let mut r = sky_r * (1.0 - s_blend) + sea_r * s_blend;
                let mut g = sky_g * (1.0 - s_blend) + sea_g * s_blend;
                let mut b = sky_b * (1.0 - s_blend) + sea_b * s_blend;
                // Soft warm sun-glow bokeh near upper-right horizon.
                let dx = (nx - 0.78) * 1.6;
                let dy = (ny - 0.34) * 2.2;
                let sun = (1.0 - (dx * dx + dy * dy).min(1.0)).powi(3);
                r += sun * 95.0;
                g += sun * 64.0;
                b += sun * 22.0;
                let dst = (y as usize * out_w as usize + x as usize) * 4;
                img[dst] = r.clamp(0.0, 255.0) as u8;
                img[dst + 1] = g.clamp(0.0, 255.0) as u8;
                img[dst + 2] = b.clamp(0.0, 255.0) as u8;
                img[dst + 3] = 255;
            }
        }
        // SRC_ALPHA / INV_SRC_ALPHA hardware-equivalent blend of the overlay onto the backdrop.
        for y in 0..h {
            let src_row = y as usize * pitch;
            for x in 0..w {
                let s = src_row + x as usize * 4;
                let sa = u32::from(src[s + 3]);
                if sa == 0 {
                    continue;
                }
                let inv = 255 - sa;
                let dst = ((y + pad_y) as usize * out_w as usize + (x + pad_x) as usize) * 4;
                img[dst] = ((u32::from(src[s]) * sa + u32::from(img[dst]) * inv + 127) / 255) as u8;
                img[dst + 1] = ((u32::from(src[s + 1]) * sa + u32::from(img[dst + 1]) * inv + 127) / 255) as u8;
                img[dst + 2] = ((u32::from(src[s + 2]) * sa + u32::from(img[dst + 2]) * inv + 127) / 255) as u8;
                img[dst + 3] = 255;
            }
        }
        (out_w, out_h, img)
    }

    #[test]
    fn xiaohu_f1_menu_visual_previews() {
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let scale = 2; // 1440p (2560x1440 -> scale = (1440/540).max(1) = 2)
        let (full_w, full_h) = size(scale);
        let pitch = (full_w * 4).next_multiple_of(256) as usize;

        // Verify Windows GDI Segoe UI TrueType font atlas loaded cleanly.
        let fonts = gdi_font::fonts_for_scale(scale);
        assert!(fonts.brand_bold.gdi_loaded, "Segoe UI Bold GDI atlas should load on Windows");
        assert!(fonts.body.gdi_loaded, "Segoe UI Regular GDI atlas should load on Windows");

        // 1. Open modern Xiaohu F1 glass menu at 1440p matching the exact mockup state.
        let mut menu = Menu {
            values: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(),
            started: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(),
            at: 0,
            note: String::new(),
            changed: false,
            vfg_supported: false,
            vfg_shown: 1,
            vfg_error: None,
            painted: None,
            buffers: None,
            failed: false,
            imports: Vec::new(),
            import_at: 0,
            picking: false,
            binds: None,
            binds_direct: false,
            mapper_menu: None,
            exiting: false,
        };
        let set_val = |m: &mut Menu, var: &str, v: &str| {
            if let Some(i) = ITEMS.iter().position(|it| it.var == var) {
                v.clone_into(&mut m.values[i]);
                v.clone_into(&mut m.started[i]);
            }
        };
        set_val(&mut menu, DLSS, "quality");
        set_val(&mut menu, CONSOLE, "series-s");
        set_val(&mut menu, S_RES, "720");
        set_val(&mut menu, FRAMEGEN, "2");
        set_val(&mut menu, FG_TYPE, "auto");
        set_val(&mut menu, "VICTORY_FPS_LINE", "1");
        set_val(&mut menu, "VICTORY_PANEL", "0");
        set_val(&mut menu, "VICTORY_MNK", "foxhound");
        // Highlight FRAME GENERATION to showcase glowing amber card + < 2X > + live toggles + notice box.
        menu.at = ITEMS.iter().position(|i| i.var == FRAMEGEN).unwrap();

        let (lines, meta) = menu.lines_with_meta();
        assert_eq!(lines.len(), LINES as usize);
        assert!(lines[0].starts_with("XIAOHU  //  SETTINGS"), "{}", lines[0]);
        assert_eq!(lines[lines.len() - 1], FOOTER);
        assert_eq!(meta.active_section, SidebarSection::FrameGen);

        // Warm reusable scratch buffers once, then time steady-state zero-alloc rasterization in us.
        let mut scratch = Vec::new();
        let mut rgba_tmp = Vec::new();
        paint_menu_into(&lines, &meta, format, scale, pitch, full_h, &mut scratch, &mut rgba_tmp);
        let t0 = std::time::Instant::now();
        for _ in 0..5 {
            paint_menu_into(&lines, &meta, format, scale, pitch, full_h, &mut scratch, &mut rgba_tmp);
        }
        let open_us = t0.elapsed().as_micros() / 5;
        let (ow, oh, open_rgba) = composite_scenic_preview(&scratch, pitch, full_w, full_h, 112, 48);
        let open_png = encode_rgba_png(ow, oh, &open_rgba);
        assert_eq!(&open_png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // 1b. Scrolled bottom view highlighting EXIT GAME under ACTIONS (verifies DualSense rows + Actions + power icon + about box).
        menu.at = ITEMS.len() + EXIT;
        let (act_lines, act_meta) = menu.lines_with_meta();
        assert_eq!(act_lines.len(), LINES as usize);
        assert_eq!(act_meta.active_section, SidebarSection::Actions);
        paint_menu_into(&act_lines, &act_meta, format, scale, pitch, full_h, &mut scratch, &mut rgba_tmp);
        let (aw, ah, actions_rgba) = composite_scenic_preview(&scratch, pitch, full_w, full_h, 112, 48);
        let actions_png = encode_rgba_png(aw, ah, &actions_rgba);
        assert_eq!(&actions_png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // 2. Closed corner FPS pill at 1440p strictly via the VICTORY_MENU_FAST_STRIP=1 path.
        let fps_text = "FPS: 41.2  FG: 82.4";
        let sh = strip_height(scale);
        let sw = fps_strip_width(fps_text, scale);
        assert!((sh as usize * pitch) <= 128 * 1024);
        paint_fps_strip_into(fps_text, format, scale, pitch, sh, &mut scratch, &mut rgba_tmp);
        let t1 = std::time::Instant::now();
        for _ in 0..20 {
            paint_fps_strip_into(fps_text, format, scale, pitch, sh, &mut scratch, &mut rgba_tmp);
        }
        let fps_us = t1.elapsed().as_micros() / 20;
        let mut raw_fps = vec![0u8; (sw * sh * 4) as usize];
        for y in 0..sh as usize {
            raw_fps[y * sw as usize * 4..(y + 1) * sw as usize * 4]
                .copy_from_slice(&scratch[y * pitch..y * pitch + sw as usize * 4]);
        }
        let fps_png = encode_rgba_png(sw, sh, &raw_fps);
        assert_eq!(&fps_png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        let timing = format!(
            "XIAOHU_HUD_TIMING open={}x{} {}us fps_strip={}x{} ({} KiB) {}us\n",
            full_w,
            full_h,
            open_us,
            sw,
            sh,
            (sh as usize * pitch) / 1024,
            fps_us
        );
        eprint!("{timing}");

        // Output directory via env var (zero hardcoded personal paths); defaults to %TEMP%.
        let custom_dir = std::env::var_os("VICTORY_PREVIEW_OUT_DIR").filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
        let out_dir = custom_dir.clone().unwrap_or_else(std::env::temp_dir);
        let _ = std::fs::create_dir_all(&out_dir);
        std::fs::write(out_dir.join("xiaohu-modern-f1-open.png"), &open_png).expect("write open menu preview");
        std::fs::write(out_dir.join("xiaohu-modern-f1-actions.png"), &actions_png).expect("write actions menu preview");
        std::fs::write(out_dir.join("xiaohu-modern-f1-fps.png"), &fps_png).expect("write fps strip preview");
        if custom_dir.is_some() {
            std::fs::write(out_dir.join("xiaohu-modern-f1-timing.txt"), timing).expect("write hud timing");
        }
    }

    #[test]
    fn vfg_error_surfaced_in_menu_row_and_about() {
        let fg_row = ITEMS.iter().position(|i| i.var == FRAMEGEN).expect("FRAMEGEN in menu");
        for reason in [
            "NvVFX_Load (-105, SM 8.6)",
            "create shared VFG buffer: E_OUTOFMEMORY (0x8007000E)",
            "NVIDIA VFG runtime DLLs not found (run Get-NVIDIA-VFG.cmd)",
            "Cannot load C:\\sdk\\NVVideoEffects.dll: module not found",
        ] {
            for val in ["0", "2", "6"] {
                let mut menu = Menu {
                    values: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(),
                    started: Vec::new(),
                    at: fg_row,
                    note: String::new(),
                    changed: false,
                    vfg_supported: true,
                    vfg_shown: 1,
                    vfg_error: Some(reason.to_owned()),
                    painted: None,
                    buffers: None,
                    failed: false,
                    imports: Vec::new(),
                    import_at: 0,
                    picking: false,
                    binds: None,
                    binds_direct: false,
                    mapper_menu: None,
                    exiting: false,
                };
                menu.values[fg_row] = val.to_owned();
                menu.started = menu.values.clone();
                let lines = menu.lines();
                assert_eq!(lines.len(), LINES as usize);
                let fg_line = lines.iter().find(|l| l.contains("FRAME GENERATION")).expect("fg row");
                assert!(fg_line.contains("ERR:"), "missing ERR in {fg_line:?} for {reason}");
                let about = &lines[lines.len() - 5..lines.len() - 2];
                assert!(about[0].contains("VFG FAILED"), "about[0]={:?}", about[0]);
                assert!(!about[1].is_empty(), "about[1] empty for {reason}");
                for line in &lines {
                    assert!(line.len() <= COLUMNS as usize, "too wide ({}): {line}", line.len());
                    for c in line.bytes() {
                        assert_ne!(
                            glyph(c.to_ascii_uppercase()),
                            glyph(b'#'),
                            "bad glyph in {line:?}: {}",
                            c as char
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn exit_game_action_placement_visibility_and_glyphs() {
        assert_eq!(ACTIONS[RESTART_ACTION], "SAVE AND RESTART NOW");
        assert_eq!(ACTIONS[EXIT], "EXIT GAME");
        let mut menu = Menu {
            values: ITEMS.iter().map(|_| String::new()).collect(),
            started: ITEMS.iter().map(|_| String::new()).collect(),
            at: 0,
            note: String::new(),
            changed: false,
            vfg_supported: false,
            vfg_shown: 1,
            vfg_error: None,
            painted: None,
            buffers: None,
            failed: false,
            imports: Vec::new(),
            import_at: 0,
            picking: false,
            binds: None,
            binds_direct: false,
            mapper_menu: None,
            exiting: false,
        };
        // Pressing Up once from the first item wraps to the bottom action (CLOSE), where both
        // SAVE AND RESTART NOW and EXIT GAME are visible on-screen without extra scrolling.
        menu.at = menu.step(-1);
        assert_eq!(menu.at, ITEMS.len() + ACTIONS.len() - 1);
        let bottom_lines = menu.lines();
        assert!(bottom_lines.iter().any(|l| l == "  SAVE AND RESTART NOW"), "{bottom_lines:?}");
        assert!(bottom_lines.iter().any(|l| l == "  EXIT GAME"), "{bottom_lines:?}");
        assert!(bottom_lines.iter().any(|l| l == "> CLOSE"), "{bottom_lines:?}");

        // Highlighting EXIT GAME shows ABOUT_EXIT; arming CONFIRM_EXIT swaps the row label clearly.
        menu.at = ITEMS.len() + EXIT;
        let idle = menu.lines();
        assert!(idle.iter().any(|l| l == "> EXIT GAME"), "{idle:?}");
        assert_eq!(&idle[idle.len() - 5..idle.len() - 2], ABOUT_EXIT);

        menu.note = CONFIRM_EXIT.to_owned();
        let armed = menu.lines();
        assert!(armed.iter().any(|l| l == &format!("> {CONFIRM_EXIT_ROW}")), "{armed:?}");
        assert_eq!(armed[armed.len() - 2], CONFIRM_EXIT);
        for line in idle
            .iter()
            .chain(&armed)
            .map(String::as_str)
            .chain(ABOUT_EXIT)
            .chain([CONFIRM_EXIT_ROW, CONFIRM_EXIT, EXITING_NOTE, EXIT_FAILED_NOTE])
        {
            assert!(line.len() <= COLUMNS as usize, "{line}");
            for c in line.bytes() {
                assert_ne!(glyph(c.to_ascii_uppercase()), glyph(b'#'), "{line}: {}", c as char);
            }
        }
    }

    #[test]
    fn exit_game_requires_two_press_confirm_cancels_cleanly_and_never_restarts() {
        let mut menu = Menu {
            values: ITEMS.iter().map(|_| String::new()).collect(),
            started: ITEMS.iter().map(|_| String::new()).collect(),
            at: ITEMS.len() + EXIT,
            note: String::new(),
            changed: false,
            vfg_supported: false,
            vfg_shown: 1,
            vfg_error: None,
            painted: None,
            buffers: None,
            failed: false,
            imports: Vec::new(),
            import_at: 0,
            picking: false,
            binds: None,
            binds_direct: false,
            mapper_menu: None,
            exiting: false,
        };
        let mut open = true;
        let mut close_calls = 0usize;
        let press = |menu: &mut Menu, vk: u16, open: &mut bool, calls: &mut usize, ok: bool| {
            menu.handle_key_with(KbmMode::Other, vk, open, || None, || {
                *calls += 1;
                ok
            });
        };

        // 1. First Enter (or gamepad A) only arms confirmation; does NOT close yet.
        press(&mut menu, pad_button_vk(MenuPadButton::Confirm), &mut open, &mut close_calls, true);
        assert!(open && !menu.exiting && close_calls == 0);
        assert_eq!(menu.note, CONFIRM_EXIT);

        // 2. Esc / gamepad B cancels confirmation without closing the menu; a second Esc/B closes it.
        press(&mut menu, pad_button_vk(MenuPadButton::Back), &mut open, &mut close_calls, true);
        assert!(open && menu.note.is_empty() && close_calls == 0);
        press(&mut menu, pad_button_vk(MenuPadButton::Back), &mut open, &mut close_calls, true);
        assert!(!open && close_calls == 0);

        // 3. Re-open with F1, arm confirmation, move cursor down/up: confirmation is cancelled.
        press(&mut menu, VK_F1, &mut open, &mut close_calls, true);
        assert!(open);
        menu.at = ITEMS.len() + EXIT;
        press(&mut menu, VK_RETURN, &mut open, &mut close_calls, true);
        assert_eq!(menu.note, CONFIRM_EXIT);
        press(&mut menu, pad_button_vk(MenuPadButton::Down), &mut open, &mut close_calls, true);
        assert!(menu.note.is_empty() && close_calls == 0);
        press(&mut menu, pad_button_vk(MenuPadButton::Up), &mut open, &mut close_calls, true);
        assert_eq!(menu.at, ITEMS.len() + EXIT);
        // After moving back, a single Enter only re-arms (never exits immediately).
        press(&mut menu, VK_RETURN, &mut open, &mut close_calls, true);
        assert_eq!(menu.note, CONFIRM_EXIT);
        assert_eq!(close_calls, 0);

        // 4. Closing with F1 clears the pending confirmation so reopening never stays armed.
        press(&mut menu, VK_F1, &mut open, &mut close_calls, true);
        assert!(!open && menu.note.is_empty());
        press(&mut menu, VK_F1, &mut open, &mut close_calls, true);
        assert!(open && menu.note.is_empty());

        // 5. Cross-action isolation: CONFIRM_PRELOAD on PRELOAD cannot confirm EXIT.
        menu.at = ITEMS.len() + PRELOAD;
        press(&mut menu, VK_RETURN, &mut open, &mut close_calls, true);
        assert_eq!(menu.note, CONFIRM_PRELOAD);
        menu.at = ITEMS.len() + EXIT;
        press(&mut menu, VK_RETURN, &mut open, &mut close_calls, true);
        assert_eq!(menu.note, CONFIRM_EXIT);
        assert_eq!(close_calls, 0);

        // 6. Failed close (no window): reports error, does not mark exiting, does not restart.
        press(&mut menu, VK_RETURN, &mut open, &mut close_calls, false);
        assert_eq!(close_calls, 1);
        assert!(!menu.exiting);
        assert_eq!(menu.note, EXIT_FAILED_NOTE);

        // 7. Confirmed clean exit via gamepad A (two presses): invokes clean close once, sets note,
        // never triggers restart, and suppresses duplicate presses while shutdown is in flight.
        press(&mut menu, pad_button_vk(MenuPadButton::Confirm), &mut open, &mut close_calls, true);
        assert_eq!(menu.note, CONFIRM_EXIT);
        assert_eq!(close_calls, 1);
        press(&mut menu, pad_button_vk(MenuPadButton::Confirm), &mut open, &mut close_calls, true);
        assert_eq!(close_calls, 2);
        assert!(menu.exiting);
        assert_eq!(menu.note, EXITING_NOTE);
        // Repeated confirms while already exiting keep EXITING_NOTE and do not post duplicate closes.
        press(&mut menu, VK_RETURN, &mut open, &mut close_calls, true);
        assert_eq!(menu.note, EXITING_NOTE);
        press(&mut menu, VK_RETURN, &mut open, &mut close_calls, true);
        assert_eq!(menu.note, EXITING_NOTE);
        assert_eq!(close_calls, 2);
    }

    #[test]
    fn post_clean_close_sends_wm_syscommand_sc_close_to_window() {
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            CreateWindowExW, DestroyWindow, MSG, PM_REMOVE, PeekMessageW, SC_CLOSE, WM_SYSCOMMAND,
        };
        assert!(!post_clean_close(std::ptr::null_mut()));
        let class: Vec<u16> = "STATIC".encode_utf16().chain(Some(0)).collect();
        let title: Vec<u16> = "victory-exit-test".encode_utf16().chain(Some(0)).collect();
        // SAFETY: temporary invisible window on this thread, destroyed before returning.
        unsafe {
            let hwnd = CreateWindowExW(
                0,
                class.as_ptr(),
                title.as_ptr(),
                0,
                0,
                0,
                16,
                16,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
            );
            assert!(!hwnd.is_null());
            assert!(post_clean_close(hwnd));
            let mut msg: MSG = std::mem::zeroed();
            let got = PeekMessageW(&mut msg, hwnd, WM_SYSCOMMAND, WM_SYSCOMMAND, PM_REMOVE);
            DestroyWindow(hwnd);
            assert_ne!(got, 0);
            assert_eq!(msg.message, WM_SYSCOMMAND);
            assert_eq!(msg.wParam & 0xFFF0, SC_CLOSE as usize);
        }
    }

    #[test]
    fn gamepad_button_mapping_covers_dpad_a_b() {
        assert_eq!(pad_button_vk(MenuPadButton::Up), VK_UP);
        assert_eq!(pad_button_vk(MenuPadButton::Down), VK_DOWN);
        assert_eq!(pad_button_vk(MenuPadButton::Left), VK_LEFT);
        assert_eq!(pad_button_vk(MenuPadButton::Right), VK_RIGHT);
        assert_eq!(pad_button_vk(MenuPadButton::Confirm), VK_RETURN);
        assert_eq!(pad_button_vk(MenuPadButton::Back), VK_ESCAPE);
    }

    #[test]
    fn streamlined_f1_menu_is_uncluttered_and_save_preserves_removed_vars() {
        let mut menu = Menu {
            values: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(),
            started: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(),
            at: 0,
            note: String::new(),
            changed: false,
            vfg_supported: false,
            vfg_shown: 1,
            vfg_error: None,
            painted: None,
            buffers: None,
            failed: false,
            imports: Vec::new(),
            import_at: 0,
            picking: false,
            binds: None,
            binds_direct: false,
            mapper_menu: None,
            exiting: false,
        };
        // Streamlined default view exposes 16 player-facing settings + 7 actions (all 16 settings
        // and their 4 section headers fill the 20-row initial viewport cleanly; pressing Up once
        // reveals SAVE AND RESTART NOW, EXIT GAME, and CLOSE together).
        assert_eq!(menu.rows().len(), 16 + ACTIONS.len());
        let initial = menu.lines();
        assert!(initial.iter().any(|l| l.contains("RAY TRACING (HW DXR)")), "{initial:?}");
        assert!(initial.iter().any(|l| l.contains("DUALSENSE BUTTON ICONS")), "{initial:?}");
        assert!(initial.iter().any(|l| l.contains("DUALSENSE ADAPTIVE TRIGGERS")), "{initial:?}");

        // Removed debug/obsolete checkboxes are absent from the F1 UI.
        for removed in [
            "VICTORY_BAKE_SETTLE",
            "VICTORY_MESHLET_FOLDED",
            "VICTORY_WINDOW_REACH_KB",
            "VICTORY_LDS_COMMUTE",
            "VICTORY_LIBRARY_STATIC_SAMPLERS",
            "VICTORY_LEAVE_OUT",
            "VICTORY_BVH_BUILDER",
            "VICTORY_MFG_UNLOCKER",
            "VICTORY_RELAY",
            "VICTORY_CARD_STEPS",
            "VICTORY_THIN",
            "VICTORY_JOIN_PARTS",
            "VICTORY_ASYNC_SUBMIT",
            "VICTORY_AMBIENT",
            "VICTORY_KBM_MODES",
        ] {
            assert!(ITEMS.iter().all(|i| i.var != removed), "{removed} should be removed from F1 UI");
        }

        // Saving a menu edit to victory-settings.txt preserves every removed/custom VICTORY_* line
        // as well as an untouched VICTORY_HW_RT=1 line.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("victory-settings.txt");
        let existing = "\
VICTORY_BAKE_SETTLE=1\r\n\
VICTORY_MESHLET_FOLDED=1\r\n\
VICTORY_WINDOW_REACH_KB=4096\r\n\
VICTORY_LDS_COMMUTE=1\r\n\
VICTORY_LIBRARY_STATIC_SAMPLERS=1\r\n\
VICTORY_MFG_UNLOCKER=1\r\n\
VICTORY_LEAVE_OUT=\r\n\
VICTORY_HW_RT=1\r\n";
        std::fs::write(&file, existing).unwrap();
        let dlss = ITEMS.iter().position(|i| i.var == DLSS).expect("DLSS in menu");
        menu.change(dlss, 1);
        assert!(menu.save_to(&file));
        let saved = std::fs::read_to_string(&file).unwrap();
        assert!(saved.contains("VICTORY_MENU_DLSS=balanced\r\n"), "{saved}");
        for line in [
            "VICTORY_BAKE_SETTLE=1\r\n",
            "VICTORY_MESHLET_FOLDED=1\r\n",
            "VICTORY_WINDOW_REACH_KB=4096\r\n",
            "VICTORY_LDS_COMMUTE=1\r\n",
            "VICTORY_LIBRARY_STATIC_SAMPLERS=1\r\n",
            "VICTORY_MFG_UNLOCKER=1\r\n",
            "VICTORY_LEAVE_OUT=\r\n",
            "VICTORY_HW_RT=1\r\n",
        ] {
            assert!(saved.contains(line), "missing preserved line {line:?} in:\n{saved}");
        }
    }

    #[test]
    fn ds5_menu_items_default_off_and_render_cleanly() {
        for (var, expected_about) in [
            (DS5_ICONS, ABOUT_DS5_ICONS),
            (DS5_TRIGGERS, ABOUT_DS5_TRIGGERS),
        ] {
            let idx = ITEMS.iter().position(|i| i.var == var).expect("DS5 item in menu");
            assert_eq!(ITEMS[idx].values[0], ("", "OFF"), "{var} must default to OFF");
            assert!(!ITEMS[idx].live, "{var} applies on restart");
            assert_eq!(SidebarSection::for_row(idx), SidebarSection::Controls);
            for line in expected_about {
                assert!(line.len() <= COLUMNS as usize, "{line}");
                assert!(line.bytes().all(|c| glyph(c) != glyph(b'#')), "{line}");
            }
            let mut menu = Menu {
                values: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(),
                started: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(),
                at: idx,
                note: String::new(),
                changed: false,
                vfg_supported: false,
                vfg_shown: 1,
                vfg_error: None,
                painted: None,
                buffers: None,
                failed: false,
                imports: Vec::new(),
                import_at: 0,
                picking: false,
                binds: None,
                binds_direct: false,
                mapper_menu: None,
                exiting: false,
            };
            for &(val, _) in ITEMS[idx].values {
                menu.values[idx] = val.to_owned();
                let lines = menu.lines();
                assert_eq!(&lines[lines.len() - 5..lines.len() - 2], expected_about);
                for line in &lines {
                    assert!(line.len() <= COLUMNS as usize, "{line}");
                    for c in line.bytes() {
                        assert_ne!(glyph(c.to_ascii_uppercase()), glyph(b'#'), "{line}: {}", c as char);
                    }
                }
            }
        }
    }

    #[test]
    fn hw_rt_menu_item_defaults_off_and_renders_cleanly() {
        let idx = ITEMS.iter().position(|i| i.var == HW_RT).expect("VICTORY_HW_RT in menu");
        assert_eq!(ITEMS[idx].values[0], ("", "OFF"), "VICTORY_HW_RT must default to OFF");
        assert_eq!(ITEMS[idx].values[1], ("1", "ON"));
        assert!(!ITEMS[idx].live, "VICTORY_HW_RT applies on restart");
        assert!(is_toggle_item(&ITEMS[idx]), "VICTORY_HW_RT should render as a toggle switch");
        assert_eq!(SidebarSection::for_row(idx), SidebarSection::Visual);
        assert_eq!(format_title_case(ITEMS[idx].label), "Ray Tracing (HW DXR)");
        for line in ABOUT_HW_RT {
            assert!(line.len() <= COLUMNS as usize, "{line}");
            assert!(line.bytes().all(|c| glyph(c) != glyph(b'#')), "{line}");
        }
        let mut menu = Menu {
            values: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(),
            started: ITEMS.iter().map(|i| i.values[0].0.to_owned()).collect(),
            at: idx,
            note: String::new(),
            changed: false,
            vfg_supported: false,
            vfg_shown: 1,
            vfg_error: None,
            painted: None,
            buffers: None,
            failed: false,
            imports: Vec::new(),
            import_at: 0,
            picking: false,
            binds: None,
            binds_direct: false,
            mapper_menu: None,
            exiting: false,
        };
        for &(val, expected_shown) in ITEMS[idx].values {
            menu.values[idx] = val.to_owned();
            let (lines, meta) = menu.lines_with_meta();
            assert_eq!(meta.active_section, SidebarSection::Visual);
            assert!(lines.iter().any(|l| l.contains("RAY TRACING (HW DXR)") && l.contains(&format!("< {expected_shown} >"))), "{lines:?}");
            assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_HW_RT);
            for line in &lines {
                assert!(line.len() <= COLUMNS as usize, "{line}");
                for c in line.bytes() {
                    assert_ne!(glyph(c.to_ascii_uppercase()), glyph(b'#'), "{line}: {}", c as char);
                }
            }
        }
    }
}
