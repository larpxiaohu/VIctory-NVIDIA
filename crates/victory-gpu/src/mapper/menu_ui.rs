//! Multi-screen in-game control menu for `VICTORY_MNK=mapper`.
//!
//! Pure-Rust port of the controller-mapper v2 control editor (`MapperForm` /
//! `BindingDialog`) rendered directly inside the D3D12 overlay (`host/menu.rs`).
//! Exposes all 8 profiles, the full binding/trigger rule editor, RS/LS mouse
//! curves & speed, stick/tap-rate settings, independent LT/RT triggers,
//! non-clashing hotkeys, defaults reset, and an isolated live pad tester.

use std::path::PathBuf;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_DOWN, VK_ESCAPE, VK_LEFT, VK_RETURN, VK_RIGHT, VK_UP,
};

use super::config::{
    Binding, BindingLine, Config, DEFAULTS, DEFAULT_ALTERNATE_KEY, DEFAULT_CAPTURE_KEY,
    DEFAULT_PANIC_KEY, DEFAULT_PRECISION_KEY, DEFAULT_RAW_KEY, DEFAULT_RESET_KEY,
    DEFAULT_ROUTE_KEY, KEYS, Mode, OUTPUTS, PROFILES, WHEEL_DOWN, WHEEL_UP, append_binding,
    format_binding, is_system_reserved, key, key_name, list_profile_bindings, put_section_value,
    replace_binding_line, section_value,
};
use super::{
    ACTIVE_PROFILE, CAPTURING, Input, LIVE_TEST_ACTIVE, Mapper, Report, copy_raw_scans,
    drain_test_mouse, drain_test_wheel, request_capture, request_profile, storage,
};

pub const COLUMNS: usize = 60;
pub const ROWS: usize = 20;
pub const LINES: usize = ROWS + 9;
const FOOTER: &str = "UP/DN MOVE   L/R CHANGE   ENTER APPLY   F4/ESC CLOSE";
const CONFIRM_RESET: &str = "ENTER AGAIN: BACK UP INI AND RESET TO DEFAULTS";
const CONFIRM_REMOVE: &str = "ENTER AGAIN: REMOVE THIS BINDING AND SAVE";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuAction {
    Continue,
    Close,
}

enum SettingKind {
    Number { step: f32, min: f32, max: f32 },
    Bool01,
    Choices(&'static [&'static str]),
    Curve,
}

struct SettingSpec {
    label: &'static str,
    key: &'static str,
    kind: SettingKind,
    about: [&'static str; 3],
}

const RATE_CURVES: [&str; 4] = [
    "1:0.10,3:0.25,5:0.40,7:0.50",
    "1:0.15,3:0.30,5:0.45,7:0.50",
    "1:0.05,3:0.15,5:0.30,7:0.50",
    "1:0.25,5:0.50",
];

const MOUSE_SETTINGS: &[SettingSpec] = &[
    SettingSpec {
        label: "MOUSE ROUTE",
        key: "mouse_route",
        kind: SettingKind::Choices(&["RS", "LS", "off"]),
        about: [
            "WHICH VIRTUAL STICK RECEIVES MOUSE MOTION.",
            "IN AIRCRAFT, END TOGGLES RS/LS AND RMB SWAPS WHILE HELD.",
            "SAVED TO MAPPER-CONTROLS.INI IMMEDIATELY.",
        ],
    },
    SettingSpec {
        label: "MOUSE LS MODE",
        key: "mouse_ls_mode",
        kind: SettingKind::Choices(&["rate", "displacement"]),
        about: [
            "RATE: STICK DEFLECTION FOLLOWS MOUSE SPEED.",
            "DISPLACEMENT: INTEGRATES TRAVEL LIKE A FLIGHT YOKE.",
            "NUMENTER CENTERS DISPLACEMENT WITHOUT RELEASING KEYS.",
        ],
    },
    SettingSpec {
        label: "MOUSE MERGE MODE",
        key: "mouse_merge",
        kind: SettingKind::Choices(&["digital", "add", "recent"]),
        about: [
            "DIGITAL: KEYS OWN MATCHED AXIS, MOUSE FILLS ORTHOGONAL.",
            "ADD: SUMS KEY AND MOUSE VECTORS AND CLAMPS RADIALLY.",
            "RECENT: MOST RECENTLY ACTIVE SOURCE WINS.",
        ],
    },
    SettingSpec {
        label: "RS SENSITIVITY X",
        key: "mouse_rs_x",
        kind: SettingKind::Number { step: 0.05, min: 0.05, max: 20.0 },
        about: [
            "HORIZONTAL SENSITIVITY MULTIPLIER FOR RIGHT STICK.",
            "DEFAULT 1.00. HIGHER VALUES TURN FASTER.",
            "INDEPENDENT OF LEFT STICK SENSITIVITY.",
        ],
    },
    SettingSpec {
        label: "RS SENSITIVITY Y",
        key: "mouse_rs_y",
        kind: SettingKind::Number { step: 0.05, min: 0.05, max: 20.0 },
        about: [
            "VERTICAL SENSITIVITY MULTIPLIER FOR RIGHT STICK.",
            "DEFAULT 1.00. ADJUST INDEPENDENTLY OF X.",
            "",
        ],
    },
    SettingSpec {
        label: "RS INVERT Y",
        key: "mouse_rs_invert",
        kind: SettingKind::Bool01,
        about: [
            "INVERTS PHYSICAL MOUSE Y FOR RIGHT STICK (DEFAULT ON).",
            "ON MATCHES STANDARD PC MOUSE LOOK TO XBOX RY.",
            "",
        ],
    },
    SettingSpec {
        label: "RS RESPONSE CURVE",
        key: "mouse_rs_curve",
        kind: SettingKind::Number { step: 0.05, min: 0.1, max: 5.0 },
        about: [
            "POWER EXPONENT APPLIED TO RIGHT STICK DEFLECTION.",
            "1.00 = LINEAR. ABOVE 1.00 = FINER SLOW AIM.",
            "BELOW 1.00 = FASTER INITIAL TURN.",
        ],
    },
    SettingSpec {
        label: "RS DEADZONE COMP",
        key: "mouse_rs_deadzone",
        kind: SettingKind::Number { step: 0.02, min: 0.0, max: 0.9 },
        about: [
            "MINIMUM STICK DEFLECTION WHEN MOUSE MOVES (DEFAULT 0.20).",
            "OVERCOMES THE TITLE'S INNER STICK DEADZONE.",
            "",
        ],
    },
    SettingSpec {
        label: "RS MAX MAGNITUDE",
        key: "mouse_rs_max",
        kind: SettingKind::Number { step: 0.05, min: 0.0, max: 1.0 },
        about: [
            "MAXIMUM RIGHT STICK DEFLECTION FROM MOUSE (0..1).",
            "DEFAULT 1.00.",
            "",
        ],
    },
    SettingSpec {
        label: "LS SENSITIVITY X",
        key: "mouse_ls_x",
        kind: SettingKind::Number { step: 0.05, min: 0.05, max: 20.0 },
        about: [
            "HORIZONTAL SENSITIVITY MULTIPLIER FOR LEFT STICK MOUSE.",
            "USED WHEN MOUSE ROUTE IS LS OR SWAPPED IN AIRCRAFT.",
            "",
        ],
    },
    SettingSpec {
        label: "LS SENSITIVITY Y",
        key: "mouse_ls_y",
        kind: SettingKind::Number { step: 0.05, min: 0.05, max: 20.0 },
        about: [
            "VERTICAL SENSITIVITY MULTIPLIER FOR LEFT STICK MOUSE.",
            "USED WHEN MOUSE ROUTE IS LS OR SWAPPED IN AIRCRAFT.",
            "",
        ],
    },
    SettingSpec {
        label: "LS INVERT Y",
        key: "mouse_ls_invert",
        kind: SettingKind::Bool01,
        about: [
            "INVERTS PHYSICAL MOUSE Y FOR LEFT STICK (DEFAULT ON).",
            "",
            "",
        ],
    },
    SettingSpec {
        label: "LS RESPONSE CURVE",
        key: "mouse_ls_curve",
        kind: SettingKind::Number { step: 0.05, min: 0.1, max: 5.0 },
        about: [
            "POWER EXPONENT APPLIED TO LEFT STICK MOUSE MOTION.",
            "1.00 = LINEAR.",
            "",
        ],
    },
    SettingSpec {
        label: "LS DEADZONE COMP",
        key: "mouse_ls_deadzone",
        kind: SettingKind::Number { step: 0.02, min: 0.0, max: 0.9 },
        about: [
            "MINIMUM LEFT STICK DEFLECTION ON MOUSE MOTION.",
            "DEFAULT 0.20.",
            "",
        ],
    },
    SettingSpec {
        label: "LS MAX MAGNITUDE",
        key: "mouse_ls_max",
        kind: SettingKind::Number { step: 0.05, min: 0.0, max: 1.0 },
        about: [
            "MAXIMUM LEFT STICK DEFLECTION FROM MOUSE (0..1).",
            "DEFAULT 1.00.",
            "",
        ],
    },
    SettingSpec {
        label: "FULL RATE COUNTS/S",
        key: "mouse_full_rate",
        kind: SettingKind::Number { step: 50.0, min: 100.0, max: 10000.0 },
        about: [
            "MOUSE COUNTS/SECOND THAT REACH FULL STICK AT GAIN 1.0.",
            "LOWER REACHES MAX TURN SOONER; HIGHER SPREADS CURVE.",
            "DEFAULT 1200.",
        ],
    },
    SettingSpec {
        label: "MOUSE SMOOTHING MS",
        key: "mouse_smooth_ms",
        kind: SettingKind::Number { step: 5.0, min: 0.0, max: 1000.0 },
        about: [
            "TIME CONSTANT FOR MOUSE ATTACK SMOOTHING (DEFAULT 25 MS).",
            "0 = NO SMOOTHING.",
            "",
        ],
    },
    SettingSpec {
        label: "MOUSE RETURN MS",
        key: "mouse_return_ms",
        kind: SettingKind::Number { step: 5.0, min: 0.0, max: 1000.0 },
        about: [
            "TIME CONSTANT FOR MOUSE RETURN TO CENTER (DEFAULT 65 MS).",
            "0 = INSTANT STOP.",
            "",
        ],
    },
    SettingSpec {
        label: "DISPLACEMENT COUNTS",
        key: "mouse_displacement_counts",
        kind: SettingKind::Number { step: 25.0, min: 50.0, max: 5000.0 },
        about: [
            "TOTAL COUNTS TO REACH FULL DEFLECTION IN DISPLACEMENT.",
            "APPLIES WHEN MOUSE LS MODE IS DISPLACEMENT (DEFAULT 400).",
            "",
        ],
    },
    SettingSpec {
        label: "AUTO CENTER MS",
        key: "mouse_center_ms",
        kind: SettingKind::Number { step: 25.0, min: 0.0, max: 5000.0 },
        about: [
            "AUTO-CENTER TIME CONSTANT FOR DISPLACEMENT MODE.",
            "0 DISABLES AUTO-CENTERING (NUMENTER STILL RESETS IT).",
            "DEFAULT 250 MS.",
        ],
    },
];

const STICK_SETTINGS: &[SettingSpec] = &[
    SettingSpec {
        label: "DIGITAL OUTPUT MODE",
        key: "output_mode",
        kind: SettingKind::Choices(&["radial", "literal", "clamp"]),
        about: [
            "RADIAL: UNIT LENGTH WHEN HELD. LITERAL: EXACT SHARES.",
            "CLAMP: RAW WEIGHTS CLAMPED TO UNIT CIRCLE.",
            "",
        ],
    },
    SettingSpec {
        label: "OPPOSING DIRECTIONS",
        key: "opposites",
        kind: SettingKind::Choices(&["cancel", "first", "last"]),
        about: [
            "HOW OPPOSITE KEYS (E.G. A+D) RESOLVE: CANCEL, FIRST, LAST.",
            "",
            "",
        ],
    },
    SettingSpec {
        label: "ISOLATED TAP",
        key: "isolated_tap",
        kind: SettingKind::Choices(&["responsive", "partial"]),
        about: [
            "RESPONSIVE: FIRST CARDINAL PRESS FULL AT ONCE.",
            "PARTIAL: STARTS AT PROVISIONAL SHARE.",
            "",
        ],
    },
    SettingSpec {
        label: "PRECISION MAGNITUDE",
        key: "precision",
        kind: SettingKind::Number { step: 0.05, min: 0.0, max: 1.0 },
        about: [
            "STICK SCALE WHILE HOLDING PRECISION KEY (DEFAULT RALT).",
            "DEFAULT 0.40 (40 PCT).",
            "",
        ],
    },
    SettingSpec {
        label: "TAP MAGNITUDE",
        key: "tap_magnitude",
        kind: SettingKind::Number { step: 0.05, min: 0.0, max: 1.0 },
        about: [
            "MAGNITUDE MULTIPLIER FOR REPEATED PARTIAL TAPS (0..1).",
            "DEFAULT 0.40.",
            "",
        ],
    },
    SettingSpec {
        label: "PROVISIONAL SHARE",
        key: "provisional",
        kind: SettingKind::Number { step: 0.05, min: 0.0, max: 0.5 },
        about: [
            "INITIAL SECONDARY DIRECTION SHARE BEFORE TAP HISTORY.",
            "RANGE 0.00..0.50, DEFAULT 0.10.",
            "",
        ],
    },
    SettingSpec {
        label: "INITIAL SEED HZ",
        key: "seed_hz",
        kind: SettingKind::Number { step: 0.5, min: 0.1, max: 30.0 },
        about: [
            "ASSUMED TAP FREQUENCY BEFORE SECOND TAP ARRIVES.",
            "DEFAULT 1.0 HZ.",
            "",
        ],
    },
    SettingSpec {
        label: "RATE CURVE PRESET",
        key: "rate_curve",
        kind: SettingKind::Curve,
        about: [
            "CYCLES HZ:SHARE TAP-RATE CURVE PRESETS.",
            "DEFAULT: 1:0.10,3:0.25,5:0.40,7:0.50.",
            "CUSTOM CURVES CAN ALSO BE EDITED IN MAPPER-CONTROLS.INI.",
        ],
    },
    SettingSpec {
        label: "STICK ATTACK MS",
        key: "attack_ms",
        kind: SettingKind::Number { step: 5.0, min: 0.0, max: 1000.0 },
        about: [
            "DIGITAL STICK RAMP-UP SMOOTHING TIME (DEFAULT 35 MS).",
            "",
            "",
        ],
    },
    SettingSpec {
        label: "STICK RELEASE MS",
        key: "release_ms",
        kind: SettingKind::Number { step: 5.0, min: 0.0, max: 1000.0 },
        about: [
            "DIGITAL STICK RETURN SMOOTHING TIME (DEFAULT 65 MS).",
            "",
            "",
        ],
    },
    SettingSpec {
        label: "PULSE TIME MS",
        key: "pulse_ms",
        kind: SettingKind::Number { step: 5.0, min: 5.0, max: 1000.0 },
        about: [
            "DURATION OF TAP, DOUBLE, WHEEL AND SEQUENCE PULSES.",
            "DEFAULT 55 MS.",
            "",
        ],
    },
    SettingSpec {
        label: "HOLD THRESHOLD MS",
        key: "hold_ms",
        kind: SettingKind::Number { step: 10.0, min: 10.0, max: 5000.0 },
        about: [
            "TIME BEFORE A KEY BECOMES SUSTAINED HOLD (DEFAULT 180 MS).",
            "",
            "",
        ],
    },
    SettingSpec {
        label: "DOUBLE TAP MS",
        key: "double_ms",
        kind: SettingKind::Number { step: 10.0, min: 10.0, max: 5000.0 },
        about: [
            "MAXIMUM GAP BETWEEN TWO TAPS FOR DOUBLE TRIGGER.",
            "DEFAULT 250 MS.",
            "",
        ],
    },
    SettingSpec {
        label: "PHYSICAL REPEAT CNT",
        key: "repeat_count",
        kind: SettingKind::Number { step: 1.0, min: 1.0, max: 10.0 },
        about: [
            "SHORT TAPS REQUIRED FOR PHYSICAL_REPEAT (DEFAULT 2).",
            "",
            "",
        ],
    },
    SettingSpec {
        label: "REPEAT OSCILLATOR HZ",
        key: "repeat_hz",
        kind: SettingKind::Number { step: 1.0, min: 1.0, max: 30.0 },
        about: [
            "DEFAULT FREQUENCY FOR OPT-IN REPEAT TRIGGERS (1..30 HZ).",
            "",
            "",
        ],
    },
    SettingSpec {
        label: "REPEAT DUTY CYCLE",
        key: "duty",
        kind: SettingKind::Number { step: 0.05, min: 0.05, max: 0.95 },
        about: [
            "ON-FRACTION FOR OPT-IN REPEAT TRIGGERS (DEFAULT 0.50).",
            "",
            "",
        ],
    },
    SettingSpec {
        label: "TAP WINDOW MS",
        key: "window_ms",
        kind: SettingKind::Number { step: 25.0, min: 50.0, max: 5000.0 },
        about: [
            "SLIDING OBSERVATION WINDOW FOR TAP RATE (DEFAULT 750 MS).",
            "",
            "",
        ],
    },
    SettingSpec {
        label: "DECAY HALF LIFE MS",
        key: "half_life_ms",
        kind: SettingKind::Number { step: 10.0, min: 10.0, max: 5000.0 },
        about: [
            "HALF-LIFE OF TAP WEIGHT DECAY AFTER RELEASE (160 MS).",
            "",
            "",
        ],
    },
    SettingSpec {
        label: "STALE TAP MS",
        key: "stale_ms",
        kind: SettingKind::Number { step: 10.0, min: 20.0, max: 5000.0 },
        about: [
            "TIME AFTER WHICH TAP HISTORY EXPIRES (DEFAULT 450 MS).",
            "",
            "",
        ],
    },
    SettingSpec {
        label: "SEQUENCE PRE MS",
        key: "sequence_pre_ms",
        kind: SettingKind::Number { step: 10.0, min: 0.0, max: 5000.0 },
        about: [
            "HOLD TIME BEFORE SECOND OUTPUT PULSES IN SEQUENCE (350).",
            "",
            "",
        ],
    },
    SettingSpec {
        label: "SEQUENCE POST MS",
        key: "sequence_post_ms",
        kind: SettingKind::Number { step: 10.0, min: 0.0, max: 5000.0 },
        about: [
            "HOLD TIME AFTER SECOND OUTPUT PULSE IN SEQUENCE (40 MS).",
            "",
            "",
        ],
    },
];

const TRIGGER_SETTINGS: &[SettingSpec] = &[
    SettingSpec {
        label: "TRIGGER COMFORT HZ",
        key: "trigger_comfort_hz",
        kind: SettingKind::Number { step: 0.5, min: 0.5, max: 30.0 },
        about: [
            "SHARED TAP RATE THAT REACHES FULL TRIGGER PRESSURE.",
            "USED BY LT/RT IN RATE MODE WHEN OVERRIDE IS 0 (DEFAULT 6).",
            "",
        ],
    },
    SettingSpec {
        label: "LT MODE",
        key: "lt_mode",
        kind: SettingKind::Choices(&["direct", "ramp", "tap", "precision", "rate"]),
        about: [
            "DIRECT: FULL. RAMP: SMOOTHED. TAP: FIXED PRESSURE.",
            "PRECISION: PARTIAL WITH RALT. RATE: TAP-SPEED PRESSURE.",
            "",
        ],
    },
    SettingSpec {
        label: "LT FULL PRESSURE HZ",
        key: "lt_full_hz",
        kind: SettingKind::Number { step: 0.5, min: 0.0, max: 30.0 },
        about: [
            "LT OVERRIDE FOR FULL PRESSURE IN RATE MODE.",
            "0 = USE TRIGGER COMFORT HZ.",
            "",
        ],
    },
    SettingSpec {
        label: "LT TAP/PREC PRESSURE",
        key: "lt_pressure",
        kind: SettingKind::Number { step: 0.05, min: 0.0, max: 1.0 },
        about: [
            "LT PRESSURE IN TAP OR PRECISION MODE (DEFAULT 0.50).",
            "",
            "",
        ],
    },
    SettingSpec {
        label: "LT ATTACK MS",
        key: "lt_attack_ms",
        kind: SettingKind::Number { step: 5.0, min: 0.0, max: 1000.0 },
        about: [
            "LT RISE SMOOTHING TIME IN MS (DEFAULT 0 = INSTANT).",
            "",
            "",
        ],
    },
    SettingSpec {
        label: "LT RELEASE MS",
        key: "lt_release_ms",
        kind: SettingKind::Number { step: 5.0, min: 0.0, max: 1000.0 },
        about: [
            "LT FALL SMOOTHING TIME IN MS (DEFAULT 0 = INSTANT).",
            "",
            "",
        ],
    },
    SettingSpec {
        label: "RT MODE",
        key: "rt_mode",
        kind: SettingKind::Choices(&["direct", "ramp", "tap", "precision", "rate"]),
        about: [
            "DIRECT: FULL. RAMP: SMOOTHED. TAP: FIXED PRESSURE.",
            "PRECISION: PARTIAL WITH RALT. RATE: TAP-SPEED PRESSURE.",
            "",
        ],
    },
    SettingSpec {
        label: "RT FULL PRESSURE HZ",
        key: "rt_full_hz",
        kind: SettingKind::Number { step: 0.5, min: 0.0, max: 30.0 },
        about: [
            "RT OVERRIDE FOR FULL PRESSURE IN RATE MODE.",
            "0 = USE TRIGGER COMFORT HZ.",
            "",
        ],
    },
    SettingSpec {
        label: "RT TAP/PREC PRESSURE",
        key: "rt_pressure",
        kind: SettingKind::Number { step: 0.05, min: 0.0, max: 1.0 },
        about: [
            "RT PRESSURE IN TAP OR PRECISION MODE (DEFAULT 0.50).",
            "",
            "",
        ],
    },
    SettingSpec {
        label: "RT ATTACK MS",
        key: "rt_attack_ms",
        kind: SettingKind::Number { step: 5.0, min: 0.0, max: 1000.0 },
        about: [
            "RT RISE SMOOTHING TIME IN MS (DEFAULT 0 = INSTANT).",
            "",
            "",
        ],
    },
    SettingSpec {
        label: "RT RELEASE MS",
        key: "rt_release_ms",
        kind: SettingKind::Number { step: 5.0, min: 0.0, max: 1000.0 },
        about: [
            "RT FALL SMOOTHING TIME IN MS (DEFAULT 0 = INSTANT).",
            "",
            "",
        ],
    },
];

struct HotkeySpec {
    label: &'static str,
    section: &'static str,
    key: &'static str,
    fallback: &'static str,
}

const HOTKEY_SPECS: &[HotkeySpec] = &[
    HotkeySpec { label: "CAPTURE TOGGLE KEY", section: "settings", key: "capture_key", fallback: DEFAULT_CAPTURE_KEY },
    HotkeySpec { label: "PANIC RELEASE KEY", section: "settings", key: "panic_key", fallback: DEFAULT_PANIC_KEY },
    HotkeySpec { label: "PRECISION MODIFIER", section: "settings", key: "precision_key", fallback: DEFAULT_PRECISION_KEY },
    HotkeySpec { label: "RAW LAYER KEY", section: "settings", key: "raw_key", fallback: DEFAULT_RAW_KEY },
    HotkeySpec { label: "AIRCRAFT ALT KEY", section: "settings", key: "alternate_key", fallback: DEFAULT_ALTERNATE_KEY },
    HotkeySpec { label: "AIRCRAFT ROUTE KEY", section: "settings", key: "route_key", fallback: DEFAULT_ROUTE_KEY },
    HotkeySpec { label: "MOUSE RESET KEY", section: "settings", key: "reset_key", fallback: DEFAULT_RESET_KEY },
    HotkeySpec { label: "BASE PROFILE KEY", section: "Base", key: "hotkey", fallback: "F5" },
    HotkeySpec { label: "GROUND PROFILE KEY", section: "Ground", key: "hotkey", fallback: "F6" },
    HotkeySpec { label: "AIRCRAFT PROFILE KEY", section: "Aircraft", key: "hotkey", fallback: "F7" },
    HotkeySpec { label: "CYCLE PROFILE KEY", section: "Cycle", key: "hotkey", fallback: "F8" },
    HotkeySpec { label: "WATER PROFILE KEY", section: "Water", key: "hotkey", fallback: "F9" },
    HotkeySpec { label: "GLIDE PROFILE KEY", section: "Glide", key: "hotkey", fallback: "F10" },
    HotkeySpec { label: "UI PROFILE KEY", section: "UI", key: "hotkey", fallback: "PageUp" },
];

const QUICK_SOURCES: &[usize] = &[
    1,          // LMB
    2,          // RMB
    4,          // MMB
    5,          // Mouse4
    6,          // Mouse5
    WHEEL_UP,   // WheelUp
    WHEEL_DOWN, // WheelDown
    27,         // Esc
    13,         // Enter
    32,         // Space
    9,          // Tab
    8,          // Backspace
    512 + 0x1c, // NumEnter
];

const QUICK_MODS: &[Option<ModChoice>] = &[
    None,
    Some(ModChoice::Alternate),
    Some(ModChoice::Key(164)), // LAlt
    Some(ModChoice::Key(165)), // RAlt
    Some(ModChoice::Key(160)), // LShift
    Some(ModChoice::Key(162)), // LCtrl
    Some(ModChoice::Key(2)),   // RMB
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum ModChoice {
    Alternate,
    Key(usize),
}

struct BindingDraft {
    profile: usize,
    /// Existing line index in INI, or `None` when adding a new rule.
    line_index: Option<usize>,
    source1: usize,
    source2: Option<usize>,
    ordered: bool,
    modifier: Option<ModChoice>,
    out1: Option<usize>,
    out2: Option<usize>,
    mode: Mode,
    exclusive: bool,
    param1: Option<f32>,
    param2: Option<f32>,
    param3: Option<f32>,
    at: usize,
    confirm_remove: bool,
}

impl BindingDraft {
    fn new_empty(profile: usize) -> Self {
        Self {
            profile,
            line_index: None,
            source1: b'F' as usize,
            source2: None,
            ordered: false,
            modifier: None,
            out1: Some(2), // A
            out2: None,
            mode: Mode::Direct,
            exclusive: false,
            param1: None,
            param2: None,
            param3: None,
            at: 0,
            confirm_remove: false,
        }
    }

    fn from_line(line: &BindingLine) -> Self {
        let b = &line.binding;
        let modifier = if b.alternate {
            Some(ModChoice::Alternate)
        } else {
            b.condition.map(ModChoice::Key)
        };
        Self {
            profile: b.profile,
            line_index: Some(line.line_index),
            source1: b.source.first().copied().unwrap_or(b'F' as usize),
            source2: b.source.get(1).copied(),
            ordered: b.ordered,
            modifier,
            out1: b.outputs.first().copied(),
            out2: b.outputs.get(1).copied(),
            mode: b.mode,
            exclusive: b.exclusive,
            param1: b.params.first().copied(),
            param2: b.params.get(1).copied(),
            param3: b.params.get(2).copied(),
            at: 0,
            confirm_remove: false,
        }
    }

    fn to_binding(&self) -> Binding {
        let mut source = vec![self.source1];
        if let Some(s2) = self.source2
            && s2 != self.source1
        {
            source.push(s2);
        }
        if !self.ordered {
            source.sort_unstable();
            source.dedup();
        }
        let mut outputs = Vec::new();
        if let Some(o1) = self.out1 {
            outputs.push(o1);
        }
        if let Some(o2) = self.out2 {
            outputs.push(o2);
        }
        let mut params = Vec::new();
        if let Some(p1) = self.param1 {
            params.push(p1);
            if let Some(p2) = self.param2 {
                params.push(p2);
                if let Some(p3) = self.param3 {
                    params.push(p3);
                }
            }
        }
        Binding {
            profile: self.profile,
            source,
            ordered: self.ordered && self.source2.is_some(),
            condition: match self.modifier {
                Some(ModChoice::Key(k)) => Some(k),
                _ => None,
            },
            alternate: matches!(self.modifier, Some(ModChoice::Alternate)),
            outputs,
            mode: self.mode,
            exclusive: self.exclusive,
            params,
        }
    }
}

struct LiveTestState {
    mapper: Mapper,
    origin: Instant,
    report: Report,
}

impl LiveTestState {
    fn new(config: Config, profile: usize) -> Self {
        let mut mapper = Mapper::new(config);
        mapper.set_profile(profile.min(6));
        mapper.capture = true;
        // Clear any pending deltas from before entering live test.
        let _ = drain_test_mouse();
        let _ = drain_test_wheel();
        LIVE_TEST_ACTIVE.store(true, Relaxed);
        Self {
            mapper,
            origin: Instant::now(),
            report: Report {
                profile: profile.min(6),
                capture: true,
                ..Report::default()
            },
        }
    }

    fn step_live(&mut self) {
        let mut input = Input {
            focused: true,
            connected: true,
            ..Input::default()
        };
        for vk in 1..256 {
            // SAFETY: plain query.
            input.keys[vk] = unsafe { GetAsyncKeyState(vk as i32) } < 0;
        }
        // Never feed Escape into the tested mapper while inside the menu.
        input.keys[VK_ESCAPE as usize] = false;
        copy_raw_scans(&mut input.keys);
        input.normalize_keypad();
        input.mouse = drain_test_mouse();
        input.wheel = drain_test_wheel();
        let now = self.origin.elapsed().as_secs_f64();
        self.report = self.mapper.step(now, &input);
    }
}

impl Drop for LiveTestState {
    fn drop(&mut self) {
        LIVE_TEST_ACTIVE.store(false, Relaxed);
    }
}

#[derive(Clone, Copy)]
enum ListenTarget {
    BindingSource1,
    BindingSource2,
    BindingModifier,
    Hotkey(usize),
}

struct KeyListen {
    target: ListenTarget,
    baseline: [bool; KEYS],
}

enum Screen {
    Hub { at: usize, confirm_reset: bool },
    Bindings { profile: usize, at: usize },
    EditBinding(BindingDraft),
    Mouse { at: usize },
    Stick { at: usize },
    Triggers { at: usize },
    Hotkeys { at: usize },
    LiveTest(LiveTestState),
}

/// Pure-Rust in-game control menu for `VICTORY_MNK=mapper`.
pub struct MapperMenu {
    path: PathBuf,
    text: String,
    screen: Screen,
    note: String,
    listening: Option<KeyListen>,
}

impl Drop for MapperMenu {
    fn drop(&mut self) {
        LIVE_TEST_ACTIVE.store(false, Relaxed);
    }
}

impl MapperMenu {
    pub fn open() -> Result<Self, String> {
        let path = storage::file().map_err(|e| format!("MAPPER FILE ERROR: {e}"))?;
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("COULD NOT READ MAPPER INI: {e}"))?;
        let text = text.trim_start_matches('\u{feff}').to_owned();
        // Validate on open so we can warn if the user broke the file externally.
        let note = match Config::parse(&text) {
            Ok(c) => {
                let w = c.warnings();
                if w.is_empty() {
                    String::new()
                } else {
                    sanitize(w.lines().next().unwrap_or(""))
                }
            }
            Err(e) => sanitize(&format!("INI ERROR: {e}")),
        };
        Ok(Self {
            path,
            text,
            screen: Screen::Hub {
                at: 0,
                confirm_reset: false,
            },
            note,
            listening: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn from_text_for_test(path: PathBuf, text: String) -> Self {
        Self {
            path,
            text,
            screen: Screen::Hub {
                at: 0,
                confirm_reset: false,
            },
            note: String::new(),
            listening: None,
        }
    }

    pub fn is_live_testing(&self) -> bool {
        matches!(self.screen, Screen::LiveTest(_))
    }

    pub fn is_listening(&self) -> bool {
        self.listening.is_some()
    }

    /// Periodic frame update: polls captured key if listening, or steps the
    /// isolated live pad tester. Returns `true` when the overlay needs redraw.
    pub fn tick(&mut self) -> bool {
        if let Screen::LiveTest(state) = &mut self.screen {
            state.step_live();
            return true;
        }
        if let Some(code) = self.poll_captured_key() {
            self.apply_captured_key(code);
            return true;
        }
        false
    }

    /// Handles a menu navigation key (`VK_UP`, `VK_DOWN`, `VK_LEFT`,
    /// `VK_RIGHT`, `VK_RETURN`, `VK_ESCAPE`).
    pub fn on_key(&mut self, vk: u16) -> MenuAction {
        if self.listening.is_some() {
            if vk == VK_ESCAPE {
                self.listening = None;
                self.note = "CAPTURE CANCELLED".to_owned();
            }
            return MenuAction::Continue;
        }

        if let Screen::LiveTest(_) = &self.screen {
            if vk == VK_ESCAPE {
                self.screen = Screen::Hub {
                    at: 7,
                    confirm_reset: false,
                };
                self.note.clear();
            }
            return MenuAction::Continue;
        }

        if vk == VK_ESCAPE {
            return match &self.screen {
                Screen::Hub { .. } => MenuAction::Close,
                Screen::EditBinding(d) => {
                    let p = d.profile;
                    self.screen = Screen::Bindings { profile: p, at: 0 };
                    self.note.clear();
                    MenuAction::Continue
                }
                Screen::Bindings { .. } => {
                    self.screen = Screen::Hub { at: 2, confirm_reset: false };
                    self.note.clear();
                    MenuAction::Continue
                }
                Screen::Mouse { .. } => {
                    self.screen = Screen::Hub { at: 3, confirm_reset: false };
                    self.note.clear();
                    MenuAction::Continue
                }
                Screen::Stick { .. } => {
                    self.screen = Screen::Hub { at: 4, confirm_reset: false };
                    self.note.clear();
                    MenuAction::Continue
                }
                Screen::Triggers { .. } => {
                    self.screen = Screen::Hub { at: 5, confirm_reset: false };
                    self.note.clear();
                    MenuAction::Continue
                }
                Screen::Hotkeys { .. } => {
                    self.screen = Screen::Hub { at: 6, confirm_reset: false };
                    self.note.clear();
                    MenuAction::Continue
                }
                Screen::LiveTest(_) => MenuAction::Continue,
            };
        }

        match &mut self.screen {
            Screen::Hub { at, confirm_reset } => {
                const HUB_ROWS: usize = 10;
                let was_confirm = *confirm_reset;
                *confirm_reset = false;
                match vk {
                    VK_UP => *at = (*at + HUB_ROWS - 1) % HUB_ROWS,
                    VK_DOWN => *at = (*at + 1) % HUB_ROWS,
                    VK_LEFT | VK_RIGHT => {
                        let step = if vk == VK_LEFT { -1i32 } else { 1i32 };
                        match *at {
                            0 => {
                                let cur = ACTIVE_PROFILE.load(Relaxed).min(6) as i32;
                                let next = (cur + step).rem_euclid(7) as usize;
                                request_profile(next);
                                self.note = format!("PROFILE: {}", PROFILES[next].to_ascii_uppercase());
                            }
                            1 => {
                                let next = !CAPTURING.load(Relaxed);
                                request_capture(next);
                                self.note = format!("CAPTURE: {}", if next { "ON" } else { "OFF" });
                            }
                            _ => {}
                        }
                    }
                    VK_RETURN => match *at {
                        0 => {
                            let cur = ACTIVE_PROFILE.load(Relaxed).min(6) as usize;
                            let next = (cur + 1) % 7;
                            request_profile(next);
                            self.note = format!("PROFILE: {}", PROFILES[next].to_ascii_uppercase());
                        }
                        1 => {
                            let next = !CAPTURING.load(Relaxed);
                            request_capture(next);
                            self.note = format!("CAPTURE: {}", if next { "ON" } else { "OFF" });
                        }
                        2 => {
                            let profile = ACTIVE_PROFILE.load(Relaxed).min(6) as usize;
                            self.screen = Screen::Bindings { profile, at: 0 };
                            self.note.clear();
                        }
                        3 => {
                            self.screen = Screen::Mouse { at: 0 };
                            self.note.clear();
                        }
                        4 => {
                            self.screen = Screen::Stick { at: 0 };
                            self.note.clear();
                        }
                        5 => {
                            self.screen = Screen::Triggers { at: 0 };
                            self.note.clear();
                        }
                        6 => {
                            self.screen = Screen::Hotkeys { at: 0 };
                            self.note.clear();
                        }
                        7 => match Config::parse(&self.text) {
                            Ok(cfg) => {
                                let p = ACTIVE_PROFILE.load(Relaxed).min(6) as usize;
                                self.screen = Screen::LiveTest(LiveTestState::new(cfg, p));
                                self.note.clear();
                            }
                            Err(e) => {
                                self.note = sanitize(&format!("FIX INI FIRST: {e}"));
                            }
                        },
                        8 => {
                            if !was_confirm {
                                *confirm_reset = true;
                                self.note = CONFIRM_RESET.to_owned();
                            } else {
                                self.save_text(DEFAULTS.to_owned(), "RESET TO DEFAULTS. PRESS F11 TO CAPTURE");
                            }
                        }
                        _ => return MenuAction::Close,
                    },
                    _ => {}
                }
            }
            Screen::Bindings { profile, at } => {
                let p = *profile;
                let bindings = list_profile_bindings(&self.text, p);
                // Rows: 0=Profile, 1=Magnitude, 2=Add new, 3..3+len=bindings, last=Back
                let total = 3 + bindings.len() + 1;
                if *at >= total {
                    *at = total.saturating_sub(1);
                }
                match vk {
                    VK_UP => *at = (*at + total - 1) % total,
                    VK_DOWN => *at = (*at + 1) % total,
                    VK_LEFT | VK_RIGHT => {
                        let step = if vk == VK_LEFT { -1i32 } else { 1i32 };
                        if *at == 0 {
                            let next = (*profile as i32 + step).rem_euclid(PROFILES.len() as i32) as usize;
                            *profile = next;
                            *at = 0;
                            self.note.clear();
                        } else if *at == 1 {
                            let cur = section_value(&self.text, PROFILES[p], "magnitude")
                                .and_then(|s| s.parse::<f32>().ok())
                                .unwrap_or(1.0);
                            let next = (((cur + step as f32 * 0.05) * 100.0).round() / 100.0).clamp(0.0, 1.0);
                            let updated = put_section_value(&self.text, PROFILES[p], "magnitude", &format_num(next));
                            self.save_text(updated, &format!("{} MAGNITUDE: {:.2}", PROFILES[p].to_ascii_uppercase(), next));
                        }
                    }
                    VK_RETURN => {
                        if *at == 0 {
                            *profile = (*profile + 1) % PROFILES.len();
                        } else if *at == 2 {
                            self.screen = Screen::EditBinding(BindingDraft::new_empty(p));
                            self.note.clear();
                        } else if *at >= 3 && *at < 3 + bindings.len() {
                            let line = &bindings[*at - 3];
                            self.screen = Screen::EditBinding(BindingDraft::from_line(line));
                            self.note.clear();
                        } else if *at + 1 == total {
                            self.screen = Screen::Hub { at: 2, confirm_reset: false };
                            self.note.clear();
                        }
                    }
                    _ => {}
                }
            }
            Screen::EditBinding(_) => {
                self.handle_edit_binding_key(vk);
            }
            Screen::Mouse { at } => {
                let row = *at;
                self.handle_settings_screen_key(vk, MOUSE_SETTINGS, row, 3);
            }
            Screen::Stick { at } => {
                let row = *at;
                self.handle_settings_screen_key(vk, STICK_SETTINGS, row, 4);
            }
            Screen::Triggers { at } => {
                let row = *at;
                self.handle_settings_screen_key(vk, TRIGGER_SETTINGS, row, 5);
            }
            Screen::Hotkeys { at } => {
                // Row 0 = focus_bound, rows 1..=HOTKEY_SPECS.len() = keys, last = Back
                let total = 1 + HOTKEY_SPECS.len() + 1;
                match vk {
                    VK_UP => *at = (*at + total - 1) % total,
                    VK_DOWN => *at = (*at + 1) % total,
                    VK_LEFT | VK_RIGHT if *at == 0 => {
                        let cur = section_value(&self.text, "settings", "focus_bound").unwrap_or("1");
                        let next = if cur == "0" { "1" } else { "0" };
                        let updated = put_section_value(&self.text, "settings", "focus_bound", next);
                        self.save_text(
                            updated,
                            if next == "1" { "FOCUS BOUND: ON" } else { "FOCUS BOUND: OFF" },
                        );
                    }
                    VK_RETURN => {
                        if *at == 0 {
                            let cur = section_value(&self.text, "settings", "focus_bound").unwrap_or("1");
                            let next = if cur == "0" { "1" } else { "0" };
                            let updated = put_section_value(&self.text, "settings", "focus_bound", next);
                            self.save_text(
                                updated,
                                if next == "1" { "FOCUS BOUND: ON" } else { "FOCUS BOUND: OFF" },
                            );
                        } else if *at <= HOTKEY_SPECS.len() {
                            let idx = *at - 1;
                            self.start_listen(ListenTarget::Hotkey(idx));
                        } else {
                            self.screen = Screen::Hub { at: 6, confirm_reset: false };
                            self.note.clear();
                        }
                    }
                    _ => {}
                }
            }
            Screen::LiveTest(_) => {}
        }
        MenuAction::Continue
    }

    fn handle_settings_screen_key(
        &mut self,
        vk: u16,
        specs: &'static [SettingSpec],
        row: usize,
        hub_return_at: usize,
    ) {
        let total = specs.len() + 1;
        let next_row = match vk {
            VK_UP => Some((row + total - 1) % total),
            VK_DOWN => Some((row + 1) % total),
            _ => None,
        };
        if let Some(nr) = next_row {
            match &mut self.screen {
                Screen::Mouse { at } | Screen::Stick { at } | Screen::Triggers { at } => *at = nr,
                _ => {}
            }
            return;
        }
        if vk == VK_RETURN && row >= specs.len() {
            self.screen = Screen::Hub {
                at: hub_return_at,
                confirm_reset: false,
            };
            self.note.clear();
            return;
        }
        if row < specs.len() && matches!(vk, VK_LEFT | VK_RIGHT | VK_RETURN) {
            let step = if vk == VK_LEFT { -1i32 } else { 1i32 };
            let spec = &specs[row];
            let cur = section_value(&self.text, "settings", spec.key).unwrap_or("");
            let next_val = match spec.kind {
                SettingKind::Number { step: delta, min, max } => {
                    let n = cur.parse::<f32>().unwrap_or(min);
                    let v = (((n + step as f32 * delta) * 100.0).round() / 100.0).clamp(min, max);
                    format_num(v)
                }
                SettingKind::Bool01 => {
                    if cur == "0" { "1".to_owned() } else { "0".to_owned() }
                }
                SettingKind::Choices(choices) => {
                    let i = choices.iter().position(|c| *c == cur).unwrap_or(0) as i32;
                    choices[(i + step).rem_euclid(choices.len() as i32) as usize].to_owned()
                }
                SettingKind::Curve => {
                    let i = RATE_CURVES.iter().position(|c| *c == cur).unwrap_or(0) as i32;
                    RATE_CURVES[(i + step).rem_euclid(RATE_CURVES.len() as i32) as usize].to_owned()
                }
            };
            let updated = put_section_value(&self.text, "settings", spec.key, &next_val);
            self.save_text(updated, &format!("{}: {}", spec.label, next_val.to_ascii_uppercase()));
        }
    }

    fn handle_edit_binding_key(&mut self, vk: u16) {
        let Screen::EditBinding(draft) = &mut self.screen else {
            return;
        };
        let has_remove = draft.line_index.is_some();
        // Rows:
        // 0: Source 1
        // 1: Source 2
        // 2: Chord Order
        // 3: Held Modifier
        // 4: Output 1
        // 5: Output 2
        // 6: Trigger Mode
        // 7: Exclusive (!)
        // 8: Param 1
        // 9: Param 2
        // 10: Param 3
        // 11: Apply & Save
        // 12: Remove (if existing) OR Cancel (if new)
        // 13: Cancel (if existing)
        let total = if has_remove { 14 } else { 13 };
        let was_confirm_remove = draft.confirm_remove;
        draft.confirm_remove = false;
        match vk {
            VK_UP => draft.at = (draft.at + total - 1) % total,
            VK_DOWN => draft.at = (draft.at + 1) % total,
            VK_LEFT | VK_RIGHT => {
                let step = if vk == VK_LEFT { -1i32 } else { 1i32 };
                match draft.at {
                    0 => {
                        let pos = QUICK_SOURCES
                            .iter()
                            .position(|&k| k == draft.source1)
                            .map(|i| (i as i32 + step).rem_euclid(QUICK_SOURCES.len() as i32) as usize)
                            .unwrap_or(0);
                        draft.source1 = QUICK_SOURCES[pos];
                    }
                    1 => {
                        if vk == VK_LEFT {
                            draft.source2 = None;
                        }
                    }
                    2 => draft.ordered = !draft.ordered,
                    3 => {
                        let pos = QUICK_MODS
                            .iter()
                            .position(|m| *m == draft.modifier)
                            .map(|i| (i as i32 + step).rem_euclid(QUICK_MODS.len() as i32) as usize)
                            .unwrap_or(0);
                        draft.modifier = QUICK_MODS[pos];
                    }
                    4 => {
                        // None + 0..OUTPUTS.len()
                        let count = (OUTPUTS.len() + 1) as i32;
                        let cur = draft.out1.map_or(0, |o| o as i32 + 1);
                        let next = (cur + step).rem_euclid(count);
                        draft.out1 = if next == 0 { None } else { Some((next - 1) as usize) };
                    }
                    5 => {
                        let count = (OUTPUTS.len() + 1) as i32;
                        let cur = draft.out2.map_or(0, |o| o as i32 + 1);
                        let next = (cur + step).rem_euclid(count);
                        draft.out2 = if next == 0 { None } else { Some((next - 1) as usize) };
                    }
                    6 => {
                        let cur = Mode::ALL.iter().position(|m| *m == draft.mode).unwrap_or(0) as i32;
                        let next = (cur + step).rem_euclid(Mode::ALL.len() as i32) as usize;
                        draft.mode = Mode::ALL[next];
                        // Sequence requires two outputs; prefill a sensible second if empty.
                        if draft.mode == Mode::Sequence {
                            if draft.out1.is_none() {
                                draft.out1 = Some(9); // DRight
                            }
                            if draft.out2.is_none() {
                                draft.out2 = Some(11); // RB
                            }
                        }
                    }
                    7 => draft.exclusive = !draft.exclusive,
                    8 => {
                        draft.param1 = adjust_opt_param(draft.param1, draft.mode, 0, step);
                    }
                    9 => {
                        draft.param2 = adjust_opt_param(draft.param2, draft.mode, 1, step);
                    }
                    10 => {
                        draft.param3 = adjust_opt_param(draft.param3, draft.mode, 2, step);
                    }
                    _ => {}
                }
            }
            VK_RETURN => match draft.at {
                0 => self.start_listen(ListenTarget::BindingSource1),
                1 => self.start_listen(ListenTarget::BindingSource2),
                2 => draft.ordered = !draft.ordered,
                3 => self.start_listen(ListenTarget::BindingModifier),
                7 => draft.exclusive = !draft.exclusive,
                11 => {
                    let profile = draft.profile;
                    let line_index = draft.line_index;
                    let binding = draft.to_binding();
                    let rule = format_binding(&binding);
                    let updated = match line_index {
                        Some(idx) => replace_binding_line(&self.text, idx, Some(&rule)),
                        None => append_binding(&self.text, profile, &rule),
                    };
                    if self.save_text(updated, "BINDING SAVED (PRESS F11 TO CAPTURE)") {
                        self.screen = Screen::Bindings { profile, at: 0 };
                    }
                }
                12 if has_remove => {
                    if !was_confirm_remove {
                        draft.confirm_remove = true;
                        self.note = CONFIRM_REMOVE.to_owned();
                    } else {
                        let profile = draft.profile;
                        let idx = draft.line_index.unwrap();
                        let updated = replace_binding_line(&self.text, idx, None);
                        if self.save_text(updated, "BINDING REMOVED") {
                            self.screen = Screen::Bindings { profile, at: 0 };
                        }
                    }
                }
                _ => {
                    let profile = draft.profile;
                    self.screen = Screen::Bindings { profile, at: 0 };
                    self.note.clear();
                }
            },
            _ => {}
        }
    }

    fn start_listen(&mut self, target: ListenTarget) {
        self.listening = Some(KeyListen {
            target,
            baseline: snapshot_keys(),
        });
        self.note = "PRESS ANY KEY OR MOUSE BUTTON (ESC CANCELS)".to_owned();
    }

    fn poll_captured_key(&mut self) -> Option<usize> {
        let listen = self.listening.as_mut()?;
        let now = snapshot_keys();
        // Check physical numpad / extended scan codes first so Num0..Num9 and
        // NumEnter are captured distinctly from navigation/Enter keys.
        const NUMPAD_SCANS: [usize; 16] = [
            256 + 0x52, // Num0
            256 + 0x4f, // Num1
            256 + 0x50, // Num2
            256 + 0x51, // Num3
            256 + 0x4b, // Num4
            256 + 0x4c, // Num5
            256 + 0x4d, // Num6
            256 + 0x47, // Num7
            256 + 0x48, // Num8
            256 + 0x49, // Num9
            256 + 0x53, // NumDecimal
            256 + 0x4e, // NumPlus
            256 + 0x4a, // NumMinus
            256 + 0x37, // NumMultiply
            512 + 0x35, // NumDivide
            512 + 0x1c, // NumEnter
        ];
        let mut found = NUMPAD_SCANS
            .into_iter()
            .find(|&code| now[code] && !listen.baseline[code]);
        if found.is_none() {
            // Prefer sided modifiers (LShift/RShift/LCtrl/RCtrl/LAlt/RAlt) over generic 16/17/18.
            found = (160..=165).find(|&vk| now[vk] && !listen.baseline[vk]);
        }
        if found.is_none() {
            found = (1..255).find(|&vk| {
                !matches!(vk, 16..=18 | 27) && now[vk] && !listen.baseline[vk]
            });
        }
        listen.baseline = now;
        found
    }

    fn apply_captured_key(&mut self, code: usize) {
        let Some(listen) = self.listening.take() else {
            return;
        };
        if is_system_reserved(code) {
            self.note = "F1-F4 ARE RESERVED FOR MENUS".to_owned();
            return;
        }
        match listen.target {
            ListenTarget::BindingSource1 => {
                if let Screen::EditBinding(draft) = &mut self.screen {
                    draft.source1 = code;
                    self.note = sanitize(&format!("SOURCE 1: {}", key_name(code)));
                }
            }
            ListenTarget::BindingSource2 => {
                if let Screen::EditBinding(draft) = &mut self.screen {
                    draft.source2 = Some(code);
                    self.note = sanitize(&format!("SOURCE 2: {}", key_name(code)));
                }
            }
            ListenTarget::BindingModifier => {
                if let Screen::EditBinding(draft) = &mut self.screen {
                    draft.modifier = Some(ModChoice::Key(code));
                    self.note = sanitize(&format!("MODIFIER: {}", key_name(code)));
                }
            }
            ListenTarget::Hotkey(idx) => {
                if let Some(spec) = HOTKEY_SPECS.get(idx) {
                    let name = key_name(code);
                    let updated = put_section_value(&self.text, spec.section, spec.key, &name);
                    self.save_text(updated, &format!("{}: {}", spec.label, name.to_ascii_uppercase()));
                }
            }
        }
    }

    fn save_text(&mut self, updated: String, ok_note: &str) -> bool {
        let cfg = match Config::parse(&updated) {
            Ok(c) => c,
            Err(err) => {
                self.note = sanitize(&format!("INVALID: {err}"));
                return false;
            }
        };
        if let Err(err) = storage::save_atomic(&self.path, &updated) {
            self.note = sanitize(&format!("SAVE FAILED: {err}"));
            return false;
        }
        self.text = updated;
        crate::MNK_BINDINGS_CHANGED.fetch_add(1, Relaxed);
        let warn = cfg.warnings();
        if warn.is_empty() {
            self.note = sanitize(ok_note);
        } else {
            self.note = sanitize(&format!("SAVED (WARN: {})", warn.lines().next().unwrap_or("")));
        }
        true
    }

    /// Renders the active mapper menu screen as strictly `LINES` lines, each
    /// `<= COLUMNS` characters, using only glyphs supported by `host/font.rs`.
    pub fn lines(&self) -> Vec<String> {
        match &self.screen {
            Screen::Hub { at, .. } => self.render_hub(*at),
            Screen::Bindings { profile, at } => self.render_bindings(*profile, *at),
            Screen::EditBinding(draft) => self.render_edit_binding(draft),
            Screen::Mouse { at } => {
                self.render_settings_screen("MOUSE SETTINGS", MOUSE_SETTINGS, *at)
            }
            Screen::Stick { at } => {
                self.render_settings_screen("STICK AND TAP SETTINGS", STICK_SETTINGS, *at)
            }
            Screen::Triggers { at } => {
                self.render_settings_screen("TRIGGER SETTINGS", TRIGGER_SETTINGS, *at)
            }
            Screen::Hotkeys { at } => self.render_hotkeys(*at),
            Screen::LiveTest(state) => self.render_live_test(state),
        }
    }

    fn render_hub(&self, at: usize) -> Vec<String> {
        let profile = PROFILES
            .get(ACTIVE_PROFILE.load(Relaxed) as usize)
            .copied()
            .unwrap_or("Base")
            .to_ascii_uppercase();
        let capture = if CAPTURING.load(Relaxed) { "ON" } else { "OFF" };
        let items: [(&str, String); 10] = [
            ("ACTIVE PROFILE", format!("< {profile} >")),
            ("INPUT CAPTURE", format!("< {capture} >")),
            ("PROFILE BINDINGS (8 PROFILES)", "ENTER OPENS".to_owned()),
            ("MOUSE SETTINGS (RS/LS/CURVES)", "ENTER OPENS".to_owned()),
            ("STICK AND TAP-RATE SETTINGS", "ENTER OPENS".to_owned()),
            ("TRIGGER SETTINGS (LT / RT)", "ENTER OPENS".to_owned()),
            ("HOTKEYS AND SYSTEM", "ENTER OPENS".to_owned()),
            ("LIVE PAD TESTER", "ENTER OPENS".to_owned()),
            ("RESET TO DOCUMENT DEFAULTS", "ENTER TWICE".to_owned()),
            ("CLOSE MAPPER MENU", String::new()),
        ];
        let mut rows = Vec::with_capacity(items.len());
        for (i, (label, val)) in items.iter().enumerate() {
            let cur = if i == at { '>' } else { ' ' };
            if val.is_empty() {
                rows.push(format!("{cur} {label}"));
            } else {
                rows.push(format!("{cur} {label:<31} {val}"));
            }
        }
        let about: [&str; 3] = match at {
            0 => [
                "SWITCH ACTIVE PROFILE LIVE (F5 BASE, F6 GROUND, F7 AIR,",
                "F8 CYCLE, F9 WATER, F10 GLIDE, PAGEUP UI).",
                "HOLD RCTRL FOR RAW LAYER. HOLD RALT FOR PRECISION.",
            ],
            1 => [
                "F11 TOGGLES CAPTURE. F12 RELEASES ALL AND STOPS CAPTURE.",
                "CAPTURE STARTS OFF AT LAUNCH AND AFTER CONFIG SAVES.",
                "F1 SETTINGS  F2 FOXHOUND  F3 STATS  F4 MAPPER MENU",
            ],
            2 => [
                "VIEW, EDIT, ADD OR REMOVE BINDINGS IN ANY OF THE 8",
                "PROFILES INCLUDING CHORDS, MODIFIERS AND TRIGGER MODES.",
                "SAVES WITH .INI.BAK BACKUP TO MAPPER-CONTROLS.INI.",
            ],
            3 => [
                "INDEPENDENT RS AND LS SENSITIVITY, CURVES, DEADZONE,",
                "INVERT Y, FULL RATE, SMOOTHING, RETURN AND DISPLACEMENT.",
                "IN AIRCRAFT: END TOGGLES RS/LS, PAGEDOWN TOGGLES ALT.",
            ],
            4 => [
                "TAP-RATE DIRECTION CURVE, RADIAL/LITERAL/CLAMP OUTPUT,",
                "OPPOSITES, PRECISION, HOLD/DOUBLE/PULSE/SEQUENCE TIMING.",
                "",
            ],
            5 => [
                "INDEPENDENT LT AND RT MODES (DIRECT/RAMP/TAP/PREC/RATE),",
                "COMFORT HZ, PER-TRIGGER FULL HZ OVERRIDE AND RAMPS.",
                "",
            ],
            6 => [
                "REBIND PROFILE HOTKEYS, CAPTURE/PANIC/RAW/PRECISION AND",
                "AIRCRAFT KEYS. F1-F4 ARE PROTECTED FOR HOST MENUS.",
                "",
            ],
            7 => [
                "TESTS YOUR SAVED MAPPER CONFIG IN AN ISOLATED INSTANCE.",
                "SHOWS LS/RS AXES, LT/RT, RAW WEIGHTS, TAP HZ AND BUTTONS.",
                "DOES NOT SEND CONTROLLER INPUT TO THE GAME.",
            ],
            8 => [
                "BACKS UP YOUR CURRENT FILE TO .INI.BAK AND WRITES THE",
                "FULL CONTROLLER-MAPPER V2 DOCUMENT DEFAULTS.",
                "",
            ],
            _ => [
                "F4 OR SHIFT+F2 OPENS THIS MENU ANYTIME IN MAPPER MODE.",
                "F1 ALWAYS OPENS GAME SETTINGS. F3 ALWAYS OPENS STATS.",
                "",
            ],
        };
        let status = format!("PROFILE: {profile}   CAPTURE: {capture}   F11 CAPTURE / F12 PANIC");
        self.frame_box(
            "XIAOHU  //  MAPPER CONTROLS               F4/ESC CLOSE",
            "UP/DOWN PICK  LEFT/RIGHT CHANGE  ENTER OPENS",
            &status,
            &rows,
            at,
            about,
        )
    }

    fn render_bindings(&self, profile: usize, at: usize) -> Vec<String> {
        let pname = PROFILES[profile].to_ascii_uppercase();
        let mag = section_value(&self.text, PROFILES[profile], "magnitude").unwrap_or("1");
        let bindings = list_profile_bindings(&self.text, profile);
        let mut rows = Vec::with_capacity(bindings.len() + 4);
        rows.push(format!("{} {:<27} < {pname} >", cursor(at == 0), "EDIT PROFILE"));
        rows.push(format!("{} {:<27} < {mag} >", cursor(at == 1), "PROFILE STICK MAGNITUDE"));
        rows.push(format!("{} {}", cursor(at == 2), "ADD NEW BINDING (ENTER)"));
        for (i, line) in bindings.iter().enumerate() {
            let b = &line.binding;
            let sep = if b.ordered { ">" } else { "+" };
            let mut src = b.source.iter().map(|&k| key_name(k)).collect::<Vec<_>>().join(sep);
            if b.alternate {
                src.push_str(" (ALT)");
            } else if let Some(c) = b.condition {
                src.push_str(&format!(" ({})", key_name(c)));
            }
            let out_str = if b.outputs.is_empty() {
                "NONE".to_owned()
            } else {
                let osep = if b.mode == Mode::Sequence { ">" } else { "," };
                b.outputs
                    .iter()
                    .filter_map(|&o| OUTPUTS.get(o).copied())
                    .collect::<Vec<_>>()
                    .join(osep)
            };
            let mode_str = format!(
                "{}{}",
                b.mode.as_str(),
                if b.exclusive { "!" } else { "" }
            );
            rows.push(format!(
                "{} {:<19} {:<13} {}",
                cursor(at == 3 + i),
                truncate(&src.to_ascii_uppercase(), 19),
                truncate(&out_str.to_ascii_uppercase(), 13),
                mode_str.to_ascii_uppercase()
            ));
        }
        rows.push(format!("{} BACK TO MAPPER MENU", cursor(at == 3 + bindings.len())));
        let title = format!("XIAOHU  //  BINDINGS: {pname:<14}        ESC BACK");
        let help = format!("{} BINDINGS  LEFT/RIGHT PROFILE/MAG  ENTER EDITS", bindings.len());
        let about = [
            "PICK PROFILE ON ROW 1 (BASE..UI AND RAW STANDALONE).",
            "PRESS ENTER ON ANY BINDING TO EDIT SOURCE/OUTPUT/TRIGGER.",
            "PROFILE BINDINGS OVERRIDE INHERITED RULES FOR SAME SOURCE.",
        ];
        self.frame_box(&title, &help, "", &rows, at, about)
    }

    fn render_edit_binding(&self, d: &BindingDraft) -> Vec<String> {
        let pname = PROFILES[d.profile].to_ascii_uppercase();
        let src1 = key_name(d.source1).to_ascii_uppercase();
        let src2 = d
            .source2
            .map(|k| key_name(k).to_ascii_uppercase())
            .unwrap_or_else(|| "NONE".to_owned());
        let order = if d.ordered { "ORDERED (>)" } else { "SIMULTANEOUS (+)" };
        let modifier = match d.modifier {
            None => "NONE".to_owned(),
            Some(ModChoice::Alternate) => "ALTERNATE (AIRCRAFT)".to_owned(),
            Some(ModChoice::Key(k)) => key_name(k).to_ascii_uppercase(),
        };
        let out1 = d
            .out1
            .and_then(|o| OUTPUTS.get(o).copied())
            .unwrap_or("NONE")
            .to_ascii_uppercase();
        let out2 = d
            .out2
            .and_then(|o| OUTPUTS.get(o).copied())
            .unwrap_or("NONE")
            .to_ascii_uppercase();
        let mode = d.mode.as_str().to_ascii_uppercase();
        let excl = if d.exclusive { "ON (!)" } else { "OFF" };
        let p1 = d.param1.map(format_num).unwrap_or_else(|| "DEFAULT".to_owned());
        let p2 = d.param2.map(format_num).unwrap_or_else(|| "DEFAULT".to_owned());
        let p3 = d.param3.map(format_num).unwrap_or_else(|| "DEFAULT".to_owned());
        let mut rows = vec![
            format!("{} {:<24} < {src1} >", cursor(d.at == 0), "SOURCE KEY 1 (ENTER)"),
            format!("{} {:<24} < {src2} >", cursor(d.at == 1), "SOURCE KEY 2 (LEFT=CLR)"),
            format!("{} {:<24} < {order} >", cursor(d.at == 2), "CHORD ORDER"),
            format!("{} {:<24} < {modifier} >", cursor(d.at == 3), "HELD MODIFIER"),
            format!("{} {:<24} < {out1} >", cursor(d.at == 4), "CONTROLLER OUTPUT 1"),
            format!("{} {:<24} < {out2} >", cursor(d.at == 5), "OUTPUT 2 (COMBO/SEQ)"),
            format!("{} {:<24} < {mode} >", cursor(d.at == 6), "TRIGGER MODE"),
            format!("{} {:<24} < {excl} >", cursor(d.at == 7), "EXCLUSIVE (!)"),
            format!("{} {:<24} < {p1} >", cursor(d.at == 8), "PARAM 1 (MS OR HZ)"),
            format!("{} {:<24} < {p2} >", cursor(d.at == 9), "PARAM 2 (PULSE/DUTY)"),
            format!("{} {:<24} < {p3} >", cursor(d.at == 10), "PARAM 3 (SEQ POST MS)"),
            format!("{} APPLY AND SAVE", cursor(d.at == 11)),
        ];
        if d.line_index.is_some() {
            rows.push(format!("{} REMOVE BINDING (ENTER TWICE)", cursor(d.at == 12)));
            rows.push(format!("{} CANCEL", cursor(d.at == 13)));
        } else {
            rows.push(format!("{} CANCEL", cursor(d.at == 12)));
        }
        let preview = sanitize(&format!("RULE: {}", format_binding(&d.to_binding())));
        let title = format!("XIAOHU  //  EDIT BINDING: {pname:<12}      ESC BACK");
        let about = [
            "ENTER ON SOURCE/MOD CAPTURES PHYSICAL KEY OR MOUSE BTN.",
            "LEFT/RIGHT CYCLES OUTPUTS, TRIGGER MODES AND PARAMS.",
            "EXCLUSIVE (!) CONSUMES SUBSET CHORDS / DEFERS AMBIG TAP.",
        ];
        self.frame_box(
            &title,
            "UP/DOWN PICK  LEFT/RIGHT CHANGE  ENTER CAPTURES/SAVES",
            &preview,
            &rows,
            d.at,
            about,
        )
    }

    fn render_settings_screen(&self, title: &str, specs: &[SettingSpec], at: usize) -> Vec<String> {
        let mut rows = Vec::with_capacity(specs.len() + 1);
        for (i, spec) in specs.iter().enumerate() {
            let raw = section_value(&self.text, "settings", spec.key).unwrap_or("");
            let display = match spec.kind {
                SettingKind::Bool01 => {
                    if raw == "0" { "OFF".to_owned() } else { "ON".to_owned() }
                }
                SettingKind::Curve => match RATE_CURVES.iter().position(|c| *c == raw) {
                    Some(0) => "DEFAULT".to_owned(),
                    Some(1) => "WIDE".to_owned(),
                    Some(2) => "TIGHT".to_owned(),
                    Some(3) => "FAST".to_owned(),
                    _ => "CUSTOM".to_owned(),
                },
                _ => raw.to_ascii_uppercase(),
            };
            rows.push(format!(
                "{} {:<27} < {} >",
                cursor(at == i),
                spec.label,
                truncate(&display, 24)
            ));
        }
        rows.push(format!("{} BACK TO MAPPER MENU", cursor(at == specs.len())));
        let about = specs.get(at).map_or(["", "", ""], |s| s.about);
        let full_title = format!("XIAOHU  //  {title:<32}  ESC BACK");
        self.frame_box(
            &full_title,
            "UP/DOWN PICK  LEFT/RIGHT CHANGE  SAVED AT ONCE",
            "",
            &rows,
            at,
            about,
        )
    }

    fn render_hotkeys(&self, at: usize) -> Vec<String> {
        let fb = section_value(&self.text, "settings", "focus_bound").unwrap_or("1");
        let mut rows = Vec::with_capacity(HOTKEY_SPECS.len() + 2);
        rows.push(format!(
            "{} {:<27} < {} >",
            cursor(at == 0),
            "FOCUS BOUND",
            if fb == "0" { "OFF" } else { "ON" }
        ));
        for (i, spec) in HOTKEY_SPECS.iter().enumerate() {
            let val = section_value(&self.text, spec.section, spec.key)
                .unwrap_or(spec.fallback)
                .to_ascii_uppercase();
            rows.push(format!(
                "{} {:<27} < {val} >",
                cursor(at == i + 1),
                spec.label
            ));
        }
        rows.push(format!(
            "{} BACK TO MAPPER MENU",
            cursor(at == HOTKEY_SPECS.len() + 1)
        ));
        let about = [
            "PRESS ENTER ON A KEY ROW, THEN PRESS THE NEW KEY.",
            "F1 SETTINGS, F2 FOXHOUND, F3 STATS, F4 MAPPER MENU",
            "ARE PROTECTED AND CANNOT BE STOLEN BY HOTKEYS.",
        ];
        self.frame_box(
            "XIAOHU  //  MAPPER HOTKEYS                  ESC BACK",
            "UP/DOWN PICK  ENTER CAPTURES NEW KEY",
            "",
            &rows,
            at,
            about,
        )
    }

    fn render_live_test(&self, state: &LiveTestState) -> Vec<String> {
        let r = &state.report;
        let pname = PROFILES.get(r.profile).copied().unwrap_or("Base").to_ascii_uppercase();
        let cap = if r.capture { "ON" } else { "OFF" };
        let ls_mag = r.axes[0].hypot(r.axes[1]);
        let rs_mag = r.axes[2].hypot(r.axes[3]);
        let lt_pct = (r.values[14] * 100.0).round() as u32;
        let rt_pct = (r.values[15] * 100.0).round() as u32;
        let buttons: Vec<&str> = (0..14)
            .filter(|&i| r.values[i] > 0.0)
            .map(|i| OUTPUTS[i])
            .collect();
        let btn_line = if buttons.is_empty() {
            "NONE".to_owned()
        } else {
            buttons.join(" ").to_ascii_uppercase()
        };

        let mut rows = vec![
            format!("  TEST PROFILE: {pname:<12}  CAPTURE: {cap}"),
            String::new(),
            format!(
                "  LS  X: {:+.3}   Y: {:+.3}   MAG: {:.3}",
                r.axes[0], r.axes[1], ls_mag
            ),
            format!(
                "  RS  X: {:+.3}   Y: {:+.3}   MAG: {:.3}",
                r.axes[2], r.axes[3], rs_mag
            ),
            format!("  LT: {lt_pct:>3} PCT     RT: {rt_pct:>3} PCT"),
            String::new(),
            format!(
                "  RAW U/D/L/R: {:.2} / {:.2} / {:.2} / {:.2}",
                r.raw[0], r.raw[1], r.raw[2], r.raw[3]
            ),
            format!(
                "  HZ  U/D/L/R: {:.2} / {:.2} / {:.2} / {:.2}",
                r.rates[0], r.rates[1], r.rates[2], r.rates[3]
            ),
            String::new(),
            format!("  BUTTONS: {}", truncate(&btn_line, 48)),
            String::new(),
            "  LEFT STICK               RIGHT STICK".to_owned(),
        ];
        // 7-row ASCII stick visualizer for LS and RS side by side
        let ls_col = ((r.axes[0] * 4.0).round() as i32 + 4).clamp(0, 8) as usize;
        let ls_row = ((-r.axes[1] * 3.0).round() as i32 + 3).clamp(0, 6) as usize;
        let rs_col = ((r.axes[2] * 4.0).round() as i32 + 4).clamp(0, 8) as usize;
        let rs_row = ((-r.axes[3] * 3.0).round() as i32 + 3).clamp(0, 6) as usize;
        for gy in 0..7 {
            let mut lgrid = String::with_capacity(9);
            let mut rgrid = String::with_capacity(9);
            for gx in 0..9 {
                let lc = if gx == ls_col && gy == ls_row {
                    '*'
                } else if gx == 4 && gy == 3 {
                    '+'
                } else if gy == 3 {
                    '-'
                } else if gx == 4 {
                    '!'
                } else {
                    '.'
                };
                let rc = if gx == rs_col && gy == rs_row {
                    '*'
                } else if gx == 4 && gy == 3 {
                    '+'
                } else if gy == 3 {
                    '-'
                } else if gx == 4 {
                    '!'
                } else {
                    '.'
                };
                lgrid.push(lc);
                rgrid.push(rc);
            }
            rows.push(format!("  ({lgrid})              ({rgrid})"));
        }

        let about = [
            "USES YOUR SAVED MAPPER CONFIG IN AN ISOLATED ENGINE.",
            "SWITCH PROFILES WITH F5-F10 / PAGEUP. MOVE MOUSE TO TEST.",
            "PRESS ESC TO LEAVE THE LIVE TESTER.",
        ];
        self.frame_box(
            "XIAOHU  //  LIVE PAD TEST                   ESC BACK",
            "INPUT HERE DOES NOT REACH THE GAME",
            "",
            &rows,
            0,
            about,
        )
    }

    fn frame_box(
        &self,
        title: &str,
        help: &str,
        status: &str,
        rows: &[String],
        at: usize,
        about: [&str; 3],
    ) -> Vec<String> {
        let mut out = Vec::with_capacity(LINES);
        out.push(sanitize(title));
        out.push(sanitize(help));
        out.push(sanitize(status));
        let total = rows.len();
        let first = at.saturating_sub(ROWS / 2).min(total.saturating_sub(ROWS));
        for line in &rows[first..(first + ROWS).min(total)] {
            out.push(sanitize(line));
        }
        while out.len() < 3 + ROWS {
            out.push(String::new());
        }
        out.push(String::new());
        for a in about {
            out.push(sanitize(a));
        }
        let note = if self.note.is_empty() {
            "SAVED TO MAPPER-CONTROLS.INI (BACKUP: .INI.BAK)".to_owned()
        } else {
            sanitize(&self.note)
        };
        out.push(note);
        out.push(FOOTER.to_owned());
        out
    }
}

fn cursor(selected: bool) -> char {
    if selected { '>' } else { ' ' }
}

fn truncate(s: &str, max: usize) -> String {
    s.chars().take(max).collect()
}

fn format_num(v: f32) -> String {
    if (v - v.round()).abs() < 1e-4 {
        format!("{}", v.round() as i64)
    } else {
        format!("{v:.2}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned()
    }
}

fn adjust_opt_param(cur: Option<f32>, mode: Mode, slot: usize, step: i32) -> Option<f32> {
    let (default_val, delta, min, max) = match (mode, slot) {
        (Mode::Repeat, 0) => (8.0, 1.0, 1.0, 30.0),
        (Mode::Repeat, 1) => (0.5, 0.05, 0.05, 0.95),
        (Mode::Sequence, 0) => (350.0, 10.0, 0.0, 5000.0),
        (Mode::Sequence, 1) => (55.0, 5.0, 5.0, 1000.0),
        (Mode::Sequence, 2) => (40.0, 5.0, 0.0, 5000.0),
        (Mode::Double, 0) => (250.0, 10.0, 10.0, 5000.0),
        _ => (180.0, 10.0, 0.0, 5000.0),
    };
    match cur {
        None if step < 0 => None,
        None => Some(default_val),
        Some(v) => {
            let next = (((v + step as f32 * delta) * 100.0).round() / 100.0).clamp(min, max);
            if step < 0 && (v - min).abs() < 1e-4 {
                None
            } else {
                Some(next)
            }
        }
    }
}

fn snapshot_keys() -> [bool; KEYS] {
    let mut keys = [false; KEYS];
    for (vk, slot) in keys.iter_mut().enumerate().take(255).skip(1) {
        // SAFETY: plain query.
        *slot = unsafe { GetAsyncKeyState(vk as i32) } < 0;
    }
    copy_raw_scans(&mut keys);
    keys
}

/// Ensures every rendered character exists in `host/font.rs` and fits `COLUMNS`.
pub(crate) fn sanitize(text: &str) -> String {
    let mut out = String::with_capacity(text.len().min(COLUMNS));
    for ch in text.chars() {
        if out.len() >= COLUMNS {
            break;
        }
        let u = ch.to_ascii_uppercase();
        let mapped = match u {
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
            | '?'
            | ' ' => u,
            '@' => ':',
            ';' => ' ',
            _ => '-',
        };
        out.push(mapped);
    }
    out
}

#[allow(dead_code)]
fn _assert_key_valid(name: &str) {
    debug_assert!(key(name).is_some());
}
