//! Version 2 mapper INI parser, validator, formatter, and round-trip editor.
//!
//! Hand-ported from the controller-mapper v2 specification (GPL-3.0-or-later),
//! with system-reserved menu keys (`F1`–`F4`) protected from clashes.

use std::collections::BTreeMap;

pub const DEFAULTS: &str = include_str!("defaults.ini");

pub const PROFILES: [&str; 8] = [
    "Base", "Ground", "Aircraft", "Cycle", "Water", "Glide", "UI", "Raw",
];

pub const OUTPUTS: [&str; 24] = [
    "Menu", "View", "A", "B", "X", "Y", "DUp", "DDown", "DLeft", "DRight", "LB", "RB", "L3", "R3",
    "LT", "RT", "LY+", "LY-", "LX-", "LX+", "RY+", "RY-", "RX-", "RX+",
];

pub const KEYS: usize = 768;
pub const WHEEL_UP: usize = 766;
pub const WHEEL_DOWN: usize = 767;

/// Non-clashing default hotkeys for the 7 selectable profiles:
/// `F5`..`F10` and `PageUp` (leaving `F1` game settings, `F2` FoxHound menu,
/// `F3` stats panel, and `F4` mapper control menu untouched).
pub const DEFAULT_HOTKEYS: [usize; 7] = [
    0x74, // F5  - Base
    0x75, // F6  - Ground
    0x76, // F7  - Aircraft
    0x77, // F8  - Cycle
    0x78, // F9  - Water
    0x79, // F10 - Glide
    0x21, // PageUp - UI
];

pub const DEFAULT_CAPTURE_KEY: &str = "F11";
pub const DEFAULT_PANIC_KEY: &str = "F12";
pub const DEFAULT_RAW_KEY: &str = "RCtrl";
pub const DEFAULT_PRECISION_KEY: &str = "RAlt";
pub const DEFAULT_ALTERNATE_KEY: &str = "PageDown";
pub const DEFAULT_ROUTE_KEY: &str = "End";
pub const DEFAULT_RESET_KEY: &str = "NumEnter";

/// Keys reserved for host menus/panels (`F1` settings, `F2` FoxHound controls,
/// `F3` stats panel, `F4` mapper controls). The mapper never steals these.
pub const fn is_system_reserved(code: usize) -> bool {
    matches!(code, 0x70..=0x73)
}

pub fn key(name: &str) -> Option<usize> {
    let name = name.trim();
    if let Some(n) = name.strip_prefix("vk:").or_else(|| name.strip_prefix("VK:")) {
        return usize::from_str_radix(n, 16)
            .ok()
            .filter(|n| *n > 0 && *n < 256);
    }
    if let Some(n) = name.strip_prefix("scan:").or_else(|| name.strip_prefix("SCAN:")) {
        return usize::from_str_radix(n, 16)
            .ok()
            .filter(|n| *n < 510)
            .map(|n| 256 + n);
    }
    if name.len() == 1 && name.as_bytes()[0].is_ascii_alphanumeric() {
        return Some(name.as_bytes()[0].to_ascii_uppercase() as usize);
    }
    if let Some(n) = name
        .strip_prefix('F')
        .or_else(|| name.strip_prefix('f'))
        .and_then(|n| n.parse::<usize>().ok())
        .filter(|n| (1..=24).contains(n))
    {
        return Some(111 + n);
    }
    Some(match name {
        "LMB" => 1,
        "RMB" => 2,
        "MMB" => 4,
        "Mouse4" => 5,
        "Mouse5" => 6,
        "Backspace" => 8,
        "Tab" => 9,
        "Enter" => 13,
        "Shift" => 16,
        "Ctrl" => 17,
        "Alt" => 18,
        "Pause" => 19,
        "CapsLock" => 20,
        "Esc" => 27,
        "Space" => 32,
        "PageUp" => 33,
        "PageDown" => 34,
        "End" => 35,
        "Home" => 36,
        "Left" => 37,
        "Up" => 38,
        "Right" => 39,
        "Down" => 40,
        "Insert" => 45,
        "Delete" => 46,
        "LShift" => 160,
        "RShift" => 161,
        "LCtrl" => 162,
        "RCtrl" => 163,
        "LAlt" => 164,
        "RAlt" => 165,
        "Num0" => 256 + 0x52,
        "Num1" => 256 + 0x4f,
        "Num2" => 256 + 0x50,
        "Num3" => 256 + 0x51,
        "Num4" => 256 + 0x4b,
        "Num5" => 256 + 0x4c,
        "Num6" => 256 + 0x4d,
        "Num7" => 256 + 0x47,
        "Num8" => 256 + 0x48,
        "Num9" => 256 + 0x49,
        "NumDecimal" => 256 + 0x53,
        "NumPlus" => 256 + 0x4e,
        "NumMinus" => 256 + 0x4a,
        "NumMultiply" => 256 + 0x37,
        "NumDivide" => 512 + 0x35,
        "NumEnter" => 512 + 0x1c,
        "WheelUp" => WHEEL_UP,
        "WheelDown" => WHEEL_DOWN,
        _ => return None,
    })
}

/// Canonical INI token name for a key index (inverse of [`key`]).
pub fn key_name(code: usize) -> String {
    if (b'A' as usize..=b'Z' as usize).contains(&code)
        || (b'0' as usize..=b'9' as usize).contains(&code)
    {
        return (code as u8 as char).to_string();
    }
    if (112..=135).contains(&code) {
        return format!("F{}", code - 111);
    }
    let named = match code {
        1 => "LMB",
        2 => "RMB",
        4 => "MMB",
        5 => "Mouse4",
        6 => "Mouse5",
        8 => "Backspace",
        9 => "Tab",
        13 => "Enter",
        16 => "Shift",
        17 => "Ctrl",
        18 => "Alt",
        19 => "Pause",
        20 => "CapsLock",
        27 => "Esc",
        32 => "Space",
        33 => "PageUp",
        34 => "PageDown",
        35 => "End",
        36 => "Home",
        37 => "Left",
        38 => "Up",
        39 => "Right",
        40 => "Down",
        45 => "Insert",
        46 => "Delete",
        160 => "LShift",
        161 => "RShift",
        162 => "LCtrl",
        163 => "RCtrl",
        164 => "LAlt",
        165 => "RAlt",
        x if x == 256 + 0x52 => "Num0",
        x if x == 256 + 0x4f => "Num1",
        x if x == 256 + 0x50 => "Num2",
        x if x == 256 + 0x51 => "Num3",
        x if x == 256 + 0x4b => "Num4",
        x if x == 256 + 0x4c => "Num5",
        x if x == 256 + 0x4d => "Num6",
        x if x == 256 + 0x47 => "Num7",
        x if x == 256 + 0x48 => "Num8",
        x if x == 256 + 0x49 => "Num9",
        x if x == 256 + 0x53 => "NumDecimal",
        x if x == 256 + 0x4e => "NumPlus",
        x if x == 256 + 0x4a => "NumMinus",
        x if x == 256 + 0x37 => "NumMultiply",
        x if x == 512 + 0x35 => "NumDivide",
        x if x == 512 + 0x1c => "NumEnter",
        WHEEL_UP => "WheelUp",
        WHEEL_DOWN => "WheelDown",
        _ if code > 0 && code < 256 => return format!("vk:{code:02X}"),
        _ if (256..WHEEL_UP).contains(&code) => return format!("scan:{:03X}", code - 256),
        _ => "None",
    };
    named.to_owned()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Direct,
    Tap,
    Hold,
    Double,
    PhysicalRepeat,
    Repeat,
    Toggle,
    Sequence,
    Ramp,
}

impl Mode {
    pub const ALL: [Mode; 9] = [
        Mode::Direct,
        Mode::Tap,
        Mode::Hold,
        Mode::Double,
        Mode::PhysicalRepeat,
        Mode::Repeat,
        Mode::Toggle,
        Mode::Sequence,
        Mode::Ramp,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Mode::Direct => "direct",
            Mode::Tap => "tap",
            Mode::Hold => "hold",
            Mode::Double => "double",
            Mode::PhysicalRepeat => "physical_repeat",
            Mode::Repeat => "repeat",
            Mode::Toggle => "toggle",
            Mode::Sequence => "sequence",
            Mode::Ramp => "ramp",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Binding {
    pub profile: usize,
    pub source: Vec<usize>,
    pub ordered: bool,
    pub condition: Option<usize>,
    pub alternate: bool,
    pub outputs: Vec<usize>,
    pub mode: Mode,
    pub exclusive: bool,
    pub params: Vec<f32>,
}

/// One parsed binding line together with its zero-based line index in the INI.
#[derive(Clone, Debug)]
pub struct BindingLine {
    pub line_index: usize,
    pub binding: Binding,
    pub raw: String,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub settings: BTreeMap<String, String>,
    pub bindings: Vec<Binding>,
    pub hotkeys: [usize; 7],
    pub magnitudes: [f32; 8],
    pub parents: [usize; 8],
    pub curve: Vec<(f32, f32)>,
}

impl Config {
    pub fn number(&self, key: &str, default: f32) -> f32 {
        self.settings
            .get(key)
            .and_then(|s| s.parse().ok())
            .unwrap_or(default)
    }

    pub fn text(&self, key: &str) -> &str {
        self.settings.get(key).map(String::as_str).unwrap_or("")
    }

    pub fn key(&self, name: &str, fallback: &str) -> usize {
        let code = key(self
            .settings
            .get(name)
            .map(String::as_str)
            .unwrap_or(fallback))
        .unwrap_or(0);
        if is_system_reserved(code) {
            key(fallback).unwrap_or(0)
        } else {
            code
        }
    }

    /// Profile hotkey with system-reserved keys (`F1`–`F4`) automatically
    /// mapped back to their non-clashing defaults so imported v2 INIs never
    /// hijack the settings menu, FoxHound menu, stats panel, or mapper menu.
    pub fn effective_hotkey(&self, profile: usize) -> usize {
        let code = self.hotkeys.get(profile).copied().unwrap_or(0);
        if is_system_reserved(code) {
            DEFAULT_HOTKEYS.get(profile).copied().unwrap_or(0)
        } else {
            code
        }
    }

    pub fn effective_hotkeys(&self) -> [usize; 7] {
        std::array::from_fn(|i| self.effective_hotkey(i))
    }

    pub fn defaults() -> Self {
        Self::parse(DEFAULTS).expect("embedded mapper defaults")
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let mut c = Self {
            settings: BTreeMap::new(),
            bindings: Vec::new(),
            hotkeys: DEFAULT_HOTKEYS,
            magnitudes: [1.; 8],
            parents: [0; 8],
            curve: vec![(1., 0.1), (3., 0.25), (5., 0.4), (7., 0.5)],
        };
        let mut section = None;
        let mut version = false;
        for (line, raw) in text.trim_start_matches('\u{feff}').lines().enumerate() {
            let raw = raw.trim();
            if raw.is_empty() || raw.starts_with('#') {
                continue;
            }
            let error = |why: &str| format!("Line {}: {}", line + 1, why);
            if raw.starts_with('[') {
                let name = raw
                    .strip_prefix('[')
                    .and_then(|s| s.strip_suffix(']'))
                    .ok_or_else(|| error("invalid section"))?;
                section = if name == "settings" {
                    None
                } else {
                    Some(
                        PROFILES
                            .iter()
                            .position(|p| *p == name)
                            .ok_or_else(|| error("unknown profile"))?,
                    )
                };
                continue;
            }
            let (left, right) = raw
                .split_once('=')
                .ok_or_else(|| error("expected name=value"))?;
            let (left, right) = (left.trim(), right.trim());
            if left == "version" {
                if right != "2" {
                    return Err(error("supported version is 2"));
                }
                version = true;
                continue;
            }
            let Some(profile) = section else {
                validate_setting(left, right).map_err(|why| error(&why))?;
                c.settings.insert(left.into(), right.into());
                continue;
            };
            if left == "hotkey" {
                if profile < 7 {
                    c.hotkeys[profile] = key(right).ok_or_else(|| error("invalid hotkey"))?;
                }
                continue;
            }
            if left == "magnitude" {
                c.magnitudes[profile] = finite(right)
                    .filter(|v| (0. ..=1.).contains(v))
                    .ok_or_else(|| error("magnitude must be 0..1"))?;
                continue;
            }
            if left == "inherit" {
                let parent = PROFILES
                    .iter()
                    .position(|p| *p == right)
                    .ok_or_else(|| error("unknown parent"))?;
                if parent >= profile {
                    return Err(error("inherit from an earlier profile"));
                }
                c.parents[profile] = parent;
                continue;
            }
            let binding = parse_binding_line(profile, left, right).map_err(|why| error(&why))?;
            c.bindings.push(binding);
        }
        if !version {
            return Err("Configuration needs version=2".into());
        }
        if let Some(curve) = c.settings.get("rate_curve") {
            c.curve = parse_curve(curve)?;
        }
        Ok(c)
    }

    pub fn share(&self, hz: f32) -> f32 {
        if hz <= self.curve[0].0 {
            return self.curve[0].1;
        }
        for pair in self.curve.windows(2) {
            let [(x0, y0), (x1, y1)] = [pair[0], pair[1]];
            if hz <= x1 {
                return y0 + (y1 - y0) * (hz - x0) / (x1 - x0);
            }
        }
        self.curve.last().unwrap().1
    }

    pub fn warnings(&self) -> String {
        let mut warnings = Vec::new();
        let eff_hotkeys = self.effective_hotkeys();
        for (i, &raw_hk) in self.hotkeys.iter().enumerate() {
            if is_system_reserved(raw_hk) {
                warnings.push(format!(
                    "{} hotkey {} clashes with F1-F4 menus (using {})",
                    PROFILES[i],
                    key_name(raw_hk),
                    key_name(eff_hotkeys[i])
                ));
            }
        }
        let mut reserved = vec![
            self.key("capture_key", DEFAULT_CAPTURE_KEY),
            self.key("panic_key", DEFAULT_PANIC_KEY),
            self.key("raw_key", DEFAULT_RAW_KEY),
        ];
        reserved.extend(eff_hotkeys);
        for (i, b) in self.bindings.iter().enumerate() {
            if b.source
                .iter()
                .any(|k| reserved.contains(k) || is_system_reserved(*k))
            {
                warnings.push(format!(
                    "{} binding uses a reserved profile/menu/capture/raw key and will be consumed",
                    PROFILES[b.profile]
                ));
            }
            if self.bindings[..i].iter().any(|a| {
                a.profile == b.profile
                    && a.source == b.source
                    && a.condition == b.condition
                    && a.alternate == b.alternate
                    && a.mode == b.mode
            }) {
                warnings.push(format!(
                    "{} has overlapping bindings for {:?}",
                    PROFILES[b.profile], b.source
                ));
            }
        }
        for i in 0..7 {
            if eff_hotkeys[..i].contains(&eff_hotkeys[i]) {
                warnings.push("Profile hotkeys overlap".into());
            }
        }
        for i in 0..reserved.len() {
            if reserved[..i].contains(&reserved[i]) {
                warnings.push("Capture, panic, raw layer or profile controls overlap".into());
            }
        }
        warnings.join("\n")
    }
}

pub fn parse_binding_line(profile: usize, left: &str, right: &str) -> Result<Binding, String> {
    let (source, condition) = left
        .split_once('@')
        .map_or((left, None), |(s, c)| (s, Some(c)));
    let ordered = source.contains('>');
    let mut source = source
        .split(if ordered { '>' } else { '+' })
        .map(|s| key(s).ok_or_else(|| "unknown source key".to_owned()))
        .collect::<Result<Vec<_>, _>>()?;
    if !ordered {
        source.sort_unstable();
        source.dedup();
    }
    let mut parts = right.split(';').map(str::trim);
    let outs = parts.next().unwrap_or("");
    let outputs = if outs == "None" {
        Vec::new()
    } else {
        outs.split([',', '>'])
            .map(|s| {
                OUTPUTS
                    .iter()
                    .position(|o| *o == s.trim())
                    .ok_or_else(|| "unknown controller output".to_owned())
            })
            .collect::<Result<Vec<_>, _>>()?
    };
    let trigger = parts.next().unwrap_or("direct");
    let exclusive = trigger.ends_with('!');
    let mode = match trigger.trim_end_matches('!') {
        "direct" => Mode::Direct,
        "tap" => Mode::Tap,
        "hold" => Mode::Hold,
        "double" => Mode::Double,
        "physical_repeat" => Mode::PhysicalRepeat,
        "repeat" => Mode::Repeat,
        "toggle" => Mode::Toggle,
        "sequence" => Mode::Sequence,
        "ramp" => Mode::Ramp,
        _ => return Err("unknown trigger type".into()),
    };
    let params = parts
        .map(|v| {
            finite(v)
                .filter(|n| *n >= 0. && *n <= 10000.)
                .ok_or_else(|| "invalid timing parameter".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    if mode == Mode::Sequence && outputs.len() != 2 {
        return Err("sequence needs exactly two outputs".into());
    }
    if mode == Mode::Repeat && params.first().is_some_and(|n| *n < 1. || *n > 30.) {
        return Err("repeat rate must be 1..30 Hz".into());
    }
    if mode == Mode::Repeat && params.get(1).is_some_and(|n| *n <= 0. || *n >= 1.) {
        return Err("repeat duty must be between 0 and 1".into());
    }
    let alternate = condition == Some("Alternate");
    let condition = condition
        .filter(|_| !alternate)
        .map(|s| key(s).ok_or_else(|| "unknown modifier".to_owned()))
        .transpose()?;
    Ok(Binding {
        profile,
        source,
        ordered,
        condition,
        alternate,
        outputs,
        mode,
        exclusive,
        params,
    })
}

/// Formats a [`Binding`] back into canonical INI syntax (`src[@mod]=out;mode[!][;params...]`).
pub fn format_binding(b: &Binding) -> String {
    let sep = if b.ordered { ">" } else { "+" };
    let mut left = b
        .source
        .iter()
        .map(|&k| key_name(k))
        .collect::<Vec<_>>()
        .join(sep);
    if b.alternate {
        left.push_str("@Alternate");
    } else if let Some(cond) = b.condition {
        left.push('@');
        left.push_str(&key_name(cond));
    }
    let outs = if b.outputs.is_empty() {
        "None".to_owned()
    } else {
        let out_sep = if b.mode == Mode::Sequence { ">" } else { "," };
        b.outputs
            .iter()
            .filter_map(|&o| OUTPUTS.get(o).copied())
            .collect::<Vec<_>>()
            .join(out_sep)
    };
    let mut right = format!("{outs};{}", b.mode.as_str());
    if b.exclusive {
        right.push('!');
    }
    for &p in &b.params {
        right.push(';');
        if (p - p.round()).abs() < 1e-4 {
            right.push_str(&format!("{}", p.round() as i64));
        } else {
            right.push_str(&format!("{p}"));
        }
    }
    format!("{left}={right}")
}

/// Reads a key's raw value inside `[section]` (falling back to [`DEFAULTS`]).
pub fn section_value<'a>(text: &'a str, section: &str, name: &str) -> Option<&'a str> {
    find_section_value(text, section, name)
        .or_else(|| find_section_value(DEFAULTS, section, name))
}

fn find_section_value<'a>(text: &'a str, section: &str, name: &str) -> Option<&'a str> {
    let mut inside = false;
    let mut found = None;
    for line in text.trim_start_matches('\u{feff}').lines().map(str::trim) {
        if line.starts_with('[') && line.ends_with(']') {
            inside = &line[1..line.len() - 1] == section;
            continue;
        }
        if inside
            && !line.starts_with('#')
            && let Some((k, v)) = line.split_once('=')
            && k.trim() == name
        {
            found = Some(v.trim());
        }
    }
    found
}

/// Replaces (or inserts) `name=value` inside `[section]` while preserving all
/// other sections, comments, and line endings.
pub fn put_section_value(text: &str, section: &str, name: &str, value: &str) -> String {
    let eol = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let clean = text.trim_start_matches('\u{feff}');
    let mut lines: Vec<String> = clean.lines().map(str::to_owned).collect();
    let mut inside = false;
    let mut section_start = None;
    let total_lines = lines.len();
    let mut section_end = total_lines;
    let mut replaced = false;
    for (idx, line) in lines.iter_mut().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            if inside && section_end == total_lines {
                section_end = idx;
            }
            inside = &trimmed[1..trimmed.len() - 1] == section;
            if inside && section_start.is_none() {
                section_start = Some(idx);
            }
            continue;
        }
        if inside
            && !trimmed.starts_with('#')
            && let Some((k, _)) = trimmed.split_once('=')
            && k.trim() == name
        {
            *line = format!("{name}={value}");
            replaced = true;
            break;
        }
    }
    if !replaced {
        if let Some(start) = section_start {
            // Insert right after the section header (or before the next section)
            let insert_at = if name == "hotkey" || name == "magnitude" {
                start + 1
            } else {
                // Skip trailing blank lines before next section
                let mut at = section_end;
                while at > start + 1 && lines[at - 1].trim().is_empty() {
                    at -= 1;
                }
                at
            };
            lines.insert(insert_at, format!("{name}={value}"));
        } else {
            if !lines.is_empty() && !lines.last().unwrap().trim().is_empty() {
                lines.push(String::new());
            }
            lines.push(format!("[{section}]"));
            lines.push(format!("{name}={value}"));
        }
    }
    let mut out = lines.join(eol);
    if !out.ends_with(eol) {
        out.push_str(eol);
    }
    out
}

/// Lists every binding line inside `[PROFILES[profile]]` with its line index.
pub fn list_profile_bindings(text: &str, profile: usize) -> Vec<BindingLine> {
    let Some(&target_name) = PROFILES.get(profile) else {
        return Vec::new();
    };
    let mut inside = false;
    let mut out = Vec::new();
    for (idx, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            inside = &trimmed[1..trimmed.len() - 1] == target_name;
            continue;
        }
        if !inside {
            continue;
        }
        let Some((left, right)) = trimmed.split_once('=') else {
            continue;
        };
        let (left, right) = (left.trim(), right.trim());
        if matches!(left, "version" | "hotkey" | "magnitude" | "inherit") {
            continue;
        }
        if let Ok(binding) = parse_binding_line(profile, left, right) {
            out.push(BindingLine {
                line_index: idx,
                binding,
                raw: trimmed.to_owned(),
            });
        }
    }
    out
}

/// Replaces or removes one binding line by zero-based line index.
pub fn replace_binding_line(text: &str, line_index: usize, replacement: Option<&str>) -> String {
    let eol = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let clean = text.trim_start_matches('\u{feff}');
    let mut lines: Vec<String> = clean.lines().map(str::to_owned).collect();
    if line_index < lines.len() {
        match replacement {
            Some(new_line) => lines[line_index] = new_line.to_owned(),
            None => {
                lines.remove(line_index);
            }
        }
    }
    let mut out = lines.join(eol);
    if !out.ends_with(eol) {
        out.push_str(eol);
    }
    out
}

/// Appends a formatted binding rule to `[PROFILES[profile]]`.
pub fn append_binding(text: &str, profile: usize, rule: &str) -> String {
    let Some(&section) = PROFILES.get(profile) else {
        return text.to_owned();
    };
    let eol = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let clean = text.trim_start_matches('\u{feff}');
    let mut lines: Vec<String> = clean.lines().map(str::to_owned).collect();
    let mut inside = false;
    let mut section_start = None;
    let mut section_end = lines.len();
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            if inside && section_end == lines.len() {
                section_end = idx;
            }
            inside = &trimmed[1..trimmed.len() - 1] == section;
            if inside && section_start.is_none() {
                section_start = Some(idx);
            }
        }
    }
    if let Some(start) = section_start {
        let mut at = section_end;
        while at > start + 1 && lines[at - 1].trim().is_empty() {
            at -= 1;
        }
        lines.insert(at, rule.to_owned());
    } else {
        if !lines.is_empty() && !lines.last().unwrap().trim().is_empty() {
            lines.push(String::new());
        }
        lines.push(format!("[{section}]"));
        lines.push(rule.to_owned());
    }
    let mut out = lines.join(eol);
    if !out.ends_with(eol) {
        out.push_str(eol);
    }
    out
}

fn finite(text: &str) -> Option<f32> {
    text.parse::<f32>().ok().filter(|n| n.is_finite())
}

fn parse_curve(text: &str) -> Result<Vec<(f32, f32)>, String> {
    let mut curve = Vec::new();
    for point in text.split(',') {
        let (x, y) = point.split_once(':').ok_or("Curve needs Hz:share points")?;
        let x = finite(x)
            .filter(|n| *n > 0.)
            .ok_or("Invalid curve frequency")?;
        let y = finite(y)
            .filter(|n| (0. ..=0.5).contains(n))
            .ok_or("Curve shares must be 0..0.5")?;
        if curve.last().is_some_and(|p: &(f32, f32)| p.0 >= x) {
            return Err("Curve frequencies must increase".into());
        }
        curve.push((x, y));
    }
    if curve.is_empty() {
        return Err("Empty curve".into());
    }
    Ok(curve)
}

fn validate_setting(name: &str, value: &str) -> Result<(), String> {
    if name == "rate_curve" {
        parse_curve(value)?;
        return Ok(());
    }
    if name.ends_with("_key") {
        return key(value)
            .map(|_| ())
            .ok_or_else(|| format!("Invalid key {value}"));
    }
    let choices = match name {
        "output_mode" => Some(&["radial", "literal", "clamp"][..]),
        "opposites" => Some(&["cancel", "first", "last"][..]),
        "isolated_tap" => Some(&["responsive", "partial"][..]),
        "mouse_route" => Some(&["LS", "RS", "off"][..]),
        "mouse_ls_mode" => Some(&["rate", "displacement"][..]),
        "mouse_merge" => Some(&["digital", "add", "recent"][..]),
        "lt_mode" | "rt_mode" => Some(&["direct", "ramp", "tap", "rate", "precision"][..]),
        _ => None,
    };
    if let Some(choices) = choices {
        return if choices.contains(&value) {
            Ok(())
        } else {
            Err(format!("Invalid {name}"))
        };
    }
    if !DEFAULTS
        .lines()
        .any(|l| l.split_once('=').is_some_and(|(k, _)| k == name))
    {
        return Err(format!("Unknown setting {name}"));
    }
    let n = finite(value)
        .filter(|n| *n >= 0. && *n <= 10000.)
        .ok_or_else(|| format!("Invalid {name}"))?;
    if matches!(
        name,
        "repeat_hz"
            | "trigger_comfort_hz"
            | "mouse_full_rate"
            | "mouse_displacement_counts"
            | "half_life_ms"
            | "window_ms"
            | "stale_ms"
            | "pulse_ms"
            | "hold_ms"
    ) && n <= 0.
    {
        return Err(format!("{name} must be positive"));
    }
    if (matches!(name, "precision" | "duty" | "provisional" | "tap_magnitude")
        || name.ends_with("_pressure")
        || name.ends_with("_deadzone")
        || name.ends_with("_max"))
        && n > 1.
    {
        return Err(format!("{name} must be 0..1"));
    }
    Ok(())
}
