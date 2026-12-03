//! Adapter for the controller-mapper v2 INI. Profile overrides are by source,
//! so a Ground binding shadows that input's entire Base rule list.
use super::{Controls, Profile};
use std::collections::BTreeMap;
use std::sync::Arc;

pub const DEFAULTS: &str = include_str!("controller-mapper-v2.ini");
pub const OUTPUTS: [&str; 24] = [
    "Menu", "View", "A", "B", "X", "Y", "DUp", "DDown", "DLeft", "DRight", "LB", "RB", "L3", "R3",
    "LT", "RT", "LY+", "LY-", "LX-", "LX+", "RY+", "RY-", "RX-", "RX+",
];
const NAMED: &[(&str, u16)] = &[
    ("LMB", 1),
    ("RMB", 2),
    ("MMB", 4),
    ("Mouse4", 5),
    ("Mouse5", 6),
    ("Backspace", 8),
    ("Tab", 9),
    ("Enter", 13),
    ("Shift", 16),
    ("Ctrl", 17),
    ("Alt", 18),
    ("Pause", 19),
    ("CapsLock", 20),
    ("Esc", 27),
    ("Space", 32),
    ("Left", 37),
    ("Up", 38),
    ("Right", 39),
    ("Down", 40),
    ("Insert", 45),
    ("Delete", 46),
    ("LShift", 160),
    ("RShift", 161),
    ("LCtrl", 162),
    ("RCtrl", 163),
    ("LAlt", 164),
    ("RAlt", 165),
    ("WheelUp", 256),
    ("WheelDown", 257),
];

pub fn key(s: &str) -> Option<u16> {
    if s.len() == 1 && s.as_bytes()[0].is_ascii_alphanumeric() {
        return Some(s.as_bytes()[0].to_ascii_uppercase().into());
    }
    if let Some(hex) = s.strip_prefix("vk:") {
        return u8::from_str_radix(hex, 16)
            .ok()
            .filter(|&k| k != 0)
            .map(u16::from);
    }
    if let Some(n) = s
        .strip_prefix('F')
        .and_then(|v| v.parse::<u16>().ok())
        .filter(|n| (1..=24).contains(n))
    {
        return Some(111 + n);
    }
    NAMED
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case(s))
        .map(|&(_, k)| k)
}

fn key_name(k: u8) -> String {
    if k.is_ascii_uppercase() || k.is_ascii_digit() {
        return char::from(k).to_string();
    }
    NAMED
        .iter()
        .find(|(_, v)| *v == u16::from(k))
        .map_or_else(|| format!("vk:{k:02X}"), |(s, _)| s.to_string())
}

#[derive(Clone, PartialEq, Debug)]
pub struct Rule {
    pub source: Vec<u16>,
    pub ordered: bool,
    pub modifier: Option<u16>,
    pub outputs: u32,
    pub second: u32,
    pub kind: Kind,
    pub consume: bool,
    pub defer: Option<f32>,
    pub timing: [f32; 3],
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Direct,
    Sequence,
    Tap,
    Hold,
    Double,
    PhysicalRepeat,
    Repeat,
    Toggle,
    Ramp,
}

#[derive(Clone, PartialEq, Debug)]
pub struct Analog {
    pub hold: f32,
    pub half_life: f32,
    pub stale: f32,
    pub window: f32,
    pub seed: f32,
    pub provisional: f32,
    pub tap: f32,
    pub attack: f32,
    pub release: f32,
    pub response: Vec<(f32, f32)>,
    pub partial: bool,
    pub output: String,
    pub opposites: String,
}
#[derive(Clone, PartialEq, Debug)]
pub struct Trigger {
    pub mode: String,
    pub pressure: f32,
    pub full_hz: f32,
    pub attack: f32,
    pub release: f32,
}
#[derive(Clone, PartialEq, Debug)]
pub struct Layout {
    pub analog: Analog,
    pub triggers: [Trigger; 2],
    pub mouse_y_ratio: f32,
    pub mouse_smooth: f32,
    pub mouse_return: f32,
    pub mouse_max: f32,
    pub rules: Vec<Rule>,
    pub raw: Vec<Rule>,
    pub raw_key: usize,
    pub precision_key: usize,
    pub precision: f32,
    pub pulse_ms: f32,
    pub magnitude: f32,
}
fn outputs(s: &str) -> Option<u32> {
    if s.eq_ignore_ascii_case("None") {
        return Some(0);
    }
    s.split(',').try_fold(0, |mask, name| {
        Some(
            mask | (1
                << OUTPUTS
                    .iter()
                    .position(|o| o.eq_ignore_ascii_case(name.trim()))?),
        )
    })
}

fn rule(source: &str, spec: &str, settings: &BTreeMap<String, String>) -> Option<Rule> {
    let (src, modifier) = if let Some((s, m)) = source.split_once('@') {
        (s, Some(key(m)?))
    } else {
        (source, None)
    };
    let ordered = src.contains('>');
    let source = src.split(['+', '>']).map(key).collect::<Option<Vec<_>>>()?;
    let mut words = spec.split(';').map(str::trim);
    let (first, second) = words
        .next()?
        .split_once('>')
        .unwrap_or((spec.split(';').next()?, "None"));
    let behavior = words.next().unwrap_or("direct");
    let kind = match behavior.trim_end_matches('!') {
        "direct" => Kind::Direct,
        "sequence" => Kind::Sequence,
        "tap" => Kind::Tap,
        "hold" => Kind::Hold,
        "double" => Kind::Double,
        "physical_repeat" => Kind::PhysicalRepeat,
        "repeat" => Kind::Repeat,
        "toggle" => Kind::Toggle,
        "ramp" => Kind::Ramp,
        _ => return None,
    };
    let value = |k: &str, fallback: f32| {
        settings
            .get(k)
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(fallback)
    };
    let mut timing = match kind {
        Kind::Sequence => [
            value("sequence_pre_ms", 350.),
            value("pulse_ms", 55.),
            value("sequence_post_ms", 40.),
        ],
        Kind::Double | Kind::PhysicalRepeat => [value("double_ms", 250.), 0., 0.],
        Kind::Repeat => [value("repeat_hz", 8.), value("duty", 0.5), 0.],
        _ => [value("hold_ms", 180.), 0., 0.],
    };
    for (i, s) in words.enumerate() {
        *timing.get_mut(i)? = s.parse().ok()?;
    }
    if timing.iter().any(|n| !n.is_finite() || *n < 0.) {
        return None;
    }
    Some(Rule {
        source,
        ordered,
        modifier,
        outputs: outputs(first)?,
        second: outputs(second)?,
        kind,
        consume: behavior.ends_with('!'),
        defer: None,
        timing,
    })
}

impl Profile {
    pub fn section(self) -> &'static str {
        match self {
            Self::OnFoot => "Base",
            Self::Driving => "Ground",
        }
    }
    pub fn parse(self, text: &str) -> Result<Controls, String> {
        let mut section = "";
        let mut version = false;
        let mut settings = BTreeMap::new();
        let mut base = BTreeMap::<String, Vec<String>>::new();
        let mut raw = Vec::new();
        let mut ground = BTreeMap::<String, Vec<String>>::new();
        let mut magnitude = 1.0f32;
        for (index, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with(['#', ';']) {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = &line[1..line.len() - 1];
                continue;
            }
            let (name, value) = line
                .split_once('=')
                .ok_or_else(|| format!("expected assignment on line {}", index + 1))?;
            let (name, value) = (name.trim(), value.trim());
            match section {
                "" if name == "version" => version = value == "2",
                "settings" => {
                    settings.insert(name.to_owned(), value.to_owned());
                }
                "Raw" if !matches!(name, "magnitude" | "hotkey") => {
                    raw.push((name, value));
                }
                "Base" | "Ground" if name == "magnitude" => {
                    if self.section() == section {
                        magnitude = value.parse().map_err(|_| "invalid magnitude")?;
                    }
                }
                "Base" | "Ground" if name != "hotkey" && name != "inherit" => {
                    let layer = if section == "Base" {
                        &mut base
                    } else {
                        &mut ground
                    };
                    layer
                        .entry(
                            key(name)
                                .and_then(|k| u8::try_from(k).ok())
                                .map_or_else(|| name.to_owned(), key_name),
                        )
                        .or_default()
                        .push(value.to_owned());
                }
                _ => {}
            }
        }
        if !magnitude.is_finite() {
            return Err("invalid magnitude".into());
        }
        if !version {
            return Err("expected version=2".into());
        }
        if self == Self::Driving {
            base.extend(ground);
        }
        let mut c = Controls::default();
        c.keys = [[0; 2]; 24];
        let mut rules = Vec::new();
        for (source, specs) in base {
            for spec in specs {
                let r = rule(&source, &spec, &settings)
                    .ok_or_else(|| format!("unsupported binding {source}"))?;
                if r.kind == Kind::Direct
                    && r.modifier.is_none()
                    && r.source.len() == 1
                    && r.source[0] < 256
                    && r.outputs.count_ones() == 1
                {
                    let slots = &mut c.keys[r.outputs.trailing_zeros() as usize];
                    if let Some(slot) = slots.iter_mut().find(|s| **s == 0) {
                        *slot = r.source[0] as u8;
                    }
                }
                rules.push(r);
            }
        }
        let val = |k: &str, d: f32| -> Result<f32, String> {
            let n = match settings.get(k) {
                Some(s) => s.parse().map_err(|_| format!("invalid {k}"))?,
                None => d,
            };
            if n.is_finite() {
                Ok(n)
            } else {
                Err(format!("invalid {k}"))
            }
        };
        c.mouse = val("mouse_enabled", 1.)? != 0.;
        c.sensitivity = val("mouse_rs_x", 1.)?.clamp(0.05, 20.);
        c.invert_y = val("mouse_rs_invert", 1.)? == 0.;
        c.deadzone = val("mouse_rs_deadzone", 0.2)?.clamp(0., 0.9);
        c.curve = val("mouse_rs_curve", 1.)?.clamp(0.3, 3.);
        c.full_at = val("mouse_full_rate", 1200.)?.clamp(200., 20000.);
        let modifier = |name: &str, default: u16| -> Result<usize, String> {
            Ok(match settings.get(name) {
                Some(s) => key(s)
                    .filter(|v| *v < 256)
                    .ok_or_else(|| format!("invalid {name}"))?,
                None => default,
            } as usize)
        };
        let mut raw = raw
            .into_iter()
            .map(|(k, v)| {
                rule(k, v, &settings).ok_or_else(|| format!("unsupported raw binding {k}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let choice = |name: &str, choices: &[&str]| -> Result<String, String> {
            let value = settings.get(name).map(String::as_str).unwrap_or(choices[0]);
            choices
                .contains(&value)
                .then(|| value.to_owned())
                .ok_or_else(|| format!("invalid {name}"))
        };
        let curve = settings
            .get("rate_curve")
            .map(String::as_str)
            .unwrap_or("1:0.10,3:0.25,5:0.40,7:0.50");
        let mut response = Vec::<(f32, f32)>::new();
        for point in curve.split(',') {
            let (hz, share) = point.split_once(':').ok_or("invalid rate curve")?;
            let hz = hz.parse::<f32>().map_err(|_| "invalid tap frequency")?;
            let share = share
                .parse::<f32>()
                .map_err(|_| "invalid directional share")?;
            if !hz.is_finite()
                || hz <= 0.
                || !(0.0..=0.5).contains(&share)
                || response.last().is_some_and(|&(last, _)| last >= hz)
            {
                return Err("invalid rate curve".into());
            }
            response.push((hz, share));
        }
        let trigger = |prefix: &str| -> Result<Trigger, String> {
            let full = val(&format!("{prefix}_full_hz"), 0.)?;
            Ok(Trigger {
                mode: choice(
                    &format!("{prefix}_mode"),
                    &["direct", "ramp", "tap", "precision", "rate"],
                )?,
                pressure: val(&format!("{prefix}_pressure"), 0.5)?.clamp(0., 1.),
                full_hz: if full > 0. {
                    full
                } else {
                    val("trigger_comfort_hz", 6.)?.max(0.1)
                },
                attack: val(&format!("{prefix}_attack_ms"), 0.)?.max(0.),
                release: val(&format!("{prefix}_release_ms"), 0.)?.max(0.),
            })
        };
        for layer in [&mut rules, &mut raw] {
            let doubles: Vec<_> = layer
                .iter()
                .filter(|r| r.kind == Kind::Double && r.consume)
                .map(|r| (r.source.clone(), r.modifier, r.timing[0]))
                .collect();
            for tap in layer.iter_mut().filter(|r| r.kind == Kind::Tap) {
                tap.defer = doubles
                    .iter()
                    .find(|(keys, m, _)| keys == &tap.source && *m == tap.modifier)
                    .map(|(_, _, ms)| *ms);
            }
        }
        c.layout = Some(Arc::new(Layout {
            mouse_y_ratio: val("mouse_rs_y", 1.)?.clamp(0.05, 20.) / c.sensitivity,
            mouse_smooth: val("mouse_smooth_ms", 25.)?.max(0.),
            mouse_return: val("mouse_return_ms", 65.)?.max(0.),
            mouse_max: val("mouse_rs_max", 1.)?.clamp(0., 1.),
            triggers: [trigger("lt")?, trigger("rt")?],
            analog: Analog {
                hold: val("hold_ms", 180.)?.max(1.),
                half_life: val("half_life_ms", 160.)?.max(1.),
                stale: val("stale_ms", 450.)?.max(0.),
                window: val("window_ms", 750.)?.max(1.),
                seed: val("seed_hz", 1.)?.max(0.1),
                provisional: val("provisional", 0.1)?.clamp(0., 0.5),
                tap: val("tap_magnitude", 0.4)?.clamp(0., 1.),
                attack: val("attack_ms", 35.)?.max(0.),
                release: val("release_ms", 65.)?.max(0.),
                response,
                partial: choice("isolated_tap", &["responsive", "partial"])? == "partial",
                output: choice("output_mode", &["radial", "literal", "clamp"])?,
                opposites: choice("opposites", &["cancel", "first", "last"])?,
            },
            raw,
            precision_key: modifier("precision_key", 165)?,
            raw_key: modifier("raw_key", 163)?,
            rules,
            precision: val("precision", 0.4)?.clamp(0., 1.),
            pulse_ms: val("pulse_ms", 55.)?.clamp(1., 5000.),
            magnitude: f32::clamp(magnitude, 0., 1.),
        }));
        Ok(c)
    }
}

// Rewrite a single source in one section. Keep other sections and comments.
pub(super) fn put(text: &str, section: &str, key: &str, value: &str) -> String {
    let mut result = String::new();
    let mut inside = false;
    let mut wrote = false;
    let mut found = false;
    for line in text.lines() {
        let l = line.trim();
        if l.starts_with('[') && l.ends_with(']') {
            if inside && !wrote {
                result.push_str(&format!("{key}={value}\n"));
                wrote = true;
            }
            inside = l[1..l.len() - 1].eq_ignore_ascii_case(section);
            found |= inside;
        }
        if inside
            && l.split_once('=')
                .is_some_and(|(k, _)| k.trim().eq_ignore_ascii_case(key))
        {
            if !wrote {
                result.push_str(&format!("{key}={value}\n"));
                wrote = true;
            }
        } else {
            result.push_str(line);
            result.push('\n');
        }
    }
    if !found {
        result.push_str(&format!("\n[{section}]\n"));
    }
    if !wrote {
        result.push_str(&format!("{key}={value}\n"));
    }
    result
}

// Carry inherited non-direct rules into an override, so editing a visible
// alias does not remove a hold or sequence attached to the same key.
fn edit_alias(text: &str, profile: Profile, vk: u8, output: &str, add: bool) -> String {
    let mut base = Vec::new();
    let mut ground = Vec::new();
    let mut section = "";
    let mut cleaned = String::new();
    for line in text.lines() {
        let l = line.trim();
        if l.starts_with('[') && l.ends_with(']') {
            section = &l[1..l.len() - 1];
        }
        if let Some((k, value)) = l.split_once('=')
            && key(k.trim()) == Some(vk.into())
        {
            match section {
                "Base" => base.push(value.trim()),
                "Ground" => ground.push(value.trim()),
                _ => {}
            }
            if section == profile.section() {
                continue;
            }
        }
        cleaned.push_str(line);
        cleaned.push('\n');
    }
    let mut rules = if profile == Profile::Driving && !ground.is_empty() {
        ground
    } else {
        base
    };
    rules.retain(|s| {
        let (target, kind) = s.split_once(';').unwrap_or((s, "direct"));
        !(target.eq_ignore_ascii_case("None")
            || (target.eq_ignore_ascii_case(output) && matches!(kind, "direct" | "direct!")))
    });
    let assignment = format!("{output};direct");
    if add {
        rules.push(&assignment);
    }
    if rules.is_empty() {
        rules.push("None;direct");
    }
    let name = key_name(vk);
    let repeated = rules.join(&format!("\n{name}="));
    put(&cleaned, profile.section(), &name, &repeated)
}

pub fn edit(profile: Profile, text: &str, row: usize, after: &Controls) -> Result<String, String> {
    let before = profile.parse(text)?;
    let mut result = text.to_owned();
    if row < 48 {
        let old = before.keys[row / 2][row % 2];
        let new = after.keys[row / 2][row % 2];
        if old == new {
            return Ok(result);
        }
        if old != 0 {
            result = edit_alias(&result, profile, old, OUTPUTS[row / 2], false);
        }
        if new != 0 {
            result = edit_alias(&result, profile, new, OUTPUTS[row / 2], true);
        }
    } else {
        let (key, value) = match row - 48 {
            0 => ("mouse_enabled", u8::from(after.mouse).to_string()),
            1 => ("mouse_rs_x", after.sensitivity.to_string()),
            2 => ("mouse_rs_invert", u8::from(!after.invert_y).to_string()),
            3 => ("mouse_rs_deadzone", after.deadzone.to_string()),
            4 => ("mouse_rs_curve", after.curve.to_string()),
            5 => ("mouse_full_rate", after.full_at.to_string()),
            _ => return Err("invalid editor row".into()),
        };
        result = put(&result, "settings", key, &value);
        if row == 49 {
            result = put(&result, "settings", "mouse_rs_y", &value);
        }
    }
    profile.parse(&result)?;
    Ok(result)
}
