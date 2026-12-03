use super::{Profile, profiles};
enum Values {
    Number(f32, f32, f32),
    Choices(&'static [&'static str]),
}
use Values::{Choices, Number};
const OPTIONS: &[(&str, &str, Values)] = &[
    (
        "PROFILE STICK MAGNITUDE",
        "magnitude",
        Number(0.05f32, 0f32, 1f32),
    ),
    (
        "PRECISION STICK MAGNITUDE",
        "precision",
        Number(0.05f32, 0f32, 1f32),
    ),
    (
        "DIGITAL OUTPUT",
        "output_mode",
        Choices(&["radial", "literal", "clamp"]),
    ),
    (
        "OPPOSING DIRECTIONS",
        "opposites",
        Choices(&["cancel", "first", "last"]),
    ),
    (
        "SINGLE TAP",
        "isolated_tap",
        Choices(&["responsive", "partial"]),
    ),
    ("TAP STRENGTH", "tap_magnitude", Number(0.05f32, 0f32, 1f32)),
    (
        "PROVISIONAL SHARE",
        "provisional",
        Number(0.05f32, 0f32, 0.5f32),
    ),
    ("HOLD TIME MS", "hold_ms", Number(10f32, 1f32, 5000f32)),
    (
        "DOUBLE TAP TIME MS",
        "double_ms",
        Number(10f32, 1f32, 5000f32),
    ),
    ("PULSE TIME MS", "pulse_ms", Number(5f32, 1f32, 1000f32)),
    ("STICK ATTACK MS", "attack_ms", Number(5f32, 0f32, 1000f32)),
    (
        "STICK RELEASE MS",
        "release_ms",
        Number(5f32, 0f32, 1000f32),
    ),
    (
        "TAP DECAY HALF LIFE MS",
        "half_life_ms",
        Number(10f32, 1f32, 5000f32),
    ),
    (
        "STALE TAP TIME MS",
        "stale_ms",
        Number(10f32, 1f32, 5000f32),
    ),
    ("TAP WINDOW MS", "window_ms", Number(10f32, 1f32, 5000f32)),
    (
        "INITIAL TAP RATE HZ",
        "seed_hz",
        Number(0.5f32, 0.1f32, 30f32),
    ),
    (
        "TRIGGER COMFORT RATE HZ",
        "trigger_comfort_hz",
        Number(0.5f32, 0.1f32, 30f32),
    ),
    (
        "LT RESPONSE",
        "lt_mode",
        Choices(&["direct", "ramp", "tap", "precision", "rate"]),
    ),
    (
        "LT FULL PRESSURE HZ",
        "lt_full_hz",
        Number(0.5f32, 0f32, 30f32),
    ),
    (
        "LT TAP PRESSURE",
        "lt_pressure",
        Number(0.05f32, 0f32, 1f32),
    ),
    ("LT ATTACK MS", "lt_attack_ms", Number(5f32, 0f32, 1000f32)),
    (
        "LT RELEASE MS",
        "lt_release_ms",
        Number(5f32, 0f32, 1000f32),
    ),
    (
        "RT RESPONSE",
        "rt_mode",
        Choices(&["direct", "ramp", "tap", "precision", "rate"]),
    ),
    (
        "RT FULL PRESSURE HZ",
        "rt_full_hz",
        Number(0.5f32, 0f32, 30f32),
    ),
    (
        "RT TAP PRESSURE",
        "rt_pressure",
        Number(0.05f32, 0f32, 1f32),
    ),
    ("RT ATTACK MS", "rt_attack_ms", Number(5f32, 0f32, 1000f32)),
    (
        "RT RELEASE MS",
        "rt_release_ms",
        Number(5f32, 0f32, 1000f32),
    ),
    (
        "MOUSE VERTICAL GAIN",
        "mouse_rs_y",
        Number(0.05f32, 0.05f32, 20f32),
    ),
    (
        "MOUSE SMOOTHING MS",
        "mouse_smooth_ms",
        Number(5f32, 0f32, 1000f32),
    ),
    (
        "MOUSE RETURN MS",
        "mouse_return_ms",
        Number(5f32, 0f32, 1000f32),
    ),
    ("MOUSE MAXIMUM", "mouse_rs_max", Number(0.05f32, 0f32, 1f32)),
];
pub const COUNT: usize = OPTIONS.len();

fn value<'a>(text: &'a str, section: &str, key: &str) -> Option<&'a str> {
    let mut inside = false;
    let mut result = None;
    for line in text.lines().map(str::trim) {
        if line.starts_with('[') && line.ends_with(']') {
            inside = &line[1..line.len() - 1] == section;
        }
        if inside
            && let Some((k, v)) = line.split_once('=')
            && k.trim() == key
        {
            result = Some(v.trim());
        }
    }
    result
}

fn section(profile: Profile, key: &str) -> &'static str {
    if key == "magnitude" {
        profile.section()
    } else {
        "settings"
    }
}

pub fn row(profile: Profile, text: &str, index: usize) -> Option<(String, String)> {
    let (label, key, _) = OPTIONS.get(index)?;
    let section = section(profile, key);
    let v = value(text, section, key).or_else(|| value(profiles::DEFAULTS, section, key))?;
    Some((label.to_string(), v.to_ascii_uppercase()))
}
pub fn adjust(profile: Profile, text: &str, index: usize, step: i32) -> Result<String, String> {
    let (_, key, kind) = OPTIONS.get(index).ok_or("unknown option")?;
    let section = section(profile, key);
    let v = value(text, section, key)
        .or_else(|| value(profiles::DEFAULTS, section, key))
        .ok_or("missing option")?;
    let updated = match kind {
        Number(amount, min, max) => {
            let n = v.parse::<f32>().map_err(|_| "invalid number")?;
            (((n + step as f32 * amount) * 100.).round() / 100.)
                .clamp(*min, *max)
                .to_string()
        }
        Choices(choices) => {
            let i = choices
                .iter()
                .position(|s| *s == v)
                .ok_or("invalid choice")?;
            choices[(i as i32 + step).rem_euclid(choices.len() as i32) as usize].into()
        }
    };
    Ok(profiles::put(text, section, key, &updated))
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_profile_editor_option_round_trips() {
        let mut text = profiles::DEFAULTS.to_owned();
        for i in 0..COUNT {
            let before = row(Profile::Driving, &text, i).unwrap();
            text = adjust(Profile::Driving, &text, i, 1).unwrap();
            let after = row(Profile::Driving, &text, i).unwrap();
            assert_eq!(before.0, after.0);
            Profile::Driving.parse(&text).unwrap();
        }
        assert_eq!(
            Profile::OnFoot
                .parse(&text)
                .unwrap()
                .layout
                .unwrap()
                .magnitude,
            1.
        );
    }
}
