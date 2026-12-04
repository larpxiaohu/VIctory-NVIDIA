//! Foxhound keyboard and mouse controls shared by the input layer and F1.
use std::{
    io::{self, Write},
    path::PathBuf,
    sync::OnceLock,
};

pub mod options;
pub mod profiles;

fn selected(value: Option<&str>) -> bool {
    value == Some("foxhound")
}

fn fox_selected() -> bool {
    if crate::mapper::enabled() {
        return false;
    }
    static MODE: OnceLock<bool> = OnceLock::new();
    *MODE.get_or_init(|| selected(std::env::var("VICTORY_MNK").ok().as_deref()))
}

pub fn enabled() -> bool {
    modes_enabled() || fox_selected()
}

/// `VICTORY_MNK=foxhound` without `VICTORY_KBM_MODES=1`: FoxHound's own
/// controls (`controls.txt`) and its F2 controls menu.
pub fn fox_controls_enabled() -> bool {
    !modes_enabled() && fox_selected()
}

pub fn modes_enabled() -> bool {
    if crate::mapper::enabled() {
        return false;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("VICTORY_KBM_MODES").as_deref() == Ok("1"))
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum Profile {
    #[default]
    OnFoot,
    Driving,
}

// Low bit selects the layout. A manual selection locks it for the session.
static PROFILE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

static CAPTURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn capturing() -> bool {
    CAPTURE.load(std::sync::atomic::Ordering::Relaxed)
}

static INPUT_EPOCH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
pub fn input_epoch() -> u32 {
    INPUT_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}
pub fn rearm() {
    INPUT_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}
pub fn set_capture(value: bool) {
    if CAPTURE.swap(value, std::sync::atomic::Ordering::Relaxed) != value {
        rearm();
    }
}

impl Profile {
    pub fn current() -> Self {
        if PROFILE.load(std::sync::atomic::Ordering::Relaxed) & 1 != 0 {
            Self::Driving
        } else {
            Self::OnFoot
        }
    }

    pub fn select(self) {
        PROFILE.store(
            2 | (self == Self::Driving) as u8,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    pub fn suggest(self) {
        use std::sync::atomic::Ordering::Relaxed;
        let _ = PROFILE.fetch_update(Relaxed, Relaxed, |state| {
            (state < 2).then_some((self == Self::Driving) as u8)
        });
    }
}

pub const FUNCTIONS: [(&str, [u8; 2]); 24] = [
    ("menu", [0x1B, 0]),
    ("view", [0x09, 0]),
    ("a", [0x0D, 0x20]),
    ("b", [0x08, 0]),
    ("x", [b'X', 0]),
    ("y", [b'Y', 0]),
    ("up", [0x26, 0]),
    ("down", [0x28, 0]),
    ("left", [0x25, 0]),
    ("right", [0x27, 0]),
    ("lb", [b'Q', 0]),
    ("rb", [b'E', 0]),
    ("ls", [b'F', 0x10]),
    ("rs", [b'H', 0x04]),
    ("lt", [b'Z', 0x02]),
    ("rt", [b'C', 0x01]),
    ("move_up", [b'W', 0]),
    ("move_down", [b'S', 0]),
    ("move_left", [b'A', 0]),
    ("move_right", [b'D', 0]),
    ("look_up", [b'I', 0]),
    ("look_down", [b'K', 0]),
    ("look_left", [b'J', 0]),
    ("look_right", [b'L', 0]),
];

/// Display labels for each of the 24 pad functions in FoxHound's controls menu
/// (ported from `readmet3xt-lab/foxhound` 95031b8 `ControlSet.Labels`).
pub const FUNCTION_LABELS: [&str; 24] = [
    "MENU (START)",
    "VIEW (BACK)",
    "A",
    "B",
    "X",
    "Y",
    "D-PAD UP",
    "D-PAD DOWN",
    "D-PAD LEFT",
    "D-PAD RIGHT",
    "LEFT BUMPER (LB)",
    "RIGHT BUMPER (RB)",
    "LEFT STICK CLICK (LS)",
    "RIGHT STICK CLICK (RS)",
    "LEFT TRIGGER (LT)",
    "RIGHT TRIGGER (RT)",
    "MOVE FORWARD",
    "MOVE BACK",
    "MOVE LEFT",
    "MOVE RIGHT",
    "LOOK UP",
    "LOOK DOWN",
    "LOOK LEFT",
    "LOOK RIGHT",
];

/// Human-readable key or mouse button name for FoxHound's controls menu
/// (ported from `readmet3xt-lab/foxhound` 95031b8 `ControlSet.KeyName`).
pub fn key_name(vk: u8) -> String {
    match vk {
        0 => "-".into(),
        0x01 => "MOUSE LEFT".into(),
        0x02 => "MOUSE RIGHT".into(),
        0x04 => "MOUSE MIDDLE".into(),
        0x05 => "MOUSE SIDE 1".into(),
        0x06 => "MOUSE SIDE 2".into(),
        0x08 => "BACKSPACE".into(),
        0x09 => "TAB".into(),
        0x0D => "ENTER".into(),
        0x10 => "SHIFT".into(),
        0x11 => "CTRL".into(),
        0x12 => "ALT".into(),
        0x14 => "CAPS LOCK".into(),
        0x1B => "ESC".into(),
        0x20 => "SPACE".into(),
        0x21 => "PAGE UP".into(),
        0x22 => "PAGE DOWN".into(),
        0x23 => "END".into(),
        0x24 => "HOME".into(),
        0x25 => "LEFT".into(),
        0x26 => "UP".into(),
        0x27 => "RIGHT".into(),
        0x28 => "DOWN".into(),
        0x2D => "INSERT".into(),
        0x2E => "DELETE".into(),
        0x30..=0x39 | 0x41..=0x5A => (vk as char).to_string(),
        0x60..=0x69 => format!("NUM {}", vk - 0x60),
        0x70..=0x87 => format!("F{}", vk - 0x6F),
        0xA0 => "LSHIFT".into(),
        0xA1 => "RSHIFT".into(),
        0xA2 => "LCTRL".into(),
        0xA3 => "RCTRL".into(),
        0xA4 => "LALT".into(),
        0xA5 => "RALT".into(),
        _ => format!("0X{vk:02X}"),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Controls {
    pub keys: [[u8; 2]; 24],
    pub layout: Option<std::sync::Arc<profiles::Layout>>,
    /// The mouse turns the camera (the right stick), and the cursor is
    /// hidden and kept in the window while the title is in front.
    pub mouse: bool,
    /// Mouse counts a second that push the stick all the way, at 1.0: 1200.
    pub sensitivity: f32,
    pub invert_y: bool,
    /// The least deflection the stick is given when the mouse moves at all:
    /// a title ignores small ones (its own dead zone).
    pub deadzone: f32,
    /// The response curve: the stick's travel past the dead zone is the
    /// mouse's share of [`Controls::full_at`] to this power (`curve <x>`, 0.3
    /// to 3; 1, the default, is today's straight line; above 1, slow movement
    /// aims finer and fast movement still reaches the edge).
    pub curve: f32,
    /// Mouse counts a second, at sensitivity 1, that push the stick all the
    /// way (`full_at <n>`, 200 to 20000; 1200 by default, as before). Faster
    /// movement cannot turn the camera faster than the title's own full
    /// stick: a lower value reaches that sooner, a higher one spreads the
    /// curve over faster movement.
    pub full_at: f32,
}

impl Default for Controls {
    fn default() -> Self {
        Controls {
            layout: None,
            keys: FUNCTIONS.map(|(_, keys)| keys),
            mouse: true,
            sensitivity: 1.0,
            invert_y: false,
            deadzone: 0.2,
            curve: 1.0,
            full_at: 1200.0,
        }
    }
}

impl Controls {
    /// Lines `<function> <key> [<key>]` (keys in hex), and `mouse 0|1`,
    /// `sensitivity <x>`, `invert_y 0|1`, `deadzone <x>`, `curve <x>`,
    /// `full_at <n>`. What is not
    /// there keeps its default.
    pub fn parse(text: &str) -> Controls {
        let mut c = Controls::default();
        for line in text.trim_start_matches('\u{FEFF}').lines() {
            let mut words = line.split_whitespace();
            let Some(name) = words.next() else { continue };
            let number = |w: Option<&str>| {
                w.and_then(|v| v.parse::<f32>().ok())
                    .filter(|v| v.is_finite())
            };
            match name {
                "mouse" => c.mouse = words.next() != Some("0"),
                "invert_y" => c.invert_y = words.next() == Some("1"),
                "sensitivity" => {
                    c.sensitivity =
                        number(words.next()).map_or(c.sensitivity, |v| v.clamp(0.05, 20.0))
                }
                "deadzone" => {
                    c.deadzone = number(words.next()).map_or(c.deadzone, |v| v.clamp(0.0, 0.9))
                }
                "curve" => c.curve = number(words.next()).map_or(c.curve, |v| v.clamp(0.3, 3.0)),
                "full_at" => {
                    c.full_at = number(words.next()).map_or(c.full_at, |v| v.clamp(200.0, 20000.0))
                }
                _ => {
                    if let Some(i) = FUNCTIONS.iter().position(|(n, ..)| *n == name) {
                        let mut keys = [0u8; 2];
                        for (key, word) in keys.iter_mut().zip(words) {
                            *key = u8::from_str_radix(word, 16).unwrap_or(0);
                        }
                        c.keys[i] = keys;
                    }
                }
            }
        }
        c
    }
}

pub fn mouse_stick(vx: f32, vy: f32, c: &Controls) -> (f32, f32) {
    let speed = vx.hypot(vy);
    let push = speed * c.sensitivity / c.full_at;
    if push < 0.01 {
        return (0.0, 0.0);
    }
    let shaped = if c.curve == 1.0 {
        push.min(1.0)
    } else {
        push.min(1.0).powf(c.curve)
    };
    let m = c.deadzone + (1.0 - c.deadzone) * shaped;
    let flip = if c.invert_y { 1.0 } else { -1.0 };
    (m * vx / speed, flip * m * vy / speed)
}

impl Controls {
    pub fn text(&self) -> String {
        let mut text = format!(
            "mouse {}\nsensitivity {}\ninvert_y {}\ndeadzone {}\ncurve {}\nfull_at {}\n",
            self.mouse as u8,
            self.sensitivity,
            self.invert_y as u8,
            self.deadzone,
            self.curve,
            self.full_at
        );
        for ((name, _), [a, b]) in FUNCTIONS.iter().zip(self.keys) {
            text.push_str(&format!("{name} {a:02X} {b:02X}\n"));
        }
        text
    }

    /// Other pad functions that also use virtual key `vk` (excluding `slot` in `0..48`),
    /// ported from `readmet3xt-lab/foxhound` 95031b8 `ControlsForm.Bind`.
    pub fn duplicate_labels(&self, slot: usize, vk: u8) -> Vec<&'static str> {
        if vk == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for m in 0..FUNCTIONS.len() * 2 {
            if m != slot && self.keys[m / 2][m % 2] == vk {
                let label = FUNCTION_LABELS[m / 2];
                if !out.contains(&label) {
                    out.push(label);
                }
            }
        }
        out
    }
}

fn controls_path(
    controls_file: Option<std::ffi::OsString>,
    victory_home: Option<std::ffi::OsString>,
    local_app_data: Option<std::ffi::OsString>,
) -> io::Result<PathBuf> {
    let non_empty = |v: Option<std::ffi::OsString>| v.filter(|s| !s.is_empty()).map(PathBuf::from);
    non_empty(controls_file)
        .or_else(|| non_empty(victory_home).map(|p| p.join("controls.txt")))
        .or_else(|| non_empty(local_app_data).map(|p| p.join("victory").join("controls.txt")))
        .ok_or_else(|| io::Error::other("no controls directory"))
}

pub fn file() -> io::Result<PathBuf> {
    let path = controls_path(
        std::env::var_os("VICTORY_CONTROLS_FILE"),
        std::env::var_os("VICTORY_HOME"),
        std::env::var_os("LOCALAPPDATA"),
    )?;
    if modes_enabled() {
        return ensure_file(path.with_file_name("controller-mapper-v2.ini"), true);
    }
    ensure_file(path, false)
}

fn ensure_file(path: PathBuf, modes: bool) -> io::Result<PathBuf> {
    if !path.exists() {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if modes {
            use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
            static ATTEMPT: AtomicUsize = AtomicUsize::new(0);
            let temp = path.with_extension(format!(
                "{}.{}.tmp",
                std::process::id(),
                ATTEMPT.fetch_add(1, Relaxed)
            ));
            let mut file = std::fs::File::create_new(&temp)?;
            let created = file.write_all(profiles::DEFAULTS.as_bytes()).and_then(|_| {
                drop(file);
                std::fs::hard_link(&temp, &path)
            });
            let _ = std::fs::remove_file(temp);
            if let Err(e) = created
                && e.kind() != io::ErrorKind::AlreadyExists
            {
                return Err(e);
            }
            return Ok(path);
        }
        match std::fs::File::create_new(&path) {
            Ok(mut f) => f.write_all(Controls::default().text().as_bytes())?,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => (),
            Err(e) => return Err(e),
        }
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn defaults_and_partial_profile() {
        let c = Controls::parse("a 41 42\ncurve nan\nfull_at 4\ndeadzone 9");
        assert_eq!(c.keys[2], [65, 66]);
        assert_eq!(c.keys[3], [8, 0]);
        assert_eq!((c.curve, c.full_at, c.deadzone), (1., 200., 0.9));
        assert_eq!(Controls::parse(&c.text()), c);
        assert!(!selected(None) && !selected(Some("1")) && selected(Some("foxhound")));
    }
    #[test]
    fn profile_defaults_persist_independently() {
        let dir = tempfile::tempdir().unwrap();
        let legacy = dir.path().join("controls.txt");
        std::fs::write(&legacy, "legacy").unwrap();
        let path = ensure_file(legacy.with_file_name("controller-mapper-v2.ini"), true).unwrap();
        let doc = std::fs::read_to_string(&path).unwrap();
        let foot = Profile::OnFoot.parse(&doc).unwrap();
        let mut ground = Profile::Driving.parse(&doc).unwrap();
        assert_eq!(foot.keys[15], [1, 0]);
        assert_eq!(ground.keys[15], [b'W', 0]);
        ground.keys[15][0] = b'N';
        let edited = profiles::edit(Profile::Driving, &doc, 30, &ground).unwrap();
        std::fs::write(&path, &edited).unwrap();
        ensure_file(path.clone(), true).unwrap();
        assert_eq!(std::fs::read_to_string(path).unwrap(), edited);
        assert_eq!(Profile::Driving.parse(&edited).unwrap().keys[15], [b'N', 0]);
        assert_eq!(Profile::OnFoot.parse(&edited).unwrap(), foot);
        assert_eq!(std::fs::read_to_string(legacy).unwrap(), "legacy");
        Profile::Driving.select();
        assert_eq!(Profile::current(), Profile::Driving);
        Profile::OnFoot.suggest();
        assert_eq!(Profile::current(), Profile::Driving);
        Profile::OnFoot.select();
        assert_eq!(Profile::current(), Profile::OnFoot);
    }

    #[test]
    fn response() {
        let c = Controls::default();
        assert_eq!(mouse_stick(600., 0., &c), (0.6, 0.));
        assert_eq!(mouse_stick(0., 1200., &c), (0., -1.));
        let c = Controls::parse("curve 2\nfull_at 2400\ninvert_y 1");
        assert_eq!(mouse_stick(0., 1200., &c), (0., 0.4));
    }

    #[test]
    fn foxhound_key_names_duplicates_and_paths() {
        assert_eq!(key_name(0), "-");
        assert_eq!(key_name(0x01), "MOUSE LEFT");
        assert_eq!(key_name(0x02), "MOUSE RIGHT");
        assert_eq!(key_name(0x04), "MOUSE MIDDLE");
        assert_eq!(key_name(0x05), "MOUSE SIDE 1");
        assert_eq!(key_name(0x06), "MOUSE SIDE 2");
        assert_eq!(key_name(0x1B), "ESC");
        assert_eq!(key_name(0x2E), "DELETE");
        assert_eq!(key_name(0x65), "NUM 5");
        assert_eq!(key_name(0x71), "F2");
        assert_eq!(key_name(b'W'), "W");

        let mut c = Controls::default();
        assert!(c.duplicate_labels(0, 0).is_empty());
        assert!(c.duplicate_labels(0, 0x1B).is_empty());
        // Bind B slot 2 to Space (already on A slot 2): duplicate reported.
        c.keys[3][1] = 0x20;
        assert_eq!(c.duplicate_labels(7, 0x20), vec!["A"]);
        // Also parse FoxHound's own BOM + CRLF + single-key format cleanly.
        let parsed = Controls::parse(
            "\u{FEFF}a 20\r\nrt 43 02\r\nmouse 0\r\nsensitivity 2.5\r\ninvert_y 1\r\ncurve 1.5\r\nfull_at 2400\r\nnonsense 1\r\n",
        );
        assert_eq!(parsed.keys[2], [0x20, 0]);
        assert_eq!(parsed.keys[15], [0x43, 0x02]);
        assert!(!parsed.mouse && parsed.invert_y);
        assert_eq!((parsed.sensitivity, parsed.curve, parsed.full_at), (2.5, 1.5, 2400.0));
        assert_eq!(Controls::parse(&parsed.text()), parsed);

        // Path resolution skips empty env vars and checks VICTORY_CONTROLS_FILE -> VICTORY_HOME -> LOCALAPPDATA.
        let p = controls_path(
            Some("".into()),
            Some(r"C:\Home".into()),
            Some(r"C:\AppData".into()),
        )
        .unwrap();
        assert_eq!(p, PathBuf::from(r"C:\Home\controls.txt"));
        let p = controls_path(None, Some("".into()), Some(r"C:\AppData".into())).unwrap();
        assert_eq!(p, PathBuf::from(r"C:\AppData\victory\controls.txt"));
        let p = controls_path(
            Some(r"D:\custom\controls.txt".into()),
            Some(r"C:\Home".into()),
            Some(r"C:\AppData".into()),
        )
        .unwrap();
        assert_eq!(p, PathBuf::from(r"D:\custom\controls.txt"));
    }
}
