use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y,
};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use windows_sys::Win32::{
    Foundation::{HWND, POINT, RECT},
    UI::{Input::KeyboardAndMouse::GetAsyncKeyState, WindowsAndMessaging as wm},
};

const BUTTONS: &[(&str, u32)] = &[
    ("A", A),
    ("B", B),
    ("X", X),
    ("Y", Y),
    ("LB", LEFT_SHOULDER),
    ("RB", RIGHT_SHOULDER),
    ("LS", LEFT_STICK),
    ("RS", RIGHT_STICK),
    ("Menu", MENU),
    ("View", VIEW),
    ("DpadUp", UP),
    ("DpadDown", DOWN),
    ("DpadLeft", LEFT),
    ("DpadRight", RIGHT),
];
const AXES: [&str; 6] = ["LT", "RT", "MoveLeft", "MoveRight", "MoveDown", "MoveUp"];

struct Bindings {
    buttons: Vec<(u8, u32)>,
    axes: [Vec<u8>; 6],
    sensitivity: f32,
}

fn key(name: &str) -> Option<u8> {
    let name = name.trim().to_ascii_uppercase();
    if name.len() == 1 && name.as_bytes()[0].is_ascii_alphanumeric() {
        return Some(name.as_bytes()[0]);
    }
    if let Some(hex) = name.strip_prefix("0X") {
        return u8::from_str_radix(hex, 16)
            .ok()
            .filter(|v| *v > 0 && *v < 255);
    }
    Some(match name.as_str() {
        "MOUSE1" => 1,
        "MOUSE2" => 2,
        "MOUSE3" => 4,
        "MOUSE4" => 5,
        "MOUSE5" => 6,
        "BACKSPACE" => 8,
        "TAB" => 9,
        "ENTER" => 13,
        "SHIFT" => 16,
        "CTRL" => 17,
        "ALT" => 18,
        "ESC" => 27,
        "SPACE" => 32,
        "LEFT" => 37,
        "UP" => 38,
        "RIGHT" => 39,
        "DOWN" => 40,
        _ => return None,
    })
}

fn parse(file: &str) -> Result<Bindings, String> {
    // A file saved with a byte-order mark (Windows PowerShell 5.1's `Set-Content -Encoding utf8`,
    // Notepad's "UTF-8 with BOM"): the mark is not whitespace to `trim`, so the first line was
    // refused and mouse and keyboard turned off.
    let file = file.strip_prefix('\u{FEFF}').unwrap_or(file);
    let mut b = Bindings {
        buttons: Vec::new(),
        axes: Default::default(),
        sensitivity: 0.045,
    };
    for (i, line) in file.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let err = || format!("Invalid binding on line {}: {}", i + 1, line);
        let (out, input) = line.split_once('=').ok_or_else(err)?;
        let out = out.trim();
        if out.eq_ignore_ascii_case("Sensitivity") {
            b.sensitivity = input
                .trim()
                .parse::<f32>()
                .ok()
                .filter(|s| s.is_finite() && *s > 0.0)
                .ok_or_else(err)?;
            continue;
        }
        let keys = input
            .split(',')
            .map(|k| key(k).ok_or_else(err))
            .collect::<Result<Vec<_>, _>>()?;
        if let Some((_, bit)) = BUTTONS
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(out))
        {
            b.buttons.extend(keys.into_iter().map(|k| (k, *bit)));
        } else {
            let index = AXES
                .iter()
                .position(|s| s.eq_ignore_ascii_case(out))
                .ok_or_else(err)?;
            b.axes[index].extend(keys);
        }
    }
    Ok(b)
}

const DEFAULT_BINDINGS: &str = include_str!("../../../../bindings.ini");

fn resolve_bindings_path(
    explicit: Option<&std::ffi::OsStr>,
    mnk: Option<&str>,
    victory_home: Option<&std::ffi::OsStr>,
    local_appdata: Option<&std::ffi::OsStr>,
) -> Option<std::path::PathBuf> {
    if let Some(file) = explicit.filter(|v| !v.is_empty()) {
        return Some(std::path::PathBuf::from(file));
    }
    if mnk.map(str::trim) != Some("1") {
        return None;
    }
    let home = victory_home
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| {
            local_appdata
                .filter(|v| !v.is_empty())
                .map(|d| std::path::PathBuf::from(d).join("victory"))
        })?;
    let file = home.join("bindings.ini");
    if !file.is_file() {
        let _ = std::fs::create_dir_all(&home);
        let _ = std::fs::write(&file, DEFAULT_BINDINGS);
    }
    Some(file)
}

fn load() -> Option<Bindings> {
    let explicit = std::env::var_os("VICTORY_MNK_BINDINGS");
    let mnk = std::env::var("VICTORY_MNK").ok();
    let victory_home = std::env::var_os("VICTORY_HOME");
    let local_appdata = std::env::var_os("LOCALAPPDATA");
    let file = resolve_bindings_path(
        explicit.as_deref(),
        mnk.as_deref(),
        victory_home.as_deref(),
        local_appdata.as_deref(),
    )?;
    match std::fs::read_to_string(&file)
        .map_err(|e| e.to_string())
        .and_then(|s| parse(&s))
    {
        Ok(b) => Some(b),
        Err(e) => {
            eprintln!("Mouse and keyboard disabled: {e}");
            None
        }
    }
}

/// The bindings, read again each time F1's KEY BINDINGS wrote the file
/// (`victory_gpu::MNK_BINDINGS_CHANGED`); a file that no longer reads keeps the last ones.
fn config() -> Option<Arc<Bindings>> {
    static CONFIG: Mutex<(u32, Option<Option<Arc<Bindings>>>)> = Mutex::new((0, None));
    let changed = victory_gpu::MNK_BINDINGS_CHANGED.load(Relaxed);
    let mut c = CONFIG.lock().unwrap_or_else(|e| e.into_inner());
    match &c.1 {
        None => *c = (changed, Some(load().map(Arc::new))),
        Some(Some(_)) if c.0 != changed => {
            c.0 = changed;
            if let Some(b) = load() {
                c.1 = Some(Some(Arc::new(b)));
            }
        }
        _ => {}
    }
    c.1.clone().flatten()
}

pub(crate) fn enabled() -> bool {
    !victory_gpu::mapper::enabled() && !victory_gpu::foxhound::enabled() && config().is_some()
}

/// Relative hardware mouse counts from `WM_INPUT` (`lifecycle::raw_mouse_inner`).
/// Unclamped by screen edges or borderless fullscreen (`VICTORY_FULLSCREEN=1`) boundaries.
static RAW_MOVED: [std::sync::atomic::AtomicI32; 2] =
    [const { std::sync::atomic::AtomicI32::new(0) }; 2];
static RAW_SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn mouse_moved(dx: i32, dy: i32) {
    RAW_SEEN.store(true, Relaxed);
    RAW_MOVED[0].fetch_add(dx, Relaxed);
    RAW_MOVED[1].fetch_add(dy, Relaxed);
}

pub(crate) fn raw_seen() -> bool {
    RAW_SEEN.load(Relaxed)
}

/// Selects the unclamped raw hardware delta (`WM_INPUT`) once raw input has arrived,
/// avoiding any screen-edge clamping in borderless fullscreen (`VICTORY_FULLSCREEN=1`),
/// and falls back to cursor recenter displacement when raw input is unavailable.
fn choose_delta(
    raw_seen: bool,
    raw: [i32; 2],
    centered: bool,
    recenter: Option<[i32; 2]>,
) -> [i32; 2] {
    if raw_seen {
        raw
    } else if centered {
        recenter.unwrap_or_default()
    } else {
        [0, 0]
    }
}

/// True when `cursor` is within `margin` pixels of any edge of `area` (or outside it),
/// so the hidden cursor should be recentered before touching borderless screen edges.
fn near_edge(area: &RECT, cursor: POINT, margin: i32) -> bool {
    let w = area.right - area.left;
    let h = area.bottom - area.top;
    if w <= 0 || h <= 0 {
        return false;
    }
    let mx = margin.min(w / 4);
    let my = margin.min(h / 4);
    cursor.x <= area.left + mx
        || cursor.x >= area.right - mx
        || cursor.y <= area.top + my
        || cursor.y >= area.bottom - my
}

#[derive(Default)]
struct Mouse {
    window: usize,
    velocity: [f32; 2],
    stick: [f32; 2],
    last: Option<Instant>,
    last_motion: Option<Instant>,
    centered: bool,
}
fn mouse() -> std::sync::MutexGuard<'static, Mouse> {
    static STATE: OnceLock<Mutex<Mouse>> = OnceLock::new();
    STATE.get_or_init(Default::default).lock().unwrap()
}

// Sample cursor displacement on the input polling thread, independently of frame delivery.
// When raw `WM_INPUT` deltas are active (`only_near_edge`), only recenters once the hidden
// cursor approaches a window edge so it never hits borderless edges or auto-hide taskbars.
fn recenter(hwnd: HWND, only_near_edge: bool) -> Option<[i32; 2]> {
    let mut rect = RECT::default();
    let mut origin = POINT::default();
    let mut cursor = POINT::default();
    unsafe {
        if wm::GetClientRect(hwnd, &mut rect) == 0 || rect.right <= 0 || rect.bottom <= 0 {
            return None;
        }
        if windows_sys::Win32::Graphics::Gdi::ClientToScreen(hwnd, &mut origin) == 0
            || wm::GetCursorPos(&mut cursor) == 0
            || wm::GetForegroundWindow() != hwnd
        {
            return None;
        }
        let area = RECT {
            left: origin.x + rect.left,
            top: origin.y + rect.top,
            right: origin.x + rect.right,
            bottom: origin.y + rect.bottom,
        };
        let center = POINT {
            x: area.left + (area.right - area.left) / 2,
            y: area.top + (area.bottom - area.top) / 2,
        };
        let delta = [cursor.x - center.x, cursor.y - center.y];
        if only_near_edge {
            if near_edge(&area, cursor, 64) {
                let _ = wm::SetCursorPos(center.x, center.y);
            }
            return Some(delta);
        }
        if delta != [0, 0] && wm::SetCursorPos(center.x, center.y) == 0 {
            return None;
        }
        Some(delta)
    }
}

impl Mouse {
    fn update_look(&mut self, delta: [i32; 2], now: Instant, elapsed: Duration, sensitivity: f32) {
        if delta != [0, 0] {
            self.last_motion = Some(now);
        }
        if self
            .last_motion
            .is_none_or(|t| now.duration_since(t) >= Duration::from_millis(40))
        {
            self.velocity = [0.0; 2];
            self.stick = [0.0; 2];
            return;
        }
        let seconds = elapsed.as_secs_f32();
        let weight = 1.0 - (-seconds / 0.020).exp();
        // Filter velocity before limiting it. Clamping bursts first loses motion at low FPS.
        for (v, d) in self
            .velocity
            .iter_mut()
            .zip([delta[0] as f32, -(delta[1] as f32)])
        {
            let target = d * sensitivity * 0.008 / seconds;
            *v += weight * (target - *v);
        }
        let length = self.velocity[0].hypot(self.velocity[1]);
        if length <= 0.001 {
            self.stick = [0.0; 2];
        } else {
            // Map small movements beyond the controller dead zone, retaining direction.
            let gain = (0.24 + 0.76 * length.min(1.0)) / length;
            self.stick = self.velocity.map(|v| v * gain);
        }
    }
}
pub(super) fn sample() -> Option<PadState> {
    let b = config()?;
    let mut m = mouse();
    // F1 open: the mouse is left free and no key reaches the game.
    if victory_gpu::SETTINGS_MENU_OPEN.load(Relaxed) {
        let _ = RAW_MOVED.each_ref().map(|v| v.swap(0, Relaxed));
        *m = Mouse::default();
        return Some(PadState::default());
    }
    let hwnd = unsafe { wm::GetForegroundWindow() };
    let mut pid = 0;
    unsafe { wm::GetWindowThreadProcessId(hwnd, &mut pid) };
    if hwnd.is_null() || pid != std::process::id() {
        let _ = RAW_MOVED.each_ref().map(|v| v.swap(0, Relaxed));
        *m = Mouse::default();
        return Some(PadState::default());
    }
    if m.window != hwnd as usize {
        let _ = RAW_MOVED.each_ref().map(|v| v.swap(0, Relaxed));
        *m = Mouse {
            window: hwnd as usize,
            ..Default::default()
        };
    }
    let now = Instant::now();
    let elapsed = m
        .last
        .map_or(Duration::from_millis(8), |last| now.duration_since(last));
    if elapsed >= Duration::from_millis(8) {
        let raw_on = raw_seen();
        let raw = RAW_MOVED.each_ref().map(|v| v.swap(0, Relaxed));
        let displacement = recenter(hwnd, raw_on);
        let delta = choose_delta(raw_on, raw, m.centered, displacement);
        m.centered = displacement.is_some();
        m.update_look(delta, now, elapsed, b.sensitivity);
        m.last = Some(now);
    }
    let held = |vk: u8| (unsafe { GetAsyncKeyState(vk.into()) }) < 0;
    let axes = b
        .axes
        .each_ref()
        .map(|keys| u8::from(keys.iter().copied().any(held)) as f32);
    Some(PadState {
        buttons: b
            .buttons
            .iter()
            .filter(|(vk, _)| held(*vk))
            .fold(0, |v, (_, bit)| v | bit),
        left_trigger: axes[0],
        right_trigger: axes[1],
        left_x: axes[3] - axes[2],
        left_y: axes[5] - axes[4],
        right_x: m.stick[0],
        right_y: m.stick[1],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn continuous_motion_and_release() {
        let mut m = Mouse::default();
        let start = Instant::now();
        let dt = Duration::from_millis(8);
        m.update_look([1, 0], start, dt, 0.135);
        assert!(m.stick[0] > 0.24);
        for i in 1..12 {
            m.update_look([20, -20], start + dt * i, dt, 0.135);
        }
        assert!((m.stick[0] - m.stick[1]).abs() < 0.001);
        assert!((m.stick[0].hypot(m.stick[1]) - 1.0).abs() < 0.001);
        m.update_look([0, 0], start + dt * 12, dt, 0.135);
        assert!(m.stick[0] > 0.0);
        m.update_look([0, 0], start + dt * 17, dt, 0.135);
        assert_eq!(m.stick, [0.0; 2]);
    }

    #[test]
    fn shipped_profile_maps_triggers_and_vehicle() {
        let b = parse(include_str!("../../../../bindings.ini")).unwrap();
        assert_eq!(b.axes[1], [1]);
        assert_eq!(b.axes[0], [2]);
        assert!(b.buttons.contains(&(b'F', Y)));
        assert!(parse("RT=NotAKey").is_err());
    }

    #[test]
    fn a_file_with_a_byte_order_mark_is_read() {
        let shipped = include_str!("../../../../bindings.ini");
        let plain = parse(shipped).unwrap();
        let marked = parse(&format!("\u{FEFF}{shipped}")).unwrap();
        assert_eq!(
            (marked.buttons, marked.axes, marked.sensitivity),
            (plain.buttons, plain.axes, plain.sensitivity)
        );
        // The mark right before a binding, as a file whose first line is one is saved.
        let b = parse("\u{FEFF}RT = Mouse1\r\nSensitivity = 0.2\r\n").unwrap();
        assert_eq!((b.axes[1].as_slice(), b.sensitivity), ([1u8].as_slice(), 0.2));
        // From a file, as the game reads it (bytes EF BB BF first).
        let file = std::env::temp_dir().join(format!("victory-mnk-bom-{}.txt", std::process::id()));
        std::fs::write(&file, [b"\xEF\xBB\xBF".as_slice(), b"RT = Mouse1\r\n"].concat()).unwrap();
        let read = std::fs::read_to_string(&file)
            .map_err(|e| e.to_string())
            .and_then(|s| parse(&s));
        let _ = std::fs::remove_file(&file);
        assert_eq!(read.unwrap().axes[1], [1]);
        // Only a leading mark is taken away.
        assert!(parse("RT = Mouse1\n\u{FEFF}Y = F\n").is_err());
    }

    #[test]
    fn mnk_one_without_bindings_env_falls_back_to_home_bindings_ini() {
        use std::ffi::OsStr;
        let dir = std::env::temp_dir().join(format!("victory-mnk-fallback-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        // Disabled when VICTORY_MNK is unset or not "1" and VICTORY_MNK_BINDINGS is unset.
        assert_eq!(resolve_bindings_path(None, None, Some(dir.as_os_str()), None), None);
        assert_eq!(resolve_bindings_path(None, Some("foxhound"), Some(dir.as_os_str()), None), None);

        // VICTORY_MNK=1 without VICTORY_MNK_BINDINGS resolves to VICTORY_HOME/bindings.ini and seeds it.
        let p = resolve_bindings_path(None, Some("1"), Some(dir.as_os_str()), None).expect("fallback path");
        assert_eq!(p, dir.join("bindings.ini"));
        assert!(p.is_file());
        let parsed = parse(&std::fs::read_to_string(&p).unwrap()).expect("seeded bindings parse");
        assert_eq!(parsed.axes[1], [1]);

        // Falls back to LOCALAPPDATA/victory/bindings.ini when VICTORY_HOME is unset.
        let local = dir.join("local");
        let p2 = resolve_bindings_path(None, Some("1"), None, Some(local.as_os_str())).expect("localappdata fallback");
        assert_eq!(p2, local.join("victory").join("bindings.ini"));
        assert!(p2.is_file());

        // Explicit VICTORY_MNK_BINDINGS always wins.
        let explicit = OsStr::new(r"C:\custom\my-bindings.ini");
        assert_eq!(
            resolve_bindings_path(Some(explicit), Some("1"), Some(dir.as_os_str()), None),
            Some(std::path::PathBuf::from(explicit))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn raw_mouse_delta_bypasses_screen_edge_clamp_and_falls_back_cleanly() {
        // When raw WM_INPUT is active, full unclamped hardware motion is kept even if the
        // logical OS cursor hit an edge (recenter == Some([0, 0])) or SetCursorPos failed (None).
        assert_eq!(choose_delta(true, [42, -15], false, None), [42, -15]);
        assert_eq!(choose_delta(true, [-300, 120], true, Some([0, 0])), [-300, 120]);
        // Without raw WM_INPUT, falls back to recenter delta only once centered.
        assert_eq!(choose_delta(false, [0, 0], false, Some([50, 10])), [0, 0]);
        assert_eq!(choose_delta(false, [0, 0], true, Some([50, -10])), [50, -10]);
        assert_eq!(choose_delta(false, [0, 0], true, None), [0, 0]);

        // Borderless 1440p monitor and negative-origin secondary monitor edge detection.
        let main = RECT { left: 0, top: 0, right: 2560, bottom: 1440 };
        assert!(!near_edge(&main, POINT { x: 1280, y: 720 }, 64));
        assert!(near_edge(&main, POINT { x: 2559, y: 720 }, 64));
        assert!(near_edge(&main, POINT { x: 1280, y: 1439 }, 64));
        assert!(near_edge(&main, POINT { x: 10, y: 720 }, 64));
        let left_mon = RECT { left: -1920, top: 0, right: 0, bottom: 1080 };
        assert!(!near_edge(&left_mon, POINT { x: -960, y: 540 }, 64));
        assert!(near_edge(&left_mon, POINT { x: -10, y: 540 }, 64));
        assert!(near_edge(&left_mon, POINT { x: -1910, y: 540 }, 64));
    }
}
