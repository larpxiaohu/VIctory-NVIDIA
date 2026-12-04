//! Runtime host bridge for `VICTORY_MNK=mapper`.
//!
//! Reads physical keyboard/mouse/wheel inputs, steps `victory_gpu::mapper::Mapper`,
//! hot-reloads `mapper-controls.ini`, and converts `Report` to a GameInput `PadState`.

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock, atomic::Ordering::Relaxed};
use std::time::{Duration, Instant, SystemTime};

use victory_gpu::mapper::{
    self, ACTIVE_PROFILE, CAPTURING, Input, Mapper, REQUEST_CAPTURE, REQUEST_PROFILE,
    config::{Config, KEYS, WHEEL_UP},
    storage,
};
use windows_sys::Win32::UI::{
    Input::KeyboardAndMouse::GetAsyncKeyState, WindowsAndMessaging as wm,
};

use super::{
    A, B, DOWN, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y,
};

struct Runtime {
    path: PathBuf,
    stamp: Option<SystemTime>,
    revision: u32,
    checked: Instant,
    origin: Instant,
    mapper: Option<Mapper>,
}

static RUNTIME: OnceLock<Option<Mutex<Runtime>>> = OnceLock::new();

pub(crate) fn mapper_capture() -> bool {
    CAPTURING.load(Relaxed) && !victory_gpu::SETTINGS_MENU_OPEN.load(Relaxed)
}

pub(crate) fn disconnected() {
    if let Some(Some(runtime)) = RUNTIME.get() {
        let mut rt = runtime.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(engine) = rt.mapper.as_mut() {
            engine.disconnect();
        }
    }
    CAPTURING.store(false, Relaxed);
    mapper::clear_pending_motion();
}

pub(crate) fn report_to_pad(values: &[f32; 24], axes: &[f32; 4]) -> PadState {
    const BITS: [u32; 14] = [
        MENU,
        VIEW,
        A,
        B,
        X,
        Y,
        UP,
        DOWN,
        LEFT,
        RIGHT,
        LEFT_SHOULDER,
        RIGHT_SHOULDER,
        LEFT_STICK,
        RIGHT_STICK,
    ];
    let buttons = BITS
        .into_iter()
        .enumerate()
        .filter_map(|(i, bit)| (values[i] > 0.0).then_some(bit))
        .fold(0, |acc, bit| acc | bit);
    PadState {
        buttons,
        left_trigger: values[14].clamp(0.0, 1.0),
        right_trigger: values[15].clamp(0.0, 1.0),
        left_x: axes[0].clamp(-1.0, 1.0),
        left_y: axes[1].clamp(-1.0, 1.0),
        right_x: axes[2].clamp(-1.0, 1.0),
        right_y: axes[3].clamp(-1.0, 1.0),
    }
}

pub(super) fn sample(keys: &[KeyState]) -> PadState {
    let Some(runtime) = RUNTIME
        .get_or_init(|| {
            let path = storage::file().ok()?;
            Some(Mutex::new(Runtime {
                path,
                stamp: None,
                revision: u32::MAX,
                checked: Instant::now() - Duration::from_secs(1),
                origin: Instant::now(),
                mapper: None,
            }))
        })
        .as_ref()
    else {
        CAPTURING.store(false, Relaxed);
        return PadState::default();
    };
    let mut rt = runtime.lock().unwrap_or_else(|e| e.into_inner());
    let revision = victory_gpu::MNK_BINDINGS_CHANGED.load(Relaxed);
    if revision != rt.revision || rt.checked.elapsed() >= Duration::from_millis(500) {
        rt.checked = Instant::now();
        let stamp = std::fs::metadata(&rt.path)
            .and_then(|m| m.modified())
            .ok();
        if revision != rt.revision || stamp != rt.stamp || rt.mapper.is_none() {
            rt.stamp = stamp;
            rt.revision = revision;
            let keep_profile = rt.mapper.as_ref().map_or(0, |m| m.profile);
            match std::fs::read_to_string(&rt.path)
                .map_err(|e| e.to_string())
                .and_then(|s| Config::parse(&s))
            {
                Ok(config) => {
                    let mut engine = Mapper::new(config);
                    engine.set_profile(keep_profile);
                    rt.mapper = Some(engine);
                    tracing::info!(
                        path = %rt.path.display(),
                        "Mapper configuration loaded; F11 capture, F4 mapper menu, F5-F10/PageUp profiles"
                    );
                }
                Err(reason) => {
                    rt.mapper = None;
                    tracing::warn!(%reason, "Mapper configuration rejected");
                }
            }
        }
    }

    let mut pid = 0;
    // SAFETY: plain query.
    unsafe { wm::GetWindowThreadProcessId(wm::GetForegroundWindow(), &mut pid) };
    let menu_open = victory_gpu::SETTINGS_MENU_OPEN.load(Relaxed);
    let focused = pid == std::process::id() && !menu_open;

    let mut input = Input {
        focused,
        connected: true,
        ..Input::default()
    };
    for vk in 1..256 {
        // SAFETY: plain query.
        input.keys[vk] = unsafe { GetAsyncKeyState(vk as i32) } < 0;
    }
    if !mapper::copy_raw_scans(&mut input.keys) {
        for key in keys {
            let index = 256
                + (key.scan_code as usize & 255)
                + if key.scan_code & 0xff00 != 0 { 256 } else { 0 };
            if index < WHEEL_UP && index < KEYS {
                input.keys[index] = true;
            }
        }
    }
    input.normalize_keypad();
    input.mouse = mapper::drain_mouse();
    input.wheel = mapper::drain_wheel();

    let now = rt.origin.elapsed().as_secs_f64();
    let Some(engine) = rt.mapper.as_mut() else {
        CAPTURING.store(false, Relaxed);
        return PadState::default();
    };
    let req_profile = REQUEST_PROFILE.swap(-1, Relaxed);
    if (0..7).contains(&req_profile) {
        engine.set_profile(req_profile as usize);
    }
    let req_capture = REQUEST_CAPTURE.swap(-1, Relaxed);
    if req_capture >= 0 {
        engine.set_capture(req_capture != 0);
    }

    let report = engine.step(now, &input);
    CAPTURING.store(report.capture && focused, Relaxed);
    ACTIVE_PROFILE.store(report.profile as u32, Relaxed);
    report_to_pad(&report.values, &report.axes)
}

#[cfg(test)]
#[test]
fn mapper_report_converts_all_buttons_triggers_and_sticks() {
    let mut values = [0.0f32; 24];
    values[2] = 1.0; // A
    values[11] = 1.0; // RB
    values[14] = 0.75; // LT
    values[15] = 0.5; // RT
    let axes = [0.25, -0.5, 1.0, -1.0];
    let pad = report_to_pad(&values, &axes);
    assert_eq!(pad.buttons, A | RIGHT_SHOULDER);
    assert_eq!(pad.left_trigger, 0.75);
    assert_eq!(pad.right_trigger, 0.5);
    assert_eq!((pad.left_x, pad.left_y), (0.25, -0.5));
    assert_eq!((pad.right_x, pad.right_y), (1.0, -1.0));
}
