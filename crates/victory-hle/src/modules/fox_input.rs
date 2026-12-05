//! Raw mouse motion and the keyboard stand-in for Foxhound mode.
use super::{
    A, B, DOWN, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y,
};
use std::{
    sync::{Mutex, OnceLock, atomic::Ordering::Relaxed},
    time::{Duration, Instant},
};
use windows_sys::Win32::UI::{
    Input::KeyboardAndMouse::GetAsyncKeyState, WindowsAndMessaging as wm,
};

#[path = "seat.rs"]
mod seat;

fn auto_enabled() -> bool {
    static AUTO: OnceLock<bool> = OnceLock::new();
    *AUTO.get_or_init(|| std::env::var("VICTORY_KBM_AUTO_MODE").as_deref() == Ok("1"))
}

static MOUSE_MOVED: [std::sync::atomic::AtomicI32; 2] =
    [const { std::sync::atomic::AtomicI32::new(0) }; 2];

pub(crate) fn mouse_moved(dx: i32, dy: i32) {
    MOUSE_MOVED[0].fetch_add(dx, Relaxed);
    MOUSE_MOVED[1].fetch_add(dy, Relaxed);
}

use victory_gpu::foxhound::{self as fox, Controls};

fn controls() -> Controls {
    #[derive(Default)]
    struct Cache {
        checked: Option<Instant>,
        stamp: Option<std::time::SystemTime>,
        revision: u32,
        reads: u64,
        profile: Option<fox::Profile>,
        controls: Controls,
    }
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    let mut cache = CACHE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let revision = victory_gpu::MNK_BINDINGS_CHANGED.load(Relaxed);
    let profile = fox::modes_enabled().then(fox::Profile::current);
    if profile != cache.profile {
        *cache = Cache {
            profile,
            ..Default::default()
        };
    }
    if revision != cache.revision
        || cache
            .checked
            .is_none_or(|t| t.elapsed() >= Duration::from_millis(500))
    {
        cache.checked = Some(Instant::now());
        if let Ok(path) = fox::file() {
            let stamp = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
            if (cache.reads == 0 || revision != cache.revision || stamp != cache.stamp)
                && let Ok(text) = std::fs::read_to_string(&path)
            {
                cache.controls = if let Some(profile) = profile {
                    if cache.reads > 0 {
                        fox::set_capture(false);
                    }
                    profile.parse(&text).unwrap_or_else(|error| {
                        tracing::warn!(%error, "KBM profile rejected");
                        Controls::default()
                    })
                } else {
                    Controls::parse(&text)
                };
                cache.stamp = stamp;
                cache.revision = revision;
                cache.reads += 1;
                tracing::info!("foxhound controls file read; reloads={}", cache.reads - 1);
            }
        }
    }
    cache.controls.clone()
}

static WHEEL: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
pub(crate) fn wheel(delta: i16) {
    if fox::capturing() && !victory_gpu::SETTINGS_MENU_OPEN.load(Relaxed) {
        WHEEL.fetch_add(i32::from(delta), Relaxed);
    }
}

pub(crate) fn fox_capture() -> bool {
    if fox::modes_enabled() && !fox::capturing() {
        return false;
    }
    if victory_gpu::SETTINGS_MENU_OPEN.load(Relaxed) {
        return false;
    }
    let c = controls();
    c.mouse && (!fox::modes_enabled() || c.layout.is_some())
}

fn fox_pad(c: &Controls, held: impl Fn(u8) -> bool, stick: (f32, f32)) -> PadState {
    let pressed = c
        .keys
        .map(|keys| keys.into_iter().any(|vk| vk != 0 && held(vk)));
    let bits = [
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
    let on = |i: usize| u8::from(pressed[i]) as f32;
    let look = (on(23) - on(22), on(20) - on(21));
    let (right_x, right_y) = if stick.0.hypot(stick.1) > look.0.hypot(look.1) {
        stick
    } else {
        look
    };
    PadState {
        buttons: bits
            .into_iter()
            .zip(pressed)
            .filter_map(|(b, p)| p.then_some(b))
            .fold(0, |a, b| a | b),
        left_trigger: on(14),
        right_trigger: on(15),
        left_x: on(19) - on(18),
        left_y: on(16) - on(17),
        right_x,
        right_y,
    }
}

#[path = "profile_input.rs"]
mod profile_input;
use profile_input::ProfileInput;

fn mouse_smooth_seconds(layout: Option<&fox::profiles::Layout>, moving: bool, fast: bool) -> f32 {
    match layout {
        None => {
            if !fast {
                0.025
            } else if moving {
                0.008
            } else {
                0.012
            }
        }
        Some(l) => {
            let ms = if !moving {
                if fast && (l.mouse_return - 65.).abs() < 0.01 {
                    15.
                } else {
                    l.mouse_return
                }
            } else if fast && (l.mouse_smooth - 25.).abs() < 0.01 {
                8.
            } else {
                l.mouse_smooth
            };
            ms / 1000.
        }
    }
}

pub(super) fn sample(keys: &[KeyState]) -> PadState {
    if fox::modes_enabled() && auto_enabled() {
        static OBSERVER: OnceLock<Mutex<seat::Observer>> = OnceLock::new();
        OBSERVER
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .poll();
    }
    let c = controls();
    let [dx, dy] = MOUSE_MOVED.each_ref().map(|v| v.swap(0, Relaxed));
    #[derive(Default)]
    struct Motion {
        velocity: [f32; 2],
        input: Option<ProfileInput>,
        input_epoch: u32,
        last: Option<Instant>,
    }
    static MOTION: OnceLock<Mutex<Motion>> = OnceLock::new();
    let mut m = MOTION
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let hwnd = unsafe { wm::GetForegroundWindow() };
    let mut pid = 0;
    unsafe { wm::GetWindowThreadProcessId(hwnd, &mut pid) };
    if pid != std::process::id()
        || victory_gpu::SETTINGS_MENU_OPEN.load(Relaxed)
        || (fox::modes_enabled() && !fox::capturing())
    {
        if fox::modes_enabled() {
            WHEEL.store(0, Relaxed);
        }
        *m = Motion::default();
        return PadState::default();
    }
    let now = Instant::now();
    let dt = m
        .last
        .replace(now)
        .map_or(0.008, |t| now.duration_since(t).as_secs_f32())
        .clamp(0.001, 0.1);
    let fast = victory_gpu::fast_input();
    let stick = if c.mouse {
        for (v, d) in m.velocity.iter_mut().zip([dx, dy]) {
            let seconds = mouse_smooth_seconds(c.layout.as_deref(), d != 0, fast);
            *v += (d as f32 / dt - *v) * (dt / seconds.max(f32::EPSILON)).min(1.);
        }
        if let Some(layout) = &c.layout {
            let (x, y) = fox::mouse_stick(m.velocity[0], m.velocity[1] * layout.mouse_y_ratio, &c);
            (x * layout.mouse_max, y * layout.mouse_max)
        } else {
            fox::mouse_stick(m.velocity[0], m.velocity[1], &c)
        }
    } else {
        m.velocity = [0.; 2];
        (0., 0.)
    };
    if fox::modes_enabled() {
        let Some(layout) = &c.layout else {
            return PadState::default();
        };
        let mut held = [false; 256];
        for key in keys {
            held[key.virtual_key as usize] = true;
        }
        for vk in [1, 2, 4, 5, 6] {
            held[vk] = (unsafe { GetAsyncKeyState(vk as i32) }) < 0;
        }
        for vk in 0..3 {
            held[0x10 + vk] = held[0xa0 + vk * 2] || held[0xa1 + vk * 2];
        }
        let profile = fox::Profile::current();
        let epoch = fox::input_epoch();
        if m.input_epoch != epoch || m.input.as_ref().is_none_or(|p| !p.matches(profile, layout)) {
            m.input_epoch = epoch;
            m.input = Some(ProfileInput::new(profile, layout.clone(), held, now));
            m.velocity = [0.; 2];
            WHEEL.store(0, Relaxed);
            return PadState::default();
        }
        return m
            .input
            .as_mut()
            .unwrap()
            .sample(&held, stick, now, WHEEL.swap(0, Relaxed));
    }
    sampled_pad(&c, keys, stick, |vk| {
        (unsafe { GetAsyncKeyState(i32::from(vk)) }) < 0
    })
}

fn sampled_pad(
    c: &Controls,
    keys: &[KeyState],
    stick: (f32, f32),
    mouse_held: impl Fn(u8) -> bool,
) -> PadState {
    let has = |vk| keys.iter().any(|k| k.virtual_key == vk);
    fox_pad(
        c,
        |vk| match vk {
            1 | 2 | 4..=6 => mouse_held(vk),
            0x10 => has(0xa0) || has(0xa1),
            0x11 => has(0xa2) || has(0xa3),
            0x12 => has(0xa4) || has(0xa5),
            _ => has(vk),
        },
        stick,
    )
}

#[cfg(test)]
#[test]
fn either_foxhound_key_presses_the_same_button() {
    let c = Controls::default();
    for key in [13, 32] {
        assert_eq!(fox_pad(&c, |vk| vk == key, (0., 0.)).buttons, A);
    }
}

#[test]
fn scripted_spin_reaches_pad_with_mouse_idle() {
    let keys = [KeyState {
        virtual_key: b'L',
        ..Default::default()
    }];
    let pad = sampled_pad(&Controls::default(), &keys, (0., 0.), |_| false);
    assert_eq!(pad.right_x, 1.);
}

#[cfg(test)]
#[test]
fn latency_fox_mouse_smooth_defaults_and_fast_mode() {
    // Unset (`fast == false`): exact 25 ms classic FOXHOUND constant.
    assert_eq!(mouse_smooth_seconds(None, true, false), 0.025);
    assert_eq!(mouse_smooth_seconds(None, false, false), 0.025);
    // `VICTORY_INPUT_FAST=1`: crisp 8 ms attack / 12 ms return.
    assert_eq!(mouse_smooth_seconds(None, true, true), 0.008);
    assert_eq!(mouse_smooth_seconds(None, false, true), 0.012);
}
