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
        controls: Controls,
    }
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    let mut cache = CACHE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let revision = victory_gpu::MNK_BINDINGS_CHANGED.load(Relaxed);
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
                cache.controls = Controls::parse(&text);
                cache.stamp = stamp;
                cache.revision = revision;
                cache.reads += 1;
                tracing::info!("foxhound controls file read; reloads={}", cache.reads - 1);
            }
        }
    }
    cache.controls.clone()
}

pub(crate) fn fox_capture() -> bool {
    !victory_gpu::SETTINGS_MENU_OPEN.load(Relaxed) && controls().mouse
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

pub(super) fn sample(keys: &[KeyState]) -> PadState {
    let c = controls();
    let [dx, dy] = MOUSE_MOVED.each_ref().map(|v| v.swap(0, Relaxed));
    #[derive(Default)]
    struct Motion {
        velocity: [f32; 2],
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
    if pid != std::process::id() || victory_gpu::SETTINGS_MENU_OPEN.load(Relaxed) {
        *m = Motion::default();
        return PadState::default();
    }
    let now = Instant::now();
    let dt = m
        .last
        .replace(now)
        .map_or(0.008, |t| now.duration_since(t).as_secs_f32())
        .clamp(0.001, 0.1);
    let stick = if c.mouse {
        for (v, d) in m.velocity.iter_mut().zip([dx, dy]) {
            *v += (d as f32 / dt - *v) * (dt / 0.025).min(1.);
        }
        fox::mouse_stick(m.velocity[0], m.velocity[1], &c)
    } else {
        m.velocity = [0.; 2];
        (0., 0.)
    };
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
