//! Full keyboard & mouse controller mapper (`VICTORY_MNK=mapper`, label `MAPPER`).
//!
//! Hand-ported from the controller-mapper v2 engine (GPL-3.0-or-later) with
//! non-clashing system shortcuts (`F1` game settings, `F2` FoxHound menu,
//! `F3` stats panel, `F4` mapper control menu; `F5`–`F10` + `PageUp` profiles;
//! `F11` capture; `F12` panic; `PageDown` / `End` aircraft toggles;
//! `NumEnter` mouse displacement reset; `RAlt` precision; `RCtrl` raw layer).

pub mod config;
#[cfg(windows)]
pub mod menu_ui;
pub mod storage;

use std::collections::{BTreeMap, VecDeque};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering::Relaxed};

use config::{
    Config, DEFAULT_ALTERNATE_KEY, DEFAULT_CAPTURE_KEY, DEFAULT_PANIC_KEY, DEFAULT_PRECISION_KEY,
    DEFAULT_RAW_KEY, DEFAULT_RESET_KEY, DEFAULT_ROUTE_KEY, KEYS, Mode, WHEEL_DOWN, WHEEL_UP,
    is_system_reserved,
};

pub static CAPTURING: AtomicBool = AtomicBool::new(false);
pub static ACTIVE_PROFILE: AtomicU32 = AtomicU32::new(0);
pub static LIVE_TEST_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Live requests issued from the in-game mapper control menu.
/// `-1` means no pending request.
pub static REQUEST_PROFILE: AtomicI32 = AtomicI32::new(-1);
pub static REQUEST_CAPTURE: AtomicI32 = AtomicI32::new(-1);

static RAW_SCANS: [AtomicBool; KEYS] = [const { AtomicBool::new(false) }; KEYS];
static RAW_SEEN: AtomicBool = AtomicBool::new(false);
static MOUSE_MOVED: [AtomicI32; 2] = [const { AtomicI32::new(0) }; 2];
static WHEEL_DELTA: AtomicI32 = AtomicI32::new(0);
static TEST_MOUSE_MOVED: [AtomicI32; 2] = [const { AtomicI32::new(0) }; 2];
static TEST_WHEEL_DELTA: AtomicI32 = AtomicI32::new(0);

pub fn selected(value: Option<&str>) -> bool {
    value == Some("mapper")
}

/// True when the game was started with `VICTORY_MNK=mapper`.
pub fn enabled() -> bool {
    static MODE: OnceLock<bool> = OnceLock::new();
    *MODE.get_or_init(|| selected(std::env::var("VICTORY_MNK").ok().as_deref()))
}

/// Records a raw keyboard scan-code edge from `WM_INPUT` (`RIM_TYPEKEYBOARD`).
pub fn keyboard_event(scan: u16, extended: bool, down: bool) {
    let index = 256 + usize::from(scan) + if extended { 256 } else { 0 };
    if index < WHEEL_UP {
        RAW_SCANS[index].store(down, Relaxed);
        RAW_SEEN.store(true, Relaxed);
    }
}

/// Records raw relative mouse motion from `WM_INPUT` (`RIM_TYPEMOUSE`).
pub fn mouse_moved(dx: i32, dy: i32) {
    if LIVE_TEST_ACTIVE.load(Relaxed) {
        TEST_MOUSE_MOVED[0].fetch_add(dx, Relaxed);
        TEST_MOUSE_MOVED[1].fetch_add(dy, Relaxed);
    } else {
        MOUSE_MOVED[0].fetch_add(dx, Relaxed);
        MOUSE_MOVED[1].fetch_add(dy, Relaxed);
    }
}

/// Records raw mouse wheel delta from `WM_INPUT` (`RI_MOUSE_WHEEL`).
pub fn wheel(delta: i16) {
    if LIVE_TEST_ACTIVE.load(Relaxed) {
        TEST_WHEEL_DELTA.fetch_add(i32::from(delta), Relaxed);
    } else {
        WHEEL_DELTA.fetch_add(i32::from(delta), Relaxed);
    }
}

/// Drains accumulated gameplay mouse delta.
pub fn drain_mouse() -> [f32; 2] {
    [
        MOUSE_MOVED[0].swap(0, Relaxed) as f32,
        MOUSE_MOVED[1].swap(0, Relaxed) as f32,
    ]
}

/// Drains full wheel notches (120 units each), preserving sub-notch remainder.
pub fn drain_wheel() -> i32 {
    let raw = WHEEL_DELTA.swap(0, Relaxed);
    WHEEL_DELTA.fetch_add(raw % 120, Relaxed);
    raw / 120
}

/// Drains accumulated live-tester mouse delta.
pub fn drain_test_mouse() -> [f32; 2] {
    [
        TEST_MOUSE_MOVED[0].swap(0, Relaxed) as f32,
        TEST_MOUSE_MOVED[1].swap(0, Relaxed) as f32,
    ]
}

/// Drains accumulated live-tester wheel notches.
pub fn drain_test_wheel() -> i32 {
    let raw = TEST_WHEEL_DELTA.swap(0, Relaxed);
    TEST_WHEEL_DELTA.fetch_add(raw % 120, Relaxed);
    raw / 120
}

/// Zeroes pending gameplay mouse and wheel accumulators (e.g. on disconnect).
pub fn clear_pending_motion() {
    MOUSE_MOVED[0].store(0, Relaxed);
    MOUSE_MOVED[1].store(0, Relaxed);
    WHEEL_DELTA.store(0, Relaxed);
}

/// Copies physical raw scan-code states into `dst[256..WHEEL_UP]` if raw
/// keyboard events have been observed. Returns whether raw scans were seen.
pub fn copy_raw_scans(dst: &mut [bool; KEYS]) -> bool {
    if !RAW_SEEN.load(Relaxed) {
        return false;
    }
    for (i, scan) in RAW_SCANS.iter().enumerate().take(WHEEL_UP).skip(256) {
        dst[i] = scan.load(Relaxed);
    }
    true
}

/// Requests a live profile switch from the control menu (`0..=6`).
pub fn request_profile(profile: usize) {
    if profile < 7 {
        REQUEST_PROFILE.store(profile as i32, Relaxed);
        ACTIVE_PROFILE.store(profile as u32, Relaxed);
    }
}

/// Requests a live capture state change from the control menu.
pub fn request_capture(on: bool) {
    REQUEST_CAPTURE.store(i32::from(on), Relaxed);
}

pub struct Input {
    pub keys: [bool; KEYS],
    pub mouse: [f32; 2],
    pub wheel: i32,
    pub focused: bool,
    pub connected: bool,
}

impl Default for Input {
    fn default() -> Self {
        Self {
            keys: [false; KEYS],
            mouse: [0.; 2],
            wheel: 0,
            focused: true,
            connected: true,
        }
    }
}

impl Input {
    /// Distinguish keypad navigation with Num Lock off from the extended arrow cluster.
    pub fn normalize_keypad(&mut self) {
        for (scan, vk) in [
            (0x47, 36),
            (0x48, 38),
            (0x49, 33),
            (0x4b, 37),
            (0x4d, 39),
            (0x4f, 35),
            (0x50, 40),
            (0x51, 34),
            (0x52, 45),
            (0x53, 46),
        ] {
            if self.keys[256 + scan] && !self.keys[512 + scan] {
                self.keys[vk] = false;
            }
        }
        if self.keys[512 + 0x1c] && !self.keys[256 + 0x1c] {
            self.keys[13] = false;
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Report {
    pub values: [f32; 24],
    pub axes: [f32; 4],
    pub raw: [f32; 4],
    pub rates: [f32; 4],
    pub profile: usize,
    pub capture: bool,
}

impl Report {
    pub fn sticks_i16(&self) -> [i16; 4] {
        self.axes
            .map(|v| (v.clamp(-1., 1.) * if v < 0. { 32768. } else { 32767. }).round() as i16)
    }

    pub fn triggers_u8(&self) -> [u8; 2] {
        [self.values[14], self.values[15]].map(|v| (v.clamp(0., 1.) * 255.).round() as u8)
    }
}

#[derive(Default, Clone)]
struct History {
    down: bool,
    start: f64,
    taps: VecDeque<f64>,
    last_tap: Option<f64>,
    rate: f32,
}

impl History {
    fn update(&mut self, down: bool, now: f64, c: &Config) {
        if down && !self.down {
            self.start = now;
        }
        if !down && self.down && now - self.start < c.number("hold_ms", 180.) as f64 / 1000. {
            self.taps.push_back(now);
            let window = c.number("window_ms", 750.) as f64 / 1000.;
            while self.taps.front().is_some_and(|t| now - t > window) {
                self.taps.pop_front();
            }
            self.rate = if self.taps.len() > 1 {
                ((self.taps.len() - 1) as f64 / (now - self.taps[0]).max(0.001)) as f32
            } else if let Some(last) = self
                .last_tap
                .filter(|last| now - last <= c.number("stale_ms", 450.) as f64 / 1000.)
            {
                (1. / (now - last).max(0.001)) as f32
            } else {
                c.number("seed_hz", 1.)
            };
            self.last_tap = Some(now);
        }
        self.down = down;
    }

    fn sustained(&self, now: f64, c: &Config) -> bool {
        self.down && now - self.start >= c.number("hold_ms", 180.) as f64 / 1000.
    }

    fn fading(&self, now: f64, c: &Config) -> f32 {
        let Some(last) = self.last_tap else {
            return 0.;
        };
        let age = (now - last) as f32;
        let stale = c.number("stale_ms", 450.) / 1000.;
        if age >= stale {
            return 0.;
        }
        let grace = (1. / self.rate.max(0.1)).min(stale * 0.8);
        (-std::f32::consts::LN_2 * (age - grace).max(0.)
            / (c.number("half_life_ms", 160.) / 1000.))
            .exp()
    }
}

#[derive(Default)]
struct BindingState {
    down: bool,
    start: f64,
    taps: VecDeque<f64>,
    pulse_until: f64,
    pending: Option<f64>,
    last_release: Option<f64>,
    toggle: bool,
    sequence: Option<f64>,
    wheel: u64,
    wheel_end: f64,
}

pub struct Mapper {
    pub config: Config,
    pub profile: usize,
    pub capture: bool,
    alternate: bool,
    route_ls: bool,
    history: Vec<History>,
    states: Vec<BindingState>,
    previous: [bool; KEYS],
    blocked: [bool; KEYS],
    digital_blocked: [bool; KEYS],
    previous_layer: (usize, bool, bool),
    last: Option<f64>,
    available: bool,
    axes: [f32; 4],
    mouse: [f32; 2],
    displacement: [f32; 2],
    mouse_route: bool,
    mouse_activity: f64,
    digital_activity: [f64; 2],
    triggers: [f32; 2],
    sustained_previous: [bool; 2],
    promoted: [Option<usize>; 2],
    selected: Vec<usize>,
}

fn smooth(current: f32, target: f32, dt: f32, ms: f32) -> f32 {
    if ms <= 0. {
        return target;
    }
    let result = current + (target - current) * (1. - (-dt / (ms / 1000.)).exp());
    if target == 0. && result.abs() < 0.001 {
        0.
    } else {
        result
    }
}

fn clamp_radial(v: &mut [f32; 2]) {
    let len = v[0].hypot(v[1]);
    if len > 1. {
        v[0] /= len;
        v[1] /= len;
    }
}

impl Mapper {
    pub fn new(config: Config) -> Self {
        let states = (0..config.bindings.len())
            .map(|_| BindingState::default())
            .collect();
        let route_ls = config.text("mouse_route") == "LS";
        Self {
            config,
            states,
            profile: 0,
            capture: false,
            alternate: false,
            route_ls,
            history: vec![History::default(); KEYS],
            previous: [false; KEYS],
            blocked: [false; KEYS],
            digital_blocked: [false; KEYS],
            previous_layer: (0, false, false),
            last: None,
            available: false,
            axes: [0.; 4],
            mouse: [0.; 2],
            displacement: [0.; 2],
            mouse_route: route_ls,
            mouse_activity: 0.,
            digital_activity: [0.; 2],
            triggers: [0.; 2],
            sustained_previous: [false; 2],
            promoted: [None; 2],
            selected: Vec::new(),
        }
    }

    /// Selects a profile directly (e.g. from the in-game control menu).
    pub fn set_profile(&mut self, profile: usize) {
        if profile < 7 {
            self.profile = profile;
        }
    }

    /// Sets capture state directly (e.g. from the in-game control menu),
    /// clearing held inputs so keys require a fresh press.
    pub fn set_capture(&mut self, capture: bool) {
        if self.capture != capture {
            self.capture = capture;
            self.clear(&self.previous.clone());
        }
    }

    fn clear(&mut self, keys: &[bool; KEYS]) {
        self.blocked = *keys;
        self.digital_blocked = *keys;
        self.history.fill(History::default());
        for state in &mut self.states {
            *state = BindingState::default();
        }
        self.axes = [0.; 4];
        self.mouse = [0.; 2];
        self.displacement = [0.; 2];
        self.triggers = [0.; 2];
        self.sustained_previous = [false; 2];
        self.promoted = [None; 2];
        self.selected.clear();
    }

    pub fn disconnect(&mut self) {
        self.clear(&self.previous.clone());
        self.available = false;
    }

    pub fn step(&mut self, now: f64, input: &Input) -> Report {
        let now = if now.is_finite() {
            now.max(self.last.unwrap_or(now))
        } else {
            self.last.unwrap_or(0.)
        };
        let dt = self
            .last
            .replace(now)
            .map_or(0.004, |last| (now - last) as f32)
            .clamp(0., 5.);
        let pressed = |key: usize| key < KEYS && input.keys[key] && !self.previous[key];
        let panic = pressed(self.config.key("panic_key", DEFAULT_PANIC_KEY));
        let toggle = pressed(self.config.key("capture_key", DEFAULT_CAPTURE_KEY));
        let available =
            input.connected && (input.focused || self.config.number("focus_bound", 1.) == 0.);
        if panic {
            self.capture = false;
            self.clear(&input.keys);
        } else if toggle && available {
            self.capture = !self.capture;
            self.clear(&input.keys);
        }
        if !available {
            self.clear(&input.keys);
            self.available = false;
            self.previous = input.keys;
            return Report {
                profile: self.profile,
                capture: self.capture,
                ..Report::default()
            };
        }
        if !self.available {
            self.clear(&input.keys);
            self.available = true;
        }
        let pressed = |key: usize| key < KEYS && input.keys[key] && !self.previous[key];
        if self.capture {
            if !input.keys[17] && !input.keys[16] && !input.keys[18] {
                for i in 0..7 {
                    let hk = self.config.effective_hotkey(i);
                    if !is_system_reserved(hk) && pressed(hk) {
                        self.profile = i;
                    }
                }
            }
            if self.profile == 2 {
                if pressed(self.config.key("alternate_key", DEFAULT_ALTERNATE_KEY)) {
                    self.alternate = !self.alternate;
                }
                if pressed(self.config.key("route_key", DEFAULT_ROUTE_KEY)) {
                    self.route_ls = !self.route_ls;
                }
            }
        }
        let raw = input.keys[self.config.key("raw_key", DEFAULT_RAW_KEY)];
        let layer = (
            if raw { 7 } else { self.profile },
            self.alternate,
            input.keys[164],
        );
        if layer != self.previous_layer {
            for h in &mut self.history {
                h.taps.clear();
                h.last_tap = None;
                h.rate = 0.;
            }
            for state in &mut self.states {
                *state = BindingState {
                    down: state.down,
                    start: state.start,
                    ..BindingState::default()
                };
            }
            self.axes = [0.; 4];
            self.mouse = [0.; 2];
            self.displacement = [0.; 2];
            self.triggers = [0.; 2];
            self.sustained_previous = [false; 2];
            self.promoted = [None; 2];
            self.previous_layer = layer;
        }
        for k in 0..KEYS {
            if !input.keys[k] {
                self.blocked[k] = false;
                self.digital_blocked[k] = false;
            }
            self.history[k].update(
                input.keys[k] && !self.blocked[k] && self.capture,
                now,
                &self.config,
            );
        }
        self.previous = input.keys;
        if !self.capture {
            return Report {
                profile: self.profile,
                ..Report::default()
            };
        }
        let selected = self.resolve(layer.0, input);
        for &i in &selected {
            let b = &self.config.bindings[i];
            if !self.selected.contains(&i)
                && b.source
                    .iter()
                    .all(|k| self.history[*k].down && self.history[*k].start < now)
            {
                for &key in &b.source {
                    self.digital_blocked[key] = true;
                }
            }
        }
        self.selected = selected.clone();
        let mut report = Report {
            profile: self.profile,
            capture: true,
            ..Report::default()
        };
        let mut directions: [Vec<usize>; 8] = std::array::from_fn(|_| Vec::new());
        let mut trigger_sources: [Vec<usize>; 2] = std::array::from_fn(|_| Vec::new());
        for i in 0..self.config.bindings.len() {
            if !selected.contains(&i) {
                self.states[i] = BindingState::default();
                continue;
            }
            let b = &self.config.bindings[i];
            let active = b.source.iter().all(|k| self.history[*k].down)
                && (!b.ordered
                    || b.source
                        .windows(2)
                        .all(|w| self.history[w[0]].start < self.history[w[1]].start));
            let source = b
                .source
                .iter()
                .copied()
                .max_by(|a, b| self.history[*a].start.total_cmp(&self.history[*b].start))
                .unwrap_or(0);
            let analog_direct = b.mode == Mode::Direct;
            if analog_direct {
                for &out in &b.outputs {
                    if out >= 16 {
                        if b.source.len() == 1 || active {
                            directions[out - 16].push(source);
                        }
                    } else if out >= 14 && (b.source.len() == 1 || active) {
                        trigger_sources[out - 14].push(source);
                    }
                }
            }
            let blocked = b.source.iter().any(|k| self.digital_blocked[*k]);
            let value = self.binding_value(i, active && !blocked, now, input.wheel, dt);
            let b = &self.config.bindings[i];
            if b.mode == Mode::Sequence {
                if let Some(start) = self.states[i].sequence {
                    let pre = b
                        .params
                        .first()
                        .copied()
                        .unwrap_or(self.config.number("sequence_pre_ms", 350.))
                        as f64
                        / 1000.;
                    let pulse = b
                        .params
                        .get(1)
                        .copied()
                        .unwrap_or(self.config.number("pulse_ms", 55.))
                        as f64
                        / 1000.;
                    let post = b
                        .params
                        .get(2)
                        .copied()
                        .unwrap_or(self.config.number("sequence_post_ms", 40.))
                        as f64
                        / 1000.;
                    if now - start < pre + pulse + post {
                        report.values[b.outputs[0]] = 1.;
                    }
                    if now - start >= pre && now - start < pre + pulse {
                        report.values[b.outputs[1]] = 1.;
                    }
                }
            } else {
                for &out in &b.outputs {
                    if !analog_direct || out < 14 {
                        report.values[out] = report.values[out].max(value);
                    }
                }
            }
        }
        for stick in 0..2 {
            let range = stick * 4..stick * 4 + 4;
            let sustained = directions[range.clone()]
                .iter()
                .flatten()
                .any(|k| self.history[*k].sustained(now, &self.config));
            if self.promoted[stick].is_some_and(|k| !self.history[k].down) {
                self.promoted[stick] = None;
            }
            if self.sustained_previous[stick] && !sustained {
                self.promoted[stick] = directions[range.clone()]
                    .iter()
                    .flatten()
                    .copied()
                    .find(|k| self.history[*k].down);
            }
            self.sustained_previous[stick] = sustained;
            let fresh_cardinal = self.promoted[stick].is_some()
                || (self.config.text("isolated_tap") != "partial"
                    && directions[range.clone()].iter().flatten().any(|k| {
                        let h = &self.history[*k];
                        h.down && (h.taps.len() < 2 || h.fading(now, &self.config) == 0.)
                    }));
            let mut weights = [0f32; 4];
            let mut rates = [0f32; 4];
            let mut starts = [0f64; 4];
            let mut held = [false; 4];
            for direction in 0..4 {
                for &key in &directions[stick * 4 + direction] {
                    let h = &self.history[key];
                    rates[direction] = rates[direction].max(h.rate);
                    starts[direction] = starts[direction].max(h.start);
                    held[direction] |= h.down;
                    let w = if raw {
                        if h.down { 1. } else { 0. }
                    } else if h.sustained(now, &self.config) {
                        1.
                    } else if h.down && !sustained && fresh_cardinal {
                        1.
                    } else {
                        let p = if h.last_tap.is_some() {
                            self.config.share(h.rate)
                        } else {
                            self.config.number("provisional", 0.1).min(0.5)
                        };
                        let decay = if h.down {
                            1.
                        } else {
                            h.fading(now, &self.config)
                        };
                        p / (1. - p).max(0.5) * decay
                    };
                    weights[direction] = weights[direction].max(w);
                }
                weights[direction] =
                    weights[direction].max(report.values[16 + stick * 4 + direction]);
            }
            for (positive, negative) in [(0, 1), (3, 2)] {
                if held[positive] && held[negative] {
                    match self.config.text("opposites") {
                        "first" => {
                            if starts[positive] <= starts[negative] {
                                weights[negative] = 0.;
                            } else {
                                weights[positive] = 0.;
                            }
                        }
                        "last" => {
                            if starts[positive] >= starts[negative] {
                                weights[negative] = 0.;
                            } else {
                                weights[positive] = 0.;
                            }
                        }
                        _ => {
                            weights[positive] = 0.;
                            weights[negative] = 0.;
                        }
                    }
                } else if held[positive] {
                    weights[negative] = 0.;
                    for &k in &directions[stick * 4 + negative] {
                        self.history[k].last_tap = None;
                    }
                } else if held[negative] {
                    weights[positive] = 0.;
                    for &k in &directions[stick * 4 + positive] {
                        self.history[k].last_tap = None;
                    }
                }
            }
            if stick == 0 {
                report.raw = weights;
                report.rates = rates;
            }
            let mut vector = [weights[3] - weights[2], weights[0] - weights[1]];
            let any_held = held.iter().any(|v| *v);
            let magnitude = self.config.magnitudes[layer.0]
                * if input.keys[self.config.key("precision_key", DEFAULT_PRECISION_KEY)] {
                    self.config.number("precision", 0.4)
                } else {
                    1.
                };
            match self.config.text("output_mode") {
                "literal" => {
                    let sum = (vector[0].abs() + vector[1].abs()).max(1.);
                    vector[0] /= sum;
                    vector[1] /= sum;
                }
                "clamp" => clamp_radial(&mut vector),
                _ => {
                    let len = vector[0].hypot(vector[1]);
                    if len > 0. && any_held && (sustained || fresh_cardinal || raw) {
                        vector[0] /= len;
                        vector[1] /= len;
                    } else {
                        clamp_radial(&mut vector);
                    }
                }
            }
            let mapped_analog = report.values[16 + stick * 4..20 + stick * 4]
                .iter()
                .any(|v| *v > 0.);
            if !sustained && !fresh_cardinal && !raw && !mapped_analog {
                vector[0] *= self.config.number("tap_magnitude", 0.4);
                vector[1] *= self.config.number("tap_magnitude", 0.4);
            }
            for axis in 0..2 {
                let target = vector[axis] * magnitude;
                let ms = if target.abs() > self.axes[stick * 2 + axis].abs() {
                    self.config.number("attack_ms", 35.)
                } else {
                    self.config.number("release_ms", 65.)
                };
                self.axes[stick * 2 + axis] = if !any_held && weights == [0.; 4] {
                    0.
                } else {
                    smooth(self.axes[stick * 2 + axis], target, dt, ms)
                };
            }
            if any_held {
                self.digital_activity[stick] = starts.into_iter().fold(0., f64::max);
            }
        }
        for trigger in 0..2 {
            let prefix = if trigger == 0 { "lt" } else { "rt" };
            let mode = if raw {
                "direct"
            } else {
                self.config.text(&format!("{prefix}_mode"))
            };
            let mut target = report.values[14 + trigger];
            for &key in &trigger_sources[trigger] {
                let h = &self.history[key];
                if self.digital_blocked[key] {
                    continue;
                }
                let value = match mode {
                    "rate" => {
                        if h.sustained(now, &self.config) {
                            1.
                        } else {
                            let rate = if h.last_tap.is_some() {
                                h.rate
                            } else {
                                self.config.number("seed_hz", 1.)
                            };
                            let override_hz = self.config.number(&format!("{prefix}_full_hz"), 0.);
                            let full = if override_hz > 0. {
                                override_hz
                            } else {
                                self.config.number("trigger_comfort_hz", 6.)
                            };
                            (rate / full.max(0.1)).min(1.)
                                * if h.down {
                                    1.
                                } else {
                                    h.fading(now, &self.config)
                                }
                        }
                    }
                    "tap" => {
                        if h.down {
                            self.config.number(&format!("{prefix}_pressure"), 0.5)
                        } else {
                            0.
                        }
                    }
                    "precision" => {
                        if h.down {
                            if input.keys[self.config.key("precision_key", DEFAULT_PRECISION_KEY)] {
                                self.config.number(&format!("{prefix}_pressure"), 0.5)
                            } else {
                                1.
                            }
                        } else {
                            0.
                        }
                    }
                    _ => {
                        if h.down {
                            1.
                        } else {
                            0.
                        }
                    }
                };
                target = target.max(value);
            }
            let ms = if target > self.triggers[trigger] {
                self.config.number(&format!("{prefix}_attack_ms"), 0.)
            } else {
                self.config.number(&format!("{prefix}_release_ms"), 0.)
            };
            self.triggers[trigger] = smooth(self.triggers[trigger], target, dt, ms);
            report.values[14 + trigger] = self.triggers[trigger].clamp(0., 1.);
        }
        report.axes = self.axes;
        self.merge_mouse(input, now, dt, raw, &mut report);
        for stick in 0..2 {
            let mut v = [report.axes[stick * 2], report.axes[stick * 2 + 1]];
            clamp_radial(&mut v);
            report.axes[stick * 2..stick * 2 + 2].copy_from_slice(&v);
        }
        for (i, (x, y)) in [
            (report.axes[0], report.axes[1]),
            (report.axes[2], report.axes[3]),
        ]
        .into_iter()
        .enumerate()
        {
            report.values[16 + i * 4] = y.max(0.);
            report.values[17 + i * 4] = (-y).max(0.);
            report.values[18 + i * 4] = (-x).max(0.);
            report.values[19 + i * 4] = x.max(0.);
        }
        report
    }

    fn resolve(&self, profile: usize, input: &Input) -> Vec<usize> {
        let mut reserved = vec![
            self.config.key("capture_key", DEFAULT_CAPTURE_KEY),
            self.config.key("panic_key", DEFAULT_PANIC_KEY),
            self.config.key("raw_key", DEFAULT_RAW_KEY),
        ];
        reserved.extend(self.config.effective_hotkeys());
        if self.profile == 2 {
            reserved.push(self.config.key("alternate_key", DEFAULT_ALTERNATE_KEY));
            reserved.push(self.config.key("route_key", DEFAULT_ROUTE_KEY));
        }
        let mut layers = vec![profile];
        if profile != 7 {
            let mut p = profile;
            while p != 0 {
                p = self.config.parents[p];
                layers.push(p);
            }
            layers.reverse();
        }
        let mut groups: BTreeMap<Vec<usize>, (usize, Vec<usize>)> = BTreeMap::new();
        for (layer, &profile) in layers.iter().enumerate() {
            for (i, b) in self
                .config
                .bindings
                .iter()
                .enumerate()
                .filter(|(_, b)| b.profile == profile)
            {
                if b.source
                    .iter()
                    .any(|key| reserved.contains(key) || is_system_reserved(*key))
                {
                    continue;
                }
                if b.condition.is_some_and(|k| !input.keys[k]) || (b.alternate && !self.alternate) {
                    continue;
                }
                let priority = layer * 3
                    + if b.condition.is_some() {
                        2
                    } else if b.alternate {
                        1
                    } else {
                        0
                    };
                let entry = groups
                    .entry(b.source.clone())
                    .or_insert((priority, Vec::new()));
                if priority > entry.0 {
                    *entry = (priority, Vec::new());
                }
                if priority == entry.0 {
                    entry.1.push(i);
                }
            }
        }
        let all: Vec<usize> = groups.into_values().flat_map(|(_, ids)| ids).collect();
        all.iter()
            .copied()
            .filter(|i| {
                let b = &self.config.bindings[*i];
                !all.iter().any(|j| {
                    let other = &self.config.bindings[*j];
                    other.exclusive
                        && other.source.len() > b.source.len()
                        && b.source.iter().all(|k| other.source.contains(k))
                        && other.source.iter().all(|k| self.history[*k].down)
                })
            })
            .collect()
    }

    fn binding_value(&mut self, i: usize, down: bool, now: f64, wheel: i32, dt: f32) -> f32 {
        let b = &self.config.bindings[i];
        let s = &mut self.states[i];
        let key = b.source.last().copied().unwrap_or(0);
        let pulse = self.config.number("pulse_ms", 55.) as f64 / 1000.;
        if key == WHEEL_UP || key == WHEEL_DOWN {
            let n = if key == WHEEL_UP {
                wheel.max(0) as u64
            } else {
                wheel.saturating_neg().max(0) as u64
            };
            s.wheel = s.wheel.saturating_add(n);
            if now >= s.wheel_end + pulse && s.wheel > 0 {
                s.wheel -= 1;
                s.wheel_end = now + pulse;
            }
            return if now < s.wheel_end { 1. } else { 0. };
        }
        let press = down && !s.down;
        let release = !down && s.down;
        if press {
            s.start = now;
        }
        let hold = if matches!(b.mode, Mode::Tap | Mode::Hold) {
            b.params
                .first()
                .copied()
                .unwrap_or(self.config.number("hold_ms", 180.))
        } else {
            self.config.number("hold_ms", 180.)
        } as f64
            / 1000.;
        let double = self.config.number("double_ms", 250.) as f64 / 1000.;
        if press
            && b.exclusive
            && b.mode == Mode::Tap
            && s.last_release.is_some_and(|last| now - last <= double)
        {
            s.pending = None;
        }
        if press && b.mode == Mode::Toggle {
            s.toggle = !s.toggle;
        }
        if press && b.mode == Mode::Sequence {
            s.sequence = Some(now);
        }
        if release && now - s.start < hold {
            s.taps.push_back(now);
            let window = self.config.number("window_ms", 750.) as f64 / 1000.;
            while s.taps.front().is_some_and(|t| now - t > window) {
                s.taps.pop_front();
            }
            match b.mode {
                Mode::Tap if b.exclusive => {
                    if s.last_release.is_some_and(|last| now - last <= double) {
                        s.pending = None;
                        s.last_release = None;
                    } else {
                        s.pending = Some(now + double);
                        s.last_release = Some(now);
                    }
                }
                Mode::Tap => s.pulse_until = now + pulse,
                Mode::Double => {
                    let window = b
                        .params
                        .first()
                        .copied()
                        .unwrap_or(self.config.number("double_ms", 250.))
                        as f64
                        / 1000.;
                    if s.last_release.is_some_and(|last| now - last <= window) {
                        s.pulse_until = now + pulse;
                        s.last_release = None;
                    } else {
                        s.last_release = Some(now);
                    }
                }
                Mode::PhysicalRepeat
                    if s.taps.len() >= self.config.number("repeat_count", 2.) as usize =>
                {
                    s.pulse_until = now + pulse;
                }
                _ => {}
            }
        }
        if b.exclusive && down && now - s.start >= hold {
            s.pending = None;
        }
        if s.pending.is_some_and(|at| now >= at) {
            s.pulse_until = now + pulse;
            s.pending = None;
        }
        let age = (now - s.start).max(0.);
        let value = match b.mode {
            Mode::Direct => down,
            Mode::Hold => down && age >= hold,
            Mode::Repeat => {
                let rate = b
                    .params
                    .first()
                    .copied()
                    .unwrap_or(self.config.number("repeat_hz", 8.))
                    .clamp(1., 30.) as f64;
                let duty = b
                    .params
                    .get(1)
                    .copied()
                    .unwrap_or(self.config.number("duty", 0.5))
                    .clamp(0.01, 0.99) as f64;
                down && (age * rate).fract() < duty
            }
            Mode::Toggle => s.toggle,
            _ => now < s.pulse_until,
        };
        s.down = down;
        if b.mode == Mode::Ramp {
            return if down {
                (age as f32 / (b.params.first().copied().unwrap_or(180.) / 1000.).max(dt)).min(1.)
            } else {
                0.
            };
        }
        u8::from(value) as f32
    }

    fn merge_mouse(&mut self, input: &Input, now: f64, dt: f32, raw: bool, out: &mut Report) {
        let route = if raw {
            false
        } else {
            self.route_ls ^ (self.profile == 2 && input.keys[2])
        };
        if route != self.mouse_route {
            self.mouse = [0.; 2];
            self.displacement = [0.; 2];
            self.mouse_route = route;
        }
        if input.keys[self.config.key("reset_key", DEFAULT_RESET_KEY)] {
            self.displacement = [0.; 2];
            self.mouse = [0.; 2];
        }
        if self.config.text("mouse_route") == "off" && !raw {
            return;
        }
        let prefix = if route { "mouse_ls" } else { "mouse_rs" };
        let sign = if self.config.number(&format!("{prefix}_invert"), 1.) != 0. {
            -1.
        } else {
            1.
        };
        let deltas = [
            input.mouse[0] * self.config.number(&format!("{prefix}_x"), 1.),
            input.mouse[1] * sign * self.config.number(&format!("{prefix}_y"), 1.),
        ];
        if deltas.iter().any(|d| d.abs() > 0.) {
            self.mouse_activity = now;
        }
        let mut target = [0.; 2];
        if route && self.config.text("mouse_ls_mode") == "displacement" {
            let counts = self
                .config
                .number("mouse_displacement_counts", 400.)
                .max(1.);
            for a in 0..2 {
                self.displacement[a] += deltas[a] / counts;
                if deltas == [0.; 2] && self.config.number("mouse_center_ms", 250.) > 0. {
                    self.displacement[a] = smooth(
                        self.displacement[a],
                        0.,
                        dt,
                        self.config.number("mouse_center_ms", 250.),
                    );
                }
            }
            clamp_radial(&mut self.displacement);
            target = self.displacement;
        } else {
            let full = self.config.number("mouse_full_rate", 1200.).max(1.);
            for a in 0..2 {
                target[a] = deltas[a] / dt.max(0.0001) / full;
            }
        }
        let len = target[0].hypot(target[1]);
        if len > 0. {
            let curve = self.config.number(&format!("{prefix}_curve"), 1.).max(0.1);
            let dz = self
                .config
                .number(&format!("{prefix}_deadzone"), 0.2)
                .clamp(0., 0.9);
            let max = self.config.number(&format!("{prefix}_max"), 1.);
            let precision = if input.keys[self.config.key("precision_key", DEFAULT_PRECISION_KEY)] {
                self.config.number("precision", 0.4)
            } else {
                1.
            };
            let magnitude = (dz + (1. - dz) * len.min(1.).powf(curve))
                * max
                * precision
                * self.config.magnitudes[if raw { 7 } else { self.profile }];
            target[0] *= magnitude / len;
            target[1] *= magnitude / len;
        }
        let stick = if route { 0 } else { 1 };
        let fast = crate::fast_input();
        for a in 0..2 {
            let moving = target[a] != 0.;
            let configured = if !moving {
                self.config.number("mouse_return_ms", 65.)
            } else {
                self.config.number("mouse_smooth_ms", 25.)
            };
            let ms = effective_mouse_ms(configured, moving, fast);
            self.mouse[a] = smooth(self.mouse[a], target[a], dt, ms);
            let digital = out.axes[stick * 2 + a];
            out.axes[stick * 2 + a] = match self.config.text("mouse_merge") {
                "add" => digital + self.mouse[a],
                "recent" => {
                    if self.mouse_activity > self.digital_activity[stick] {
                        self.mouse[a]
                    } else {
                        digital
                    }
                }
                _ => {
                    if digital.abs() > 0.001 {
                        digital
                    } else {
                        self.mouse[a]
                    }
                }
            };
        }
    }
}

fn effective_mouse_ms(configured: f32, moving: bool, fast: bool) -> f32 {
    if !fast {
        return configured;
    }
    if moving {
        if (configured - 25.).abs() < 0.01 { 8. } else { configured }
    } else if (configured - 65.).abs() < 0.01 {
        15.
    } else {
        configured
    }
}

#[cfg(test)]
#[test]
fn latency_mapper_fast_input_trims_default_smoothing_only() {
    // Unset (`fast == false`) preserves exact configured values.
    assert_eq!(effective_mouse_ms(25., true, false), 25.);
    assert_eq!(effective_mouse_ms(65., false, false), 65.);
    // `VICTORY_INPUT_FAST=1` trims only stock defaults (25 / 65 ms) to crisp 8 / 15 ms.
    assert_eq!(effective_mouse_ms(25., true, true), 8.);
    assert_eq!(effective_mouse_ms(65., false, true), 15.);
    // Explicit user overrides in F4 / mapper-controls.ini are always respected.
    assert_eq!(effective_mouse_ms(0., true, true), 0.);
    assert_eq!(effective_mouse_ms(40., false, true), 40.);
}

#[cfg(test)]
mod tests;
