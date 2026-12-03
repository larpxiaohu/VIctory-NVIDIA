use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y, fox,
};
use fox::profiles::{Kind, Layout, Rule};
use std::time::Instant;

#[path = "profile_analog.rs"]
mod analog;

#[derive(Default, Clone)]
struct Gesture {
    down: bool,
    pressed: f32,
    last_tap: Option<f32>,
    pending_tap: Option<f32>,
    pulse_until: f32,
    latched: bool,
    sequence: Option<f32>,
}

impl Gesture {
    fn sample(&mut self, rule: &Rule, down: bool, now: f32, pulse: f32) -> (u32, f32) {
        let press = down && !self.down;
        let release = !down && self.down;
        self.down = down;
        if press {
            self.pressed = now;
        }
        let elapsed = now - self.pressed;
        let [period, width, post] = rule.timing;
        let strength = match rule.kind {
            Kind::Direct => down as u8 as f32,
            Kind::Toggle => {
                if press {
                    self.latched = !self.latched;
                }
                self.latched as u8 as f32
            }
            Kind::Hold => (down && elapsed >= period) as u8 as f32,
            Kind::Ramp => {
                if down {
                    (elapsed / period.max(1.)).min(1.)
                } else {
                    0.
                }
            }
            Kind::Repeat => (down && ((elapsed * period / 1000.) % 1.) < width) as u8 as f32,
            Kind::Tap | Kind::Double | Kind::PhysicalRepeat => {
                if self.pending_tap.is_some_and(|due| now > due) {
                    self.pending_tap = None;
                    self.pulse_until = now + pulse;
                }
                if release && elapsed <= period {
                    let second = self.last_tap.is_some_and(|t| now - t <= period);
                    if let Some(delay) = rule.defer {
                        self.pending_tap = if self.pending_tap.is_some() {
                            None
                        } else {
                            Some(now + delay)
                        };
                    } else if rule.kind == Kind::Tap || second {
                        self.pulse_until = now + pulse;
                    }
                    self.last_tap = if second && rule.kind == Kind::Double {
                        None
                    } else {
                        Some(now)
                    };
                }
                (now < self.pulse_until) as u8 as f32
            }
            Kind::Sequence => {
                if press {
                    self.sequence = Some(now);
                }
                if let Some(age) = self.sequence.map(|t| now - t) {
                    if age < period + width + post {
                        let second = if (period..period + width).contains(&age) {
                            rule.second
                        } else {
                            0
                        };
                        return (rule.outputs | second, 1.);
                    }
                    self.sequence = None;
                }
                0.
            }
        };
        (rule.outputs, strength)
    }
}

pub(super) struct ProfileInput {
    pub(super) profile: fox::Profile,
    layout: std::sync::Arc<Layout>,
    blocked: [bool; 256],
    previous: [bool; 258],
    order: [u64; 258],
    sequence: u64,
    raw: bool,
    analog: analog::AnalogInput,
    gestures: Vec<Gesture>,
    suppressed: Vec<bool>,
    origin: Instant,
    wheel_delta: i32,
    wheel_pulse: Option<(Instant, usize)>,
}

impl ProfileInput {
    pub(super) fn new(
        profile: fox::Profile,
        layout: std::sync::Arc<Layout>,
        held: [bool; 256],
        now: Instant,
    ) -> Self {
        let n = layout.rules.len().max(layout.raw.len());
        Self {
            profile,
            layout,
            blocked: held,
            previous: [false; 258],
            order: [0; 258],
            sequence: 0,
            raw: false,
            analog: Default::default(),
            gestures: vec![Gesture::default(); n],
            suppressed: vec![false; n],
            origin: now,
            wheel_delta: 0,
            wheel_pulse: None,
        }
    }

    pub(super) fn matches(&self, profile: fox::Profile, layout: &std::sync::Arc<Layout>) -> bool {
        self.profile == profile && std::sync::Arc::ptr_eq(&self.layout, layout)
    }

    pub(super) fn sample(
        &mut self,
        physical: &[bool; 256],
        stick: (f32, f32),
        now: Instant,
        wheel: i32,
    ) -> PadState {
        let mut held = [false; 258];
        for (i, down) in physical.iter().copied().enumerate() {
            self.blocked[i] &= down;
            held[i] = down && !self.blocked[i];
        }
        let raw = held[self.layout.raw_key];
        if raw != self.raw {
            self.raw = raw;
            self.analog = Default::default();
            self.gestures.fill(Gesture::default());
            self.wheel_delta = 0;
            self.wheel_pulse = None;
            for (i, &down) in physical.iter().enumerate() {
                if i != self.layout.raw_key && down && self.previous[i] {
                    self.blocked[i] = true;
                    held[i] = false;
                }
            }
        }
        let rules = if raw {
            &self.layout.raw
        } else {
            &self.layout.rules
        };
        self.wheel_delta = self.wheel_delta.saturating_add(wheel);
        let pulse = self.layout.pulse_ms;
        if self
            .wheel_pulse
            .is_some_and(|(t, _)| now.duration_since(t).as_secs_f32() * 1000. >= 2. * pulse)
        {
            self.wheel_pulse = None;
        }
        if self.wheel_pulse.is_none() && self.wheel_delta.unsigned_abs() >= 120 {
            let sign = self.wheel_delta.signum();
            self.wheel_delta -= 120 * sign;
            self.wheel_pulse = Some((now, if sign > 0 { 256 } else { 257 }));
        }
        if let Some((start, k)) = self.wheel_pulse {
            held[k] = now.duration_since(start).as_secs_f32() * 1000. < pulse;
        }
        self.sequence = self.sequence.wrapping_add(1);
        for (i, &down) in held.iter().enumerate() {
            if down && !self.previous[i] {
                self.order[i] = self.sequence;
            }
        }
        self.previous = held;
        self.suppressed.fill(false);
        let active = |rule: &Rule| {
            rule.source.iter().all(|k| held[*k as usize])
                && rule.modifier.is_none_or(|k| held[k as usize])
                && (!rule.ordered
                    || rule
                        .source
                        .windows(2)
                        .all(|pair| self.order[pair[0] as usize] < self.order[pair[1] as usize]))
        };
        for r in rules {
            if (r.modifier.is_none() && !r.consume) || !active(r) {
                continue;
            }
            for (i, other) in rules.iter().enumerate() {
                if (r.modifier.is_some() && other.modifier.is_none() && r.source == other.source)
                    || (r.consume
                        && r.source.len() > other.source.len()
                        && other.source.iter().all(|k| r.source.contains(k)))
                {
                    self.suppressed[i] = true;
                }
            }
        }
        let mut values = [0f32; 24];
        let ms = now.duration_since(self.origin).as_secs_f32() * 1000.;
        for (i, (r, g)) in rules.iter().zip(&mut self.gestures).enumerate() {
            if self.suppressed[i] {
                *g = Gesture::default();
                continue;
            }
            let (mut mask, value) = g.sample(r, active(r), ms, pulse);
            while mask != 0 {
                let idx = mask.trailing_zeros() as usize;
                values[idx] = values[idx].max(value);
                mask &= mask - 1;
            }
        }
        self.analog.apply(
            &mut values,
            &self.layout,
            raw,
            held[self.layout.precision_key],
            ms,
        );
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
        let buttons = bits
            .into_iter()
            .zip(values)
            .fold(0, |m, (bit, v)| if v > 0. { m | bit } else { m });
        let scale = self.layout.magnitude
            * if held[self.layout.precision_key] {
                self.layout.precision
            } else {
                1.
            };
        let axis = |x: f32, y: f32| {
            let norm = x.hypot(y).max(1.);
            (x * scale / norm, y * scale / norm)
        };
        let (left_x, left_y) = axis(values[19] - values[18], values[16] - values[17]);
        let dx = values[23] - values[22];
        let dy = values[20] - values[21];
        let (right_x, right_y) = axis(
            if dx != 0. { dx } else { stick.0 },
            if dy != 0. { dy } else { stick.1 },
        );
        PadState {
            buttons,
            left_trigger: values[14],
            right_trigger: values[15],
            left_x,
            left_y,
            right_x,
            right_y,
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn input(profile: fox::Profile, now: Instant, held: [bool; 256]) -> ProfileInput {
        let layout = profile
            .parse(fox::profiles::DEFAULTS)
            .unwrap()
            .layout
            .unwrap();
        ProfileInput::new(profile, layout, held, now)
    }

    #[test]
    fn foot_and_ground_controls_follow_the_mapping_table() {
        let at = Instant::now();
        let mut foot = input(fox::Profile::OnFoot, at, [false; 256]);
        let mut ground = input(fox::Profile::Driving, at, [false; 256]);
        let mut held = [false; 256];
        held[87] = true;
        held[1] = true;
        let walk = foot.sample(&held, (0., 0.), at, 0);
        assert_eq!((walk.left_y, walk.right_trigger, walk.buttons), (1., 1., 0));
        let drive = ground.sample(&held, (0., 0.), at, 0);
        assert_eq!(
            (drive.left_y, drive.right_trigger, drive.buttons),
            (0., 1., RIGHT_SHOULDER)
        );
        held[164] = true;
        let alt = ground.sample(&held, (0., 0.), at + Duration::from_millis(100), 0);
        assert_eq!((alt.left_y, alt.right_trigger), (1., 0.));
    }

    #[test]
    fn capture_rearms_and_sequence_times_are_independent_of_poll_rate() {
        let at = Instant::now();
        let mut held = [false; 256];
        held[32] = true;
        let mut mapper = input(fox::Profile::OnFoot, at, held);
        assert_eq!(mapper.sample(&held, (0., 0.), at, 0).buttons, 0);
        held[32] = false;
        mapper.sample(&held, (0., 0.), at, 0);
        held[32] = true;
        held[74] = true;
        for (ms, bits) in [
            (0, A | RIGHT),
            (350, A | RIGHT | RIGHT_SHOULDER),
            (405, A | RIGHT),
            (445, A),
        ] {
            assert_eq!(
                mapper
                    .sample(&held, (0., 0.), at + Duration::from_millis(ms), 0)
                    .buttons,
                bits
            );
            held[74] = false;
        }
    }
}
