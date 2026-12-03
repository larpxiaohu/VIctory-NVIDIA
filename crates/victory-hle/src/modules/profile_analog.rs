//! Digital sources driving sticks and triggers, measured against a monotonic clock.
use victory_gpu::foxhound::profiles::Layout;

#[derive(Default, Clone)]
struct History {
    down: bool,
    since: f32,
    released: Option<f32>,
    rate: Option<f32>,
}
impl History {
    fn update(&mut self, down: bool, now: f32, hold: f32, window: f32) {
        if down == self.down {
            return;
        }
        self.down = down;
        if down {
            self.since = now;
        } else if now - self.since < hold {
            self.rate = self.released.and_then(|last| {
                let ms = now - last;
                (ms > 0. && ms <= window).then(|| 1000. / ms)
            });
            self.released = Some(now);
        } else {
            self.rate = None;
            self.released = None;
        }
    }
    fn fading(&self, now: f32, half_life: f32, stale: f32) -> f32 {
        if self.down {
            return 1.;
        }
        self.released.map_or(0., |last| {
            let age = now - last;
            if age < stale {
                (-age / half_life).exp2()
            } else {
                0.
            }
        })
    }
}

#[derive(Default)]
pub(super) struct AnalogInput {
    history: [History; 10],
    axes: [f32; 4],
    triggers: [f32; 2],
    last: Option<f32>,
}
fn smooth(old: f32, new: f32, dt: f32, interval: f32) -> f32 {
    if interval <= 0. {
        new
    } else {
        old + (new - old) * (dt / interval).clamp(0., 1.)
    }
}
fn share(curve: &[(f32, f32)], rate: f32) -> f32 {
    let Some(&(mut x, mut y)) = curve.first() else {
        return 0.;
    };
    for &(next, target) in &curve[1..] {
        if rate <= next {
            return y + (target - y) * ((rate - x) / (next - x)).clamp(0., 1.);
        }
        (x, y) = (next, target);
    }
    y
}

impl AnalogInput {
    pub(super) fn apply(
        &mut self,
        values: &mut [f32; 24],
        layout: &Layout,
        raw: bool,
        precision: bool,
        now: f32,
    ) {
        let cfg = &layout.analog;
        // A first report has no earlier sample against which to smooth.
        let dt = self
            .last
            .replace(now)
            .map_or(f32::INFINITY, |last| (now - last).max(0.));
        for (index, h) in self.history.iter_mut().enumerate() {
            h.update(values[14 + index] > 0., now, cfg.hold, cfg.window);
        }
        for (index, t) in layout.triggers.iter().enumerate() {
            let h = &self.history[index];
            let source = values[14 + index];
            let target = match if raw { "direct" } else { &t.mode } {
                "tap" => source * t.pressure,
                "precision" if precision => source * t.pressure,
                "rate" if !h.down || now - h.since < cfg.hold => {
                    (h.rate.unwrap_or(cfg.seed) / t.full_hz).min(1.)
                        * h.fading(now, cfg.half_life, cfg.stale)
                }
                _ => source,
            };
            let ms = if target > self.triggers[index] {
                t.attack
            } else {
                t.release
            };
            self.triggers[index] =
                smooth(self.triggers[index], target, dt, if raw { 0. } else { ms });
            values[14 + index] = self.triggers[index];
        }
        for stick in 0..2 {
            let at = 16 + 4 * stick;
            let hist = &self.history[2 + 4 * stick..6 + 4 * stick];
            let held = hist.iter().any(|h| h.down);
            let sustained = hist.iter().any(|h| h.down && now - h.since >= cfg.hold);
            let responsive = !cfg.partial && hist.iter().any(|h| h.down && h.rate.is_none());
            let mut weights = [0.; 4];
            for (i, h) in hist.iter().enumerate() {
                if raw || (h.down && (now - h.since >= cfg.hold || (!sustained && responsive))) {
                    weights[i] = values[at + i];
                } else {
                    let p = if h.released.is_some() {
                        share(&cfg.response, h.rate.unwrap_or(cfg.seed))
                    } else {
                        cfg.provisional
                    };
                    weights[i] = p / (1. - p) * h.fading(now, cfg.half_life, cfg.stale);
                }
            }
            for (a, b) in [(0, 1), (2, 3)] {
                match (hist[a].down, hist[b].down) {
                    (true, true) if cfg.opposites == "cancel" => {
                        weights[a] = 0.;
                        weights[b] = 0.;
                    }
                    (true, true) => {
                        let keep_a = if cfg.opposites == "first" {
                            hist[a].since <= hist[b].since
                        } else {
                            hist[a].since >= hist[b].since
                        };
                        weights[if keep_a { b } else { a }] = 0.;
                    }
                    (true, false) => weights[b] = 0.,
                    (false, true) => weights[a] = 0.,
                    _ => {}
                }
            }
            let x = weights[3] - weights[2];
            let y = weights[0] - weights[1];
            let length = x.hypot(y);
            let norm = match cfg.output.as_str() {
                "literal" => (x.abs() + y.abs()).max(1.),
                "radial" if held && (sustained || responsive || raw) => length.max(f32::EPSILON),
                _ => length.max(1.),
            };
            let strength = if !raw && !sustained && !responsive {
                cfg.tap
            } else {
                1.
            };
            for (i, v) in [x, y].into_iter().enumerate() {
                let target = v * strength / norm;
                let axis = &mut self.axes[2 * stick + i];
                let ms = if target.abs() > axis.abs() {
                    cfg.attack
                } else {
                    cfg.release
                };
                *axis = if raw || (!held && length == 0.) {
                    target
                } else {
                    smooth(*axis, target, dt, ms)
                };
            }
            let x = self.axes[2 * stick];
            let y = self.axes[2 * stick + 1];
            values[at] = y.max(0.);
            values[at + 1] = (-y).max(0.);
            values[at + 2] = (-x).max(0.);
            values[at + 3] = x.max(0.);
        }
    }
}
