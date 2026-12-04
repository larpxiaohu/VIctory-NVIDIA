use super::*;
use config::{
    DEFAULTS, DEFAULT_HOTKEYS, PROFILES, append_binding, format_binding, is_system_reserved, key,
    key_name, list_profile_bindings, put_section_value, replace_binding_line, section_value,
};

#[derive(Default)]
struct MockBackend {
    reports: Vec<Report>,
}

impl MockBackend {
    fn send(&mut self, r: Report) {
        assert!(
            r.axes
                .iter()
                .all(|v| v.is_finite() && (-1. ..=1.).contains(v))
        );
        assert!(
            r.values
                .iter()
                .all(|v| v.is_finite() && (0. ..=1.).contains(v))
        );
        assert!(r.axes[0].hypot(r.axes[1]) <= 1.00001);
        assert!(r.axes[2].hypot(r.axes[3]) <= 1.00001);
        self.reports.push(r);
    }
}

struct Sim {
    m: Mapper,
    input: Input,
    now: f64,
    dt: f64,
    backend: MockBackend,
}

impl Sim {
    fn new(text: &str, dt: f64) -> Self {
        let mut s = Self {
            m: Mapper::new(Config::parse(text).unwrap()),
            input: Input::default(),
            now: 0.,
            dt,
            backend: MockBackend::default(),
        };
        s.tick();
        s.press("F11");
        s.release("F11");
        assert!(s.m.capture);
        s
    }

    fn tick(&mut self) -> Report {
        self.now += self.dt;
        let r = self.m.step(self.now, &self.input);
        self.input.mouse = [0.; 2];
        self.input.wheel = 0;
        self.backend.send(r);
        r
    }

    fn wait(&mut self, seconds: f64) -> Report {
        let end = self.now + seconds;
        let mut r = Report::default();
        while self.now < end {
            r = self.tick();
        }
        r
    }

    fn press(&mut self, k: &str) -> Report {
        self.input.keys[key(k).unwrap()] = true;
        self.tick()
    }

    fn release(&mut self, k: &str) -> Report {
        self.input.keys[key(k).unwrap()] = false;
        self.tick()
    }

    fn profile(&mut self, n: usize) {
        let hk = key_name(DEFAULT_HOTKEYS[n]);
        self.press(&hk);
        self.release(&hk);
    }
}

fn near(a: f32, b: f32, tolerance: f32) {
    assert!((a - b).abs() <= tolerance, "{a} != {b}");
}

#[test]
fn mode_selection_only_matches_mapper() {
    assert!(selected(Some("mapper")));
    assert!(!selected(None));
    assert!(!selected(Some("")));
    assert!(!selected(Some("1")));
    assert!(!selected(Some("foxhound")));
    assert!(!selected(Some("MAPPER")));
}

#[test]
fn system_reserved_f1_to_f4_never_clash_or_switch_profiles() {
    let c = Config::defaults();
    assert!(c.warnings().is_empty(), "warnings: {}", c.warnings());
    for hk in c.effective_hotkeys() {
        assert!(!is_system_reserved(hk), "hotkey {} is reserved", key_name(hk));
    }
    // Even if an imported legacy v2 INI lists hotkey=F1..F4, effective_hotkeys
    // protects F1-F4 and warnings() flags the clash.
    let legacy = DEFAULTS
        .replace("hotkey=F5", "hotkey=F1")
        .replace("hotkey=F6", "hotkey=F2")
        .replace("hotkey=F7", "hotkey=F3")
        .replace("hotkey=F8", "hotkey=F4");
    let parsed = Config::parse(&legacy).unwrap();
    assert!(!parsed.warnings().is_empty());
    assert_eq!(parsed.effective_hotkey(0), key("F5").unwrap());
    assert_eq!(parsed.effective_hotkey(1), key("F6").unwrap());
    assert_eq!(parsed.effective_hotkey(2), key("F7").unwrap());
    assert_eq!(parsed.effective_hotkey(3), key("F8").unwrap());

    let mut s = Sim::new(&legacy, 0.004);
    assert_eq!(s.m.profile, 0);
    // Pressing F1, F2, F3, F4 must NOT change profile or emit gameplay output.
    for fk in ["F1", "F2", "F3", "F4"] {
        let r = s.press(fk);
        assert_eq!(r.profile, 0, "{fk} changed profile");
        assert_eq!(r.values, [0.; 24], "{fk} leaked output");
        s.release(fk);
    }
    // Non-clashing F6 switches to Ground cleanly.
    s.press("F6");
    s.release("F6");
    assert_eq!(s.m.profile, 1);
}

#[test]
fn bindings_parse_format_edit_and_atomic_save_with_backup() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mapper-controls.ini");
    storage::ensure(&path).unwrap();
    let original = std::fs::read_to_string(&path).unwrap();
    assert_eq!(original, DEFAULTS);

    // Every default binding round-trips through format_binding + parse.
    for profile in 0..PROFILES.len() {
        let lines = list_profile_bindings(&original, profile);
        assert!(!lines.is_empty(), "profile {} empty", PROFILES[profile]);
        for line in &lines {
            let formatted = format_binding(&line.binding);
            let (l, r) = formatted.split_once('=').unwrap();
            let reparsed = config::parse_binding_line(profile, l, r).unwrap();
            assert_eq!(reparsed, line.binding, "round-trip mismatch for {formatted}");
        }
    }

    // Modify setting, profile magnitude, append binding, replace binding, remove binding.
    let mut text = put_section_value(&original, "settings", "mouse_rs_curve", "1.5");
    text = put_section_value(&text, "Ground", "magnitude", "0.75");
    text = append_binding(&text, 0, "LShift+U=Y;tap!;200");
    let cfg = Config::parse(&text).unwrap();
    assert_eq!(cfg.number("mouse_rs_curve", 1.0), 1.5);
    assert_eq!(cfg.magnitudes[1], 0.75);
    assert_eq!(section_value(&text, "settings", "mouse_rs_curve"), Some("1.5"));

    let base_lines = list_profile_bindings(&text, 0);
    let added = base_lines.last().unwrap();
    assert_eq!(added.binding.mode, Mode::Tap);
    assert!(added.binding.exclusive);
    assert_eq!(added.binding.params, vec![200.0]);

    let replaced = replace_binding_line(&text, added.line_index, Some("O>N=B;direct"));
    let cfg2 = Config::parse(&replaced).unwrap();
    assert!(cfg2.bindings.iter().any(|b| b.ordered && b.source == vec![b'O' as usize, b'N' as usize]));

    storage::save_atomic(&path, &replaced).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), replaced);
    assert_eq!(
        std::fs::read_to_string(path.with_extension("ini.bak")).unwrap(),
        original
    );

    // Remove the line and re-save.
    let removed = replace_binding_line(&replaced, added.line_index, None);
    Config::parse(&removed).unwrap();
    storage::save_atomic(&path, &removed).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), removed);
    assert_eq!(
        std::fs::read_to_string(path.with_extension("ini.bak")).unwrap(),
        replaced
    );
}

#[test]
fn invalid_configs_are_rejected_cleanly() {
    assert!(Config::parse("[Base]\nW=LY+;direct\n").is_err()); // missing version=2
    assert!(Config::parse("version=1\n[Base]\nW=LY+;direct\n").is_err());
    assert!(Config::parse("version=2\n[settings]\nunknown_opt=1\n").is_err());
    assert!(Config::parse("version=2\n[Base]\nJ=A;sequence\n").is_err()); // needs 2 outputs
    assert!(Config::parse("version=2\n[Base]\nW=LY+;repeat;99;0.5\n").is_err()); // >30 Hz
    assert!(Config::parse("version=2\n[Ground]\ninherit=UI\n").is_err()); // forward inherit
    assert!(Config::parse("version=2\n[settings]\nrate_curve=5:0.3,3:0.4\n").is_err());
}

#[test]
fn key_name_round_trips_all_special_and_numpad_keys() {
    for name in [
        "A", "Z", "0", "9", "F1", "F12", "F24", "LMB", "RMB", "MMB", "Mouse4", "Mouse5",
        "Backspace", "Tab", "Enter", "Pause", "CapsLock", "Esc", "Space", "PageUp", "PageDown",
        "End", "Home", "Left", "Up", "Right", "Down", "Insert", "Delete", "LShift", "RShift",
        "LCtrl", "RCtrl", "LAlt", "RAlt", "Num0", "Num1", "Num2", "Num3", "Num4", "Num5", "Num6",
        "Num7", "Num8", "Num9", "NumDecimal", "NumPlus", "NumMinus", "NumMultiply", "NumDivide",
        "NumEnter", "WheelUp", "WheelDown",
    ] {
        let code = key(name).unwrap_or_else(|| panic!("missing key {name}"));
        assert_eq!(key_name(code), name, "round-trip failed for {name}");
    }
}

#[test]
fn modifier_chord_has_its_own_tap_hold_and_repeat_clock() {
    let text = format!(
        "{DEFAULTS}\n[Base]\nLShift+U=A;tap\nLShift+O=B;hold;180\nLShift+N=Y;physical_repeat\n"
    );
    let mut s = Sim::new(&text, 0.004);
    s.press("LShift");
    s.wait(2.);
    s.press("U");
    s.wait(0.03);
    assert_eq!(s.release("U").values[2], 1.);
    s.wait(0.1);
    assert_eq!(s.press("O").values[3], 0.);
    assert_eq!(s.wait(0.1).values[3], 0.);
    assert_eq!(s.wait(0.1).values[3], 1.);
    s.release("O");
    s.press("N");
    s.wait(0.03);
    assert_eq!(s.release("N").values[5], 0.);
    s.wait(0.1);
    s.press("N");
    s.wait(0.03);
    assert_eq!(s.release("N").values[5], 1.);
    assert_eq!(s.tick().values[12], 1.);
}

#[test]
fn mapping_tables_and_output_boundary() {
    let c = Config::defaults();
    assert!(c.warnings().is_empty());
    let mut s = Sim::new(DEFAULTS, 0.004);
    for (k, out) in [
        ("Space", 2),
        ("LCtrl", 3),
        ("R", 4),
        ("X", 4),
        ("F", 5),
        ("E", 5),
        ("Tab", 10),
        ("Q", 11),
        ("LShift", 12),
        ("MMB", 13),
        ("M", 1),
        ("Pause", 0),
    ] {
        assert_eq!(s.press(k).values[out], 1., "{k}");
        assert_eq!(s.wait(2.).values[out], 1., "long hold {k}");
        assert_eq!(s.release(k).values[out], 0.);
    }
    let r = Report {
        axes: [-1., 1., -0.5, 0.5],
        ..Report::default()
    };
    assert_eq!(r.sticks_i16(), [-32768, 32767, -16384, 16384]);
    assert_eq!(r.triggers_u8(), [0, 0]);
}

#[test]
fn aliases_triggers_and_simultaneous_stick_clicks() {
    let mut s = Sim::new(DEFAULTS, 0.004);
    s.press("R");
    s.press("X");
    assert_eq!(s.release("R").values[4], 1.);
    assert_eq!(s.release("X").values[4], 0.);
    s.press("LMB");
    let r = s.press("RMB");
    assert_eq!([r.values[14], r.values[15]], [1., 1.]);
    assert_eq!(s.release("LMB").values[14], 1.);
    let r = s.press("MMB");
    assert_eq!([r.values[14], r.values[13]], [1., 1.]);
    s.release("RMB");
    s.release("MMB");
    let r = s.press("CapsLock");
    assert_eq!([r.values[12], r.values[13]], [1., 1.]);
    assert_eq!(s.wait(3.).values[12], 1.);
    assert_eq!(s.release("CapsLock").values[12], 0.);
}

#[test]
fn radial_literal_and_symmetric_tap_rates() {
    for mode in ["radial", "literal"] {
        for (primary, secondary, xsign, ysign) in [
            ("W", "D", 1., 1.),
            ("W", "A", -1., 1.),
            ("S", "D", 1., -1.),
            ("S", "A", -1., -1.),
        ] {
            for hz in [1., 3., 5., 7.] {
                let text = DEFAULTS.replace("output_mode=radial", &format!("output_mode={mode}"));
                let mut s = Sim::new(&text, 0.004);
                s.press(primary);
                s.wait(0.4);
                let mut r = Report::default();
                for _ in 0..10 {
                    s.press(secondary);
                    s.wait(0.04);
                    s.release(secondary);
                    r = s.wait(0.08);
                    s.wait((1. / hz - 0.132f64).max(0.));
                }
                let share = r.axes[0].abs() / (r.axes[0].abs() + r.axes[1].abs());
                near(share, s.m.config.share(hz as f32), 0.05);
                assert_eq!(r.axes[0].signum(), xsign);
                assert_eq!(r.axes[1].signum(), ysign);
            }
        }
    }
}

#[test]
fn directional_transitions_opposites_decay_and_precision() {
    let mut s = Sim::new(DEFAULTS, 0.004);
    s.press("W");
    near(s.wait(0.3).axes[1], 1., 0.01);
    s.press("D");
    let r = s.wait(0.04);
    assert!(r.axes[0] < 0.4);
    s.wait(0.4);
    let r = s.tick();
    near(r.axes[0], 0.7071, 0.02);
    s.release("W");
    near(s.wait(0.4).axes[0], 1., 0.02);
    s.press("A");
    let r = s.wait(0.5);
    near(r.axes[0], 0., 0.01);
    s.release("A");
    s.press("RAlt");
    near(s.wait(0.5).axes[0], 0.4, 0.01);
    s.release("RAlt");
    s.release("D");
    assert_eq!(s.wait(0.6).axes, [0.; 4]);
}

#[test]
fn repeats_double_exclusive_and_ordered_sequences() {
    let text = format!("{DEFAULTS}\n[Base]\nB=A;tap!\nB=B;hold!\nB=Y;double!\nY=X;repeat;8;0.5\n");
    let mut s = Sim::new(&text, 0.004);
    s.press("B");
    s.wait(0.04);
    s.release("B");
    s.wait(0.06);
    s.press("B");
    s.wait(0.04);
    assert_eq!(s.release("B").values[5], 1.);
    s.wait(0.3);
    assert!(s.backend.reports.iter().all(|r| r.values[2] == 0.));
    s.press("B");
    assert_eq!(s.wait(0.3).values[3], 1.);
    s.release("B");
    s.press("Y");
    s.wait(0.5);
    s.release("Y");
    let mut edges = 0;
    let mut was = false;
    for r in &s.backend.reports {
        let down = r.values[4] > 0.;
        if down && !was {
            edges += 1;
        }
        was = down;
    }
    assert!(edges >= 3);
    s.press("J");
    s.release("J");
    let r = s.wait(0.3);
    assert_eq!(r.values[9], 1.);
    assert_eq!(r.values[11], 0.);
    let r = s.wait(0.06);
    assert_eq!(r.values[9], 1.);
    assert_eq!(r.values[11], 1.);
    assert_eq!(s.wait(0.12).values[9], 0.);
}

#[test]
fn numpad_profiles_raw_and_profile_held_keys() {
    let mut s = Sim::new(DEFAULTS, 0.004);
    s.profile(2);
    s.press("Num9");
    let r = s.wait(0.4);
    near(r.axes[0], 0.7071, 0.01);
    near(r.axes[1], 0.7071, 0.01);
    s.release("Num9");
    s.press("NumEnter");
    assert_eq!(s.tick().values[2], 0.);
    s.release("NumEnter");
    assert_ne!(key("Num8"), key("8"));
    assert_ne!(key("Num8"), key("Up"));
    s.press("W");
    s.profile(1);
    assert_eq!(s.wait(0.3).values[15], 0.);
    s.release("W");
    assert_eq!(s.press("W").values[15], 1.);
    s.press("LAlt");
    let r = s.wait(0.4);
    assert_eq!(r.values[15], 0.);
    near(r.axes[1], 1., 0.01);
    s.release("W");
    s.release("LAlt");
    s.press("RCtrl");
    s.press("Space");
    assert_eq!(s.tick().values[2], 1.);
    s.release("Space");
    s.release("RCtrl");
    for profile in 0..7 {
        s.profile(profile);
        assert_eq!(s.m.profile, profile, "{}", PROFILES[profile]);
    }
}

#[test]
fn aircraft_routing_merge_and_alternate() {
    let mut s = Sim::new(DEFAULTS, 0.004);
    s.profile(2);
    s.input.mouse = [20., -10.];
    let r = s.tick();
    assert!(r.axes[2] > 0.);
    assert_eq!(r.axes[0], 0.);
    s.press("RMB");
    s.input.mouse = [20., -10.];
    let r = s.tick();
    assert!(r.axes[0] > 0.);
    assert_eq!(r.values[14], 0.);
    assert_eq!(r.axes[2], 0.);
    s.press("Num8");
    s.wait(0.3);
    s.input.mouse = [20., 0.];
    let r = s.tick();
    assert!(r.axes[0] > 0. && r.axes[1] > 0.);
    s.release("RMB");
    s.release("Num8");
    assert_eq!(s.wait(0.8).axes, [0.; 4]);
    // Non-clashing Aircraft Alternate toggle: PageDown
    s.press("PageDown");
    s.release("PageDown");
    assert_eq!(s.press("W").values[15], 1.);
    s.press("LAlt");
    let r = s.wait(0.3);
    assert_eq!(r.values[15], 0.);
    assert!(r.axes[1] > 0.9);
}

#[test]
fn panic_focus_reconnect_and_wheel_queue() {
    let mut s = Sim::new(DEFAULTS, 0.004);
    s.press("W");
    s.wait(0.3);
    s.press("F12");
    assert_eq!(s.tick().axes, [0.; 4]);
    assert!(!s.m.capture);
    s.release("F12");
    s.press("F11");
    s.release("F11");
    assert_eq!(s.wait(0.3).axes, [0.; 4]);
    s.release("W");
    s.press("W");
    assert!(s.wait(0.3).axes[1] > 0.9);
    s.input.focused = false;
    assert_eq!(s.tick().axes, [0.; 4]);
    s.input.focused = true;
    assert_eq!(s.wait(0.3).axes, [0.; 4]);
    s.release("W");
    s.input.connected = false;
    s.tick();
    s.input.connected = true;
    s.tick();
    s.profile(6);
    s.input.wheel = 3;
    s.tick();
    s.wait(0.8);
    let mut edges = 0;
    let mut was = false;
    for r in &s.backend.reports {
        let down = r.values[6] > 0.;
        if down && !was {
            edges += 1;
        }
        was = down;
    }
    assert_eq!(edges, 3);
}

#[test]
fn document_profile_overrides_and_raw_table() {
    let tables: [&[(&str, usize)]; 7] = [
        &[("P", 6), ("Z", 7), ("T", 8), ("G", 9), ("Esc", 0), ("C", 13)],
        &[("W", 15), ("S", 14), ("LMB", 11), ("G", 12), ("H", 3), ("Right", 9)],
        &[
            ("R", 15),
            ("NumPlus", 15),
            ("V", 14),
            ("NumMinus", 14),
            ("Q", 4),
            ("Num0", 4),
            ("E", 3),
            ("NumDecimal", 3),
            ("LMB", 11),
            ("G", 12),
            ("Space", 2),
            ("F", 5),
            ("Tab", 10),
        ],
        &[
            ("W", 15),
            ("S", 14),
            ("LMB", 11),
            ("LShift", 2),
            ("Space", 3),
            ("G", 12),
            ("Insert", 12),
        ],
        &[("E", 11), ("F", 5), ("Space", 2), ("LShift", 12)],
        &[("Q", 14), ("E", 15), ("LMB", 11), ("RMB", 14), ("F", 5)],
        &[
            ("W", 6),
            ("A", 8),
            ("S", 7),
            ("D", 9),
            ("Enter", 2),
            ("Space", 2),
            ("LMB", 2),
            ("Esc", 3),
            ("Backspace", 3),
            ("RMB", 3),
            ("Tab", 11),
            ("Q", 10),
            ("Pause", 0),
        ],
    ];
    for (profile, table) in tables.into_iter().enumerate() {
        let mut s = Sim::new(DEFAULTS, 0.004);
        s.profile(profile);
        for &(key_tok, out) in table {
            let r = s.press(key_tok);
            assert_eq!(r.values[out], 1., "{} {key_tok}", PROFILES[profile]);
            assert_eq!(
                r.values[..16].iter().filter(|v| **v > 0.).count(),
                1,
                "overridden alias leaked: {} {key_tok}",
                PROFILES[profile]
            );
            assert_eq!(s.release(key_tok).values[..16], [0.; 16]);
        }
        s.press("RCtrl");
        for (key_tok, out) in [
            ("Space", 2),
            ("B", 3),
            ("X", 4),
            ("Y", 5),
            ("Q", 10),
            ("E", 11),
            ("LShift", 12),
            ("C", 13),
            ("LMB", 15),
            ("RMB", 14),
            ("M", 1),
            ("Esc", 0),
        ] {
            assert_eq!(s.press(key_tok).values[out], 1., "raw {key_tok}");
            assert_eq!(s.release(key_tok).values[out], 0.);
        }
    }
}

#[test]
fn trigger_rate_overrides_ramps_and_precision() {
    let text = DEFAULTS
        .replace("lt_mode=direct", "lt_mode=rate")
        .replace("rt_mode=direct", "rt_mode=rate")
        .replace("lt_full_hz=0", "lt_full_hz=3");
    let mut s = Sim::new(&text, 0.004);
    for _ in 0..8 {
        s.press("LMB");
        s.press("RMB");
        s.wait(0.03);
        s.release("LMB");
        s.release("RMB");
        s.wait(0.29);
    }
    let r = s.tick();
    near(r.values[14], 1., 0.06);
    near(r.values[15], 0.5, 0.06);
    assert_eq!(s.wait(0.5).values[14..16], [0.; 2]);
    let text = DEFAULTS
        .replace("lt_mode=direct", "lt_mode=precision")
        .replace("rt_mode=direct", "rt_mode=ramp")
        .replace("rt_attack_ms=0", "rt_attack_ms=100")
        .replace("rt_release_ms=0", "rt_release_ms=100");
    let mut s = Sim::new(&text, 0.004);
    s.press("RAlt");
    assert_eq!(s.press("RMB").values[14], 0.5);
    let r = s.press("LMB");
    assert!(r.values[15] > 0. && r.values[15] < 0.1);
    near(s.wait(0.1).values[15], 0.65, 0.05);
    s.release("LMB");
    assert!(s.tick().values[15] > 0.);
    assert_eq!(s.wait(1.).values[15], 0.);
}

#[test]
fn mouse_displacement_reset_and_recent_merge() {
    let text = DEFAULTS
        .replace("mouse_ls_mode=rate", "mouse_ls_mode=displacement")
        .replace("mouse_center_ms=250", "mouse_center_ms=0")
        .replace("mouse_smooth_ms=25", "mouse_smooth_ms=0");
    let mut s = Sim::new(&text, 0.004);
    s.profile(2);
    // Non-clashing Aircraft Mouse RS/LS Route toggle: End
    s.press("End");
    s.release("End");
    s.input.mouse = [200., 0.];
    assert!(s.tick().axes[0] > 0.5);
    assert!(s.wait(2.).axes[0] > 0.5);
    s.press("W");
    s.wait(0.3);
    let r = s.press("NumEnter");
    assert_eq!(r.axes[0], 0.);
    assert!(r.axes[1] > 0.9);
}

#[test]
fn numlock_physical_identity() {
    for numlock in [false, true] {
        let mut input = Input::default();
        input.keys[key("Num8").unwrap()] = true;
        input.keys[if numlock { 104 } else { 38 }] = true;
        input.normalize_keypad();
        assert!(input.keys[key("Num8").unwrap()]);
        assert!(!input.keys[38]);
        assert!(!input.keys[key("8").unwrap()]);
        input.keys[512 + 0x48] = true;
        input.keys[38] = true;
        input.normalize_keypad();
        assert!(input.keys[38]);
    }
    let mut input = Input::default();
    input.keys[key("NumEnter").unwrap()] = true;
    input.keys[13] = true;
    input.normalize_keypad();
    assert!(!input.keys[13]);
}

#[cfg(windows)]
#[test]
fn mapper_menu_screens_fit_and_edit_and_save() {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        VK_DOWN, VK_ESCAPE, VK_RETURN, VK_RIGHT,
    };

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mapper-controls.ini");
    std::fs::write(&path, DEFAULTS).unwrap();
    let mut menu = menu_ui::MapperMenu::from_text_for_test(path.clone(), DEFAULTS.to_owned());

    let check_lines = |lines: &[String]| {
        assert_eq!(lines.len(), menu_ui::LINES);
        for line in lines {
            assert!(line.len() <= menu_ui::COLUMNS, "line too long: {line}");
            assert_eq!(menu_ui::sanitize(line), *line, "unsanitized chars in {line}");
        }
    };

    // Check Hub
    check_lines(&menu.lines());

    // Open Profile Bindings (row 2), cycle profile, adjust magnitude, open EditBinding, save, back.
    menu.on_key(VK_DOWN);
    menu.on_key(VK_DOWN);
    menu.on_key(VK_RETURN);
    check_lines(&menu.lines());
    menu.on_key(VK_RIGHT); // Ground
    check_lines(&menu.lines());
    menu.on_key(VK_DOWN); // magnitude
    menu.on_key(VK_RIGHT);
    check_lines(&menu.lines());
    menu.on_key(VK_DOWN); // Add new binding
    menu.on_key(VK_RETURN);
    check_lines(&menu.lines());
    menu.on_key(VK_ESCAPE); // back to bindings
    menu.on_key(VK_ESCAPE); // back to hub

    // Open Mouse Settings (row 3), adjust route, verify saved to disk
    menu.on_key(VK_DOWN);
    menu.on_key(VK_RETURN);
    check_lines(&menu.lines());
    menu.on_key(VK_RIGHT); // mouse_route RS -> LS
    let saved = std::fs::read_to_string(&path).unwrap();
    assert!(saved.contains("mouse_route=LS"), "{saved}");
    assert!(path.with_extension("ini.bak").exists());
    menu.on_key(VK_ESCAPE);

    // Open Stick Settings (row 4), Trigger Settings (row 5), Hotkeys (row 6), Live Test (row 7)
    for _ in 0..4 {
        menu.on_key(VK_DOWN);
        menu.on_key(VK_RETURN);
        check_lines(&menu.lines());
        menu.on_key(VK_ESCAPE);
    }
    assert_eq!(menu.on_key(VK_ESCAPE), menu_ui::MenuAction::Close);
}
