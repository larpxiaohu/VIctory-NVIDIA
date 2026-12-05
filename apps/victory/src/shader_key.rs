//! `victory shader-key`: prints the deterministic 64-hex BLAKE3 shader
//! translation key (`shader_cache::translation()`) for the current build,
//! settings (`victory-settings.txt` / env), and host GPU in <50 ms without
//! launching the game.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Result;

#[derive(clap::Args, Clone, Debug, Default)]
pub(crate) struct Args {
    /// Path to `victory-settings.txt` to layer over launcher defaults. When
    /// given, stale non-path `VICTORY_*` variables in the parent shell are
    /// ignored (matching `scripts/play-foxhound.ps1` and `victory play`).
    #[arg(long)]
    pub(crate) settings: Option<PathBuf>,
    /// Use only the current process environment (skip launcher defaults and
    /// `victory-settings.txt`).
    #[arg(long)]
    pub(crate) env_only: bool,
    /// Leave the picture fixes (`VICTORY_BVH_MISS`, `VICTORY_NAN_SCRUB`,
    /// `VICTORY_BVH_MISS_SHADE`) unset, matching `play --no-picture-fixes`.
    #[arg(long)]
    pub(crate) no_picture_fixes: bool,
    /// Add or override a switch (`NAME=VALUE`; empty value unsets).
    #[arg(long = "set", value_name = "NAME=VALUE")]
    pub(crate) more: Vec<String>,
    /// Also probe `<cache_dir>/shaders/` against `known-shaders.bin` (read-only)
    /// and print `legacy_hits=<N>` on a second line for pre-stamp caches.
    #[arg(long)]
    pub(crate) probe_cache: bool,
    /// Print structured status (`key=`, `short=`, `status=`, `preloaded_file=`,
    /// `preloaded_count=`, `legacy_hits=`) instead of only the 64-hex hash.
    #[arg(long)]
    pub(crate) status: bool,
}

fn parse_settings_text(text: &str) -> Vec<(String, String)> {
    crate::play::parse_menu(text)
}

fn default_settings_file() -> Option<PathBuf> {
    let cwd = PathBuf::from("victory-settings.txt");
    if cwd.is_file() {
        return Some(cwd);
    }
    if let Ok(home) = crate::play::home() {
        let p = home.join("victory-settings.txt");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Pure resolution of the `VICTORY_*` environment variables for `shader-key`,
/// mirroring `scripts/play-foxhound.ps1` and `apps/victory/src/play.rs`.
/// Returns `(vars_to_set, vars_to_remove, explicit_amd_override)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_env(
    defaults: &[(&str, &str)],
    picture_fixes: &[&str],
    kept: &[&str],
    no_picture_fixes: bool,
    menu: &[(String, String)],
    sets: &[String],
    process_env: &[(String, String)],
    explicit_settings_file: bool,
    env_only: bool,
) -> (BTreeMap<String, String>, Vec<String>, bool) {
    if env_only {
        let mut map: BTreeMap<String, String> = process_env.iter().cloned().collect();
        let mut to_remove = Vec::new();
        for item in sets {
            if let Some((k, v)) = item.split_once('=') {
                let (k, v) = (k.trim(), v.trim());
                if k.is_empty() {
                    continue;
                }
                if v.is_empty() {
                    map.remove(k);
                    to_remove.push(k.to_owned());
                } else {
                    map.insert(k.to_owned(), v.to_owned());
                }
            }
        }
        return (map, to_remove, true);
    }

    let mut map: BTreeMap<String, String> = defaults
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    if no_picture_fixes {
        for k in picture_fixes {
            map.remove(*k);
        }
    }
    // Preserve path and adapter variables from the caller's environment before
    // applying `victory-settings.txt` so the file can still override them.
    for (k, v) in process_env {
        if kept.contains(&k.as_str()) && !v.is_empty() {
            map.insert(k.clone(), v.clone());
        }
    }
    let mut explicit_amd = false;
    for (k, v) in menu {
        if k.starts_with("VICTORY_MENU_") {
            continue;
        }
        if k == "VICTORY_AMD_SIZE_HANDLE" {
            explicit_amd = true;
        }
        if v.is_empty() {
            map.remove(k);
        } else {
            map.insert(k.clone(), v.clone());
        }
    }
    // In interactive CLI mode (no explicit `--settings <path>`), allow caller
    // process `VICTORY_*` overrides on top of defaults + discovered settings.
    if !explicit_settings_file {
        for (k, v) in process_env {
            if !k.starts_with("VICTORY_")
                || k.starts_with("VICTORY_MENU_")
                || kept.contains(&k.as_str())
            {
                continue;
            }
            if k == "VICTORY_AMD_SIZE_HANDLE" {
                explicit_amd = true;
            }
            if v.is_empty() {
                map.remove(k);
            } else {
                map.insert(k.clone(), v.clone());
            }
        }
    }
    for item in sets {
        if let Some((k, v)) = item.split_once('=') {
            let (k, v) = (k.trim(), v.trim());
            if k.is_empty() {
                continue;
            }
            if k == "VICTORY_AMD_SIZE_HANDLE" {
                explicit_amd = true;
            }
            if v.is_empty() {
                map.remove(k);
            } else {
                map.insert(k.to_owned(), v.to_owned());
            }
        }
    }
    let to_remove: Vec<String> = process_env
        .iter()
        .map(|(k, _)| k)
        .filter(|k| k.starts_with("VICTORY_") && !map.contains_key(k.as_str()))
        .cloned()
        .collect();
    (map, to_remove, explicit_amd)
}

fn is_amd_adapter_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    upper.contains("RADEON")
        || upper
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|w| w == "AMD")
}

/// Applies the launch-equivalent environment (single-threaded, before any
/// shader `OnceLock` runs) and computes the 32-byte shader translation key.
fn apply_env_and_compute(args: &Args) -> [u8; 32] {
    let process_env: Vec<(String, String)> = std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .filter(|(k, _)| k.starts_with("VICTORY_"))
        .collect();

    let explicit_settings = args.settings.is_some();
    let settings_path = if args.env_only {
        None
    } else {
        args.settings.clone().or_else(default_settings_file)
    };
    let menu = settings_path
        .as_deref()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|text| parse_settings_text(&text))
        .unwrap_or_default();

    let (to_set, to_remove, explicit_amd) = resolve_env(
        crate::play::SETTINGS,
        &crate::play::PICTURE_FIXES,
        crate::play::KEPT,
        args.no_picture_fixes,
        &menu,
        &args.more,
        &process_env,
        explicit_settings,
        args.env_only,
    );

    // SAFETY: called at process startup in `victory shader-key` before any
    // worker threads or shader OnceLocks are initialized.
    unsafe {
        for k in &to_remove {
            std::env::remove_var(k);
        }
        for (k, v) in &to_set {
            std::env::set_var(k, v);
        }
    }

    // Match `scripts/play-foxhound.ps1` line 456: on AMD cards without an
    // explicit `VICTORY_AMD_SIZE_HANDLE` override, default it to `1`.
    if !explicit_amd
        && !to_set.contains_key("VICTORY_AMD_SIZE_HANDLE")
        && let Some((_, name, _)) = victory_shader::emit::host::hardware_adapter()
        && is_amd_adapter_name(&name)
    {
        // SAFETY: still single-threaded before probing or calling translation().
        unsafe { std::env::set_var("VICTORY_AMD_SIZE_HANDLE", "1") };
    }

    victory_hle::shader_key::current_bytes()
}

fn cache_dir_readonly() -> Option<PathBuf> {
    victory_core::Config::load().ok().map(|cfg| cfg.cache_dir)
}

fn probe_legacy_hits(cache_dir: &Path, key: [u8; 32]) -> usize {
    let write_marks = victory_shader::emit::write_marks_on();
    victory_hle::shader_key::probe_legacy_cache_hits(cache_dir, key, write_marks, 32, 4)
}

pub(crate) fn run(args: Args) -> Result<()> {
    let key = apply_env_and_compute(&args);
    let hex = blake3::Hash::from_bytes(key).to_hex().to_string();

    if args.status {
        let cache_dir = cache_dir_readonly();
        let preloaded_file = cache_dir.as_ref().map(|d| {
            d.join("pipelines")
                .join(victory_hle::shader_key::PRELOADED_KEYS_FILE)
        });
        let recorded = preloaded_file
            .as_deref()
            .map(victory_hle::shader_key::read_preloaded_keys)
            .unwrap_or_default();
        let status = if recorded.iter().any(|k| k == &hex) {
            "up-to-date"
        } else if !recorded.is_empty() {
            "changed"
        } else {
            "not-preloaded"
        };
        let legacy_hits = if status == "not-preloaded" {
            cache_dir
                .as_deref()
                .map_or(0, |d| probe_legacy_hits(d, key))
        } else {
            0
        };
        println!("key={hex}");
        println!("short={}", &hex[..8]);
        println!("status={status}");
        println!(
            "preloaded_file={}",
            preloaded_file
                .as_ref()
                .map_or_else(String::new, |p| p.display().to_string())
        );
        println!("preloaded_count={}", recorded.len());
        println!("legacy_hits={legacy_hits}");
        return Ok(());
    }

    println!("{hex}");
    if args.probe_cache {
        let hits = cache_dir_readonly()
            .as_deref()
            .map_or(0, |d| probe_legacy_hits(d, key));
        println!("legacy_hits={hits}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_key_resolve_env_matches_launcher_and_settings_file() {
        let defaults = &[
            ("VICTORY_EARLY_DEPTH", "1"),
            ("VICTORY_WRITE_MARKS", "1"),
            ("VICTORY_BVH_MISS", "1"),
            ("VICTORY_NAN_SCRUB", "1"),
        ];
        let picture_fixes = &["VICTORY_BVH_MISS", "VICTORY_NAN_SCRUB"];
        let kept = &["VICTORY_ADAPTER", "VICTORY_CACHE_DIR", "VICTORY_HOME"];

        // 1. Explicit --settings file: defaults + file overrides + empty-value unsets;
        // stale non-KEPT shell vars are removed, while KEPT vars stay unless overridden.
        let menu = parse_settings_text(
            "\u{FEFF}# comment\r\nVICTORY_EARLY_DEPTH=0\r\nVICTORY_WRITE_MARKS=\r\nVICTORY_HW_RT=1\r\nVICTORY_MENU_DLSS=quality\r\nVICTORY_ADAPTER=RTX 4070\r\n",
        );
        let proc_env = vec![
            ("VICTORY_CACHE_DIR".to_owned(), r"E:\custom-cache".to_owned()),
            ("VICTORY_ADAPTER".to_owned(), "Old GPU".to_owned()),
            ("VICTORY_STALE_SWITCH".to_owned(), "1".to_owned()),
            ("VICTORY_BVH_NO_HIT".to_owned(), "1".to_owned()),
        ];
        let (to_set, to_remove, explicit_amd) = resolve_env(
            defaults,
            picture_fixes,
            kept,
            false,
            &menu,
            &[],
            &proc_env,
            true,
            false,
        );
        assert!(!explicit_amd);
        assert_eq!(to_set.get("VICTORY_EARLY_DEPTH").map(String::as_str), Some("0"));
        assert!(!to_set.contains_key("VICTORY_WRITE_MARKS"), "empty value must unset default");
        assert_eq!(to_set.get("VICTORY_HW_RT").map(String::as_str), Some("1"));
        assert!(!to_set.contains_key("VICTORY_MENU_DLSS"), "menu UI vars skipped");
        assert_eq!(to_set.get("VICTORY_ADAPTER").map(String::as_str), Some("RTX 4070"));
        assert_eq!(to_set.get("VICTORY_CACHE_DIR").map(String::as_str), Some(r"E:\custom-cache"));
        assert!(to_remove.contains(&"VICTORY_STALE_SWITCH".to_owned()));
        assert!(to_remove.contains(&"VICTORY_BVH_NO_HIT".to_owned()));

        // 2. Plain CLI mode (no explicit --settings): caller env flips override defaults.
        let (to_set_cli, _, _) = resolve_env(
            defaults,
            picture_fixes,
            kept,
            false,
            &[],
            &[],
            &proc_env,
            false,
            false,
        );
        assert_eq!(to_set_cli.get("VICTORY_BVH_NO_HIT").map(String::as_str), Some("1"));

        // 3. --no-picture-fixes removes picture fixes unless re-enabled by --set.
        let (to_set_nopf, _, _) = resolve_env(
            defaults,
            picture_fixes,
            kept,
            true,
            &[],
            &["VICTORY_NAN_SCRUB=1".to_owned()],
            &[],
            true,
            false,
        );
        assert!(!to_set_nopf.contains_key("VICTORY_BVH_MISS"));
        assert_eq!(to_set_nopf.get("VICTORY_NAN_SCRUB").map(String::as_str), Some("1"));

        // 4. --env-only skips launcher defaults entirely.
        let (to_set_only, _, explicit_amd_only) = resolve_env(
            defaults,
            picture_fixes,
            kept,
            false,
            &menu,
            &["VICTORY_TREE_CULL=1".to_owned()],
            &[("VICTORY_CUSTOM".to_owned(), "42".to_owned())],
            false,
            true,
        );
        assert!(explicit_amd_only);
        assert!(!to_set_only.contains_key("VICTORY_EARLY_DEPTH"));
        assert_eq!(to_set_only.get("VICTORY_CUSTOM").map(String::as_str), Some("42"));
        assert_eq!(to_set_only.get("VICTORY_TREE_CULL").map(String::as_str), Some("1"));
    }

    #[test]
    fn shader_key_amd_adapter_name_matching() {
        assert!(is_amd_adapter_name("AMD Radeon RX 7900 XTX"));
        assert!(is_amd_adapter_name("Radeon RX 6800 XT"));
        assert!(is_amd_adapter_name("AMD Graphics"));
        assert!(!is_amd_adapter_name("NVIDIA GeForce RTX 4070"));
        assert!(!is_amd_adapter_name("Intel(R) Arc(TM) A770"));
    }

    #[test]
    fn shader_key_subprocess_invariance_and_settings_file_flip() {
        const CHILD: &str = "VICTORY_APP_SHADER_KEY_SUBPROCESS_TEST";
        if let Ok(settings_spec) = std::env::var(CHILD) {
            let args = if settings_spec == "__CLI__" {
                Args::default()
            } else {
                Args {
                    settings: Some(PathBuf::from(settings_spec)),
                    ..Args::default()
                }
            };
            let key = apply_env_and_compute(&args);
            println!("\napp-shader-key={}", blake3::Hash::from_bytes(key).to_hex());
            return;
        }

        let dir = std::env::temp_dir().join(format!(
            "victory-app-shader-key-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let run = |spec: &str, extra_env: &[(&str, &str)]| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.current_dir(&dir)
                .args([
                    "shader_key::tests::shader_key_subprocess_invariance_and_settings_file_flip",
                    "--exact",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, spec)
                .env("VICTORY_HOME", &dir);
            for clear in [
                "VICTORY_EARLY_DEPTH",
                "VICTORY_WRITE_MARKS",
                "VICTORY_BVH_NO_HIT",
                "VICTORY_BVH_MISS",
                "VICTORY_DLSS_MODE",
            ] {
                cmd.env_remove(clear);
            }
            for (k, v) in extra_env {
                cmd.env(k, v);
            }
            let out = cmd.output().unwrap();
            assert!(out.status.success(), "{out:?}");
            String::from_utf8(out.stdout)
                .unwrap()
                .lines()
                .find_map(|l| l.split_once("app-shader-key=").map(|(_, k)| k.trim().to_owned()))
                .expect("child printed app-shader-key")
        };

        let f_default = dir.join("default.txt");
        let f_non_shader = dir.join("non-shader.txt");
        let f_shader_flip = dir.join("shader-flip.txt");
        let f_unset = dir.join("unset-marks.txt");
        std::fs::write(&f_default, "# default settings\r\n").unwrap();
        std::fs::write(&f_non_shader, "VICTORY_DLSS_MODE=performance\r\nVICTORY_FRAMEGEN=1\r\n").unwrap();
        std::fs::write(&f_shader_flip, "VICTORY_EARLY_DEPTH=0\r\n").unwrap();
        std::fs::write(&f_unset, "VICTORY_WRITE_MARKS=\r\n").unwrap();

        let k_def_1 = run(&f_default.to_string_lossy(), &[]);
        let k_def_2 = run(&f_default.to_string_lossy(), &[]);
        let k_non_shader = run(&f_non_shader.to_string_lossy(), &[]);
        let k_stale_env = run(&f_default.to_string_lossy(), &[("VICTORY_BVH_NO_HIT", "1")]);
        let k_flip = run(&f_shader_flip.to_string_lossy(), &[]);
        let k_unset = run(&f_unset.to_string_lossy(), &[]);
        let k_cli_flip = run("__CLI__", &[("VICTORY_BVH_NO_HIT", "1")]);

        let _ = std::fs::remove_dir_all(&dir);

        assert!(victory_hle::shader_key::is_valid_key(&k_def_1));
        assert_eq!(k_def_1, k_def_2, "repeated runs must be invariant");
        assert_eq!(k_def_1, k_non_shader, "non-shader settings must not change hash");
        assert_eq!(
            k_def_1, k_stale_env,
            "--settings must ignore stale non-KEPT shell env vars (matching play-foxhound.ps1)"
        );
        assert_ne!(k_def_1, k_flip, "toggling VICTORY_EARLY_DEPTH=0 in settings must change hash");
        assert_ne!(k_def_1, k_unset, "unsetting VICTORY_WRITE_MARKS= in settings must change hash");
        assert_ne!(k_flip, k_unset);
        assert_ne!(k_def_1, k_cli_flip, "plain CLI mode must reflect flipped shader env var");
    }
}
