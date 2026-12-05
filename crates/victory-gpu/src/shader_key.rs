//! Deterministic shader translation key (`shader_cache::translation()`) and
//! multi-key preload stamp (`preloaded-keys.txt`).
//!
//! Kept in its own module so `crates/victory-gpu/src/shader_cache.rs` (which
//! `build.rs` hashes into `VICTORY_TRANSLATOR`) remains byte-for-byte unchanged
//! and existing v2.1/v2.2 shader caches stay 100% valid.

use std::collections::HashSet;
use std::io::{self, BufReader, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

/// File under `<cache_dir>/pipelines/` storing every 64-hex shader translation
/// key that completed a clean preload (one lowercase 64-hex key per line,
/// deduplicated). Storing a set lets users preload multiple shader profiles
/// (e.g. RT-OFF and RT-ON) and switch back and forth without being nagged.
pub const PRELOADED_KEYS_FILE: &str = "preloaded-keys.txt";

/// Compile-time BLAKE3 hash of the translator sources (`build.rs`).
pub fn translator_hash() -> &'static str {
    env!("VICTORY_TRANSLATOR")
}

/// What this build translates shaders with: the hash of the translator's
/// sources (`VICTORY_TRANSLATOR`) and the shader-cache entry magic (`VSH2`).
/// A host pipeline library made under another translator holds stale pipelines
/// that slow every load (`pipeline::library::made_by_another_build`).
/// Kept in `shader_key.rs` rather than `shader_cache.rs` so non-translator
/// helpers never perturb `crates/victory-gpu/build.rs`'s `VICTORY_TRANSLATOR`.
/// Port of Darner `34b0ba7` (Darner contributors, GPL-3.0-or-later).
pub fn translator_id() -> String {
    format!("{} VSH2", translator_hash())
}

/// The 32-byte shader translation key for the current build, environment, and
/// host GPU. Probes the GPU via the lightweight D3D12 probe on Windows if no
/// full host device has been opened yet, then delegates directly to
/// `shader_cache::translation()` without altering its formula.
pub fn current_bytes() -> [u8; 32] {
    #[cfg(windows)]
    crate::descriptor::host::probe_host_lightweight();
    crate::shader_cache::translation()
}

/// The deterministic 64-character lowercase hex BLAKE3 shader translation key.
pub fn current_hex() -> String {
    blake3::Hash::from_bytes(current_bytes()).to_hex().to_string()
}

/// Whether `s` is a valid 64-character hexadecimal shader key.
pub fn is_valid_key(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Parses `preloaded-keys.txt` into a deduplicated, order-preserving list of
/// lowercase 64-hex keys. Ignores blank lines, `#` comments, UTF-8 BOM, and
/// malformed lines.
pub fn parse_preloaded_keys(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for line in text.strip_prefix('\u{FEFF}').unwrap_or(text).lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !is_valid_key(trimmed) {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        if seen.insert(lower.clone()) {
            out.push(lower);
        }
    }
    out
}

/// Reads all valid 64-hex keys recorded in `path` (empty if missing/unreadable).
pub fn read_preloaded_keys(path: &Path) -> Vec<String> {
    match std::fs::read_to_string(path) {
        Ok(text) => parse_preloaded_keys(&text),
        Err(_) => Vec::new(),
    }
}

/// Whether `key` (case-insensitive 64-hex) is recorded in `path`.
pub fn contains_preloaded_key(path: &Path, key: &str) -> bool {
    let trimmed = key.trim();
    if !is_valid_key(trimmed) {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    read_preloaded_keys(path).iter().any(|k| k == &lower)
}

/// Atomically records `key` into `path` (deduplicated, one 64-hex key per line)
/// using a unique temp file in the same directory followed by rename.
pub fn record_preloaded_key(path: &Path, key: &str) -> io::Result<()> {
    let trimmed = key.trim();
    if !is_valid_key(trimmed) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid 64-hex shader key: {trimmed:?}"),
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut keys = read_preloaded_keys(path);
    if !keys.iter().any(|k| k == &lower) {
        keys.push(lower);
    }
    let mut body = String::with_capacity(keys.len() * 65);
    for k in &keys {
        body.push_str(k);
        body.push('\n');
    }
    write_atomic(path, body.as_bytes())
}

fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let stem = path.file_name().and_then(|n| n.to_str()).unwrap_or(PRELOADED_KEYS_FILE);
    let (tmp_path, mut file) = loop {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = dir.join(format!(".{stem}.{}.{n}.tmp", std::process::id()));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&candidate) {
            Ok(f) => break (candidate, f),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let written = file.write_all(bytes);
    drop(file);
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    // Brief retry handles transient antivirus/indexer locks on Windows.
    let mut last_err = None;
    for attempt in 0..5 {
        match std::fs::rename(&tmp_path, path) {
            Ok(()) => return Ok(()),
            Err(e) => {
                last_err = Some(e);
                if attempt < 4 {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
            }
        }
    }
    let _ = std::fs::remove_file(&tmp_path);
    Err(last_err.unwrap_or_else(|| io::Error::other("atomic rename failed")))
}

/// Computes the exact disk path inside `<cache_dir>/shaders/` that
/// `shader_cache` + `victory_pipeline::Cache` uses for `(effective_key, container)`.
fn shader_cache_entry_path(shaders_dir: &Path, effective_key: &[u8; 32], container: &[u8]) -> std::path::PathBuf {
    let mut h = blake3::Hasher::new();
    h.update(b"shader.dxil");
    h.update(&[0]);
    h.update(&1u32.to_le_bytes());
    h.update(effective_key);
    h.update(container);
    let hex = h.finalize().to_hex();
    shaders_dir.join(&hex[..2]).join(&hex[2..])
}

/// Matches `shader_cache::marked_build(key, true)` without modifying `shader_cache.rs`.
fn marked_key(key: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(key);
    h.update(b"write marks");
    *h.finalize().as_bytes()
}

/// Read-only probe for pre-`preloaded-keys.txt` warm caches: scans up to
/// `max_containers` records from `<cache_dir>/pipelines/known-shaders.bin` and
/// checks whether `<cache_dir>/shaders/` already contains cached translations
/// keyed for `key` (checking write-marked entries too when `write_marks` is
/// enabled). Stops early at `stop_at_hits` and never writes to disk.
pub fn probe_legacy_cache_hits(
    cache_dir: &Path,
    key: [u8; 32],
    write_marks: bool,
    max_containers: usize,
    stop_at_hits: usize,
) -> usize {
    if max_containers == 0 || stop_at_hits == 0 {
        return 0;
    }
    let known_shaders = cache_dir.join("pipelines").join("known-shaders.bin");
    let shaders_dir = cache_dir.join("shaders");
    if !known_shaders.is_file() || !shaders_dir.is_dir() {
        return 0;
    }
    let Ok(file) = std::fs::File::open(&known_shaders) else {
        return 0;
    };
    let len = file.metadata().map_or(0, |m| m.len());
    let mut reader = BufReader::new(file);
    let mut at = 0u64;
    let mut head = [0u8; 37];
    let mut container = Vec::new();
    let marked = write_marks.then(|| marked_key(&key));
    let mut checked = 0usize;
    let mut hits = 0usize;
    // Skip pathological container sizes (> 4 MiB) when sampling.
    const MAX_SAMPLE_BYTES: u32 = 4 * 1024 * 1024;
    while checked < max_containers && hits < stop_at_hits && reader.read_exact(&mut head).is_ok() {
        let size = u32::from_le_bytes([head[33], head[34], head[35], head[36]]);
        if at + 37 + u64::from(size) > len {
            break;
        }
        at += 37 + u64::from(size);
        if size == 0 || size > MAX_SAMPLE_BYTES {
            if reader.seek_relative(i64::from(size)).is_err() {
                break;
            }
            continue;
        }
        container.resize(size as usize, 0);
        if reader.read_exact(&mut container).is_err() {
            break;
        }
        checked += 1;
        let hit = marked
            .as_ref()
            .is_some_and(|mk| shader_cache_entry_path(&shaders_dir, mk, &container).is_file())
            || shader_cache_entry_path(&shaders_dir, &key, &container).is_file();
        if hit {
            hits += 1;
        }
    }
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_key_is_valid_64_hex_and_stable_across_calls() {
        let a = current_hex();
        let b = current_hex();
        assert!(is_valid_key(&a), "expected 64-hex key, got {a:?}");
        assert_eq!(a, a.to_ascii_lowercase(), "key must be lowercase hex");
        assert_eq!(a, b, "repeated calls in unchanged env must be identical");
        assert!(is_valid_key(translator_hash()), "VICTORY_TRANSLATOR must be 64-hex");
    }

    #[test]
    fn shader_key_matches_full_translation_and_flips_with_shader_env_vars() {
        const CHILD: &str = "VICTORY_SHADER_KEY_SUBPROCESS_TEST";
        if let Ok(mode) = std::env::var(CHILD) {
            let out = match mode.as_str() {
                "full" => blake3::Hash::from_bytes(crate::shader_cache::translation())
                    .to_hex()
                    .to_string(),
                _ => current_hex(),
            };
            println!("\nshader-key-result={out}");
            return;
        }
        let run = |mode: &str, set: &[(&str, &str)]| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "shader_key::tests::shader_key_matches_full_translation_and_flips_with_shader_env_vars",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, mode);
            for clear in [
                "VICTORY_EARLY_DEPTH",
                "VICTORY_WRITE_MARKS",
                "VICTORY_SAMPLED_MARKS",
                "VICTORY_BVH_MISS",
                "VICTORY_BVH_NO_HIT",
                "VICTORY_BVH_BUILDER",
                "VICTORY_BVH_MISS_SHADE",
                "VICTORY_TREE_CULL",
                "VICTORY_WAVE_WIDE",
                "VICTORY_DLSS",
                "VICTORY_FRAMEGEN",
                "VICTORY_FLIGHT_PACE",
            ] {
                cmd.env_remove(clear);
            }
            for (k, v) in set {
                cmd.env(k, v);
            }
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{output:?}");
            String::from_utf8(output.stdout)
                .unwrap()
                .lines()
                .find_map(|l| l.split_once("shader-key-result=").map(|(_, k)| k.trim().to_owned()))
                .expect("child printed shader-key-result")
        };

        let base = run("light", &[]);
        assert!(is_valid_key(&base), "invalid key: {base}");
        assert_eq!(base, run("light", &[]), "unchanged env must produce identical key");
        assert_eq!(
            base,
            run("full", &[]),
            "lightweight D3D12 probe must match full shader_cache::translation() bit-for-bit"
        );
        // Non-shader switches MUST NOT alter the shader key.
        assert_eq!(
            base,
            run(
                "light",
                &[
                    ("VICTORY_DLSS", "1"),
                    ("VICTORY_FRAMEGEN", "1"),
                    ("VICTORY_FLIGHT_PACE", "1"),
                ]
            ),
            "non-shader runtime switches must not change shader key"
        );
        // Shader switches MUST alter the shader key.
        let early = run("light", &[("VICTORY_EARLY_DEPTH", "1")]);
        let marks = run("light", &[("VICTORY_WRITE_MARKS", "1")]);
        let bvh_no_hit = run("light", &[("VICTORY_BVH_NO_HIT", "1")]);
        let wave_wide = run("light", &[("VICTORY_WAVE_WIDE", "0")]);
        assert_ne!(base, early, "VICTORY_EARLY_DEPTH=1 must change shader key");
        assert_ne!(base, marks, "VICTORY_WRITE_MARKS=1 must change shader key");
        assert_ne!(base, bvh_no_hit, "VICTORY_BVH_NO_HIT=1 must change shader key");
        assert_ne!(base, wave_wide, "VICTORY_WAVE_WIDE=0 must change shader key");
        assert_ne!(early, marks);
        assert_ne!(early, bvh_no_hit);
    }

    #[test]
    fn shader_key_preloaded_keys_round_trip_multi_key_and_dedup() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("pipelines").join(PRELOADED_KEYS_FILE);
        let rt_off = "a".repeat(64);
        let rt_on = "b".repeat(64);
        let rt_on_upper = "B".repeat(64);

        assert!(read_preloaded_keys(&file).is_empty());
        assert!(!contains_preloaded_key(&file, &rt_off));

        // Reject invalid keys without creating the file.
        assert!(record_preloaded_key(&file, "not-a-hash").is_err());
        assert!(record_preloaded_key(&file, &"g".repeat(64)).is_err());
        assert!(!file.exists());

        // Record RT-OFF, then RT-ON, then duplicate uppercase RT-ON.
        record_preloaded_key(&file, &rt_off).unwrap();
        assert_eq!(read_preloaded_keys(&file), vec![rt_off.clone()]);
        assert!(contains_preloaded_key(&file, &rt_off));
        assert!(!contains_preloaded_key(&file, &rt_on));

        record_preloaded_key(&file, &rt_on).unwrap();
        record_preloaded_key(&file, &rt_on_upper).unwrap();
        record_preloaded_key(&file, &rt_off).unwrap();

        // Both remembered, deduplicated, preserving insertion order.
        assert_eq!(read_preloaded_keys(&file), vec![rt_off.clone(), rt_on.clone()]);
        assert!(contains_preloaded_key(&file, &rt_off));
        assert!(contains_preloaded_key(&file, &rt_on));
        assert!(contains_preloaded_key(&file, &rt_on_upper));

        // No leftover temp files beside preloaded-keys.txt.
        let files: Vec<_> = std::fs::read_dir(file.parent().unwrap())
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(files, vec![PRELOADED_KEYS_FILE]);

        // BOM, comments, whitespace, and malformed lines are ignored cleanly.
        let messy = format!("\u{FEFF}# comment\r\n  {rt_off}  \r\nshort\r\n{rt_on_upper}\r\n{rt_off}\r\n");
        assert_eq!(parse_preloaded_keys(&messy), vec![rt_off, rt_on]);
    }

    #[test]
    fn shader_key_probe_legacy_cache_hits_detects_matching_and_mismatched_keys() {
        let dir = tempfile::tempdir().unwrap();
        let pipelines = dir.path().join("pipelines");
        let shaders = dir.path().join("shaders");
        std::fs::create_dir_all(&pipelines).unwrap();
        std::fs::create_dir_all(&shaders).unwrap();

        let key_match = [0x11u8; 32];
        let key_other = [0x22u8; 32];
        let c1 = b"mock-dxil-container-one";
        let c2 = b"mock-dxil-container-two";

        // Write a minimal known-shaders.bin (stage: u8, hash: [u8; 32], len: u32, bytes).
        let mut known = Vec::new();
        for c in [c1.as_slice(), c2.as_slice()] {
            known.push(5u8);
            known.extend_from_slice(blake3::hash(c).as_bytes());
            known.extend_from_slice(&(c.len() as u32).to_le_bytes());
            known.extend_from_slice(c);
        }
        std::fs::write(pipelines.join("known-shaders.bin"), &known).unwrap();

        // Empty shaders dir -> 0 hits.
        assert_eq!(probe_legacy_cache_hits(dir.path(), key_match, true, 16, 4), 0);

        // Populate a write-marked entry for c1 and an unmarked entry for c2 under key_match.
        let p1 = shader_cache_entry_path(&shaders, &marked_key(&key_match), c1);
        let p2 = shader_cache_entry_path(&shaders, &key_match, c2);
        for p in [&p1, &p2] {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"VSH2").unwrap();
        }

        assert_eq!(probe_legacy_cache_hits(dir.path(), key_match, true, 16, 4), 2);
        assert_eq!(probe_legacy_cache_hits(dir.path(), key_match, false, 16, 4), 1);
        assert_eq!(probe_legacy_cache_hits(dir.path(), key_other, true, 16, 4), 0);
        // stop_at_hits caps the count.
        assert_eq!(probe_legacy_cache_hits(dir.path(), key_match, true, 16, 1), 1);
    }
}
