//! Storage helpers for the `VICTORY_MNK=mapper` configuration file.
//!
//! Uses `mapper-controls.ini` beside `VICTORY_CONTROLS_FILE` (or under
//! `%LOCALAPPDATA%\victory\mapper-controls.ini`, or `VICTORY_MAPPER_FILE` if
//! set explicitly) so legacy `bindings.ini`, FoxHound `controls.txt`, and
//! `controller-mapper-v2.ini` remain untouched.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::config::DEFAULTS;

/// Resolves the mapper INI path, creating it with defaults if missing.
pub fn file() -> io::Result<PathBuf> {
    let path = resolve_path()?;
    ensure(&path)?;
    Ok(path)
}

/// Resolves the mapper INI path without creating it on disk.
pub fn resolve_path() -> io::Result<PathBuf> {
    if let Some(explicit) = std::env::var_os("VICTORY_MAPPER_FILE").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(explicit));
    }
    if let Some(controls) = std::env::var_os("VICTORY_CONTROLS_FILE").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(controls).with_file_name("mapper-controls.ini"));
    }
    std::env::var_os("LOCALAPPDATA")
        .filter(|v| !v.is_empty())
        .map(|base| PathBuf::from(base).join("victory").join("mapper-controls.ini"))
        .ok_or_else(|| io::Error::other("no mapper controls directory"))
}

/// Ensures `path` exists, atomically seeding it with [`DEFAULTS`] if absent.
pub fn ensure(path: &Path) -> io::Result<()> {
    if path.exists() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    static ATTEMPT: AtomicUsize = AtomicUsize::new(0);
    let temp = path.with_extension(format!(
        "init.{}.{}.tmp",
        std::process::id(),
        ATTEMPT.fetch_add(1, Relaxed)
    ));
    let mut file = std::fs::File::create_new(&temp)?;
    let created = file.write_all(DEFAULTS.as_bytes()).and_then(|_| {
        drop(file);
        std::fs::hard_link(&temp, path)
    });
    let _ = std::fs::remove_file(&temp);
    if let Err(err) = created
        && err.kind() != io::ErrorKind::AlreadyExists
    {
        return Err(err);
    }
    Ok(())
}

/// Atomically writes `text` to `path`, keeping a `.ini.bak` copy of the
/// previous file whenever `path` already existed.
pub fn save_atomic(path: &Path, text: &str) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if path.exists() {
        let backup = path.with_extension("ini.bak");
        let existing = std::fs::read(path)?;
        std::fs::write(&backup, existing)?;
    }
    static SAVE_SEQ: AtomicUsize = AtomicUsize::new(0);
    let temp = path.with_extension(format!(
        "save.{}.{}.tmp",
        std::process::id(),
        SAVE_SEQ.fetch_add(1, Relaxed)
    ));
    let res = std::fs::write(&temp, text).and_then(|_| {
        #[cfg(windows)]
        {
            // On Windows, rename fails if the target exists; replace via remove+rename
            // only after writing temp and backup safely.
            let _ = std::fs::remove_file(path);
        }
        std::fs::rename(&temp, path)
    });
    if res.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    res
}
