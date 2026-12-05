//! Every pipeline the title has ever created, kept on disk
//! (`VICTORY_PIPELINE_BOOK=1`), and their host pipelines made ahead of a run
//! (`victory warm`), so that the driver's own cache on disk has them before
//! a draw asks for one.
//!
//! The title creates 84,000 pipelines while it loads and draws with some
//! 2,000 of them; which ones is known from earlier runs (`library`), and
//! those are made during loading. One met for the first time (a place never
//! seen, or everything after a change of the translator or of the driver) is
//! compiled when a draw wants it. Making all of them in the running title
//! (`VICTORY_EARLY_ALL=1`) ended it inside the driver's compiler; made here,
//! a compiler that crashes or hangs ends a child process, costs that pipeline
//! alone and is named in `warm-bad.txt`.
//!
//! Two files beside the library, both only ever added to (a torn end is cut
//! off): `known-shaders.bin` (stage, hash, length, container) and
//! `known-pipelines.bin` (length, then the key, the shaders' stages and
//! hashes, and the graphics state). They hold the title's own code: they stay
//! in the cache folder.

use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::windows::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;
use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// Read-only `(offset, len)` index over `known-shaders.bin` used by
/// `VICTORY_CACHE_DIET=1` to keep shader containers on disk instead of RAM.
/// `FileExt::seek_read` is thread-safe on Windows (`OVERLAPPED` offset), so
/// concurrent shader translations read without serializing on a mutex.
pub(super) struct ShaderArchive {
    file: std::fs::File,
    offsets: RwLock<HashMap<[u8; 32], (u64, u32)>>,
}

impl ShaderArchive {
    pub(super) fn open_dir(dir: &Path) -> Option<Self> {
        let path = dir.join(SHADERS);
        let file = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
            .open(&path)
            .ok()?;
        let mut offsets = HashMap::new();
        walk_shaders(dir, |_, hash, at, len| {
            offsets.insert(hash, (at, len));
        });
        tracing::info!(
            shaders = offsets.len(),
            "cache diet: indexed known-shaders.bin for disk-backed shader containers (VICTORY_CACHE_DIET=1)"
        );
        Some(Self {
            file,
            offsets: RwLock::new(offsets),
        })
    }

    pub(super) fn location(&self, hash: &[u8; 32], expected_len: usize) -> Option<(u64, u32)> {
        let &(offset, len) = self.offsets.read().unwrap_or_else(|e| e.into_inner()).get(hash)?;
        (len as usize == expected_len).then_some((offset, len))
    }

    pub(super) fn insert_many(&self, entries: &[([u8; 32], u64, u32)]) {
        if entries.is_empty() {
            return;
        }
        let mut map = self.offsets.write().unwrap_or_else(|e| e.into_inner());
        for &(hash, offset, len) in entries {
            map.entry(hash).or_insert((offset, len));
        }
    }

    pub(super) fn read(&self, offset: u64, len: u32) -> Option<Vec<u8>> {
        let mut buf = vec![0u8; len as usize];
        let mut done = 0usize;
        while done < buf.len() {
            let n = self.file.seek_read(&mut buf[done..], offset + done as u64).ok()?;
            if n == 0 {
                return None;
            }
            done += n;
        }
        Some(buf)
    }
}

static ARCHIVE: OnceLock<ShaderArchive> = OnceLock::new();

fn archive() -> Option<&'static ShaderArchive> {
    if let Some(a) = ARCHIVE.get() {
        return Some(a);
    }
    let dir = super::library::folder()?;
    if !dir.join(SHADERS).exists() {
        return None;
    }
    // Race-safe lazy open: if two threads race, `OnceLock::get_or_init` drops
    // the loser after opening, or we serialize via a small init lock.
    static OPENING: Mutex<()> = Mutex::new(());
    let _g = OPENING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(a) = ARCHIVE.get() {
        return Some(a);
    }
    let opened = ShaderArchive::open_dir(&dir)?;
    let _ = ARCHIVE.set(opened);
    ARCHIVE.get()
}

pub(super) fn archived_location(hash: &[u8; 32], expected_len: usize) -> Option<(u64, u32)> {
    archive()?.location(hash, expected_len)
}

pub(super) fn read_archived(offset: u64, len: u32) -> Option<Vec<u8>> {
    archive()?.read(offset, len)
}

fn parse_appended_shaders(bytes: &[u8], base_offset: u64) -> Vec<([u8; 32], u64, u32)> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 37 <= bytes.len() {
        let len = u32::from_le_bytes([bytes[pos + 33], bytes[pos + 34], bytes[pos + 35], bytes[pos + 36]]);
        let end = pos + 37 + len as usize;
        if end > bytes.len() {
            break;
        }
        let mut hash = [0u8; 32];
        hash.copy_from_slice(&bytes[pos + 1..pos + 33]);
        out.push((hash, base_offset + pos as u64 + 37, len));
        pos = end;
    }
    out
}

pub(super) const SHADERS: &str = "known-shaders.bin";
pub(super) const PIPELINES: &str = "known-pipelines.bin";
/// Stages by their number in the files.
pub(super) const STAGES: [&str; 8] =
    ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];

/// `VICTORY_PIPELINE_BOOK=1`: the pipelines the title creates are kept.
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_BOOK").is_some_and(|v| v == "1"))
}

struct Book {
    dir: PathBuf,
    keys: HashSet<[u8; 16]>,
    shaders: HashSet<[u8; 32]>,
    /// Not yet written: shaders, then pipelines.
    new: [Vec<u8>; 2],
    added: usize,
}

static BOOK: OnceLock<Option<Mutex<Book>>> = OnceLock::new();

fn book() -> Option<&'static Mutex<Book>> {
    BOOK.get_or_init(|| {
        let dir = super::library::folder().filter(|_| on())?;
        std::fs::create_dir_all(&dir).ok()?;
        let mut keys = HashSet::new();
        let mut shaders = HashSet::new();
        let ends = [
            walk_shaders(&dir, |_, hash, _, _| {
                shaders.insert(hash);
            }),
            walk_pipelines(&dir, |_, bytes| {
                keys.extend(bytes.first_chunk::<16>().copied());
            }),
        ];
        for (file, end) in [SHADERS, PIPELINES].iter().zip(ends) {
            let path = dir.join(file);
            if std::fs::metadata(&path).is_ok_and(|m| m.len() > end)
                && let Ok(f) = std::fs::OpenOptions::new().write(true).open(&path)
            {
                let _ = f.set_len(end);
            }
        }
        tracing::info!(pipelines = keys.len(), shaders = shaders.len(), "title pipelines known from earlier runs");
        let spawned = std::thread::Builder::new().name("victory-known".into()).spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_secs(2));
                if crate::frame_trace::detailed() {
                    crate::frame_trace::mark("timer.known", 0, 0);
                }
                flush();
                if crate::frame_trace::detailed() {
                    crate::frame_trace::mark("timer.known_end", 0, 0);
                }
            }
        });
        spawned.ok()?;
        Some(Mutex::new(Book { dir, keys, shaders, new: Default::default(), added: 0 }))
    })
    .as_ref()
}

/// The title created a pipeline.
pub(super) fn note(key: &str, shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) {
    let Some(book) = book() else { return };
    let mut id = [0u8; 16];
    for (at, b) in id.iter_mut().enumerate() {
        *b = key.get(2 * at..2 * at + 2).and_then(|x| u8::from_str_radix(x, 16).ok()).unwrap_or(0);
    }
    let mut book = book.lock().unwrap_or_else(|e| e.into_inner());
    if shaders.is_empty() || !book.keys.insert(id) {
        return;
    }
    let mut entry = id.to_vec();
    entry.push(shaders.len() as u8);
    for s in shaders {
        let hash = s.full_hash;
        let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u8;
        entry.push(stage);
        entry.extend(hash);
        if book.shaders.insert(hash) {
            s.with_container(|bytes| {
                let new = &mut book.new[0];
                new.push(stage);
                new.extend(hash);
                new.extend((bytes.len() as u32).to_le_bytes());
                new.extend(bytes);
            });
        }
    }
    entry.push(u8::from(graphics.is_some()));
    if let Some(g) = graphics {
        g.put(&mut entry);
    }
    book.new[1].extend((entry.len() as u32).to_le_bytes());
    book.new[1].extend(entry);
    book.added += 1;
}

/// Writes what was noted.
fn flush() {
    let Some(Some(book)) = BOOK.get() else { return };
    let (dir, new, added) = {
        let mut book = book.lock().unwrap_or_else(|e| e.into_inner());
        if book.added == 0 {
            return;
        }
        (book.dir.clone(), std::mem::take(&mut book.new), std::mem::take(&mut book.added))
    };
    let mut shader_base = None;
    for (file, bytes) in [SHADERS, PIPELINES].iter().zip(&new) {
        let written = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join(file))
            .and_then(|mut f| {
                if *file == SHADERS && super::cache_diet() && !bytes.is_empty() {
                    shader_base = f.metadata().ok().map(|m| m.len());
                }
                f.write_all(bytes)
            });
        if let Err(e) = written {
            tracing::warn!(error = %e, file, "title pipelines not written down");
            return;
        }
    }
    if super::cache_diet()
        && let Some(base) = shader_base
    {
        let appended = parse_appended_shaders(&new[0], base);
        if let Some(a) = archive() {
            a.insert_many(&appended);
            super::spill_shaders_to_disk(&appended);
        }
    }
    tracing::info!(pipelines = added, "title pipelines written down");
}

/// Calls `f` with each container's stage, hash, place and length; where the
/// last whole one ends.
pub(super) fn walk_shaders(dir: &Path, mut f: impl FnMut(u8, [u8; 32], u64, u32)) -> u64 {
    let Ok(file) = std::fs::File::open(dir.join(SHADERS)) else { return 0 };
    let len = file.metadata().map_or(0, |m| m.len());
    let mut file = std::io::BufReader::new(file);
    let mut at = 0;
    let mut head = [0u8; 37];
    while file.read_exact(&mut head).is_ok() {
        let size = u32::from_le_bytes([head[33], head[34], head[35], head[36]]);
        if at + 37 + u64::from(size) > len || file.seek_relative(i64::from(size)).is_err() {
            break;
        }
        let mut hash = [0; 32];
        hash.copy_from_slice(&head[1..33]);
        f(head[0], hash, at + 37, size);
        at += 37 + u64::from(size);
    }
    at
}

/// Calls `f` with each pipeline's number and entry; where the last whole one
/// ends. Streams through a `BufReader` so reading a 50+ MiB `known-pipelines.bin`
/// never allocates a contiguous whole-file buffer.
fn walk_pipelines(dir: &Path, mut f: impl FnMut(usize, &[u8])) -> u64 {
    let Ok(file) = std::fs::File::open(dir.join(PIPELINES)) else { return 0 };
    let file_len = file.metadata().map_or(0, |m| m.len());
    let mut file = std::io::BufReader::new(file);
    let (mut at, mut n) = (0u64, 0usize);
    let mut head = [0u8; 4];
    let mut entry = Vec::new();
    while file.read_exact(&mut head).is_ok() {
        let size = u32::from_le_bytes(head) as usize;
        if at + 4 + size as u64 > file_len {
            break;
        }
        entry.resize(size, 0);
        if file.read_exact(&mut entry).is_err() {
            break;
        }
        f(n, &entry);
        at += 4 + size as u64;
        n += 1;
    }
    at
}

/// How many pipelines are known in `dir`.
pub fn count(dir: &Path) -> usize {
    let mut n = 0;
    walk_pipelines(dir, |_, _| n += 1);
    n
}

/// The key of each pipeline known in `dir`, as the early list has it.
pub fn keys(dir: &Path) -> Vec<String> {
    let mut all = Vec::new();
    walk_pipelines(dir, |_, e| {
        all.push(e.get(..16).unwrap_or_default().iter().map(|b| format!("{b:02x}")).collect());
    });
    all
}

/// What a driver's cached pipelines depend on besides the title's: the
/// translator with its settings, and the driver.
pub fn fingerprint() -> String {
    let mut h = blake3::Hasher::new();
    h.update(&crate::shader_cache::translation());
    if let Some(host) = crate::host::host() {
        h.update(&host.driver().to_le_bytes());
    }
    h.update(&super::samplers::order());
    h.finalize().to_hex()[..16].to_owned()
}

/// `VICTORY_PRELOAD_AUTO=1`: what the library was last prepared for, written
/// by a preload only once it has finished (an interrupted one writes nothing,
/// so the next start runs it again).
pub const PREPARED_FILE: &str = "preload-prepared.txt";
/// `VICTORY_PRELOAD_AUTO=1`: what the last run's library open computed (the
/// launcher compares it, having no card open itself).
pub const OPENED_FILE: &str = "preload-opened.txt";

/// `VICTORY_PRELOAD_AUTO=1` is on.
pub fn preload_auto() -> bool {
    std::env::var_os("VICTORY_PRELOAD_AUTO").is_some_and(|v| v.to_str().is_some_and(|v| v.trim() == "1"))
}

/// What the library's names depend on besides the title's code: the
/// translator with its settings (the same value as the shader cache's key),
/// the card and its driver. Only with the card open (the translation's
/// settings come from it): `None` without one. Unlike [`fingerprint`], not
/// the static samplers' order (those pipelines are not in the library, and
/// the list grows as runs meet new samplers).
pub fn library_stamp() -> Option<String> {
    let host = crate::host::host()?;
    let card = crate::host::adapter::hardware_adapter().map(|(_, name, _)| name).unwrap_or_default();
    let mut h = blake3::Hasher::new();
    h.update(b"library stamp 1\n");
    h.update(&crate::shader_cache::translation());
    h.update(&host.driver().to_le_bytes());
    h.update(card.as_bytes());
    Some(h.finalize().to_hex()[..16].to_owned())
}

/// This program: its path, size and time, which change with each build.
pub fn exe_id() -> String {
    let Ok(path) = std::env::current_exe() else { return String::new() };
    let meta = std::fs::metadata(&path).ok();
    let size = meta.as_ref().map_or(0, |m| m.len());
    let time = meta
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    format!("{} {size} {time}", path.to_string_lossy().to_lowercase())
}

/// A [`library_stamp`] as kept in [`PREPARED_FILE`] or [`OPENED_FILE`]: the
/// program it was computed by, and (prepared) the seconds the preload took.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Stamp {
    pub fingerprint: String,
    pub exe: String,
    pub seconds: u64,
}

impl Stamp {
    pub fn read(path: &Path) -> Option<Stamp> {
        Self::parse(&std::fs::read_to_string(path).ok()?)
    }

    fn parse(text: &str) -> Option<Stamp> {
        let mut s = Stamp::default();
        for line in text.lines() {
            match line.split_once('=') {
                Some(("fingerprint", v)) => s.fingerprint = v.trim().to_owned(),
                Some(("exe", v)) => s.exe = v.trim().to_owned(),
                Some(("seconds", v)) => s.seconds = v.trim().parse().unwrap_or(0),
                _ => {}
            }
        }
        (!s.fingerprint.is_empty()).then_some(s)
    }

    /// Written whole or not at all (a temporary file renamed over it).
    pub fn write(&self, path: &Path) -> std::io::Result<()> {
        let text = format!("fingerprint={}\nexe={}\nseconds={}\n", self.fingerprint, self.exe, self.seconds);
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, path)).inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
    }
}

/// What the launcher does with `VICTORY_PRELOAD_AUTO=1`, from the stamps on
/// disk alone (it has no card open).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoPreload {
    /// Prepared for this program, and the last run's open saw the same.
    Skip,
    /// A used-only preload with `--auto`, which compares again with the card
    /// open and ends at once when nothing changed. Why, in plain words.
    Run(&'static str),
}

pub fn auto_preload(prepared: Option<&Stamp>, opened: Option<&Stamp>, exe: &str) -> AutoPreload {
    let Some(prepared) = prepared else {
        return AutoPreload::Run("no finished preload is recorded for this cache");
    };
    if prepared.exe != exe {
        return AutoPreload::Run("this victory.exe is not the one the last preload was for");
    }
    if let Some(opened) = opened
        && opened.exe == exe
        && opened.fingerprint != prepared.fingerprint
    {
        return AutoPreload::Run("the last run's shaders differed from the last preload's (a switch or the driver changed)");
    }
    AutoPreload::Skip
}

/// `victory preload --auto`, with the card open: whether the library still
/// needs preparing for `current` (a [`library_stamp`]).
pub fn preload_needed(prepared: Option<&Stamp>, current: &str) -> bool {
    prepared.is_none_or(|p| p.fingerprint != current)
}

/// With `VICTORY_PRELOAD_AUTO=1`, the stamp of this run's library open goes
/// beside the library, for the next start's launcher to compare.
pub(super) fn note_library_open(dir: &Path) {
    if !preload_auto() {
        return;
    }
    let Some(fingerprint) = library_stamp() else { return };
    let stamp = Stamp { fingerprint, exe: exe_id(), seconds: 0 };
    if Stamp::read(&dir.join(OPENED_FILE)).as_ref() != Some(&stamp) {
        let _ = stamp.write(&dir.join(OPENED_FILE));
    }
}

/// The translations of earlier runs are in `dir` (the pipeline library is
/// not used: what is made here is the driver's to keep).
pub fn use_translations(dir: PathBuf) {
    crate::shader_cache::use_shader_cache(dir);
}

/// The translations and the host pipeline library of a run are in the cache
/// folder `shaders`'s neighbours: what [`make`] makes from now on is stored in
/// that library (`victory preload`), which the runs load at their start.
pub fn use_library(shaders: PathBuf) {
    super::library::use_pipeline_cache(shaders.with_file_name("pipelines"));
    crate::shader_cache::use_shader_cache(shaders);
}

/// Writes the library [`use_library`] filled.
pub fn keep_library() {
    super::library::save(true);
}

/// Makes the host pipelines of those of `which` (numbers in the file) and
/// lets each go again: the driver's cache on disk keeps them. `each` is told
/// the number before, and what came of it after: milliseconds and whether
/// there is one.
pub fn make(dir: &Path, which: &[usize], mut each: impl FnMut(usize, Option<(f64, bool)>)) {
    let mut places = HashMap::new();
    walk_shaders(dir, |stage, hash, at, len| {
        places.insert(hash, (stage, at, len));
    });
    let Ok(mut file) = std::fs::File::open(dir.join(SHADERS)) else { return };
    let wanted: HashSet<usize> = which.iter().copied().collect();
    let mut entries = HashMap::new();
    walk_pipelines(dir, |n, bytes| {
        if wanted.contains(&n) {
            entries.insert(n, bytes.to_vec());
        }
    });
    let mut read = |hash: &[u8; 32]| {
        let &(_, at, len) = places.get(hash)?;
        let mut bytes = vec![0; len as usize];
        file.seek(SeekFrom::Start(at)).ok()?;
        file.read_exact(&mut bytes).ok()?;
        Some(bytes)
    };
    for n in which {
        let Some(entry) = entries.get(n) else { continue };
        each(*n, None);
        let began = std::time::Instant::now();
        let made = parse(entry, &mut read)
            .and_then(|(shaders, g)| HostPipeline::new(&shaders, g.as_deref()))
            .is_some();
        each(*n, Some((began.elapsed().as_secs_f64() * 1e3, made)));
    }
}

#[allow(clippy::type_complexity)]
fn parse(
    entry: &[u8],
    read: &mut impl FnMut(&[u8; 32]) -> Option<Vec<u8>>,
) -> Option<(Vec<Arc<Shader>>, Option<Box<GraphicsState>>)> {
    descriptor(entry, |stage, hash| Some(super::shader(stage, &read(hash)?)))
}

#[allow(clippy::type_complexity)]
pub(super) fn descriptor(
    entry: &[u8],
    mut shader: impl FnMut(&'static str, &[u8; 32]) -> Option<Arc<Shader>>,
) -> Option<(Vec<Arc<Shader>>, Option<Box<GraphicsState>>)> {
    let mut rest = entry.get(16..)?;
    let (&count, after) = rest.split_first()?;
    rest = after;
    let mut shaders = Vec::new();
    for _ in 0..count {
        let (head, after) = rest.split_first_chunk::<33>()?;
        rest = after;
        let mut hash = [0; 32];
        hash.copy_from_slice(&head[1..]);
        shaders.push(shader(STAGES.get(usize::from(head[0]))?, &hash)?);
    }
    let (&graphics, rest) = rest.split_first()?;
    let g = match graphics {
        0 => None,
        _ => Some(Box::new(GraphicsState::get(rest)?)),
    };
    Some((shaders, g))
}

/// Calls `$f` with each number of a graphics state but its input elements',
/// as a place of 32 bits, in one order.
macro_rules! numbers {
    ($g:expr, $f:ident) => {{
        $f!($g.blend.AlphaToCoverageEnable.0);
        $f!($g.blend.IndependentBlendEnable.0);
        for t in &mut $g.blend.RenderTarget {
            $f!(t.BlendEnable.0);
            $f!(t.LogicOpEnable.0);
            $f!(t.SrcBlend.0);
            $f!(t.DestBlend.0);
            $f!(t.BlendOp.0);
            $f!(t.SrcBlendAlpha.0);
            $f!(t.DestBlendAlpha.0);
            $f!(t.BlendOpAlpha.0);
            $f!(t.LogicOp.0);
            $f!(t.RenderTargetWriteMask);
        }
        $f!($g.sample_mask);
        $f!($g.rasterizer.FillMode.0);
        $f!($g.rasterizer.CullMode.0);
        $f!($g.rasterizer.FrontCounterClockwise.0);
        $f!($g.rasterizer.DepthBias);
        $f!($g.rasterizer.DepthClipEnable.0);
        $f!($g.rasterizer.MultisampleEnable.0);
        $f!($g.rasterizer.AntialiasedLineEnable.0);
        $f!($g.rasterizer.ForcedSampleCount);
        $f!($g.rasterizer.ConservativeRaster.0);
        $f!($g.depth.DepthEnable.0);
        $f!($g.depth.DepthWriteMask.0);
        $f!($g.depth.DepthFunc.0);
        $f!($g.depth.StencilEnable.0);
        $f!($g.depth.StencilReadMask);
        $f!($g.depth.StencilWriteMask);
        for face in [&mut $g.depth.FrontFace, &mut $g.depth.BackFace] {
            $f!(face.StencilFailOp.0);
            $f!(face.StencilDepthFailOp.0);
            $f!(face.StencilPassOp.0);
            $f!(face.StencilFunc.0);
        }
        $f!($g.strip_cut.0);
        $f!($g.topology.0);
        $f!($g.targets.NumRenderTargets);
        for format in &mut $g.targets.RTFormats {
            $f!(format.0);
        }
        $f!($g.depth_format.0);
        $f!($g.samples.Count);
        $f!($g.samples.Quality);
    }};
}

impl GraphicsState {
    /// The state as bytes.
    pub(super) fn put(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.depth_bounds));
        for f in [self.rasterizer.DepthBiasClamp, self.rasterizer.SlopeScaledDepthBias] {
            out.extend(f.to_le_bytes());
        }
        let mut plain = GraphicsState {
            blend: self.blend,
            sample_mask: self.sample_mask,
            rasterizer: self.rasterizer,
            depth: self.depth,
            strip_cut: self.strip_cut,
            topology: self.topology,
            targets: self.targets,
            depth_format: self.depth_format,
            samples: self.samples,
            ..Default::default()
        };
        macro_rules! write {
            ($x:expr) => {
                out.extend(($x as u32).to_le_bytes())
            };
        }
        numbers!(plain, write);
        out.push(self.inputs.len() as u8);
        for (e, name) in self.inputs.iter().zip(&self.names) {
            let name = name.as_bytes();
            out.push(name.len() as u8);
            out.extend(name);
            for v in [
                e.SemanticIndex,
                e.Format.0 as u32,
                e.InputSlot,
                e.AlignedByteOffset,
                e.InputSlotClass.0 as u32,
                e.InstanceDataStepRate,
            ] {
                out.extend(v.to_le_bytes());
            }
        }
    }

    fn get(bytes: &[u8]) -> Option<GraphicsState> {
        let mut g = GraphicsState::default();
        let (&bounds, mut rest) = bytes.split_first()?;
        g.depth_bounds = bounds != 0;
        let mut next = || {
            let (head, after) = rest.split_first_chunk::<4>()?;
            rest = after;
            Some(u32::from_le_bytes(*head))
        };
        g.rasterizer.DepthBiasClamp = f32::from_bits(next()?);
        g.rasterizer.SlopeScaledDepthBias = f32::from_bits(next()?);
        macro_rules! read {
            ($x:expr) => {
                $x = next()? as _
            };
        }
        numbers!(g, read);
        let (&count, mut rest) = rest.split_first()?;
        let mut elements = Vec::new();
        for _ in 0..count {
            let (&len, after) = rest.split_first()?;
            let (name, after) = after.split_at_checked(usize::from(len))?;
            let (numbers, after) = after.split_first_chunk::<24>()?;
            rest = after;
            let mut v = [0u32; 6];
            for (v, b) in v.iter_mut().zip(numbers.chunks_exact(4)) {
                *v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
            elements.push((CString::new(name).ok()?, v));
        }
        g.names = elements.iter().map(|e| e.0.clone()).collect();
        g.inputs = g
            .names
            .iter()
            .zip(&elements)
            .map(|(name, (_, v))| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: v[0],
                Format: DXGI_FORMAT(v[1] as i32),
                InputSlot: v[2],
                AlignedByteOffset: v[3],
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(v[4] as i32),
                InstanceDataStepRate: v[5],
            })
            .collect();
        Some(g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_state_comes_back_as_it_was() {
        let mut g = GraphicsState { sample_mask: 7, depth_bounds: true, ..Default::default() };
        g.rasterizer.DepthBias = -3;
        g.rasterizer.SlopeScaledDepthBias = 1.25;
        g.blend.RenderTarget[3].RenderTargetWriteMask = 5;
        g.depth.StencilReadMask = 9;
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[1] = DXGI_FORMAT_R8_UNORM;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;
        g.names = vec![CString::new("POSITION").unwrap(), CString::new("T").unwrap()];
        g.inputs = g
            .names
            .iter()
            .enumerate()
            .map(|(n, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: n as u32,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 2,
                AlignedByteOffset: D3D12_APPEND_ALIGNED_ELEMENT,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                InstanceDataStepRate: 4,
            })
            .collect();
        let mut bytes = Vec::new();
        g.put(&mut bytes);
        let back = GraphicsState::get(&bytes).expect("whole");
        assert_eq!(back.describe(), g.describe());
        assert!(GraphicsState::get(&bytes[..bytes.len() - 1]).is_none());
        assert!(GraphicsState::get(&bytes[..9]).is_none());
    }

    #[test]
    fn a_torn_end_is_not_read() {
        let dir = std::env::temp_dir().join(format!("victory-known-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut bytes = Vec::new();
        for n in 0..3u8 {
            bytes.extend(20u32.to_le_bytes());
            bytes.extend([n; 20]);
        }
        std::fs::write(dir.join(PIPELINES), &bytes[..bytes.len() - 5]).unwrap();
        assert_eq!(count(&dir), 2);
        assert_eq!(keys(&dir)[1], "01".repeat(16));
        assert_eq!(walk_pipelines(&dir, |_, _| ()), 48);
        let mut shader = vec![5u8];
        shader.extend([9; 32]);
        shader.extend(4u32.to_le_bytes());
        shader.extend([1, 2, 3, 4]);
        let one = shader.len() as u64;
        shader.extend_from_slice(&shader.clone()[..20]);
        std::fs::write(dir.join(SHADERS), &shader).unwrap();
        let mut seen = Vec::new();
        assert_eq!(walk_shaders(&dir, |stage, hash, at, len| seen.push((stage, hash[0], at, len))), one);
        assert_eq!(seen, [(5, 9, 37, 4)]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The prepared stamp: same -> skip, different or missing -> run, and a
    /// preload that ended before writing it runs again.
    #[test]
    fn the_preload_runs_once_per_translator() {
        let dir = tempfile::tempdir().unwrap();
        let (prepared, opened) = (dir.path().join(PREPARED_FILE), dir.path().join(OPENED_FILE));
        let exe = "c:/v/victory.exe 10 20";
        let stamp = |f: &str, e: &str| Stamp { fingerprint: f.to_owned(), exe: e.to_owned(), seconds: 95 };
        let decide = || auto_preload(Stamp::read(&prepared).as_ref(), Stamp::read(&opened).as_ref(), exe);
        // Never prepared (or a preload that was stopped: it writes nothing until it ends).
        assert!(matches!(decide(), AutoPreload::Run(_)));
        assert!(preload_needed(Stamp::read(&prepared).as_ref(), "aaaa"));
        // Stopped again: still nothing written, so still to run.
        assert!(matches!(decide(), AutoPreload::Run(_)));
        // A finished preload.
        stamp("aaaa", exe).write(&prepared).unwrap();
        assert_eq!(Stamp::read(&prepared), Some(stamp("aaaa", exe)));
        assert_eq!(decide(), AutoPreload::Skip);
        assert!(!preload_needed(Stamp::read(&prepared).as_ref(), "aaaa"));
        assert!(preload_needed(Stamp::read(&prepared).as_ref(), "bbbb"));
        // The last run opened the library with the same stamp: skip; with another: run.
        stamp("aaaa", exe).write(&opened).unwrap();
        assert_eq!(decide(), AutoPreload::Skip);
        stamp("bbbb", exe).write(&opened).unwrap();
        assert!(matches!(decide(), AutoPreload::Run(_)));
        // A stamp of another build's run says nothing about this build.
        stamp("bbbb", "c:/v/victory.exe 11 21").write(&opened).unwrap();
        assert_eq!(decide(), AutoPreload::Skip);
        // A new build: run (its `--auto` preload compares with the card open).
        assert!(matches!(auto_preload(Stamp::read(&prepared).as_ref(), None, "c:/v/victory.exe 12 22"), AutoPreload::Run(_)));
        // Damaged or empty files count as missing; no temporary file is left behind.
        std::fs::write(&prepared, "exe=x\n").unwrap();
        assert!(matches!(decide(), AutoPreload::Run(_)));
        let left: Vec<_> = std::fs::read_dir(dir.path()).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(left.len(), 2, "{left:?}");
    }

    #[test]
    fn ram_tex_deep_shader_archive_disk_roundtrip_and_streaming_walk_pipelines() {
        let dir = tempfile::tempdir().unwrap();
        let make_rec = |stage: u8, payload: &[u8]| -> ([u8; 32], Vec<u8>) {
            let hash = *blake3::hash(payload).as_bytes();
            let mut rec = Vec::with_capacity(37 + payload.len());
            rec.push(stage);
            rec.extend_from_slice(&hash);
            rec.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            rec.extend_from_slice(payload);
            (hash, rec)
        };
        let p1 = b"container-alpha-0123456789".to_vec();
        let p2 = vec![0x5Au8; 8192];
        let (h1, r1) = make_rec(0, &p1);
        let (h2, r2) = make_rec(1, &p2);
        let mut initial = Vec::new();
        initial.extend_from_slice(&r1);
        initial.extend_from_slice(&r2);
        let base_len = initial.len() as u64;
        std::fs::write(dir.path().join(SHADERS), &initial).unwrap();

        let archive = std::sync::Arc::new(ShaderArchive::open_dir(dir.path()).expect("archive opens"));
        let (o1, l1) = archive.location(&h1, p1.len()).expect("h1 indexed");
        let (o2, l2) = archive.location(&h2, p2.len()).expect("h2 indexed");
        assert!(archive.location(&h1, p1.len() + 1).is_none());

        // Concurrent seek_read across 4 threads returns byte-exact containers.
        let threads: Vec<_> = (0..4)
            .map(|t| {
                let a = archive.clone();
                let exp1 = p1.clone();
                let exp2 = p2.clone();
                std::thread::spawn(move || {
                    for _ in 0..16 {
                        if t % 2 == 0 {
                            assert_eq!(a.read(o1, l1).as_deref(), Some(exp1.as_slice()));
                            assert_eq!(a.read(o2, l2).as_deref(), Some(exp2.as_slice()));
                        } else {
                            assert_eq!(a.read(o2, l2).as_deref(), Some(exp2.as_slice()));
                            assert_eq!(a.read(o1, l1).as_deref(), Some(exp1.as_slice()));
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }

        // Appended shader registration + readback.
        let p3 = b"newly-flushed-compute-shader".to_vec();
        let (h3, r3) = make_rec(5, &p3);
        std::fs::OpenOptions::new()
            .append(true)
            .open(dir.path().join(SHADERS))
            .unwrap()
            .write_all(&r3)
            .unwrap();
        let appended = parse_appended_shaders(&r3, base_len);
        assert_eq!(appended.len(), 1);
        archive.insert_many(&appended);
        let (o3, l3) = archive.location(&h3, p3.len()).expect("h3 indexed");
        assert_eq!(archive.read(o3, l3).as_deref(), Some(p3.as_slice()));

        // Streaming walk_pipelines parity with torn end.
        let mut pbytes = Vec::new();
        for n in 0..4u8 {
            pbytes.extend_from_slice(&24u32.to_le_bytes());
            pbytes.extend_from_slice(&[n; 24]);
        }
        // Append a torn header claiming 100 bytes with only 10 present.
        pbytes.extend_from_slice(&100u32.to_le_bytes());
        pbytes.extend_from_slice(&[0xFF; 10]);
        std::fs::write(dir.path().join(PIPELINES), &pbytes).unwrap();
        let mut got = Vec::new();
        let end = walk_pipelines(dir.path(), |idx, entry| got.push((idx, entry.to_vec())));
        assert_eq!(end, 4 * 28);
        assert_eq!(got.len(), 4);
        assert_eq!(got[3], (3, vec![3u8; 24]));
    }
}
