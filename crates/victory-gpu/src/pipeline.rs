//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::mem::offset_of;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

/// Opt-in `VICTORY_PSO_LOOKUP_FAST=1` (strictly OFF when unset):
/// - Zero-lock thread-local 2-way 128-entry L1 PSO cache (`pso_tls`) validated by
///   `PSO_CACHE_EPOCH` (bumped on `Pipeline` drop and `make` completion),
/// - Read-first `Pipeline::bound` (eliminates per-`SetPipelineState` `LOCK XCHG` RFO),
/// - Direct `Stage::translated` pointer (eliminates per-draw `OnceLock` + env checks),
/// - Targeted `make.rs` screen/general condvars (zero thundering herd, 0.000 ms idle CPU),
/// - Zero-alloc `GraphicsState::write_describe` key hashing + inline FxHash tables,
/// - Zero-alloc flat `RootArgs` + batched striped counters, flat FxHash `indirect::batch::Table`,
/// - Zero-alloc stack `list::barrier` / `list::targets`, TLS `SEEN`, striped draw/dispatch counters,
/// - Zero-lock TLS caches for immortal `PLACED_TEXTURES` and epoch-validated `LIVE::next_texture_after`.
#[inline]
pub(crate) fn pso_lookup_fast() -> bool {
    #[cfg(test)]
    if let Some(override_on) = PSO_LOOKUP_FAST_OVERRIDE.with(std::cell::Cell::get) {
        return override_on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_PSO_LOOKUP_FAST").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "VICTORY_PSO_LOOKUP_FAST=1: thread-local L1 PSO cache, FxHash internal tables, targeted pipeline worker wakes, and hot-path allocation trims enabled"
            );
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    static PSO_LOOKUP_FAST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_pso_lookup_fast<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            PSO_LOOKUP_FAST_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev = PSO_LOOKUP_FAST_OVERRIDE.with(|c| c.replace(Some(on)));
    let _guard = Guard(prev);
    f()
}

/// Fast non-cryptographic 64-bit FxHash hasher (zero external crate deps).
#[derive(Default)]
pub(crate) struct FxHasher {
    hash: u64,
}

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

#[inline]
pub(crate) const fn fx_mix64(x: u64) -> u64 {
    let mut h = x.wrapping_mul(FX_K);
    h ^= h >> 32;
    h.wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

impl FxHasher {
    #[inline]
    fn add_word(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(FX_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let (chunk, rest) = bytes.split_at(8);
            self.add_word(u64::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]));
            bytes = rest;
        }
        if bytes.len() >= 4 {
            let (chunk, rest) = bytes.split_at(4);
            self.add_word(u64::from(u32::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3],
            ])));
            bytes = rest;
        }
        if bytes.len() >= 2 {
            let (chunk, rest) = bytes.split_at(2);
            self.add_word(u64::from(u16::from_ne_bytes([chunk[0], chunk[1]])));
            bytes = rest;
        }
        if let Some(&b) = bytes.first() {
            self.add_word(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_word(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_word(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

pub(crate) type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub(crate) type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
pub(crate) type FxHashSet<K> = HashSet<K, FxBuildHasher>;

/// Cache-line-padded atomic counter stripe to prevent cross-core false sharing
/// across the 12 parallel `victory-list-*` workers.
pub(crate) const COUNTER_STRIPES: usize = 16;

#[repr(align(64))]
pub(crate) struct PaddedAtomicU64(pub(crate) AtomicU64);

impl PaddedAtomicU64 {
    pub(crate) const fn new(v: u64) -> Self {
        Self(AtomicU64::new(v))
    }
}

#[inline]
pub(crate) fn thread_stripe() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static STRIPE: std::cell::Cell<usize> = std::cell::Cell::new(
            NEXT.fetch_add(1, Ordering::Relaxed) & (COUNTER_STRIPES - 1)
        );
    }
    STRIPE.with(std::cell::Cell::get)
}

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// `VICTORY_CACHE_DIET=1` (off by default): zero-hitch permanent CPU/host
/// RAM reductions across shader/pipeline/descriptor caches without touching
/// active D3D12 upload/staging pools or shader cache keys:
/// 1. Disk-backed `Shader.container` via `known-shaders.bin` `(offset, len)`
///    index (`FileExt::seek_read`) + precomputed compute metadata.
/// 2. Post-load drop of `Translated` DXIL blobs once the pipeline queue is
///    idle for 3 s, transparently reloaded from `shader_cache` on rare late
///    off-thread builds.
/// 3. `GraphicsState` interning across `Pending` pipelines + boxed
///    `HostPipeline` storage.
/// 4. `ID3D12RootSignature` deduplication by serialized blob BLAKE3 hash.
/// 5. Paced off-thread eviction of never-bound (`used == false`) early
///    `ID3D12PipelineState` objects 30 s after first 3D frame.
/// 6. Deferral of world-entry `host-pipelines.bin` double-mapping save storm
///    + faster `VirtualUnlock` (2 s quiet and post-serialise).
/// 7. Tighter default `ownerless_cap` (`131_072` vs `1_048_576`).
/// Unset = exact `rel/v2.2-tester` path untouched.
fn cache_diet_from(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

pub(crate) fn cache_diet() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = cache_diet_from(std::env::var_os("VICTORY_CACHE_DIET").as_deref());
        if on {
            tracing::info!(
                "cache diet on: disk-backed shader containers, post-load DXIL drop, GraphicsState interning, root signature dedup, unused early PSO eviction, library save/trim hygiene (VICTORY_CACHE_DIET=1)"
            );
        }
        on
    })
}

enum ContainerBacking {
    Ram(Vec<u8>),
    #[cfg(windows)]
    Disk {
        offset: u64,
        len: u32,
    },
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    /// Full 32-byte BLAKE3 of the container bytes.
    pub(crate) full_hash: [u8; 32],
    /// Byte length of the container (available without touching disk).
    container_len: u32,
    container: std::sync::RwLock<ContainerBacking>,
    /// Precomputed compute-shader classification bits (builder / RT resolve /
    /// activate rays / dead-RT kind), avoiding disk reads at pipeline creation.
    #[cfg(windows)]
    pub(super) compute_flags: u8,
    /// Its part in the stand-in for the indirect light.
    #[cfg(windows)]
    pub(crate) ambient: Option<crate::ambient::Role>,
    /// A pixel program's part in a mirror's view ([`crate::mirror`]).
    #[cfg(windows)]
    pub(crate) mirror: Option<crate::mirror::Part>,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
    /// With write marks on: its translation without them, for pipelines
    /// whose stages with marks would need more root dwords than there are
    /// ([`Shader::translated_with`]).
    #[cfg(windows)]
    plain: OnceLock<Option<Translated>>,
    #[cfg(windows)]
    root_writers_only: OnceLock<bool>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

impl Shader {
    /// Synthetic shader with pre-populated [`Translated`] metadata for unit
    /// tests that exercise [`crate::draw::State::bind`] / `bind_fast` directly.
    #[cfg(all(test, windows))]
    pub(crate) fn test_synthetic(
        stage: &'static str,
        host_shader: victory_shader::emit::HostShader,
    ) -> Arc<Self> {
        let translated = OnceLock::new();
        let _ = translated.set(Some(Translated {
            host: host_shader,
            dxil_store: std::sync::RwLock::new(None),
            threads: Some([1, 1, 1]),
            used: Vec::new(),
            tables: crate::draw::TablePlan::new(&[], &[]),
            stores: false,
            stores_by_address: false,
            picks: std::sync::atomic::AtomicU8::new(0),
        }));
        Arc::new(Self {
            stage,
            hash: "0000000000000000".to_owned(),
            full_hash: [0u8; 32],
            container_len: 0,
            container: std::sync::RwLock::new(ContainerBacking::Ram(Vec::new())),
            compute_flags: 0,
            ambient: None,
            mirror: None,
            translated,
            plain: OnceLock::new(),
            root_writers_only: OnceLock::new(),
        })
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);
/// Read-first FxHash mirror of `SHADERS` used when `VICTORY_PSO_LOOKUP_FAST=1`.
static SHADERS_FAST: RwLock<Option<FxHashMap<[u8; 32], Arc<Shader>>>> = RwLock::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let key = *full.as_bytes();
    let build = || {
        KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(windows)]
        if cache_diet()
            && let Some((offset, len)) = known::archived_location(&key, bytes.len())
        {
            return make_shader(stage, full, bytes, ContainerBacking::Disk { offset, len });
        }
        KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
        owned_shader(stage, full, bytes.to_vec())
    };
    if pso_lookup_fast() {
        if let Some(found) = SHADERS_FAST
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|m| m.get(&key).cloned())
        {
            return found;
        }
        let shared = {
            let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
            shaders
                .get_or_insert_with(HashMap::new)
                .entry(key)
                .or_insert_with(build)
                .clone()
        };
        SHADERS_FAST
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(FxHashMap::default)
            .entry(key)
            .or_insert_with(|| shared.clone());
        return shared;
    }
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(key)
        .or_insert_with(build)
        .clone()
}

fn owned_shader(stage: &'static str, full: blake3::Hash, container: Vec<u8>) -> Arc<Shader> {
    let len = container.len() as u32;
    #[cfg(windows)]
    let (ambient, compute_flags) = if stage == "compute" {
        (
            crate::ambient::role(&container),
            compute_flags_for(&container),
        )
    } else {
        (None, 0)
    };
    #[cfg(windows)]
    let mirror = (stage == "pixel" && crate::mirror::level() > 0.0)
        .then(|| crate::mirror::part(&container))
        .flatten();
    Arc::new(Shader {
        stage,
        hash: full.to_hex()[..16].to_owned(),
        full_hash: *full.as_bytes(),
        container_len: len,
        container: std::sync::RwLock::new(ContainerBacking::Ram(container)),
        #[cfg(windows)]
        compute_flags,
        #[cfg(windows)]
        ambient,
        #[cfg(windows)]
        mirror,
        #[cfg(windows)]
        translated: OnceLock::new(),
        #[cfg(windows)]
        plain: OnceLock::new(),
        #[cfg(windows)]
        root_writers_only: OnceLock::new(),
    })
}

#[cfg(windows)]
fn make_shader(
    stage: &'static str,
    full: blake3::Hash,
    bytes: &[u8],
    backing: ContainerBacking,
) -> Arc<Shader> {
    let (ambient, compute_flags) = if stage == "compute" {
        (crate::ambient::role(bytes), compute_flags_for(bytes))
    } else {
        (None, 0)
    };
    let mirror = (stage == "pixel" && crate::mirror::level() > 0.0)
        .then(|| crate::mirror::part(bytes))
        .flatten();
    Arc::new(Shader {
        stage,
        hash: full.to_hex()[..16].to_owned(),
        full_hash: *full.as_bytes(),
        container_len: bytes.len() as u32,
        container: std::sync::RwLock::new(backing),
        compute_flags,
        ambient,
        mirror,
        translated: OnceLock::new(),
        plain: OnceLock::new(),
        root_writers_only: OnceLock::new(),
    })
}

#[cfg(windows)]
const FLAG_BUILDER: u8 = 1 << 0;

#[cfg(windows)]
fn compute_flags_for(container: &[u8]) -> u8 {
    let mut flags = make::compute_flags_for(container);
    if of_builder_bytes(container) {
        flags |= FLAG_BUILDER;
    }
    flags
}

impl Shader {
    pub(crate) fn container_len(&self) -> usize {
        self.container_len as usize
    }

    /// Runs `f` with the raw console shader container bytes (borrowing in-RAM
    /// containers without copying; reading from `known-shaders.bin` via
    /// `FileExt::seek_read` when disk-backed under `VICTORY_CACHE_DIET=1`).
    pub(crate) fn with_container<R>(&self, f: impl FnOnce(&[u8]) -> R) -> R {
        let guard = self.container.read().unwrap_or_else(|e| e.into_inner());
        match &*guard {
            ContainerBacking::Ram(bytes) => f(bytes),
            #[cfg(windows)]
            &ContainerBacking::Disk { offset, len } => {
                drop(guard);
                let bytes = known::read_archived(offset, len).unwrap_or_default();
                f(&bytes)
            }
        }
    }

    /// Compares the underlying container bytes of two shaders (fast-paths
    /// matching disk offsets without I/O and never nests two container locks).
    pub(crate) fn container_eq(&self, other: &Shader) -> bool {
        if std::ptr::eq(self, other) {
            return true;
        }
        if self.container_len != other.container_len {
            return false;
        }
        #[cfg(windows)]
        {
            let a_disk = match *self.container.read().unwrap_or_else(|e| e.into_inner()) {
                ContainerBacking::Disk { offset, len } => Some((offset, len)),
                ContainerBacking::Ram(_) => None,
            };
            if let Some(loc) = a_disk {
                let b_disk = match *other.container.read().unwrap_or_else(|e| e.into_inner()) {
                    ContainerBacking::Disk { offset, len } => Some((offset, len)),
                    ContainerBacking::Ram(_) => None,
                };
                if b_disk == Some(loc) {
                    return true;
                }
            }
        }
        let a = self.with_container(|ab| ab.to_vec());
        other.with_container(|bb| a.as_slice() == bb)
    }

    #[cfg(windows)]
    fn is_builder(&self) -> bool {
        self.compute_flags & FLAG_BUILDER != 0
    }

    /// Releases the in-RAM copy of this container once it is durably backed in
    /// `known-shaders.bin` at `(offset, len)`.
    #[cfg(windows)]
    fn spill_to_disk(&self, offset: u64, len: u32) -> usize {
        let mut guard = self.container.write().unwrap_or_else(|e| e.into_inner());
        match &*guard {
            ContainerBacking::Ram(bytes) if bytes.len() as u32 == len => {
                let freed = bytes.len();
                *guard = ContainerBacking::Disk { offset, len };
                freed
            }
            _ => 0,
        }
    }

    #[cfg(all(test, windows))]
    pub(super) fn for_test(
        stage: &'static str,
        hash: &str,
        bytes: Vec<u8>,
        translated: OnceLock<Option<Translated>>,
    ) -> Arc<Shader> {
        let full = blake3::hash(&bytes);
        let compute_flags = if stage == "compute" { compute_flags_for(&bytes) } else { 0 };
        Arc::new(Shader {
            stage,
            hash: hash.to_owned(),
            full_hash: *full.as_bytes(),
            container_len: bytes.len() as u32,
            container: std::sync::RwLock::new(ContainerBacking::Ram(bytes)),
            compute_flags,
            ambient: None,
            mirror: None,
            translated,
            plain: OnceLock::new(),
            root_writers_only: OnceLock::new(),
        })
    }
}

/// Drops in-RAM container copies for shaders freshly flushed to
/// `known-shaders.bin` (`VICTORY_CACHE_DIET=1`).
#[cfg(windows)]
pub(super) fn spill_shaders_to_disk(appended: &[([u8; 32], u64, u32)]) {
    if appended.is_empty() || !cache_diet() {
        return;
    }
    let targets: Vec<(Arc<Shader>, u64, u32)> = {
        let shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = shaders.as_ref() else { return };
        appended
            .iter()
            .filter_map(|&(hash, offset, len)| map.get(&hash).map(|s| (s.clone(), offset, len)))
            .collect()
    };
    let mut freed = 0u64;
    for (shader, offset, len) in targets {
        freed += shader.spill_to_disk(offset, len) as u64;
    }
    if freed > 0 {
        KEPT[1].fetch_sub(freed, std::sync::atomic::Ordering::Relaxed);
    }
}

// Only private warmup shaders can be dropped: the normal table keeps its
// entries for the process lifetime. Their translations are counted too.
#[cfg(windows)]
impl Drop for Shader {
    fn drop(&mut self) {
        if let Some(Some(t)) = self.translated.get() {
            use std::sync::atomic::Ordering::Relaxed;
            KEPT[2].fetch_sub(1, Relaxed);
            KEPT[3].fetch_sub(t.dxil_len() as u64, Relaxed);
        }
    }
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    /// When `VICTORY_CACHE_DIET=1`, `host.dxil` is moved here at translation
    /// time so it can be swept after the pipeline queue drains (reloaded from
    /// `shader_cache` on rare late builds).
    dxil_store: std::sync::RwLock<Option<Vec<u8>>>,
    /// A compute program's threads in a group.
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    pub(crate) tables: crate::draw::TablePlan,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]).
    pub(crate) stores_by_address: bool,
    /// Whether it stores through a view it picks from the heap by an index,
    /// once asked (`crate::picked`).
    pub(crate) picks: std::sync::atomic::AtomicU8,
}

#[cfg(windows)]
impl Translated {
    pub(crate) fn dxil_len(&self) -> usize {
        if !self.host.dxil.is_empty() {
            self.host.dxil.len()
        } else {
            self.dxil_store
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .map_or(0, Vec::len)
        }
    }

    fn drop_dxil(&self) -> usize {
        self.dxil_store
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .map_or(0, |v| v.len())
    }
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                // Diagnostics timeline only (inert in release): see `library::pipeline`.
                let translating = crate::timeline::span("a shader translated");
                let done = self.with_container(|c| translate(c, victory_shader::emit::write_marks_on()));
                translating.end();
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    self.with_container(|c| {
                        let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), c);
                    });
                    if let Ok(t) = &done {
                        if !t.host.dxil.is_empty() {
                            let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                        } else if let Some(dxil) = t.dxil_store.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
                            let _ = std::fs::write(dir.join(format!("{stem}.dxil")), dxil);
                        }
                    }
                }
                if let Ok(t) = &done {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(t.dxil_len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                match &done {
                    Ok(t) => tracing::info!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader translated"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                done.ok()
            })
            .as_ref()
    }
}

#[cfg(windows)]
impl Shader {
    /// The translation with write marks if they are on
    /// (`VICTORY_WRITE_MARKS=1`), or without them if `plain`: the same
    /// unless they are on.
    pub(crate) fn translated_with(&self, plain: bool) -> Option<&Translated> {
        if !plain || !victory_shader::emit::write_marks_on() {
            return self.translated();
        }
        self.plain
            .get_or_init(|| match self.with_container(|c| translate(c, false)) {
                Ok(t) => Some(t),
                Err(e) => {
                    tracing::warn!(stage = self.stage, hash = %self.hash, error = %e, "shader does not translate without write marks");
                    None
                }
            })
            .as_ref()
    }

    /// DXIL bytecode for `HostPipeline::build`. Borrows directly when
    /// `VICTORY_CACHE_DIET` is off; when on and already swept post-load,
    /// reloads transparently from `shader_cache` on the background worker.
    pub(crate) fn dxil_for_build(&self, plain: bool) -> Option<std::borrow::Cow<'_, [u8]>> {
        let t = self.translated_with(plain)?;
        if !t.host.dxil.is_empty() {
            return Some(std::borrow::Cow::Borrowed(t.host.dxil.as_slice()));
        }
        if let Some(bytes) = t.dxil_store.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
            return Some(std::borrow::Cow::Owned(bytes.clone()));
        }
        let marks = !plain && victory_shader::emit::write_marks_on();
        let host = self
            .with_container(|c| crate::shader_cache::host_shader_marked(c, marks))
            .ok()?;
        Some(std::borrow::Cow::Owned(host.dxil))
    }

    /// Its translations made so far: the one [`Shader::translated`] gives, and
    /// the one without write marks if it was made apart.
    pub(crate) fn translations(&self) -> impl Iterator<Item = &Translated> {
        self.translated.get().and_then(Option::as_ref).into_iter().chain(self.plain.get().and_then(Option::as_ref))
    }

    /// The console programs of the container; `None` if they are not known.
    pub(crate) fn programs(&self) -> Option<Vec<victory_shader::NativeProgram>> {
        use victory_shader::{Container, FourCC};
        self.with_container(|bytes| {
            let c = Container::parse(bytes).ok()?;
            let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
            victory_shader::native_programs(part.data).ok()
        })
    }

    /// A store through a descriptor can only target a bound root view.
    /// Check lazily for the range-aware indirect batch. In particular, a
    /// heap index computed by a lane is unknowable at list recording time.
    pub(crate) fn root_writers_only(&self) -> bool {
        use victory_shader::RootType;
        *self.root_writers_only.get_or_init(|| {
            self.programs().is_some_and(|programs| {
                !programs.is_empty() && programs.iter().all(|program| {
                    program.layout.iter().all(|param| {
                        matches!(param.root, RootType::Descriptor | RootType::Constants | RootType::ImmediateSampler)
                    })
                })
            })
        })
    }
}

/// Drops cached `Translated` DXIL blobs once the pipeline worker queue has
/// stayed empty for 3 seconds (`VICTORY_CACHE_DIET=1`), freeing ~118–122 MiB
/// of permanent Private + WS memory off-thread.
#[cfg(windows)]
fn sweep_dxil() {
    use std::sync::atomic::{AtomicU64, Ordering};
    static IDLE_SINCE: AtomicU64 = AtomicU64::new(0);
    if make::waiting() > 0 {
        IDLE_SINCE.store(0, Ordering::Relaxed);
        return;
    }
    if KEPT[3].load(Ordering::Relaxed) == 0 {
        IDLE_SINCE.store(0, Ordering::Relaxed);
        return;
    }
    let now = crate::host::now_ms();
    let since = IDLE_SINCE.load(Ordering::Relaxed);
    if since == 0 {
        IDLE_SINCE.store(now, Ordering::Relaxed);
        return;
    }
    if now < since.saturating_add(3_000) {
        return;
    }
    let translated_shaders: Vec<Arc<Shader>> = {
        let shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = shaders.as_ref() else { return };
        map.values()
            .filter(|s| s.translated.get().is_some() || s.plain.get().is_some())
            .cloned()
            .collect()
    };
    let mut freed = 0u64;
    let mut count = 0u64;
    for s in translated_shaders {
        if let Some(Some(t)) = s.translated.get() {
            let n = t.drop_dxil() as u64;
            if n > 0 {
                freed += n;
                count += 1;
            }
        }
        if let Some(Some(t)) = s.plain.get() {
            let n = t.drop_dxil() as u64;
            if n > 0 {
                freed += n;
                count += 1;
            }
        }
    }
    if freed > 0 {
        let prev = KEPT[3].load(Ordering::Relaxed);
        KEPT[3].store(prev.saturating_sub(freed), Ordering::Relaxed);
        tracing::info!(
            blobs = count,
            freed_mib = format_args!("{:.1}", freed as f64 / (1024.0 * 1024.0)),
            "cache diet: dropped post-load translated DXIL blobs (VICTORY_CACHE_DIET=1)"
        );
    }
}

#[cfg(windows)]
fn translate(container: &[u8], marks: bool) -> Result<Translated, String> {
    use victory_shader::{Container, FourCC, HwStage};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) {
        Some(part) => victory_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let mut host = crate::shader_cache::host_shader_marked(container, marks)?;
    let dxil_store = if cache_diet() {
        std::sync::RwLock::new(Some(std::mem::take(&mut host.dxil)))
    } else {
        std::sync::RwLock::new(None)
    };
    let stores = programs.is_empty() || programs.iter().any(stores);
    let threads = programs.iter().find_map(|p| match &p.io {
        victory_shader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => Some(cs.threads),
        _ => None,
    });
    let stores_by_address = programs.is_empty() || programs.iter().any(stores_by_address);
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    let tables = crate::draw::TablePlan::new(&used, &host.root_indexed_views);
    crate::hwrt::note_program(container, &host.ray_queries);
    Ok(Translated {
        host,
        dxil_store,
        threads,
        used,
        tables,
        stores,
        stores_by_address,
        picks: Default::default(),
    })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). While one cannot be made the builder
/// is off; it is looked at again when the title creates another. A stage
/// that could not be bound stops the stages after it for the rest of that
/// frame and the next ([`builder_rests`]); it turned the builder off for the
/// rest of the run at first.
///
/// shortcut: and only with `VICTORY_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made, of so many (0: none).
    off: usize,
    /// No stage runs before this frame.
    rests: u64,
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: 0,
    rests: 0,
});

/// Whether `container` bytes belong to a ray-tracing structure builder shader.
#[cfg(windows)]
fn of_builder_bytes(container: &[u8]) -> bool {
    use victory_shader::{Container, FourCC};
    let Ok(c) = Container::parse(container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
}

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    let [shader] = shaders else { return false };
    shader.stage == "compute" && shader.is_builder()
}

/// `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    is_builder(this) && *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    if pso_lookup_fast()
        && let Some(way) = pso_tls::lookup(this as usize)
    {
        return (way.flags & pso_tls::FLAG_BUILDER) != 0;
    }
    pipeline(this).builder
}

/// A stage of the builder was dropped after all: none runs for the rest of
/// this frame and the next (what it fed is not there).
#[cfg(windows)]
pub(crate) fn builder_rests(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    b.rests = crate::frame::current() + 2;
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
        tracing::warn!(why, "the ray-tracing structure builder rests for this frame and the next: its stages run all or none");
    }
}

/// Whether real ray tracing structures are live (software builder or hardware DXR 1.1).
#[cfg(windows)]
pub(crate) fn rays_found() -> bool {
    builder_runs() || crate::hwrt::active()
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    if !*ALLOWED.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1")) {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off == b.pipelines.len() || crate::frame::current() < b.rests {
        return false;
    }
    if b.whole {
        return true;
    }
    let missing: Vec<String> = b.pipelines.iter().filter(|p| !make::now(p)).map(|p| make::hashes(p)).collect();
    if !missing.is_empty() {
        b.off = b.pipelines.len();
        tracing::warn!(
            missing = missing.len(),
            of = b.pipelines.len(),
            which = ?missing,
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    b.off = 0;
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
#[cfg(windows)]
fn stores(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

/// Whether a console program can store to memory through raw addresses
/// (`crate::memory`): a flat or global store or atomic, or code that does
/// not decode. The programs that only walk ray-tracing structures do not,
/// whatever they store through views.
#[cfg(windows)]
fn stores_by_address(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        matches!(i.encoding, Encoding::Flat | Encoding::Global)
            && i.name()
                .is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch"))
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    #[cfg(windows)]
    builder: bool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

#[cfg(windows)]
impl Drop for Pipeline {
    fn drop(&mut self) {
        #[cfg(test)]
        bump_pso_cache_epoch();
        #[cfg(not(test))]
        if pso_lookup_fast() {
            bump_pso_cache_epoch();
        }
    }
}

/// Global cache-line-padded invalidation epoch for `pso_tls`.
/// Bumped with `SeqCst` whenever any `Pipeline` is dropped (strictly before its
/// box memory is freed back to the allocator) and whenever a `make::Pending`
/// finishes compiling, guaranteeing zero use-after-free and zero stale PSOs on
/// address reuse or pending->ready transitions.
#[cfg(windows)]
static PSO_CACHE_EPOCH: PaddedAtomicU64 = PaddedAtomicU64::new(1);

#[cfg(windows)]
#[inline]
pub(crate) fn pso_cache_epoch() -> u64 {
    PSO_CACHE_EPOCH.0.load(Ordering::Acquire)
}

#[cfg(windows)]
#[inline]
pub(crate) fn bump_pso_cache_epoch() {
    PSO_CACHE_EPOCH.0.fetch_add(1, Ordering::SeqCst);
}

/// Zero-lock per-worker 2-way set-associative L1 PSO cache (64 sets x 2 ways =
/// 128 entries, 64 B per set = 4 KiB total, non-owning epoch-validated).
#[cfg(windows)]
mod pso_tls {
    use std::cell::UnsafeCell;

    use super::{fx_mix64, host, pso_cache_epoch, scatter};

    pub(super) const SETS: usize = 64;
    const MASK: usize = SETS - 1;

    pub(super) const FLAG_READY: u8 = 1 << 0;
    pub(super) const FLAG_REFUSED: u8 = 1 << 1;
    pub(super) const FLAG_LEFT_OUT: u8 = 1 << 2;
    pub(super) const FLAG_BUILDER: u8 = 1 << 3;
    pub(super) const FLAG_BOUND: u8 = 1 << 4;
    pub(super) const FLAG_WATER_SHIFT: u8 = 5;
    pub(super) const FLAG_WATER_MASK: u8 = 0b11 << FLAG_WATER_SHIFT;
    const FLAG_MRU_WAY1: u8 = 1 << 7; // Stored only in `ways[0].flags`.

    #[derive(Clone, Copy)]
    pub(super) struct Way {
        pub(super) this: usize,
        pub(super) epoch: u64,
        pub(super) host: *const host::HostPipeline,
        pub(super) flags: u8,
    }

    impl Way {
        const EMPTY: Self = Self {
            this: 0,
            epoch: 0,
            host: std::ptr::null(),
            flags: 0,
        };
    }

    #[repr(align(64))]
    struct Set {
        ways: [Way; 2],
    }

    impl Set {
        const EMPTY: Self = Self {
            ways: [Way::EMPTY; 2],
        };
    }

    const _: () = assert!(std::mem::size_of::<Way>() == 32);
    const _: () = assert!(std::mem::size_of::<Set>() == 64);

    pub(super) struct Cache {
        sets: [Set; SETS],
    }

    impl Cache {
        pub(super) const fn new() -> Self {
            Self {
                sets: [Set::EMPTY; SETS],
            }
        }

        #[inline]
        pub(super) fn index(this: usize) -> usize {
            ((fx_mix64(this as u64) >> (64 - 6)) as usize) & MASK
        }

        #[inline]
        pub(super) fn get(&mut self, this: usize, epoch: u64) -> Option<Way> {
            let set = &mut self.sets[Self::index(this)];
            if set.ways[0].this == this && set.ways[0].epoch == epoch {
                set.ways[0].flags &= !FLAG_MRU_WAY1;
                return Some(set.ways[0]);
            }
            if set.ways[1].this == this && set.ways[1].epoch == epoch {
                set.ways[0].flags |= FLAG_MRU_WAY1;
                return Some(set.ways[1]);
            }
            None
        }

        #[inline]
        pub(super) fn insert(
            &mut self,
            this: usize,
            epoch: u64,
            host: *const host::HostPipeline,
            flags: u8,
        ) {
            let clean_flags = flags & !FLAG_MRU_WAY1;
            let set = &mut self.sets[Self::index(this)];
            if set.ways[0].this == this && set.ways[0].epoch == epoch {
                set.ways[0] = Way { this, epoch, host, flags: clean_flags };
                return;
            }
            if set.ways[1].this == this && set.ways[1].epoch == epoch {
                set.ways[1] = Way { this, epoch, host, flags: clean_flags };
                set.ways[0].flags |= FLAG_MRU_WAY1;
                return;
            }
            let slot = if set.ways[0].epoch != epoch {
                0
            } else if set.ways[1].epoch != epoch {
                1
            } else if (set.ways[0].flags & FLAG_MRU_WAY1) != 0 {
                0
            } else {
                1
            };
            set.ways[slot] = Way { this, epoch, host, flags: clean_flags };
            if slot == 0 {
                set.ways[0].flags &= !FLAG_MRU_WAY1;
            } else {
                set.ways[0].flags |= FLAG_MRU_WAY1;
            }
        }

        #[inline]
        pub(super) fn mark_bound(&mut self, this: usize, epoch: u64) {
            let set = &mut self.sets[Self::index(this)];
            if set.ways[0].this == this && set.ways[0].epoch == epoch {
                set.ways[0].flags |= FLAG_BOUND;
            } else if set.ways[1].this == this && set.ways[1].epoch == epoch {
                set.ways[1].flags |= FLAG_BOUND;
            }
        }
    }

    thread_local! {
        static TLS: UnsafeCell<Cache> = const { UnsafeCell::new(Cache::new()) };
    }

    #[inline]
    pub(super) fn encode_water(role: scatter::Role) -> u8 {
        match role {
            scatter::Role::None => 0,
            scatter::Role::Scatter => 1 << FLAG_WATER_SHIFT,
            scatter::Role::UnderWater => 2 << FLAG_WATER_SHIFT,
        }
    }

    #[inline]
    pub(super) fn decode_water(flags: u8) -> scatter::Role {
        match (flags & FLAG_WATER_MASK) >> FLAG_WATER_SHIFT {
            1 => scatter::Role::Scatter,
            2 => scatter::Role::UnderWater,
            _ => scatter::Role::None,
        }
    }

    #[inline]
    pub(super) fn lookup(this: usize) -> Option<Way> {
        let epoch = pso_cache_epoch();
        TLS.with(|cell| {
            // SAFETY: thread-local, non-reentrant pure lookup.
            unsafe { &mut *cell.get() }.get(this, epoch)
        })
    }

    #[inline]
    pub(super) fn store(this: usize, epoch: u64, host: *const host::HostPipeline, flags: u8) {
        TLS.with(|cell| {
            // SAFETY: thread-local, non-reentrant pure store.
            unsafe { &mut *cell.get() }.insert(this, epoch, host, flags);
        });
    }

    #[inline]
    pub(super) fn mark_bound(this: usize) {
        let epoch = pso_cache_epoch();
        TLS.with(|cell| {
            // SAFETY: thread-local, non-reentrant pure flag update.
            unsafe { &mut *cell.get() }.mark_bound(this, epoch);
        });
    }
}

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

#[cold]
fn first_bind_log(this: This, p: &Pipeline) {
    let frame = crate::frame::current();
    #[cfg(windows)]
    crate::host::last_file::first_bind(
        p.shaders.iter().any(|s| s.stage == "compute"),
        p.shaders.iter().map(|s| s.hash.as_str()),
    );
    for shader in &p.shaders {
        tracing::info!(
            pipeline = ?this,
            frame,
            stage = shader.stage,
            size = shader.container_len,
            hash = %shader.hash,
            "first bind"
        );
    }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    if pso_lookup_fast() {
        #[cfg(windows)]
        if let Some(way) = pso_tls::lookup(this as usize)
            && (way.flags & pso_tls::FLAG_BOUND) != 0
        {
            return;
        }
        let p = pipeline(this);
        // Read-only Shared-state check avoids unconditional LOCK XCHG cache-line
        // bouncing across all 12 parallel list workers on every SetPipelineState.
        if p.bound.load(Ordering::Relaxed) {
            #[cfg(windows)]
            pso_tls::mark_bound(this as usize);
            return;
        }
        if p.bound.swap(true, Ordering::Relaxed) {
            #[cfg(windows)]
            pso_tls::mark_bound(this as usize);
            return;
        }
        #[cfg(windows)]
        pso_tls::mark_bound(this as usize);
        first_bind_log(this, p);
        return;
    }
    let p = pipeline(this);
    #[cfg(windows)]
    if crate::pm4_fast::on() && p.bound.load(Ordering::Relaxed) {
        return;
    }
    if p.bound.swap(true, Ordering::Relaxed) {
        return;
    }
    first_bind_log(this, p);
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    if !pso_lookup_fast() {
        return make::ready(&pipeline(this).host);
    }
    let key = this as usize;
    if let Some(way) = pso_tls::lookup(key) {
        if (way.flags & pso_tls::FLAG_READY) != 0 {
            // SAFETY: `way.epoch == current PSO_CACHE_EPOCH` proves no `Pipeline` was dropped
            // since `way` was inserted, so `this` is the exact same live `Pipeline` borrowed
            // for `'a`, and `way.host` points into its immutable `OnceLock<Option<HostPipeline>>`.
            return Some(unsafe { &*way.host });
        }
        if (way.flags & pso_tls::FLAG_LEFT_OUT) != 0 {
            make::note_left_out_fast();
            return None;
        }
        if (way.flags & pso_tls::FLAG_REFUSED) != 0 {
            return None;
        }
    }
    let epoch_before = pso_cache_epoch();
    let p = pipeline(this);
    let result = make::ready(&p.host);
    let mut base_flags = pso_tls::encode_water(p.host.water);
    if p.builder {
        base_flags |= pso_tls::FLAG_BUILDER;
    }
    if p.bound.load(Ordering::Relaxed) {
        base_flags |= pso_tls::FLAG_BOUND;
    }
    // Never cache `Pending` (`made.get().is_none()`); only cache finalized states.
    if let Some(hp) = result {
        let epoch_now = pso_cache_epoch();
        pso_tls::store(key, epoch_now, std::ptr::from_ref(hp), base_flags | pso_tls::FLAG_READY);
        return Some(hp);
    }
    if p.host.is_left_out() {
        pso_tls::store(key, epoch_before, std::ptr::null(), base_flags | pso_tls::FLAG_LEFT_OUT);
    } else if p.host.is_refused() {
        let epoch_now = pso_cache_epoch();
        pso_tls::store(key, epoch_now, std::ptr::null(), base_flags | pso_tls::FLAG_REFUSED);
    }
    None
}

/// Non-blocking prefetch of `this` onto the pipeline worker pool.
#[cfg(windows)]
pub(crate) fn prefetch(this: This) {
    if this.is_null() {
        return;
    }
    make::prefetch(&pipeline(this).host);
}

/// The title pipeline's role for the in-scattering gate (`scatter`), decided when it was
/// created: known before any host pipeline is looked up or made (`Role::None` for none bound).
#[cfg(windows)]
pub(crate) fn water_role(this: This) -> scatter::Role {
    if this.is_null() {
        return scatter::Role::None;
    }
    if pso_lookup_fast()
        && let Some(way) = pso_tls::lookup(this as usize)
    {
        return pso_tls::decode_water(way.flags);
    }
    pipeline(this).host.water
}

/// Whether one of the containers of the title pipeline `this` is one `f`
/// picks (false for none bound). Known at the call, before any host
/// pipeline is made.
#[cfg(windows)]
pub(crate) fn shaders_any(this: This, f: impl Fn(&Shader) -> bool) -> bool {
    !this.is_null() && pipeline(this).shaders.iter().any(|s| f(s))
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Draws and dispatches asked of pipelines left out on purpose since the last
/// call (ray-tracing passes without the structure builder).
#[cfg(windows)]
pub(crate) fn take_left_out() -> u64 {
    make::take_left_out()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(all(windows, feature = "diagnostics"))]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skipped_shader(p: &Pipeline) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    p.shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(pipeline(this)).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    crate::capture::op(0, || format!("DROPPED {why}"));
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = Arc::new(make::Pending::new(shaders.clone(), graphics));
    #[cfg(windows)]
    known::note(host.key(), &shaders, host.graphics.as_deref());
    #[cfg(windows)]
    let host = warmup::take(host);
    #[cfg(windows)]
    make::early(&host);
    #[cfg(windows)]
    let builder = of_builder(&shaders);
    #[cfg(windows)]
    if builder {
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(host.clone());
        b.whole = false;
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        builder,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = if pso_lookup_fast() {
        Vec::with_capacity(2)
    } else {
        Vec::new()
    };
    #[cfg(windows)]
    let mut graphics = host::GraphicsState::default();
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(copy(stage, code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, desc.stream.add(at))
        };
        at += size;
    }
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        iid,
        out,
    )
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
pub mod known;
#[cfg(windows)]
mod library;
#[cfg(windows)]
mod make;
#[cfg(windows)]
pub(crate) mod scatter;
#[cfg(windows)]
mod warmup;
#[cfg(windows)]
pub(crate) mod samplers;

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
/// With `VICTORY_CACHE_DIET=1`, also drops post-load DXIL blobs and evicts
/// never-bound early PSOs off-thread.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
    if cache_diet() {
        sweep_dxil();
        make::evict_unused_early();
    }
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Pipeline library status (`loaded`/`new_empty`/`rejected_empty`/`unavailable`/`pending`),
/// file bytes loaded, pipelines loaded from library, and pipelines compiled.
#[cfg(windows)]
pub(crate) fn library_stats() -> (&'static str, u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        library::status_label(),
        library::BLOB.load(Relaxed),
        library::LOADED.load(Relaxed),
        library::MADE.load(Relaxed),
    )
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    library::use_pipeline_cache(dir);
    warmup::init();
}

/// Title exit and close-save watchdog durations in seconds. Zero disables the
/// corresponding deadline. Either watchdog can interrupt a pipeline save.
#[cfg(windows)]
pub fn shutdown_deadlines() -> (u32, u32) {
    static SECONDS: OnceLock<(u32, u32)> = OnceLock::new();
    *SECONDS.get_or_init(|| {
        let seconds = |key| shutdown_seconds(std::env::var(key).ok().as_deref());
        (seconds("VICTORY_EXIT_DEADLINE_S"), seconds("VICTORY_CLOSE_SAVE_S"))
    })
}

#[cfg(windows)]
fn shutdown_seconds(value: Option<&str>) -> u32 {
    value.and_then(|s| s.trim().parse().ok()).unwrap_or(120)
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    library::save(true);
}

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    #[test]
    fn shutdown_deadline_settings() {
        assert_eq!(super::shutdown_seconds(None), 120);
        assert_eq!(super::shutdown_seconds(Some("-1")), 120);
        assert_eq!(super::shutdown_seconds(Some(" 7 ")), 7);
        assert_eq!(super::shutdown_seconds(Some("0")), 0);
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    use super::*;
    use crate::object::{S_OK, slot};

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.with_container(|b| b.to_vec())))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    #[test]
    fn pso_lookup_fast_is_strictly_off_when_unset() {
        assert!(!pso_lookup_fast());
        with_pso_lookup_fast(true, || assert!(pso_lookup_fast()));
        with_pso_lookup_fast(false, || assert!(!pso_lookup_fast()));
        assert!(!pso_lookup_fast());
    }

    #[cfg(windows)]
    #[test]
    fn pso_tls_cache_eviction_collision_flags_and_epoch_invalidation() {
        let mut cache = pso_tls::Cache::new();
        let epoch = 42u64;

        // Find 3 distinct synthetic addresses that map to the EXACT same set index.
        let base = 0x1000_0000usize;
        let target_set = pso_tls::Cache::index(base);
        let mut same_set = vec![base];
        let mut probe = base + 64;
        while same_set.len() < 3 {
            if pso_tls::Cache::index(probe) == target_set {
                same_set.push(probe);
            }
            probe += 64;
        }
        let (a, b, c) = (same_set[0], same_set[1], same_set[2]);
        let hp_a = 0x1111usize as *const host::HostPipeline;
        let hp_b = 0x2222usize as *const host::HostPipeline;
        let hp_c = 0x3333usize as *const host::HostPipeline;

        let flags_a = pso_tls::FLAG_READY
            | pso_tls::FLAG_BUILDER
            | pso_tls::FLAG_BOUND
            | pso_tls::encode_water(scatter::Role::Scatter);
        let flags_b = pso_tls::FLAG_READY | pso_tls::encode_water(scatter::Role::UnderWater);
        let flags_c = pso_tls::FLAG_LEFT_OUT | pso_tls::FLAG_BOUND;

        // Insert A (way 0) and B (way 1): both hit, flags round-trip exactly.
        cache.insert(a, epoch, hp_a, flags_a);
        cache.insert(b, epoch, hp_b, flags_b);
        let wa = cache.get(a, epoch).expect("A must hit");
        assert_eq!(wa.host, hp_a);
        assert_ne!(wa.flags & pso_tls::FLAG_READY, 0);
        assert_ne!(wa.flags & pso_tls::FLAG_BUILDER, 0);
        assert_ne!(wa.flags & pso_tls::FLAG_BOUND, 0);
        assert_eq!(pso_tls::decode_water(wa.flags), scatter::Role::Scatter);

        // A was just touched -> A is MRU, B is LRU. Inserting C must evict B, keeping A!
        cache.insert(c, epoch, hp_c, flags_c);
        assert!(cache.get(a, epoch).is_some(), "MRU entry A must survive eviction");
        assert!(cache.get(c, epoch).is_some(), "new entry C must hit");
        assert!(cache.get(b, epoch).is_none(), "LRU entry B must be evicted");

        // Touch C (now MRU), mark A bound, verify B re-insertion evicts A (now LRU).
        let wc = cache.get(c, epoch).unwrap();
        assert_ne!(wc.flags & pso_tls::FLAG_LEFT_OUT, 0);
        assert_eq!(pso_tls::decode_water(wc.flags), scatter::Role::None);
        cache.insert(b, epoch, hp_b, flags_b);
        assert!(cache.get(c, epoch).is_some(), "MRU entry C must survive");
        assert!(cache.get(b, epoch).is_some(), "re-inserted B must hit");
        assert!(cache.get(a, epoch).is_none(), "LRU entry A must be evicted");

        // O(1) epoch invalidation: bumping epoch immediately misses all old entries.
        assert!(cache.get(b, epoch + 1).is_none());
        assert!(cache.get(c, epoch + 1).is_none());
    }

    #[cfg(windows)]
    static PSO_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[cfg(windows)]
    #[test]
    fn pso_pending_to_ready_and_pipeline_drop_invalidation() {
        let _lock = PSO_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Create a real Pipeline whose Pending is held in MAKING (not yet completed).
        let raw_box = Box::new(Pipeline {
            object: Object::new(&FUNCTIONS),
            packet: [0; 8],
            shaders: Vec::new(),
            bound: std::sync::atomic::AtomicBool::new(false),
            host: Arc::new(make::Pending::new(Vec::new(), None)),
            builder: false,
        });
        let p_this: This = Box::into_raw(raw_box).cast();
        // Set COM refcount = 1 so `release()` frees it cleanly at the end.
        object::add_ref(p_this);

        with_pso_lookup_fast(true, || {
            // 1. Hold Pending in MAKING (unfinalized): must NEVER be cached as ready or refused.
            pipeline(p_this).host.test_mark_making();
            assert!(pso_tls::lookup(p_this as usize).is_none());

            // 2. Finalize Pending -> Some(None) (refused) and bump epoch (as make worker does).
            pipeline(p_this).host.test_finish_none();
            bump_pso_cache_epoch();

            // 3. Call `bound()` + `host_pipeline()`: now finalized -> cached as FLAG_REFUSED + FLAG_BOUND.
            bound(p_this);
            assert!(host_pipeline(p_this).is_none());
            let way = pso_tls::lookup(p_this as usize).expect("finalized refused pipeline should be cached");
            assert_ne!(way.flags & pso_tls::FLAG_REFUSED, 0);
            assert_ne!(way.flags & pso_tls::FLAG_BOUND, 0);

            // 4. Verify Pipeline::drop bumps PSO_CACHE_EPOCH and invalidates TLS immediately.
            let epoch_before_drop = pso_cache_epoch();
            let addr = p_this as usize;
            assert_eq!(release(p_this), 0);
            assert!(
                pso_cache_epoch() > epoch_before_drop,
                "dropping Pipeline must bump PSO_CACHE_EPOCH"
            );
            assert!(
                pso_tls::lookup(addr).is_none(),
                "TLS cache must immediately miss after Pipeline drop (prevents UAF/stale address reuse)"
            );
        });

        // 5. Concurrent Pending -> Ready transition across 12 threads using real OnceLock + epoch.
        let ready_slot: Arc<OnceLock<Box<u64>>> = Arc::new(OnceLock::new());
        let addr_key = std::ptr::from_ref(ready_slot.as_ref()) as usize;
        let observed_ready = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        std::thread::scope(|scope| {
            for _ in 0..12 {
                let slot = ready_slot.clone();
                let hits = observed_ready.clone();
                scope.spawn(move || {
                    with_pso_lookup_fast(true, || {
                        loop {
                            if let Some(w) = pso_tls::lookup(addr_key)
                                && (w.flags & pso_tls::FLAG_READY) != 0
                            {
                                // SAFETY: `ready_slot` outlives this scope and `OnceLock` value never moves.
                                let val = unsafe { *(w.host as *const u64) };
                                assert_eq!(val, 0xDEAD_BEEF_CAFE_BABE);
                                hits.fetch_add(1, Ordering::Relaxed);
                                break;
                            }
                            if let Some(boxed) = slot.get() {
                                let ptr = std::ptr::from_ref(boxed.as_ref()) as *const host::HostPipeline;
                                pso_tls::store(addr_key, pso_cache_epoch(), ptr, pso_tls::FLAG_READY);
                            } else {
                                // Pending: MUST NOT cache!
                                assert!(pso_tls::lookup(addr_key).is_none());
                                std::thread::yield_now();
                            }
                        }
                    });
                });
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
            let _ = ready_slot.set(Box::new(0xDEAD_BEEF_CAFE_BABE));
            bump_pso_cache_epoch();
        });
        assert_eq!(observed_ready.load(Ordering::Relaxed), 12);
    }

    #[cfg(windows)]
    #[test]
    fn pso_concurrent_12_thread_stress_and_left_out_exactness() {
        let _lock = PSO_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Create 128 real Pipelines: half finalized refused, half left_out (like RT resolve).
        let mut pipes = Vec::with_capacity(128);
        for i in 0..128usize {
            let mut pending = make::Pending::new(Vec::new(), None);
            if i % 2 == 0 {
                pending.test_set_left_out("stress test left out");
            } else {
                pending.test_finish_none();
            }
            let raw = Box::new(Pipeline {
                object: Object::new(&FUNCTIONS),
                packet: [0; 8],
                shaders: Vec::new(),
                bound: std::sync::atomic::AtomicBool::new(false),
                host: Arc::new(pending),
                builder: i % 7 == 0,
            });
            let this: This = Box::into_raw(raw).cast();
            object::add_ref(this);
            pipes.push(this as usize);
        }

        // Drain any prior left_out count.
        let _ = take_left_out();
        let pipes = Arc::new(pipes);
        const ITERS: usize = 4_000;
        const THREADS: usize = 12;

        std::thread::scope(|scope| {
            for tid in 0..THREADS {
                let pipes = pipes.clone();
                scope.spawn(move || {
                    with_pso_lookup_fast(true, || {
                        let mut rng = (tid as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                        for _ in 0..ITERS {
                            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            let idx = ((rng >> 33) as usize) & 127;
                            let this = pipes[idx] as This;
                            bound(this);
                            assert!(host_pipeline(this).is_none());
                            assert_eq!(is_builder(this), idx % 7 == 0);
                            assert_eq!(water_role(this), scatter::Role::None);
                        }
                    });
                });
            }
            // Concurrent churn thread creating and releasing short-lived pipelines (bumping epoch).
            scope.spawn(|| {
                with_pso_lookup_fast(true, || {
                    for k in 0..32u8 {
                        let bytes = [k, 0x55, 0xAA, k.wrapping_add(1)];
                        let desc = ComputeHead {
                            root: std::ptr::null(),
                            stage: Bytecode { code: bytes.as_ptr(), size: bytes.len() },
                        };
                        let mut p = std::ptr::null();
                        assert_eq!(create_compute(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p), S_OK);
                        bound(p);
                        assert_eq!(release(p), 0);
                    }
                });
            });
        });

        let left_out = take_left_out();
        assert!(left_out > 0, "left_out striped counter must record left-out hits");

        for &addr in pipes.iter() {
            assert_eq!(release(addr as This), 0);
        }
    }

    #[cfg(windows)]
    #[test]
    fn pso_graphics_state_write_describe_is_bit_identical_to_describe() {
        use std::ffi::CString;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::core::PCSTR;

        let make_state = |depth_bounds: bool, names: &[&str]| {
            let mut g = host::GraphicsState {
                sample_mask: 0x00FF_00AA,
                depth_bounds,
                ..Default::default()
            };
            g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
            g.rasterizer.DepthBias = -5;
            g.targets.NumRenderTargets = 3;
            g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            g.targets.RTFormats[1] = DXGI_FORMAT_R16G16B16A16_FLOAT;
            g.targets.RTFormats[2] = DXGI_FORMAT_R8_UINT;
            g.depth_format = DXGI_FORMAT_D32_FLOAT;
            g.names = names.iter().map(|s| CString::new(*s).unwrap()).collect();
            g.inputs = g
                .names
                .iter()
                .enumerate()
                .map(|(i, n)| D3D12_INPUT_ELEMENT_DESC {
                    SemanticName: PCSTR(n.as_ptr().cast()),
                    SemanticIndex: i as u32,
                    Format: DXGI_FORMAT_R32G32B32_FLOAT,
                    InputSlot: (i % 4) as u32,
                    AlignedByteOffset: i as u32 * 12,
                    InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                    InstanceDataStepRate: 0,
                })
                .collect();
            g
        };

        for (bounds, names) in [
            (false, &[][..]),
            (true, &["POSITION"][..]),
            (false, &["POSITION", "NORMAL", "TEXCOORD", "COLOR"][..]),
            (true, &["QUOTE\"NAME", "BACK\\SLASH", "TAB\tSEM"][..]),
        ] {
            let g = make_state(bounds, names);
            let expected = g.describe();
            let mut actual = String::new();
            g.write_describe(&mut actual);
            assert_eq!(actual, expected, "write_describe diverged for bounds={bounds}, names={names:?}");
            // Verify Pending::new key is bit-identical between OFF and ON!
            let key_off = with_pso_lookup_fast(false, || {
                make::Pending::new(Vec::new(), Some(Box::new(make_state(bounds, names)))).key().to_owned()
            });
            let key_on = with_pso_lookup_fast(true, || {
                make::Pending::new(Vec::new(), Some(Box::new(make_state(bounds, names)))).key().to_owned()
            });
            assert_eq!(key_on, key_off);
        }
    }

    #[cfg(windows)]
    #[test]
    fn pso_lookup_fast_release_microbench() {
        let _lock = PSO_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use std::hint::black_box;
        use std::time::Instant;

        // 1. 12-thread PSO lookup + bound() + water_role() + is_builder() (4,500 draws/f x 4 = 18,000/f).
        const WORKERS: usize = 12;
        const FRAMES: usize = 200;
        const DRAWS_PER_WORKER_FRAME: usize = 4_500 / WORKERS; // 375 draws/worker/frame

        let mut pipes = Vec::with_capacity(64);
        for i in 0..64usize {
            let mut pending = make::Pending::new(Vec::new(), None);
            if i % 8 == 0 {
                pending.test_set_left_out("bench left out");
            } else {
                pending.test_finish_none();
            }
            let raw = Box::new(Pipeline {
                object: Object::new(&FUNCTIONS),
                packet: [0; 8],
                shaders: Vec::new(),
                bound: std::sync::atomic::AtomicBool::new(true), // steady-state already bound
                host: Arc::new(pending),
                builder: false,
            });
            let this: This = Box::into_raw(raw).cast();
            object::add_ref(this);
            pipes.push(this as usize);
        }
        let pipes = Arc::new(pipes);

        let run_pso = |fast: bool| -> f64 {
            let barrier = Arc::new(std::sync::Barrier::new(WORKERS));
            let t0 = Instant::now();
            std::thread::scope(|scope| {
                for tid in 0..WORKERS {
                    let pipes = pipes.clone();
                    let barrier = barrier.clone();
                    scope.spawn(move || {
                        with_pso_lookup_fast(fast, || {
                            // Warm TLS on hot working set before timed loop.
                            for &addr in pipes.iter() {
                                let _ = black_box(host_pipeline(addr as This));
                            }
                            barrier.wait();
                            let mut rng = (tid as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                            let mut acc = 0usize;
                            for _ in 0..(FRAMES * DRAWS_PER_WORKER_FRAME) {
                                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                                let this = pipes[((rng >> 33) as usize) & 63] as This;
                                bound(this);
                                acc ^= usize::from(is_builder(this));
                                acc ^= water_role(this) as usize;
                                acc ^= usize::from(host_pipeline(this).is_some());
                                acc ^= usize::from(host_pipeline(this).is_some());
                            }
                            black_box(acc);
                        });
                    });
                }
            });
            let _ = take_left_out();
            t0.elapsed().as_secs_f64() * 1000.0 / (FRAMES as f64)
        };

        let pso_off_ms = run_pso(false);
        let pso_on_ms = run_pso(true);
        println!(
            "[BENCH] pso_lookup_12w (4500 draws/f, bound+builder+water+2x host_pipeline): legacy={:.4} ms/f | fast={:.4} ms/f | speedup={:.2}x",
            pso_off_ms,
            pso_on_ms,
            pso_off_ms / pso_on_ms.max(1e-9)
        );
        for &addr in pipes.iter() {
            assert_eq!(release(addr as This), 0);
        }

        // 2. 12-thread RootArgs (constants + views + clear on ExecuteIndirect)
        let run_root_args = |fast: bool| -> f64 {
            let barrier = Arc::new(std::sync::Barrier::new(WORKERS));
            let t0 = Instant::now();
            std::thread::scope(|scope| {
                for tid in 0..WORKERS {
                    let barrier = barrier.clone();
                    scope.spawn(move || {
                        with_pso_lookup_fast(fast, || {
                            let mut ra = crate::root_args::RootArgs::default();
                            let c0 = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
                            let c1 = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 99];
                            let c_ps = [42u32, 43, 44, 45];
                            barrier.wait();
                            let mut changed = 0usize;
                            for i in 0..(FRAMES * DRAWS_PER_WORKER_FRAME) {
                                if (i & 3) == 0 {
                                    ra.clear();
                                }
                                let vals = if ((i + tid) & 1) == 0 { &c0 } else { &c1 };
                                changed += usize::from(ra.constants(0, vals));
                                changed += usize::from(ra.constants(1, &c_ps));
                                changed += usize::from(ra.view(2, crate::root_args::Kind::Cbv, 0x1000));
                                changed += usize::from(ra.view(3, crate::root_args::Kind::Srv, 0x2000 + ((i & 3) as u64) * 64));
                                changed += usize::from(ra.view(4, crate::root_args::Kind::Table, 0x4000));
                                changed += usize::from(ra.view(5, crate::root_args::Kind::Table, 0x8000));
                            }
                            black_box(changed);
                        });
                    });
                }
            });
            t0.elapsed().as_secs_f64() * 1000.0 / (FRAMES as f64)
        };

        let ra_off_ms = run_root_args(false);
        let ra_on_ms = run_root_args(true);
        println!(
            "[BENCH] root_args_12w (4500 draws/f, 2 consts + 4 views + clear): legacy={:.4} ms/f | fast={:.4} ms/f | speedup={:.2}x",
            ra_off_ms,
            ra_on_ms,
            ra_off_ms / ra_on_ms.max(1e-9)
        );

        // 3. indirect::batch::Table::place (4,277 indirects/f across ~32 batches)
        let run_batch = |fast: bool| -> f64 {
            let mut mem = vec![0u32; (crate::indirect::batch::TABLE / 4) as usize];
            let t0 = Instant::now();
            with_pso_lookup_fast(fast, || {
                let mut acc = 0u64;
                for _ in 0..FRAMES {
                    for b in 0..32u64 {
                        // SAFETY: `mem` holds `TABLE` bytes, 4-byte aligned.
                        let mut table = unsafe {
                            crate::indirect::batch::Table::new(
                                mem.as_mut_ptr().cast::<u8>(),
                                0,
                                [10, 20, 30, 40],
                            )
                        };
                        for j in 0..134u64 {
                            let src = [10, 20, 30, 40][(j & 3) as usize];
                            let off = ((j % 48) + (b & 3)) * 16;
                            if let Some(p) = table.place(src, off, 2) {
                                acc ^= p;
                            }
                        }
                    }
                }
                black_box(acc);
            });
            t0.elapsed().as_secs_f64() * 1000.0 / (FRAMES as f64)
        };

        let batch_off_ms = run_batch(false);
        let batch_on_ms = run_batch(true);
        println!(
            "[BENCH] indirect_batch_table (4288 places/f): legacy={:.4} ms/f | fast={:.4} ms/f | speedup={:.2}x",
            batch_off_ms,
            batch_on_ms,
            batch_off_ms / batch_on_ms.max(1e-9)
        );

        // 4. GraphicsState BLAKE3 key hashing (5,000 pipelines)
        let mut g = host::GraphicsState::default();
        g.targets.NumRenderTargets = 2;
        let run_key_hash = |fast: bool| -> f64 {
            let t0 = Instant::now();
            with_pso_lookup_fast(fast, || {
                let mut acc = 0u8;
                for _ in 0..5_000 {
                    let mut h = blake3::Hasher::new();
                    if fast {
                        struct W<'a>(&'a mut blake3::Hasher);
                        impl std::fmt::Write for W<'_> {
                            fn write_str(&mut self, s: &str) -> std::fmt::Result {
                                self.0.update(s.as_bytes());
                                Ok(())
                            }
                        }
                        g.write_describe(&mut W(&mut h));
                    } else {
                        h.update(g.describe().as_bytes());
                    }
                    acc ^= h.finalize().as_bytes()[0];
                }
                black_box(acc);
            });
            t0.elapsed().as_secs_f64() * 1000.0
        };
        let key_off_ms = run_key_hash(false);
        let key_on_ms = run_key_hash(true);
        println!(
            "[BENCH] graphics_key_hash (5000 pipelines): legacy={:.3} ms | fast={:.3} ms | speedup={:.2}x",
            key_off_ms,
            key_on_ms,
            key_off_ms / key_on_ms.max(1e-9)
        );

        // 5. 12-thread texture::next_texture_after (12,000 root SRV queries/f)
        crate::texture::bench_live_next_after_12w();
        // 6. 12-thread resource::texture_at_existing placed texture lookup (12,000 lookups/f)
        crate::resource::bench_placed_textures_12w();
    }

    #[test]
    fn ram_tex_deep_cache_diet_defaults_flags_and_dxil_drop() {
        use std::ffi::OsStr;
        assert!(!cache_diet_from(None));
        assert!(!cache_diet_from(Some(OsStr::new(""))));
        assert!(!cache_diet_from(Some(OsStr::new("0"))));
        assert!(cache_diet_from(Some(OsStr::new("1"))));

        #[cfg(windows)]
        {
            let rt = Shader::for_test(
                "compute",
                "0011223344556677",
                b"dummy CS_RaytracingResolve shader".to_vec(),
                OnceLock::new(),
            );
            assert_eq!(rt.container_len(), b"dummy CS_RaytracingResolve shader".len());
            assert_ne!(rt.compute_flags, 0);

            let plain = Shader::for_test(
                "pixel",
                "8899aabbccddeeff",
                b"ordinary pixel shader".to_vec(),
                OnceLock::new(),
            );
            assert_eq!(plain.compute_flags, 0);
            assert!(plain.container_eq(&Shader::for_test(
                "pixel",
                "8899aabbccddeeff",
                b"ordinary pixel shader".to_vec(),
                OnceLock::new(),
            )));
            assert!(!plain.container_eq(&rt));

            // Verify `dxil_store` drop reclaims bytes cleanly.
            let translated = Translated {
                host: victory_shader::emit::HostShader {
                    stage: victory_shader::HwStage::Ps,
                    dxil: Vec::new(),
                    user_data: Vec::new(),
                    root_cbvs: Vec::new(),
                    root_srvs: Vec::new(),
                    root_uavs: Vec::new(),
                    samplers: Vec::new(),
                    static_samplers: Vec::new(),
                    root_indexed_views: Vec::new(),
                    marks: Default::default(),
                    ray_queries: Default::default(),
                },
                dxil_store: std::sync::RwLock::new(Some(vec![0xAB; 4096])),
                threads: None,
                used: Vec::new(),
                tables: crate::draw::TablePlan::new(&[], &[]),
                stores: false,
                stores_by_address: false,
                picks: Default::default(),
            };
            assert_eq!(translated.dxil_len(), 4096);
            assert_eq!(translated.drop_dxil(), 4096);
            assert_eq!(translated.dxil_len(), 0);
            assert_eq!(translated.drop_dxil(), 0);
        }
    }

    #[test]
    fn ram_stack_cache_diet_suite() {
        ram_tex_deep_cache_diet_defaults_flags_and_dxil_drop();
    }
}
