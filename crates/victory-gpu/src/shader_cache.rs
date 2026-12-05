//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by the translator
//! (the BLAKE3 of its sources) and its settings, so a changed translator
//! never serves an old translation. Entries go through
//! `victory-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::{HostShader, ScrubReplacement, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    #[cfg(windows)]
    crate::pipeline::samplers::use_folder(dir.with_file_name("pipelines"));
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What identifies a translation beside its container: the translator
/// (the BLAKE3 of its sources, `build.rs`), the settings it runs with, and
/// what it was told of the host. Not our executable: a rebuild of anything
/// else used to translate every shader again.
fn build() -> [u8; 32] {
    // The view heap's null slot differs by host GPU: a translation cached
    // without the clamp must not be served (`host_settings` below).
    crate::descriptor::host::probe_view_limit();
    static FIXED: OnceLock<Vec<u8>> = OnceLock::new();
    let fixed = FIXED.get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut bytes = env!("VICTORY_TRANSLATOR").as_bytes().to_vec();
        bytes.extend_from_slice(&limit.to_le_bytes());
        // Which group barriers wait is part of the translation too.
        bytes.push(victory_shader::emit::group_sync());
        // So are the switches that pick the form of a wave64 program:
        // without them here a run with `VICTORY_WAVE_WIDE=0` was
        // served the translations an earlier run of the same
        // executable had cached with the switch unset.
        for name in [
            "VICTORY_WAVE_WIDE",
            "VICTORY_WATER_VOLUME_PORTALS",
            "VICTORY_WAVE_DEEP_SKIPS",
            "VICTORY_WAVE_OWN_BITS",
            "VICTORY_WAVE_LOCAL",
            "VICTORY_LDS_WRITE_ONLY_OK",
            "VICTORY_F16_NEAREST",
            "VICTORY_FILTER_3D",
            "VICTORY_HELPER_OWN",
            "VICTORY_FIRSTLANE_OWN",
            "VICTORY_FIRST_HALF",
            "VICTORY_STRICT_JOINS",
            "VICTORY_MESH_OUTPUT_STRICT",
            "VICTORY_BVH_FENCES",
            "VICTORY_BVH_BOUNDS",
            "VICTORY_BVH_MISS",
            "VICTORY_NAN_SCRUB",
            "VICTORY_THREAD_TICKET",
            "VICTORY_LDS_LOOP_ATOMICS",
            "VICTORY_LDS_BOUNDS",
            "VICTORY_LDS_BOUNDS_EXEMPT",
        ] {
            bytes.extend_from_slice(name.as_bytes());
            bytes.push(b'=');
            if let Some(value) = std::env::var_os(name) {
                bytes.extend_from_slice(value.as_encoded_bytes());
            }
            bytes.push(0);
        }
        // So is whether pixel programs keep the console's early depth test
        // (`VICTORY_EARLY_DEPTH=1`): only while it is on, so that the
        // translations cached without it are still served without it.
        if victory_shader::emit::early_depth() {
            tracing::info!(
                "VICTORY_EARLY_DEPTH=1: pixel programs whose console code tests depth before them get the host's early depth-stencil test"
            );
            bytes.extend_from_slice(b"VICTORY_EARLY_DEPTH=1");
            bytes.push(0);
        }
        // And the NaN scrub (`VICTORY_NAN_SCRUB=1`), only while it is on, as above.
        if std::env::var_os("VICTORY_NAN_SCRUB").is_some_and(|v| v == "1") {
            bytes.extend_from_slice(b"VICTORY_NAN_SCRUB=1");
            bytes.push(0);
        }
        // Strict bitwise NaN/Inf scrub + clamp_hdr NaN->0 + integer-view-guarded
        // R11G11B10 UAV clamp + bufferStore.f32 scrub (`VICTORY_NAN_SCRUB_STRICT=1`,
        // opt-in): keyed only while on so default cached translations stay valid.
        // Tag `1v2` invalidates RT4's unguarded `clamp_uav_hdr` translations that
        // corrupted `R9G9B9E5` GI/reflection `R32_UINT` stores to `0x477C_0000`.
        if victory_shader::emit::nan_scrub_strict() {
            bytes.extend_from_slice(b"VICTORY_NAN_SCRUB_STRICT=1v2\0");
        }
        // And the trees' instance culling widened (`VICTORY_TREE_CULL=1`), only
        // while it is on, as above.
        if victory_shader::emit::tree_cull() {
            bytes.extend_from_slice(b"VICTORY_TREE_CULL=1");
            bytes.push(0);
        }
        if victory_shader::emit::irradiance_exact() {
            bytes.extend_from_slice(b"VICTORY_IRRADIANCE_EXACT=1\0");
        }
        if victory_shader::fold::enabled() {
            bytes.extend_from_slice(b"VICTORY_MESHLET_FOLDED=1\0");
        }
        // And the LDS analysis' three further proofs (`VICTORY_LDS_PROOFS=1`),
        // only while they are on, as above.
        if victory_shader::emit::lds_proofs() {
            bytes.extend_from_slice(b"VICTORY_LDS_PROOFS=1");
            bytes.push(0);
        }
        // Opt-in reflection shader quality/correctness bundle (`VICTORY_REFLECT_SHADERS=1`)
        // and exact wave64 folding for reflection resolves (`VICTORY_EXACT64`), each
        // appended only while active so unset keeps the rel/v2.2-tester cache key.
        if victory_shader::emit::reflect_shaders() {
            bytes.extend_from_slice(b"VICTORY_REFLECT_SHADERS=1");
            bytes.push(0);
        }
        if let Some(exact64) = victory_shader::emit::exact64_key() {
            bytes.extend_from_slice(b"VICTORY_EXACT64=");
            bytes.extend_from_slice(exact64.as_bytes());
            bytes.push(0);
        }
        // And the LDS analysis' commuting atomics (`VICTORY_LDS_COMMUTE=1`), only
        // while it is on, as above.
        if victory_shader::emit::lds_commute() {
            bytes.extend_from_slice(b"VICTORY_LDS_COMMUTE=1");
            bytes.push(0);
        }
        // Packed 32-bit texel stores emitted as integer stores
        // (`VICTORY_PACKED_TEXEL_STORE=1`, upstream 033c372): keyed only while
        // on so default cached translations stay valid.
        if victory_shader::emit::packed_texel_store() {
            bytes.extend_from_slice(b"VICTORY_PACKED_TEXEL_STORE=1\0");
        }
        // And which clean-up passes ran over the translated code.
        bytes.extend_from_slice(&victory_shader::emit::shader_opt().to_le_bytes());
        // Ray-tracing node tests answering no hit (`VICTORY_BVH_NO_HIT=1`,
        // opt-in; off by default and never active with `VICTORY_BVH_BUILDER=1`).
        // Keyed only when active so default full-traversal caches stay valid.
        if victory_shader::emit::bvh_no_hit() {
            bytes.extend_from_slice(b"VICTORY_BVH_NO_HIT=1\0");
        }
        // And the marks shaders store (`VICTORY_SAMPLED_MARKS=1`, write marks
        // `VICTORY_WRITE_MARKS=1`), each only while it is on, as above.
        if victory_shader::emit::sampled_marks_on() {
            bytes.extend_from_slice(b"VICTORY_SAMPLED_MARKS=1\0");
        }
        if victory_shader::emit::write_marks_on() {
            bytes.extend_from_slice(b"VICTORY_WRITE_MARKS=1\0");
        }
        // Shadow programs answered as occluded under VICTORY_BVH_MISS or
        // VICTORY_BVH_NO_HIT (`VICTORY_BVH_MISS_SHADE=1`, opt-in): keyed only
        // while on, so the caches made without it stay valid.
        if victory_shader::emit::bvh_miss_shade() {
            bytes.extend_from_slice(b"VICTORY_BVH_MISS_SHADE=1\0");
        }
        // Hardware ray tracing (`VICTORY_HW_RT=1`, opt-in; off by default):
        // keyed only while on, so non-RT shader caches stay separate.
        if victory_shader::emit::hw_rt() {
            bytes.extend_from_slice(b"VICTORY_HW_RT=1\0");
            if !victory_shader::emit::hw_rt_lift() {
                bytes.extend_from_slice(b"VICTORY_HW_RT_LIFT=0\0");
            }
            if victory_shader::emit::hwrt_min_t() {
                bytes.extend_from_slice(b"VICTORY_HWRT_MIN_T=1\0");
            }
        }
        bytes
    });
    let mut hash = blake3::Hasher::new();
    hash.update(fixed);
    for value in victory_shader::emit::host_settings() {
        hash.update(&value.to_le_bytes());
    }
    if victory_shader::emit::amd_size_handle() {
        hash.update(b"VICTORY_AMD_SIZE_HANDLE=1");
    }
    *hash.finalize().as_bytes()
}

/// What tells one set of translations from another ([`build`]).
pub(crate) fn translation() -> [u8; 32] {
    build()
}

/// Hex string of [`build`], used to stamp the RT-isolated host pipeline
/// library so stale libraries from older translator/RT flags are skipped.
pub(crate) fn build_key_hex() -> String {
    blake3::Hash::from_bytes(build()).to_hex().to_string()
}

/// Puts the translation of `container` into the cache before any title asks
/// for it (`victory shaders`): whether it was there already, or why it does
/// not translate. The host is opened first, as a run does: what the card
/// can do decides the form of some programs.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    let _ = crate::host::host();
    let misses = MISSES.load(Ordering::Relaxed);
    host_shader(container)?;
    // (Counts other threads' misses too: the caller only adds them up.)
    Ok(MISSES.load(Ordering::Relaxed) == misses)
}

/// The translation of a console shader container, from the cache when
/// there is one: with write marks if they are on.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    host_shader_marked(container, victory_shader::emit::write_marks_on())
}

/// What tells translations with write marks (`marks`) from those of the same
/// build without ([`build`]).
fn marked_build(build: [u8; 32], marks: bool) -> [u8; 32] {
    if !marks {
        return build;
    }
    let mut hash = blake3::Hasher::new();
    hash.update(&build);
    hash.update(b"write marks");
    *hash.finalize().as_bytes()
}

/// Only the programs that change translation get a different cache entry.
fn scrub_build(build: [u8; 32], mode: ScrubReplacement) -> [u8; 32] {
    let suffix: &[u8] = match mode {
        ScrubReplacement::Zero => return build,
        ScrubReplacement::One => b"nan scrub one",
        ScrubReplacement::Finite => b"nan scrub finite",
    };
    let mut hash = blake3::Hasher::new();
    hash.update(&build);
    hash.update(suffix);
    *hash.finalize().as_bytes()
}

/// [`host_shader`], with write marks or without (`marks`; a pipeline whose
/// stages with them would need more root dwords than there are).
pub(crate) fn host_shader_marked(container: &[u8], marks: bool) -> Result<HostShader, String> {
    // (The container's name as run logs give it, for the settings that name programs.)
    let hash = blake3::hash(container).to_hex();
    let name = &hash[..16];
    let translate = |c: &[u8]| {
        victory_shader::emit::with_program(name, || victory_shader::emit::translate(c, marks))
            .map_err(|e| e.to_string())
    };
    let shader = match CACHE.get() {
        Some(cache) => {
            let mut key = scrub_build(marked_build(build(), marks), victory_shader::emit::scrub_replacement(name));
            // LOCAL (port of victory-proud 85fc0f70): so is a shader named in
            // `VICTORY_WAVE_WIDE_ONLY` or `VICTORY_WAVE_PAIRS_ONLY` (which take another
            // form for it): naming one there translates it again, and no other.
            if let Some(marks) = list_marks(name, &|n| std::env::var(n).ok()) {
                let mut h = blake3::Hasher::new();
                h.update(&key);
                h.update(b"named in a form's list");
                h.update(&marks);
                key = *h.finalize().as_bytes();
            }
            cached(cache, &key, container, translate)
        }
        None => translate(container),
    }?;
    // Its static samplers into the list every process makes them from.
    #[cfg(windows)]
    crate::pipeline::samplers::know(&shader.static_samplers);
    Ok(shader)
}

/// The lists of forms `name` (16 hex digits of the container's BLAKE3) is
/// named in, with the paired form's float mode and raw-section switch when it
/// is in that list; `None` when in none, so the key of every other shader stays.
fn list_marks(name: &str, var: &dyn Fn(&str) -> Option<String>) -> Option<Vec<u8>> {
    let named = |list: &str| {
        var(list).is_some_and(|v| v.to_ascii_lowercase().split(',').any(|h| h.trim() == name))
    };
    let mut marks = Vec::new();
    if named("VICTORY_WAVE_WIDE_ONLY") {
        marks.extend_from_slice(b"wide;");
    }
    if named("VICTORY_WAVE_PAIRS_ONLY") {
        marks.extend_from_slice(b"pairs=");
        marks.extend_from_slice(var("VICTORY_WAVE_PAIRS_FP32").unwrap_or_default().as_bytes());
        marks.extend_from_slice(b";raw=");
        marks.extend_from_slice(var("VICTORY_WAVE_PAIRS_RAW").unwrap_or_default().as_bytes());
        marks.push(b';');
    }
    (!marks.is_empty()).then_some(marks)
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[32..]).map_err(anyhow::Error::msg)?;
        Ok(encode(&shader))
    }
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        if let Some(shader) = std::fs::read(&path).ok().and_then(|b| decode(&b)) {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

const MAGIC: &[u8; 4] = b"VSH2";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    // What write marks cover.
    let m = &s.marks;
    for v in [u32::from(m.complete), m.counted, m.ticked] {
        word(&mut out, v);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    let q = &s.ray_queries;
    if *q != victory_shader::emit::RayQueries::default() {
        word(&mut out, q.tlas_srvs.len() as u32);
        for &(tlas, table, dword) in &q.tlas_srvs {
            word(&mut out, u32::from(tlas));
            word(&mut out, u32::from(table));
            word(&mut out, dword);
        }
        word(&mut out, u32::from(q.found[0]) | u32::from(q.found[1]) << 16);
        word(&mut out, u32::from(q.lifted[0]) | u32::from(q.lifted[1]) << 16);
        let why = q.why.as_deref().map(str::as_bytes).unwrap_or_default();
        word(&mut out, why.len() as u32);
        out.extend(why);
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let marks = victory_shader::emit::MarkReport {
        complete: match r.word()? {
            0 => false,
            1 => true,
            _ => return None,
        },
        counted: r.word()?,
        ticked: r.word()?,
    };
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let mut ray_queries = victory_shader::emit::RayQueries::default();
    if !r.0.is_empty() {
        let n = r.word()? as usize;
        if n > 256 {
            return None;
        }
        for _ in 0..n {
            ray_queries.tlas_srvs.push((
                u8::try_from(r.word()?).ok()?,
                u8::try_from(r.word()?).ok()?,
                r.word()?,
            ));
        }
        let (found, lifted) = (r.word()?, r.word()?);
        ray_queries.found = [found as u16, (found >> 16) as u16];
        ray_queries.lifted = [lifted as u16, (lifted >> 16) as u16];
        let why = r.list()?;
        if !why.is_empty() {
            ray_queries.why = Some(String::from_utf8(why).ok()?);
        }
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        marks,
        ray_queries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A shader named in a form's list gets a key of its own; the others keep theirs.
    #[test]
    fn listed_shaders_get_their_own_key() {
        let env = |name: &str| match name {
            "VICTORY_WAVE_WIDE_ONLY" => Some("5dc3b25986622949, 926C46BAB3B86BD6".to_owned()),
            "VICTORY_WAVE_PAIRS_ONLY" => Some("5dc3b25986622949".to_owned()),
            "VICTORY_WAVE_PAIRS_FP32" => Some("non-ieee-rne-ftz".to_owned()),
            _ => None,
        };
        assert_eq!(list_marks("0123456789abcdef", &env), None);
        assert_eq!(list_marks("926c46bab3b86bd6", &env).as_deref(), Some(&b"wide;"[..]));
        assert_eq!(list_marks("5dc3b25986622949", &env).as_deref(), Some(&b"wide;pairs=non-ieee-rne-ftz;raw=;"[..]));
        assert_eq!(list_marks("926c46bab3b86bd6", &|_| None), None);
    }

    #[test]
    fn scrubbed_programs_have_separate_keys_with_or_without_write_marks() {
        use ScrubReplacement::*;
        let base = [42; 32];
        for marks in [false, true] {
            let key = marked_build(base, marks);
            assert_eq!(scrub_build(key, Zero), key);
            assert_ne!(scrub_build(key, One), key);
            assert_ne!(scrub_build(key, Finite), key);
            assert_ne!(scrub_build(key, Finite), scrub_build(key, One));
        }
        assert_ne!(scrub_build(base, Finite), scrub_build(marked_build(base, true), Finite));
    }

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
            marks: Default::default(),
            ray_queries: Default::default(),
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", fail).is_err());
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader());
        assert_eq!(decode(&bytes), Some(shader()));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
    }

    /// What write marks cover comes back as it went, and a cache entry of
    /// one is no other's: with marks, without, damaged.
    #[test]
    fn mark_reports_round_trip() {
        let mut s = shader();
        s.marks = victory_shader::emit::MarkReport { complete: true, counted: 7, ticked: 7 };
        let bytes = encode(&s);
        assert_eq!(decode(&bytes), Some(s.clone()));
        s.marks = victory_shader::emit::MarkReport { complete: false, counted: 9, ticked: 4 };
        assert_eq!(decode(&encode(&s)), Some(s.clone()));
        // A flag that is neither (found by the counts beside it).
        s.marks.counted = 0xA1B2_C3D4;
        let mut bad = encode(&s);
        let counted = 0xA1B2_C3D4u32.to_le_bytes();
        let at = bad.windows(4).position(|w| w == counted).expect("the counts are there") - 4;
        assert_eq!(bad[at..at + 4], [0, 0, 0, 0]);
        bad[at] = 2;
        assert_eq!(decode(&bad), None);
        let build = [3u8; 32];
        assert_eq!(marked_build(build, false), build);
        assert_ne!(marked_build(build, true), build);
    }

    /// Each of the switches of marks shaders store gives other translations
    /// a key of their own while it is on, and none while it is off.
    #[test]
    fn mark_switches_change_the_shader_cache_key() {
        const CHILD: &str = "VICTORY_CACHE_MARKS_KEY_CHILD";
        if std::env::var_os(CHILD).is_some() {
            println!("\nmarks-cache-key={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let key = |set: &[(&str, &str)]| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["mark_switches_change_the_shader_cache_key", "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .env_remove("VICTORY_WRITE_MARKS")
                .env_remove("VICTORY_SAMPLED_MARKS")
                .env_remove("VICTORY_MESHLET_FOLDED");
            for (name, value) in set {
                cmd.env(name, value);
            }
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{output:?}");
            String::from_utf8(output.stdout)
                .unwrap()
                .lines()
                .find_map(|line| line.split_once("marks-cache-key=").map(|(_, k)| k.to_owned()))
                .expect("child printed its cache key")
        };
        let off = key(&[]);
        assert_eq!(off, key(&[("VICTORY_WRITE_MARKS", "0"), ("VICTORY_SAMPLED_MARKS", "0")]), "off is unset");
        assert_eq!(off, key(&[("VICTORY_MESHLET_FOLDED", "0")]));
        assert_ne!(off, key(&[("VICTORY_MESHLET_FOLDED", "1")]));
        let write = key(&[("VICTORY_WRITE_MARKS", "1")]);
        let sampled = key(&[("VICTORY_SAMPLED_MARKS", "1")]);
        let both = key(&[("VICTORY_WRITE_MARKS", "1"), ("VICTORY_SAMPLED_MARKS", "1")]);
        assert_ne!(off, write, "VICTORY_WRITE_MARKS=1 has its own key");
        assert_ne!(off, sampled, "VICTORY_SAMPLED_MARKS=1 has its own key");
        assert_ne!(write, sampled);
        assert_ne!(both, write);
        assert_ne!(both, sampled);
    }

    /// Toggling `VICTORY_BVH_NO_HIT` or `VICTORY_BVH_BUILDER` separates the
    /// shader cache key so no-hit translations never collide with full BVH
    /// traversal translations.
    #[test]
    fn bvh_no_hit_changes_the_shader_cache_key() {
        const CHILD: &str = "VICTORY_CACHE_BVH_NO_HIT_KEY_CHILD";
        if std::env::var_os(CHILD).is_some() {
            println!("\nbvh-cache-key={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let key = |no_hit: Option<&str>, builder: Option<&str>| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "bvh_no_hit_changes_the_shader_cache_key",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env_remove("VICTORY_BVH_NO_HIT")
            .env_remove("VICTORY_BVH_BUILDER");
            if let Some(v) = no_hit {
                cmd.env("VICTORY_BVH_NO_HIT", v);
            }
            if let Some(v) = builder {
                cmd.env("VICTORY_BVH_BUILDER", v);
            }
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{output:?}");
            String::from_utf8(output.stdout)
                .unwrap()
                .lines()
                .find_map(|line| line.split_once("bvh-cache-key=").map(|(_, k)| k.to_owned()))
                .expect("child printed its cache key")
        };
        let default_key = key(None, None);
        let disabled = key(Some("0"), None);
        let builder_on = key(None, Some("1"));
        let builder_overrides_no_hit = key(Some("1"), Some("1"));
        let opt_in_on = key(Some("1"), None);
        let opt_in_builder_off = key(Some("1"), Some("0"));
        assert_eq!(default_key, disabled, "default is off and matches VICTORY_BVH_NO_HIT=0");
        assert_eq!(default_key, builder_on, "default shares key with VICTORY_BVH_BUILDER=1");
        assert_eq!(
            default_key, builder_overrides_no_hit,
            "VICTORY_BVH_BUILDER=1 disables VICTORY_BVH_NO_HIT=1"
        );
        assert_eq!(opt_in_on, opt_in_builder_off, "opt-in no-hit shares one key");
        assert_ne!(default_key, opt_in_on, "VICTORY_BVH_NO_HIT=1 must use a distinct key");
    }

    /// `VICTORY_BVH_MISS_SHADE=1` gets its own shader cache key; unset or
    /// `0` keeps the key of a build without it.
    #[test]
    fn bvh_miss_shade_changes_the_shader_cache_key() {
        const CHILD: &str = "VICTORY_CACHE_BVH_MISS_SHADE_KEY_CHILD";
        if std::env::var_os(CHILD).is_some() {
            println!("
shade-cache-key={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let key = |shade: Option<&str>| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "bvh_miss_shade_changes_the_shader_cache_key",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env_remove("VICTORY_BVH_MISS_SHADE");
            if let Some(v) = shade {
                cmd.env("VICTORY_BVH_MISS_SHADE", v);
            }
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{output:?}");
            String::from_utf8(output.stdout)
                .unwrap()
                .lines()
                .find_map(|line| line.split_once("shade-cache-key=").map(|(_, k)| k.to_owned()))
                .expect("child printed its cache key")
        };
        let default_key = key(None);
        assert_eq!(default_key, key(Some("0")), "off by default and the same as =0");
        assert_ne!(default_key, key(Some("1")), "VICTORY_BVH_MISS_SHADE=1 must use a distinct key");
    }

    #[test]
    fn a_program_with_ray_queries_comes_back_with_them_and_one_without_as_before() {
        let plain = shader();
        let mut lifted = shader();
        lifted.ray_queries = victory_shader::emit::RayQueries {
            tlas_srvs: vec![(victory_shader::emit::SLOT_TLAS_BASE, 1, 16)],
            found: [3, 1],
            lifted: [2, 0],
            why: Some("callback".to_owned()),
        };
        let bytes = encode(&lifted);
        let back = decode(&bytes).expect("decoded");
        assert_eq!(back.ray_queries, lifted.ray_queries);
        assert_eq!(decode(&encode(&plain)).expect("decoded").ray_queries, Default::default());
        assert!(decode(&bytes[..bytes.len() - 1]).is_none(), "a cut record is no entry");
    }

    /// `VICTORY_HW_RT=1` gets its own shader cache key; unset or `0` keeps the
    /// non-RT key, `VICTORY_HW_RT_LIFT=0` separates the diagnostic no-lift key,
    /// and `VICTORY_RT_SHADOW_FIX=1` separates the HW-RT key (matching
    /// `VICTORY_HWRT_MIN_T=1`) while leaving the non-RT key untouched.
    #[test]
    fn hw_rt_changes_the_shader_cache_key() {
        const CHILD: &str = "VICTORY_CACHE_HW_RT_KEY_CHILD";
        if std::env::var_os(CHILD).is_some() {
            println!("hwrt-cache-key={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let key = |hwrt: Option<&str>, lift: Option<&str>, min_t: Option<&str>, rt_shadow_fix: Option<&str>| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "hw_rt_changes_the_shader_cache_key",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env_remove("VICTORY_HW_RT")
            .env_remove("VICTORY_HW_RT_LIFT")
            .env_remove("VICTORY_HWRT_MIN_T")
            .env_remove("VICTORY_RT_SHADOW_FIX");
            if let Some(v) = hwrt {
                cmd.env("VICTORY_HW_RT", v);
            }
            if let Some(v) = lift {
                cmd.env("VICTORY_HW_RT_LIFT", v);
            }
            if let Some(v) = min_t {
                cmd.env("VICTORY_HWRT_MIN_T", v);
            }
            if let Some(v) = rt_shadow_fix {
                cmd.env("VICTORY_RT_SHADOW_FIX", v);
            }
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{output:?}");
            String::from_utf8(output.stdout)
                .unwrap()
                .lines()
                .find_map(|line| line.split_once("hwrt-cache-key=").map(|(_, k)| k.to_owned()))
                .expect("child printed its cache key")
        };
        let default_key = key(None, None, None, None);
        assert_eq!(default_key, key(Some("0"), None, None, None), "off by default and matches VICTORY_HW_RT=0");
        assert_eq!(
            default_key,
            key(None, None, None, Some("1")),
            "VICTORY_RT_SHADOW_FIX=1 without VICTORY_HW_RT must keep the non-RT key invariant"
        );
        let on_key = key(Some("1"), None, None, None);
        assert_ne!(default_key, on_key, "VICTORY_HW_RT=1 must use a distinct key");
        assert_eq!(
            on_key,
            key(Some("1"), None, None, Some("0")),
            "VICTORY_RT_SHADOW_FIX=0 must match unset under VICTORY_HW_RT=1"
        );
        let fix_key = key(Some("1"), None, None, Some("1"));
        assert_ne!(on_key, fix_key, "VICTORY_RT_SHADOW_FIX=1 must separate the HW-RT cache key");
        assert_eq!(
            fix_key,
            key(Some("1"), None, Some("1"), None),
            "VICTORY_RT_SHADOW_FIX=1 must share the VICTORY_HWRT_MIN_T=1 HW-RT cache key"
        );
        let no_lift_key = key(Some("1"), Some("0"), None, None);
        assert_ne!(on_key, no_lift_key, "VICTORY_HW_RT_LIFT=0 must use a distinct key");
    }

    /// `VICTORY_PACKED_TEXEL_STORE=1` gets its own shader cache key; unset or
    /// `0` keeps the key of a build without it.
    #[test]
    fn packed_texel_store_changes_the_shader_cache_key() {
        const CHILD: &str = "VICTORY_CACHE_PACKED_TEXEL_STORE_KEY_CHILD";
        if std::env::var_os(CHILD).is_some() {
            println!("\npacked-cache-key={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let key = |packed: Option<&str>| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "packed_texel_store_changes_the_shader_cache_key",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env_remove("VICTORY_PACKED_TEXEL_STORE");
            if let Some(v) = packed {
                cmd.env("VICTORY_PACKED_TEXEL_STORE", v);
            }
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{output:?}");
            String::from_utf8(output.stdout)
                .unwrap()
                .lines()
                .find_map(|line| line.split_once("packed-cache-key=").map(|(_, k)| k.to_owned()))
                .expect("child printed its cache key")
        };
        let default_key = key(None);
        assert_eq!(default_key, key(Some("0")), "off by default and the same as =0");
        assert_ne!(
            default_key,
            key(Some("1")),
            "VICTORY_PACKED_TEXEL_STORE=1 must use a distinct key"
        );
    }

    /// `VICTORY_NAN_SCRUB_STRICT=1` gets its own shader cache key; unset or
    /// `0` keeps the key of a build without it.
    #[test]
    fn rt_flicker_nan_scrub_strict_changes_the_shader_cache_key() {
        const CHILD: &str = "VICTORY_CACHE_NAN_SCRUB_STRICT_KEY_CHILD";
        if std::env::var_os(CHILD).is_some() {
            println!("\nnan-strict-cache-key={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let key = |strict: Option<&str>| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "rt_flicker_nan_scrub_strict_changes_the_shader_cache_key",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env_remove("VICTORY_NAN_SCRUB_STRICT");
            if let Some(v) = strict {
                cmd.env("VICTORY_NAN_SCRUB_STRICT", v);
            }
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{output:?}");
            String::from_utf8(output.stdout)
                .unwrap()
                .lines()
                .find_map(|line| line.split_once("nan-strict-cache-key=").map(|(_, k)| k.to_owned()))
                .expect("child printed its cache key")
        };
        let default_key = key(None);
        assert_eq!(default_key, key(Some("0")), "off by default and matches =0");
        assert_ne!(
            default_key,
            key(Some("1")),
            "VICTORY_NAN_SCRUB_STRICT=1 must use a distinct key"
        );
    }

    #[test]
    fn rt_shadow_fix_changes_only_the_hw_rt_shader_cache_key() {
        hw_rt_changes_the_shader_cache_key();
    }

    /// `VICTORY_REFLECT_SHADERS` and `VICTORY_EXACT64` alter `build()` ONLY
    /// when active; unset, empty, `0`, and `rt` without RT share the exact
    /// RT-OFF key.
    #[test]
    fn reflect_shaders_and_exact64_change_the_shader_cache_key() {
        const CHILD: &str = "VICTORY_CACHE_REFLECT_KEY_CHILD";
        if std::env::var_os(CHILD).is_some() {
            println!("\nreflect-cache-key={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let key = |reflect: Option<&str>, exact64: Option<&str>, bvh: Option<&str>, hw_rt: Option<&str>| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "reflect_shaders_and_exact64_change_the_shader_cache_key",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env_remove("VICTORY_REFLECT_SHADERS")
            .env_remove("VICTORY_EXACT64")
            .env_remove("VICTORY_BVH_BUILDER")
            .env_remove("VICTORY_HW_RT");
            if let Some(v) = reflect {
                cmd.env("VICTORY_REFLECT_SHADERS", v);
            }
            if let Some(v) = exact64 {
                cmd.env("VICTORY_EXACT64", v);
            }
            if let Some(v) = bvh {
                cmd.env("VICTORY_BVH_BUILDER", v);
            }
            if let Some(v) = hw_rt {
                cmd.env("VICTORY_HW_RT", v);
            }
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{output:?}");
            String::from_utf8(output.stdout)
                .unwrap()
                .lines()
                .find_map(|line| line.split_once("reflect-cache-key=").map(|(_, k)| k.to_owned()))
                .expect("child printed its cache key")
        };
        let off = key(None, None, None, None);
        assert_eq!(off, key(Some("0"), Some("0"), None, None), "0 matches unset");
        assert_eq!(off, key(Some(""), Some(""), None, None), "empty matches unset");
        assert_eq!(
            off,
            key(Some("rt"), Some("rt"), None, None),
            "VICTORY_REFLECT_SHADERS=rt and VICTORY_EXACT64=rt without HW_RT must keep RT-OFF cache key invariant"
        );
        let two = key(None, Some("71883e40620a567a+7168dd781ca7efb9"), None, None);
        let all = key(None, Some("1"), None, None);
        assert_ne!(off, two, "EXACT64 two-hash gets its own key");
        assert_ne!(off, all, "EXACT64=1 gets its own key");
        assert_ne!(two, all, "two-hash and =1 keys differ");
        assert_eq!(two, key(None, Some("auto"), None, None), "auto without RT matches two-hash");
        assert_eq!(all, key(None, Some("auto"), Some("1"), None), "auto with BVH matches =1");
        assert_eq!(
            key(None, Some("1"), None, Some("1")),
            key(None, Some("auto"), None, Some("1")),
            "auto with HW_RT matches =1 under HW_RT"
        );
        let refl_auto = key(Some("1"), None, None, None);
        let refl_no_exact = key(Some("1"), Some("0"), None, None);
        let refl_rt = key(Some("rt"), Some("rt"), None, Some("1"));
        assert_ne!(off, refl_auto, "VICTORY_REFLECT_SHADERS=1 gets its own key");
        assert_ne!(refl_auto, two, "VICTORY_REFLECT_SHADERS=1 differs from EXACT64 alone");
        assert_ne!(refl_auto, refl_no_exact, "EXACT64=0 override changes key");
        assert_ne!(refl_auto, refl_rt, "HW_RT=1 + rt mode has its own RT-ON key");
    }
}
