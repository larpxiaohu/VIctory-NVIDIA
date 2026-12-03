//! Static samplers given to the card's driver in one order in every process.
//!
//! The driver (NVIDIA, 4070 SUPER) keeps static samplers in a table of its
//! own, in the order in which a process first makes each, and a compiled
//! pipeline holds its samplers' places in that table (`library`'s
//! `with_static_samplers`). The driver's cache on disk finds a pipeline again
//! only where those places are the same. The title's pipelines are made by
//! several threads in the order the title asks for them, so the places
//! differed from run to run and from the processes of `victory warm`:
//!
//! - 120 pipelines made by `victory warm --these` from a folder never used
//!   before: 13.6 s the first time, 0.6 s again in the same order, 2.5 s in
//!   the reverse order (compiled again), 0.6 s in the reverse order again.
//! - The title started to its menu from a folder whose pipelines `victory
//!   warm` had all made: 15 pipelines a second with 12 processors busy for
//!   13 s, on the first start and on every later one; the opening then ran
//!   at 3 to 9 frames a second for 30 s with up to 900 draws dropped
//!   (launcher run rel3, 2026-11-27). The driver's cache grew by 46 MB with
//!   every such start. A folder used for two days of runs held 6.0 GB of
//!   such variants and found most of them.
//!
//! So every distinct static sampler is written to a list in the cache
//! ([`FILE`], one line each, in the order first met), and every process
//! makes them all in that order when its device is made ([`prime`]), in root
//! signatures of their own that live as long as the process: a sampler's
//! place is then its line in the list, whoever asks first. A sampler met
//! later ([`know`]) is added at the end, by one process at a time. The title
//! has 28 in all (the driver's table holds 2,032).
//!
//! `VICTORY_SAMPLER_ORDER=0`: in the order each process makes them, as before.
//!
//! Which lines [`prime`] made in this process is kept ([`primed_line`]): only
//! those have the same place in every process, so only a pipeline whose
//! static samplers are all among them may go into the pipeline library
//! (`VICTORY_LIBRARY_STATIC_SAMPLERS=1`, `library::with_guarded_samplers`).

use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use victory_shader::emit::StaticSampler;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;

/// The list, beside the pipeline library.
const FILE: &str = "static-samplers.txt";

/// A sampler as the host is given it: filter, the three address modes, the
/// LOD bias (bits), the anisotropy, the comparison, the border, the least
/// and the greatest LOD (bits).
type Words = [u32; 10];

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Those made so far in this process, for [`know`]'s quick answer.
static SEEN: RwLock<Option<HashSet<Words>>> = RwLock::new(None);

/// The samplers [`prime`] made in this process, by their label ([`record`]:
/// place in the making order and a digest of the list up to it): filled only
/// inside `prime`'s [`sync`].
static PRIMED: RwLock<Option<HashMap<Words, String>>> = RwLock::new(None);

struct Made {
    known: HashSet<Words>,
    /// The root signatures that hold them: kept, so that the driver keeps
    /// their places.
    kept: Vec<ID3D12RootSignature>,
}

// SAFETY: D3D12 objects are free-threaded; these are only held.
unsafe impl Send for Made {}

static MADE: Mutex<Option<Made>> = Mutex::new(None);

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SAMPLER_ORDER").is_none_or(|v| v != "0"))
}

/// The list is kept in `dir` (the pipelines' folder of the cache) from now on.
pub(crate) fn use_folder(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// What `victory warm` adds to its fingerprint: pipelines made with the
/// samplers in another order are not the driver's to find again.
pub(crate) fn order() -> Vec<u8> {
    if !on() {
        return Vec::new();
    }
    // (The text names the scheme: changed when the samplers came to be made
    // first of all, before Streamline has the device.)
    let mut bytes = b"static samplers in one order, made first\n".to_vec();
    if let Some(listed) = DIR.get().and_then(|d| std::fs::read(d.join(FILE)).ok()) {
        bytes.extend(listed);
    }
    bytes
}

/// Makes the samplers of the list, in its order: called when the device is
/// made, before anything else has a static sampler.
pub(crate) fn prime(device: &ID3D12Device) {
    let guarded = super::library::static_samplers_guarded();
    if on() {
        let made = sync(device, &[], guarded);
        tracing::info!(samplers = made, "static samplers made in the order of the cache's list");
        if guarded {
            let primed = PRIMED.read().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, HashMap::len);
            tracing::info!(
                primed,
                "VICTORY_LIBRARY_STATIC_SAMPLERS=1: guarded: pipelines whose static samplers are all among the primed lines go into the pipeline library, named with those lines; the others are made every run"
            );
        }
    } else if guarded {
        tracing::info!(
            "VICTORY_LIBRARY_STATIC_SAMPLERS=1 with VICTORY_SAMPLER_ORDER=0: no lines primed, so pipelines with static samplers stay out of the pipeline library"
        );
    }
}

/// The label of the sampler `s` if `prime` made it in this process: its
/// place in the driver's table (the same in every process that primed the
/// same list) and a digest of that list up to it ([`record`]). `None` with `VICTORY_SAMPLER_ORDER=0`, for a sampler added later
/// ([`know`]: its place depends on what else this process made since), and for
/// one that was refused (or came after a refused one).
pub(crate) fn primed_line(s: &StaticSampler, aniso_point_mip_supported: bool) -> Option<String> {
    let primed = PRIMED.read().unwrap_or_else(|e| e.into_inner());
    primed_line_in(on(), primed.as_ref(), &words(s, aniso_point_mip_supported))
}

fn primed_line_in(on: bool, primed: Option<&HashMap<Words, String>>, w: &Words) -> Option<String> {
    if !on {
        return None;
    }
    primed?.get(w).cloned()
}

/// What `sync` makes, in order: the list's samplers this process has not made
/// yet (`true`: from the list), then those of `mine` that are new to the list
/// (`false`: added now); and the text to append to the list. A line that does
/// not parse makes nothing and so takes no place.
fn plan(listed: &str, known: &mut HashSet<Words>, mine: &[Words]) -> (Vec<(Words, bool)>, String) {
    let mut new = Vec::new();
    for w in listed.lines().filter_map(parse) {
        if known.insert(w) {
            new.push((w, true));
        }
    }
    let mut added = String::new();
    for w in mine {
        if known.insert(*w) {
            new.push((*w, false));
            added.push_str(&line(w));
            added.push('\n');
        }
    }
    (new, added)
}

/// Keeps the labels of those `prime` made (`made`: the sampler, whether it
/// is from the list, and whether the device took it), in the order made, up
/// to the first one refused or not from the list: after it, the places in
/// this process are not those of a process that made it. A label is the
/// sampler's place in the making order (its place in the driver's table) and
/// a digest of every sampler made up to it, so that a library stored beside
/// another list (copied without its own, or a list rebuilt) never matches.
fn record(primed: &mut HashMap<Words, String>, made: impl IntoIterator<Item = (Words, bool, bool)>) {
    let mut prefix = blake3::Hasher::new();
    for (place, (w, listed, ok)) in made.into_iter().enumerate() {
        if !(listed && ok) {
            return;
        }
        for word in w {
            prefix.update(&word.to_le_bytes());
        }
        primed.insert(w, format!("{place}.{}", &prefix.finalize().to_hex()[..8]));
    }
}

/// A shader with these static samplers is about to get a pipeline, or was
/// translated: those not yet in the list are added to it and made.
pub(crate) fn know(samplers: &[StaticSampler]) {
    if samplers.is_empty() || !on() {
        return;
    }
    // Not `host()`: a translation must not open the device.
    let Some(host) = crate::host::host_made() else { return };
    let supported = crate::sampler::aniso_point_mip(&host.device);
    let words: Vec<Words> = samplers.iter().map(|s| words(s, supported)).collect();
    {
        let seen = SEEN.read().unwrap_or_else(|e| e.into_inner());
        if seen.as_ref().is_some_and(|seen| words.iter().all(|w| seen.contains(w))) {
            return;
        }
    }
    sync(&host.device, &words, false);
}

/// A root signature of the host's own (`blob`, compiled from a
/// `[RootSignature]`) is about to be made: its static samplers take their
/// places in the list like the title's. Left out, such a sampler is made
/// where a process first asks for it (the composer's at the first present
/// with two planes), and the title's samplers met after it take other places
/// than in a process that asked for it later.
pub(crate) fn know_own(device: &ID3D12Device, blob: &[u8]) {
    if !super::library::static_samplers_guarded() || !on() {
        return;
    }
    // SAFETY: the blob lives through the calls; the deserializer owns the
    // description it hands back until it is dropped, after its last use.
    let words: Vec<Words> = unsafe {
        let mut d: Option<ID3D12VersionedRootSignatureDeserializer> = None;
        let made = D3D12CreateVersionedRootSignatureDeserializer(
            blob.as_ptr().cast(),
            blob.len(),
            &<ID3D12VersionedRootSignatureDeserializer as windows::core::Interface>::IID,
            std::ptr::from_mut(&mut d).cast(),
        );
        let Some(d) = d.filter(|_| made.is_ok()) else {
            tracing::warn!(error = ?made, "a root signature of the host's own was not read: its static samplers are not in the list");
            return;
        };
        let Ok(desc) = d.GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1) else { return };
        let desc = &(*desc).Anonymous.Desc_1_1;
        if desc.NumStaticSamplers == 0 {
            return;
        }
        std::slice::from_raw_parts(desc.pStaticSamplers, desc.NumStaticSamplers as usize)
            .iter()
            .map(|s| {
                [
                    s.Filter.0 as u32,
                    s.AddressU.0 as u32,
                    s.AddressV.0 as u32,
                    s.AddressW.0 as u32,
                    s.MipLODBias.to_bits(),
                    s.MaxAnisotropy,
                    s.ComparisonFunc.0 as u32,
                    s.BorderColor.0 as u32,
                    s.MinLOD.to_bits(),
                    s.MaxLOD.to_bits(),
                ]
            })
            .collect()
    };
    sync(device, &words, false);
}

fn words(s: &StaticSampler, aniso_point_mip_supported: bool) -> Words {
    let [u, v, w] = s.address;
    [
        s.filter_for_host(aniso_point_mip_supported),
        u,
        v,
        w,
        s.mip_lod_bias.to_bits(),
        s.max_anisotropy,
        s.comparison,
        s.border,
        s.min_lod.to_bits(),
        s.max_lod.to_bits(),
    ]
}

fn line(w: &Words) -> String {
    w.iter().map(|v| format!("{v:x}")).collect::<Vec<_>>().join(" ")
}

fn parse(line: &str) -> Option<Words> {
    let mut words = [0u32; 10];
    let mut given = line.split_ascii_whitespace();
    for w in &mut words {
        *w = u32::from_str_radix(given.next()?, 16).ok()?;
    }
    given.next().is_none().then_some(words)
}

/// The list's file, open for this process alone (others wait in their own
/// call of this), or `None` without a folder or after ten seconds.
fn open_alone() -> Option<std::fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    let dir = DIR.get()?;
    let _ = std::fs::create_dir_all(dir);
    let began = Instant::now();
    loop {
        match std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).share_mode(0).open(dir.join(FILE)) {
            Ok(file) => return Some(file),
            Err(e) if began.elapsed() < Duration::from_secs(10) => {
                // (32: another process has it open.)
                let _ = e;
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                tracing::warn!(error = %e, "the list of static samplers could not be opened; their order is this process's own");
                return None;
            }
        }
    }
}

/// Makes what the list holds and this process has not made yet, in the
/// list's order, then `mine` where new (added to the list). How many this
/// process has made in all. `priming`: [`prime`]'s call, whose lines are kept.
fn sync(device: &ID3D12Device, mine: &[Words], priming: bool) -> usize {
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(|| Made { known: HashSet::new(), kept: Vec::new() });
    let mut file = open_alone();
    let mut listed = String::new();
    if let Some(file) = &mut file {
        let _ = file.read_to_string(&mut listed);
    }
    let (new, mut added) = plan(&listed, &mut made.known, mine);
    let mut outcomes = Vec::with_capacity(new.len());
    for &(w, listed) in &new {
        let ok = match root_with(device, &w) {
            Ok(root) => {
                made.kept.push(root);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, sampler = line(&w), "a static sampler of the list was refused");
                false
            }
        };
        outcomes.push((w, listed, ok));
    }
    if priming {
        record(PRIMED.write().unwrap_or_else(|e| e.into_inner()).get_or_insert_default(), outcomes);
    }
    let new: Vec<Words> = new.into_iter().map(|(w, _)| w).collect();
    if let Some(file) = &mut file
        && !added.is_empty()
    {
        if !listed.is_empty() && !listed.ends_with('\n') {
            added.insert(0, '\n');
        }
        if let Err(e) = file.seek(SeekFrom::End(0)).and_then(|_| file.write_all(added.as_bytes())) {
            tracing::warn!(error = %e, "the list of static samplers was not written");
        }
    }
    drop(file);
    let mut seen = SEEN.write().unwrap_or_else(|e| e.into_inner());
    seen.get_or_insert_default().extend(new);
    made.known.len()
}

/// A root signature with the one static sampler `w`.
fn root_with(device: &ID3D12Device, w: &Words) -> windows::core::Result<ID3D12RootSignature> {
    let sampler = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(w[0] as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(w[1] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(w[2] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(w[3] as i32),
        MipLODBias: f32::from_bits(w[4]),
        MaxAnisotropy: w[5],
        ComparisonFunc: D3D12_COMPARISON_FUNC(w[6] as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(w[7] as i32),
        MinLOD: f32::from_bits(w[8]),
        MaxLOD: f32::from_bits(w[9]),
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumStaticSamplers: 1,
                pStaticSamplers: &sampler,
                ..Default::default()
            },
        },
    };
    // SAFETY: the description points at `sampler`, which lives through the
    // call; the blob is read in full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_reads_back_as_its_sampler() {
        let w: Words = [0x15, 3, 3, 3, 0, 1, 1, 0, 0, 0x4140_0000];
        assert_eq!(parse(&line(&w)), Some(w));
        assert_eq!(parse("15 3 3"), None);
        assert_eq!(parse("15 3 3 3 0 1 1 0 0 41400000 7"), None);
        assert_eq!(parse(""), None);
    }

    fn w(n: u32) -> Words {
        [0x15, 3, 3, 3, 0, n, 1, 0, 0, 0x4140_0000]
    }

    /// Labels as `prime` would record them for `listed` (every sampler taken).
    fn primed_for(listed: &str) -> HashMap<Words, String> {
        let (new, _) = plan(listed, &mut HashSet::new(), &[]);
        let mut primed = HashMap::new();
        record(&mut primed, new.into_iter().map(|(w, listed)| (w, listed, true)));
        primed
    }

    /// The guard, through the real functions: a primed sampler's label is its
    /// place in the making order (a line that does not parse takes none) with
    /// a digest of the list up to it; a sampler added later, refused or after
    /// a refused one, or with the order off, has none and keeps the pipeline
    /// out of the library; labels go into the library name, and other labels
    /// (another list) give another name.
    #[test]
    fn the_guard_names_primed_samplers_and_skips_the_rest() {
        let l = |n: u32| line(&w(n));
        let listed = format!("{}\n{}\nnot a sampler\n{}\n{}\n", l(1), l(2), l(3), l(4));
        let mut known = HashSet::new();
        let (new, added) = plan(&listed, &mut known, &[w(9)]);
        assert_eq!(new, [(w(1), true), (w(2), true), (w(3), true), (w(4), true), (w(9), false)]);
        assert_eq!(added, format!("{}\n", l(9)));
        // Line 4 (place 3) refused: neither it nor anything after it is labelled.
        let mut primed = HashMap::new();
        let ok = [true, true, true, false, true];
        record(&mut primed, new.iter().zip(ok).map(|(&(w, listed), ok)| (w, listed, ok)));
        assert_eq!(primed.len(), 3);
        let at = |x: &Words| primed_line_in(true, Some(&primed), x);
        let place = |x: &Words| at(x).map(|s| s.split('.').next().unwrap().to_owned());
        // The unparsable line took no place: w(3) is the third made, place 2.
        assert_eq!((place(&w(1)), place(&w(2)), place(&w(3))), (Some("0".into()), Some("1".into()), Some("2".into())));
        assert_eq!((at(&w(4)), at(&w(9))), (None, None));
        // The same list without the broken line: the same places, the same labels.
        let clean = primed_for(&format!("{}\n{}\n{}\n{}\n", l(1), l(2), l(3), l(4)));
        assert_eq!(clean.get(&w(3)), at(&w(3)).as_ref());
        // Another list (another folder: w(5) where w(2) was): the first label
        // is the same, every later one differs even at the same place.
        let other = primed_for(&format!("{}\n{}\n{}\n", l(1), l(5), l(3)));
        assert_eq!(other.get(&w(1)), at(&w(1)).as_ref());
        assert_ne!(other.get(&w(3)), at(&w(3)).as_ref());
        // `know` later (not priming): nothing recorded, the new one has no label.
        let (later, _) = plan(&format!("{listed}{}\n", l(9)), &mut known, &[w(7)]);
        assert_eq!(later, [(w(7), false)]);
        assert_eq!(at(&w(7)), None);
        // Recording stops at the first sampler not from the list.
        let mut mixed = HashMap::new();
        record(&mut mixed, [(w(1), true, true), (w(8), false, true), (w(2), true, true)]);
        assert_eq!(mixed.len(), 1);
        // VICTORY_SAMPLER_ORDER=0: no labels at all.
        assert_eq!(primed_line_in(false, Some(&primed), &w(1)), None);

        use super::super::library::{guarded_state, name};
        let named = |lines: &[Option<String>]| {
            guarded_state(true, lines).map(|ss| name("graphics", b"root", &[&b"vs"[..], &b"ps"[..]], &format!("state{ss}")))
        };
        // No static samplers: the name as ever, guard or not.
        assert_eq!(guarded_state(true, &[]), Some(String::new()));
        assert_eq!(guarded_state(false, &[]), Some(String::new()));
        // Guard off: kept out (made every run), as by default.
        assert_eq!(guarded_state(false, &[at(&w(1))]), None);
        // An unlabelled sampler (later, refused, or the order off): kept out.
        assert_eq!(guarded_state(true, &[at(&w(1)), at(&w(9))]), None);
        assert_eq!(guarded_state(true, &[primed_line_in(false, Some(&primed), &w(1))]), None);
        // All labelled: the labels are in the name's state.
        let ss = guarded_state(true, &[at(&w(1)), at(&w(3))]).unwrap();
        assert_eq!(ss, format!("|ss:{},{}", at(&w(1)).unwrap(), at(&w(3)).unwrap()));
        assert!(ss.starts_with("|ss:0.") && ss.contains(",2."), "{ss}");
        let first = named(&[at(&w(1)), at(&w(3))]).unwrap();
        // Other labels (another list, another order): another name; and not
        // the name of an entry stored without labels (before the guard).
        assert_ne!(named(&[at(&w(1)), other.get(&w(3)).cloned()]).unwrap(), first);
        assert_ne!(named(&[at(&w(3)), at(&w(1))]).unwrap(), first);
        assert_ne!(name("graphics", b"root", &[&b"vs"[..], &b"ps"[..]], "state"), first);
    }
}
