//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory was written since the last detiling
//! ([`crate::watch`]), in write-watched memory; in physical-page views,
//! which cannot be watched, a content hash of the whole memory at every
//! submission that samples it.
//!
//! shortcut: a change detiles the whole texture, not the pages written.
//! Only textures read through descriptor tables are brought up to date
//! (directly indexed views are not known per draw); plane 0 is uploaded
//! (every mip and array slice), depth and stencil planes are not.

pub(crate) mod ahead;
pub(crate) mod hoist;
pub(crate) mod par;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use crate::object::This;
use windows_sys::Win32::System::ProcessStatus::PSAPI_WORKING_SET_EX_INFORMATION;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// Mapped D3D12 upload buffer backing one texture upload (either a piece of a
/// pooled 64 MiB upload block or a standalone committed upload buffer).
/// Decrements `STAGED[0..1]` when dropped so `live_staging_bytes()` tracks
/// actual live CPU-side GPU upload memory.
pub(crate) struct UploadBuf {
    buffer: ID3D12Resource,
    base: u64,
    _piece: Option<crate::pool::StagingPiece>,
    data: *mut u8,
    bytes: u64,
}

impl UploadBuf {
    /// Whether this upload buffer is a standalone committed `ID3D12Resource`
    /// (not a pooled `StagingPiece`): standalone drops trigger WDDM
    /// `DestroyAllocation` and are offloaded to `host::retire` on list reset.
    pub(crate) fn is_standalone(&self) -> bool {
        self._piece.is_none()
    }
}

// SAFETY: D3D12 resources are free-threaded; `data` is the persistent CPU
// mapping of `buffer` (or of the pool block held alive by `_piece`), written
// exclusively under `Staging::last` or by its single owning worker before GPU
// submission.
unsafe impl Send for UploadBuf {}
// SAFETY: as above.
unsafe impl Sync for UploadBuf {}

impl Drop for UploadBuf {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        STAGED[0].fetch_sub(1, Relaxed);
        STAGED[1].fetch_sub(self.bytes, Relaxed);
    }
}

/// Per-`Staging` transient upload state (`VICTORY_TEX_COPIES_RELEASE=1`):
/// holds the pending buffer awaiting `PreludeUpload::finish_refresh()` plus
/// up to [`HOT_TRANSIENT_SLOTS`] reusable slots for hot small dynamic textures
/// (drained after [`HOT_TRANSIENT_IDLE`] so static textures hold 0 bytes).
#[derive(Default)]
struct TransientUpload {
    pending: Option<Arc<UploadBuf>>,
    last_detile: Option<std::time::Instant>,
    hot: Vec<Arc<UploadBuf>>,
}

/// A texture's upload state: the staging buffer laid out as the host
/// texture's subresources, and what was last detiled.
pub(crate) struct Staging {
    /// Eager upload buffer kept for the lifetime of `Staging` (default path,
    /// `baking`, `on_demand`, `gpu`, `UPLOAD_AHEAD`, `TEXPAR`). `None` when
    /// `transient == true` (`VICTORY_TEX_COPIES_RELEASE=1` on tabled textures).
    eager: Option<Arc<UploadBuf>>,
    /// Transient upload state (`pending` + bounded `hot` dynamic ring) used
    /// when `transient == true`.
    transient_upload: Mutex<TransientUpload>,
    /// Fast atomic flag indicating `transient_upload.hot` is non-empty so
    /// `texture::let_go_idle()` skips locking static `Staging` entries.
    has_hot_uploads: std::sync::atomic::AtomicBool,
    /// Whether this `Staging` uses transient on-demand upload buffers instead
    /// of keeping a D3D12 upload buffer pinned in RAM between uploads.
    transient: bool,
    /// Title resource address for naming standalone transient upload buffers.
    resource_id: usize,
    /// Its bytes.
    #[cfg(feature = "diagnostics")]
    size: u64,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: victory_formats::texture::Layout,
    /// Mips per array slice, of the title's texture.
    mips: u32,
    /// The first of them that is read and uploaded
    /// (`crate::resource::held_only`), the one the host copy begins at, and
    /// the bytes of title memory read.
    first: u32,
    level0: u32,
    read: usize,
    /// Which host copy it uploads into, and what that is told to hold.
    serial: u64,
    holds: Arc<crate::resource::Holds>,
    /// Made by the pass over textures picked by index, for one upload
    /// ([`once`]): read when the list is submitted, and never looked at again.
    once: std::sync::atomic::AtomicBool,
    /// The staging buffer's bytes (counted in `STAGED` while it lives).
    bytes: u64,
    memory: *const u8,
    last: Mutex<Last>,
    /// Whether the staging buffer was detiled since a submitted list last
    /// uploaded it, and whether one has uploaded it at all: a list records
    /// the upload only then. (Every list that sampled a title texture
    /// uploaded all of it again, changed or not: 5,411 subresource copies
    /// of 1,120 textures in one frame of run 18.)
    dirty: std::sync::atomic::AtomicBool,
    uploaded: std::sync::atomic::AtomicBool,
    /// When a list last recorded a use of it (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    /// How many bytes of the texture's memory were mapped when a list last
    /// recorded an upload of it ([`fill_unlocked`]; 0: not asked).
    expected: std::sync::atomic::AtomicU64,
    /// Levels on demand (`crate::tiles`): the texture's host copy was made
    /// without memory of its own when the staging buffer was made.
    on_demand: bool,
    /// For such a texture: the levels that were the title's at the last
    /// detiling (a bit a level; the staging buffer holds zeros for the
    /// others), and what that was judged by ([`Staging::judgement`]).
    detiled: std::sync::atomic::AtomicU32,
    judged: [std::sync::atomic::AtomicU64; 2],
    /// For such a texture: when an upload last left a held level without
    /// tiles (`crate::host::moment`, never 0; 0: none did). The upload is
    /// recorded again about a second later if the card has room by then
    /// ([`upload`]).
    waiting: std::sync::atomic::AtomicU64,
    /// Recorded for a one-shot decoration bake (`BAKING`): submission-time
    /// refresh must wait for title memory to stop remapping
    /// (`title_memory_reading`) instead of taking `no_wait()` /
    /// `refresh_unlocked()` or the 30-frame partial-read throttle.
    exact: std::sync::atomic::AtomicBool,
    /// Detiled on the card (`crate::gpudetile`, `VICTORY_GPU_DETILE`):
    /// `buffer` then holds the title's bytes as they lie in its memory
    /// (and the levels' mask and the pattern tables after them), and this
    /// what the card detiles them into and the list copies from.
    gpu: Option<Gpu>,
    /// Reused pooled upload memory whose zero-fill was deferred to a
    /// background `UPLOAD_AHEAD` worker (`VICTORY_UPLOAD_AHEAD_MORE=1`).
    needs_zero: std::sync::atomic::AtomicBool,
    /// Set when the last `refresh()` could not read or detile title memory
    /// (e.g. `VICTORY_TEXTURE_NO_WAIT=1` during a remap with `TEXTURE_FILL=0`,
    /// `fill()` reading 0 bytes, or transient upload-buffer OOM). Prevents
    /// `PreludeUpload::finish_refresh()` and `texture::ahead` from copying
    /// all-zero staging memory and permanently marking `uploaded = true`.
    refresh_incomplete: std::sync::atomic::AtomicBool,
}

/// A texture's detiling on the card ([`Staging::gpu`]).
struct Gpu {
    /// Device-local, laid out as `footprints`; in the common state between
    /// submissions.
    linear: ID3D12Resource,
    /// Its pool size ([`linear_buffer`]; 0: not pooled).
    pooled: u64,
    raw: crate::gpudetile::Raw,
    jobs: Vec<crate::gpudetile::Job>,
    /// The submission whose prelude last recorded the detiling (one
    /// detiling serves every list of a submission: they all copy what the
    /// staging buffer holds when the submission runs).
    recorded: std::sync::atomic::AtomicU64,
}

type LinearPool = (std::collections::BTreeMap<u64, Vec<SpareLinear>>, u64);

/// Device-local buffers of [`Gpu::linear`] nothing holds, by size.
static SPARE_LINEAR: Mutex<LinearPool> =
    Mutex::new((std::collections::BTreeMap::new(), 0));

const LINEAR_ITEM_MOST: u64 = 64 << 20;
const LINEAR_POOL_MOST: u64 = 256 << 20;

struct SpareLinear(ID3D12Resource);
// SAFETY: a device-local buffer only lists name.
unsafe impl Send for SpareLinear {}

pub(crate) static DETILE_TRIMMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The spare detile targets, all gone: every sibling spare pool trims when
/// the card's memory is under pressure, and this one did not — up to
/// `LINEAR_POOL_MOST` of idle device-local bytes stayed committed while
/// the texture queue refused uploads at the budget line. The buffers
/// re-make on demand ([`linear_buffer`]).
pub(crate) fn trim_spare_linear(has_room: bool) {
    let released = drain_spare_linear(&SPARE_LINEAR, has_room);
    if released != 0 {
        DETILE_TRIMMED.fetch_add(released, std::sync::atomic::Ordering::Relaxed);
    }
}

fn drain_spare_linear(pool: &Mutex<LinearPool>, has_room: bool) -> u64 {
    if has_room {
        return 0;
    }
    let mut all = pool.lock().unwrap_or_else(|e| e.into_inner());
    if all.1 == 0 {
        return 0;
    }
    let spare = std::mem::take(&mut all.0);
    let released = std::mem::take(&mut all.1);
    drop(all);
    let flat: Vec<SpareLinear> = spare.into_values().flatten().collect();
    crate::host::sweeper::drop_paced("the blocks' room", flat, 2);
    released
}

/// A device-local buffer of `total` bytes shaders may write, in the common
/// state, and its pool size (0: not pooled). Its contents are whatever the
/// last texture left: the card writes every row's own bytes anew.
fn linear_buffer(host: &crate::host::Host, total: u64) -> Option<(ID3D12Resource, u64)> {
    let size = total.max(64 << 10).next_power_of_two();
    if size > LINEAR_ITEM_MOST {
        return host.uav_buffer(total).map(|b| (b, 0));
    }
    let spare = {
        let mut all = SPARE_LINEAR.lock().unwrap_or_else(|e| e.into_inner());
        let taken = all.0.get_mut(&size).and_then(Vec::pop);
        if taken.is_some() {
            all.1 -= size;
        }
        taken
    };
    match spare {
        Some(SpareLinear(buffer)) => Some((buffer, size)),
        None => host.uav_buffer(size).map(|b| (b, size)),
    }
}

/// Since the last frame-rate line, of detiling on the PC: the time it took
/// (microseconds, all threads), the bytes of title memory detiled, the
/// textures.
pub(crate) static DETILED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// Since the last frame-rate line: the bytes detiled either way, by
/// swizzle mode (`victory_formats::texture::Swizzle` numbers 0 to 27).
pub(crate) static BY_MODE: [std::sync::atomic::AtomicU64; 28] = [const { std::sync::atomic::AtomicU64::new(0) }; 28];

/// What a texture's staging buffer holds: the hash of the memory detiled
/// (memory not watched), or the write-watch asking it was detiled after.
#[derive(Default)]
struct Last {
    hash: Option<Digest>,
    asked: u64,
    /// The frame a partly mapped texture was last read in.
    partial: Option<u64>,
    /// Until this frame a guarded texture is hashed at every check: its
    /// first checks, and after the hash found a change the guard had not
    /// seen ([`hot_textures`]). 0: not checked under the guard yet.
    hot_until: u64,
    /// With `VICTORY_REFRESH_SPLIT=1`: the frame it was last hashed in
    /// (`crate::refresh_split::stamp`); kept for that count alone.
    hashed_in: u64,
    /// With `VICTORY_HASH_ONCE=1`: the frame its memory was last hashed whole
    /// in, + 1 (0: not since the switch was read; [`hashed_now`]).
    hashed: u64,
}

/// Frames a guarded texture is hashed at every check from its first check,
/// and after the hash found a change the guard did not see.
const HOT_FRAMES: u64 = 64;

/// Every how many frames a partly mapped texture is read while the guards
/// see no write to it (reading around unmapped pages is slow).
const PARTIAL_EVERY: u64 = 30;

/// Whether a partly mapped texture last read in frame `at` is read again in
/// `frame`: once a frame while the guards see writes to it, else every
/// [`PARTIAL_EVERY`]th frame. A texture streamed into pages mapped with
/// another's bytes was read with those, and kept them for up to 30 frames
/// after its own texels landed: blocks of noise on the shirt of a close-up.
fn partial_due(at: Option<u64>, frame: u64, written: bool) -> bool {
    at.is_none_or(|at| if written { frame != at } else { frame >= at + PARTIAL_EVERY })
}

/// Whether a write the guards see makes a partly mapped texture read again
/// the next frame (`VICTORY_PARTIAL_WRITTEN=1`; off by default: every 30th
/// frame only, as before). Port of upstream `dbba4ad7`, where it was always
/// on in its author's branch against blocks of noise on a close-up's shirt;
/// upstream gave no frame-time measurement. Safe to flip mid-run
/// (`VICTORY_AB`): the only state it leaves is a texture's `asked` set to 0,
/// which makes the next check see a write, once, as after a remap.
fn partial_written() -> bool {
    crate::asked_for!("VICTORY_PARTIAL_WRITTEN")
}

/// Whether a guarded texture whose memory the hash found changed although
/// the guard saw no write is hashed at every check for a while
/// ([`HOT_FRAMES`]), not every eighth frame. A title that writes such a
/// texture through another view of its pages (the guard sees none of it)
/// every frame, a video's frames in a ring of three, showed each one up
/// to eight frames late and in turns: the boot logo video and the loading
/// animation flickered between old and new pictures (fx-flicker run 1441:
/// the presented picture cycled through three, a new one every eight
/// frames). A texture also starts hot, for the ones written that way from
/// the start (the six-star screen of the first seconds, which the hash
/// never caught changing). `VICTORY_TEXTURE_HOT=0`: every eighth frame
/// only, as before.
fn hot_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_HOT").is_none_or(|v| v != "0"))
}

/// Whether a guarded texture is hashed at most once a frame
/// (`VICTORY_HASH_ONCE=1`; off by default): a check in a frame it was hashed
/// whole in already passes it over when nothing told of a write to its
/// memory since that hash, and it is neither hot nor asked to be exact
/// ([`hashed_this_frame`]). The turn (every eighth frame) is not changed.
/// Only with hot textures on ([`hot_textures`], on unless
/// `VICTORY_TEXTURE_HOT=0`): hot is what keeps a change the guards were not
/// told of, or a hash taken half-way through such a write, from being passed
/// over. With them off every check hashes as without the switch.
///
/// Why: a texture is checked at every submission that names it, and in the
/// frame of its turn each of those checks hashed it whole. In the heavy test
/// scenes (`VICTORY_REFRESH_SPLIT=1`, 30 Nov) 18 to 29 MB a frame were
/// hashed on their turn, none found changed, and 13 to 23 MB a frame were
/// hashed a second time in the same frame.
///
/// What a second hash in the frame could still see that the first could not:
/// a write between the two checks that no one tells the guards of, through a
/// view of the texture's pages they do not know. The writes they are told of
/// (a fault through a guarded view, another known view of the pages, the
/// runtime's mapping, our own bytes put in beside a guard) make the check's
/// asking report a write, and the texture is hashed. A texture in which the
/// hash ever found a write the guards were not told of is hot, hashed at
/// every check for [`HOT_FRAMES`], and is not passed over. So one write is
/// found later than without the switch: an untold write to a texture that
/// is not hot, made in its turn's frame after that frame's first hash, is
/// found at the next turn, up to eight frames later (without the switch the
/// next check of the same frame found it). That happens at most once each
/// time such a texture starts being written so, for it is hot from then on;
/// and no such write is found later than the latest one made in the other
/// seven frames is.
fn hash_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_HASH_ONCE").is_some_and(|v| v == "1");
        if on {
            tracing::info!("guarded textures hashed at most once a frame while nothing tells of a write (VICTORY_HASH_ONCE)");
        }
        on
    })
}

/// [`hash_once`]'s rule for a check in `frame` of a guarded texture last
/// hashed whole in frame `hashed` - 1: whether it is passed over. Hot
/// textures on (`hot_on`), not asked to be exact, nothing told of a write
/// since the last check (`unwritten`; every check since that hash was told
/// nothing, or it would have hashed), not hot, and that hash in this frame.
fn hashed_this_frame(exact: bool, unwritten: bool, hot: bool, hot_on: bool, hashed: u64, frame: u64) -> bool {
    hot_on && !exact && unwritten && !hot && hashed == frame.wrapping_add(1)
}

/// With [`hash_once`] or [`tex_simd_fast`]: the texture's memory was hashed whole just now.
fn hashed_now(last: &mut Last) {
    if hash_once() || tex_simd_fast() {
        last.hashed = crate::frame::current().wrapping_add(1);
    }
}

#[cfg(test)]
mod hash_once_tests {
    use super::hashed_this_frame;

    /// `VICTORY_HASH_ONCE`'s rule against a table: (exact, unwritten, hot,
    /// hot textures on, hashed, frame) and whether the check passes the
    /// texture over.
    #[test]
    fn only_a_quiet_second_hash_in_the_frame_is_passed_over() {
        let table: &[(bool, bool, bool, bool, u64, u64, bool)] = &[
            // Hashed whole in frame 8, nothing told since: in frame 8 only.
            (false, true, false, true, 9, 8, true),
            (false, true, false, true, 9, 9, false),
            (false, true, false, true, 9, 16, false),
            (false, true, false, true, 9, 7, false),
            // Not hashed since the switch was read.
            (false, true, false, true, 0, 8, false),
            // A write told since the last check.
            (false, false, false, true, 9, 8, false),
            // Hot: hashed at every check.
            (false, true, true, true, 9, 8, false),
            // Asked to be exact.
            (true, true, false, true, 9, 8, false),
            (true, false, true, true, 9, 8, false),
            // Frame 0.
            (false, true, false, true, 1, 0, true),
            // Hot textures off (`VICTORY_TEXTURE_HOT=0`): never passed over.
            (false, true, false, false, 9, 8, false),
            (false, true, false, false, 1, 0, false),
        ];
        for &(exact, unwritten, hot, hot_on, hashed, frame, want) in table {
            assert_eq!(
                hashed_this_frame(exact, unwritten, hot, hot_on, hashed, frame),
                want,
                "exact {exact} unwritten {unwritten} hot {hot} hot on {hot_on} hashed {hashed} frame {frame}"
            );
        }
    }

    /// Checks of a guarded texture at address 0 (its turn in frames 0, 8, 16)
    /// as a texture's refresh makes them, several a frame, written now and
    /// then: with the switch it is hashed at the first check of its turn's
    /// frame and at every check after a write was told, and at no other;
    /// without, at every check of its turn's frame too. The checks that read
    /// it at all are the same (the turn is not changed).
    #[test]
    fn hashed_once_a_turn_and_after_every_write() {
        // (frame, a write told since the last check, hashed with the switch,
        // hashed without).
        let checks: &[(u64, bool, bool, bool)] = &[
            (7, false, false, false),
            (8, false, true, true),
            (8, false, false, true),
            (8, true, true, true),
            (8, false, false, true),
            (9, false, false, false),
            (9, true, true, true),
            (9, false, false, false),
            (16, false, true, true),
            (16, false, false, true),
            (16, true, true, true),
            (17, false, false, false),
        ];
        let mut hashed = 0u64;
        for (i, &(frame, written, with, without)) in checks.iter().enumerate() {
            // The check before the switch: read only for a reason.
            let read = crate::refresh_split::hash_reason(false, written, frame, 0, 0, false).is_some();
            assert_eq!(read, without, "check {i} in frame {frame}, without the switch");
            let hashes = read && !hashed_this_frame(false, !written, false, true, hashed, frame);
            if hashes {
                hashed = frame + 1;
            }
            assert_eq!(hashes, with, "check {i} in frame {frame}, with the switch");
        }
    }
}

// SAFETY: the staging mapping is written only at submission, under
// `last`'s lock; the title memory is only read.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

static STAGING: Mutex<Option<crate::host::ByCopy<Arc<Staging>>>> = Mutex::new(None);

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
///
/// The buffer is made with the `Through`, as before, unless the two formats
/// copy straight into each other and [`alias_direct`] is on then: it is made
/// the first time a copy needs it (the switch turned off later in an A/B run).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AliasKey {
    from_format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    to_format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    width: u64,
    height: u32,
    parts: u32,
}

impl AliasKey {
    fn of(of_from: &D3D12_RESOURCE_DESC, of_to: &D3D12_RESOURCE_DESC, parts: u32) -> Self {
        Self {
            from_format: of_from.Format,
            to_format: of_to.Format,
            width: of_from.Width,
            height: of_from.Height,
            parts,
        }
    }
}

struct Through {
    buffer: std::sync::OnceLock<ID3D12Resource>,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
    /// The buffer's size: the bytes of every part.
    bytes: u64,
    /// The written and read formats copy straight into each other
    /// ([`copies_straight`]).
    straight: bool,
    /// Source/destination formats and dimensions this layout was built for.
    key: AliasKey,
}

/// Whether [`alias`] validates cached `THROUGH` copy layouts against the
/// current source and destination texture descriptions (`VICTORY_ALIAS_CACHE_SAFE=1`;
/// off by default). Without it, if the title replaces the target at the alias
/// address with another same-texel-width format (e.g. `R16G16_FLOAT` <->
/// `R32_UINT`), the cached `THROUGH` keeps the old `DXGI_FORMAT` in its
/// `D3D12_PLACED_SUBRESOURCE_FOOTPRINT` and stale `straight` flag.
fn alias_cache_safe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| alias_cache_safe_from(std::env::var_os("VICTORY_ALIAS_CACHE_SAFE").as_deref()))
}

fn alias_cache_safe_from(raw: Option<&std::ffi::OsStr>) -> bool {
    raw.is_some_and(|v| v == "1")
}

/// Number of stale `THROUGH` alias entries rebuilt after source/destination
/// format or shape change (`VICTORY_ALIAS_CACHE_SAFE=1`), since the start.
static ALIAS_CACHE_REBUILT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One part of a [`Through`]: its layout in the written texture's format,
/// then in the read one's.
type AliasPart = (D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_PLACED_SUBRESOURCE_FOOTPRINT);

/// Levels times layers of a texture of `d` (a volume's slices are one part).
fn alias_parts(d: &D3D12_RESOURCE_DESC) -> u32 {
    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(d.DepthOrArraySize)
    };
    u32::from(d.MipLevels) * layers
}

/// Whether the layouts `parts` and straight-copy eligibility that [`alias`]
/// made once for a view still hold for copies from a written texture of
/// `written` into the view's texture of `read` (upstream `2a6376178`, `Lyrnc`).
fn through_fits(
    parts: &[AliasPart],
    straight: bool,
    written: &D3D12_RESOURCE_DESC,
    read: &D3D12_RESOURCE_DESC,
) -> bool {
    let Some((w, r)) = parts.first() else { return false };
    parts.len() == alias_parts(written) as usize
        && parts.len() == alias_parts(read) as usize
        && w.Footprint.Format == written.Format
        && r.Footprint.Format == read.Format
        && straight == copies_straight(written.Format, read.Format)
}

impl Through {
    /// Whether it was made for the two textures as they are now ([`through_fits`]).
    fn fits(&self, written: &D3D12_RESOURCE_DESC, read: &D3D12_RESOURCE_DESC) -> bool {
        through_fits(&self.parts, self.straight, written, read)
    }
}

/// Since the start: alias layouts made again because the textures they were
/// made for changed ([`through_fits`]).
static THROUGH_STALE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether [`alias`] copies texture to texture, without the buffer, where the
/// host may copy the written format into the read one as it is
/// (`VICTORY_ALIAS_DIRECT=1`; off by default; read per copy, so the in-run A/B
/// can flip it).
///
/// Upstream `1ef976c3`: D3D12 copies the bits of R32_UINT and R32_SINT into
/// R9G9B9E5_SHAREDEXP and back (`CopyTextureRegion` between those formats is
/// allowed as they are; upstream `3e047fef` read the bits back the same both
/// ways). Those were every alias copy of an upstream play run, 81 a frame for
/// 8.4 ms of card time: two copies and three buffer barriers each, where one
/// copy does. Here too every alias view of the cell run and of the owner's play
/// (59 of 59) is R32_UINT written, R9G9B9E5 read. The bits land the same, so
/// the picture should not change.
fn alias_direct() -> bool {
    crate::asked_for!("VICTORY_ALIAS_DIRECT")
}

/// Whether the host copies texels of `written` into `read` as they are
/// (R32_UINT / R32_SINT and R9G9B9E5_SHAREDEXP, either way).
fn copies_straight(
    written: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    read: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::*;
    let word = |f| f == DXGI_FORMAT_R32_UINT || f == DXGI_FORMAT_R32_SINT;
    let shared = |f| f == DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
    word(written) && shared(read) || shared(written) && word(read)
}

/// Whether [`alias`] also refreshes a view whose source the list wrote and
/// moved back to the copy source state since the view's last copy
/// (`VICTORY_ALIAS_REFRESH_CHECKED`; on unless `0`; `0` is the behaviour
/// before it). Without it, within one list: copy the view, write its source,
/// copy the source elsewhere (back to the copy source state), read the view
/// again: the view's copy is skipped, as the source shows no change of state,
/// and the view shows the texels from before the write (second review
/// rr-alias, finding 2; on both the buffer and the direct path). On by
/// default: the off path shows stale texels, and the cost is small: while on,
/// each move of a title texture's host copy into a write state in a list
/// counts one write in a per-list map (a lock no other lock is taken under,
/// next to the barrier that move records), and each alias read compares one
/// count; the only extra card work is the copies that were missing.
pub(crate) fn alias_refresh_checked() -> bool {
    crate::toggled!("VICTORY_ALIAS_REFRESH_CHECKED")
}

/// Whether host state `state` lets the card write the texture: render target,
/// unordered access, depth write, stream out, copy or resolve destination, or
/// common (counted as a write, to be safe).
pub(crate) fn writes_in(state: u32) -> bool {
    const WRITES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000;
    state == 0 || state & WRITES != 0
}

/// Whether [`alias`] copies the source into the view: the list's first read
/// of the view, the source's state changed since its last copy (`moved`), or,
/// with `checked` (`VICTORY_ALIAS_REFRESH_CHECKED`), the source's write count
/// in the list (`now`: host copy, writes) differs from the one the view was
/// last copied at (`seen`).
fn alias_refreshes(first: bool, moved: bool, checked: Option<(Option<(usize, u64)>, (usize, u64))>) -> bool {
    first || moved || checked.is_some_and(|(seen, now)| seen != Some(now))
}

#[cfg(test)]
mod alias_refresh_tests {
    use super::{alias_refreshes, writes_in};

    #[test]
    fn alias_refresh_decision() {
        let src = 0x1000;
        // First read, or a change of state: copied, checked or not.
        assert!(alias_refreshes(true, false, None));
        assert!(alias_refreshes(false, true, None));
        assert!(alias_refreshes(false, true, Some((Some((src, 0)), (src, 0)))));
        // Unchecked (today): no change of state, no copy, even after a write.
        assert!(!alias_refreshes(false, false, None));
        // Checked: no write since the last copy, no copy.
        assert!(!alias_refreshes(false, false, Some((Some((src, 2)), (src, 2)))));
        // Checked: copy, write, copy elsewhere (back to copy source): the
        // count moved, so the view is copied again.
        assert!(alias_refreshes(false, false, Some((Some((src, 2)), (src, 3)))));
        // Checked: another source behind the view, or no count kept: copied.
        assert!(alias_refreshes(false, false, Some((Some((src, 2)), (0x2000, 2)))));
        assert!(alias_refreshes(false, false, Some((None, (src, 0)))));
    }

    #[test]
    fn alias_refresh_write_states() {
        for write in [0x0, 0x4, 0x8, 0x10, 0x100, 0x400, 0x1000] {
            assert!(writes_in(write), "{write:#x}");
        }
        // Copy source, pixel and non-pixel shader resource, depth read.
        for read in [0x800, 0x40, 0x80, 0xc0, 0x20] {
            assert!(!writes_in(read), "{read:#x}");
        }
    }

    #[test]
    fn texflicker_res_alias_cache_detects_format_and_shape_change() {
        use std::ffi::OsStr;
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        };
        assert!(!super::alias_cache_safe_from(None));
        assert!(!super::alias_cache_safe_from(Some(OsStr::new("0"))));
        assert!(super::alias_cache_safe_from(Some(OsStr::new("1"))));
        if std::env::var_os("VICTORY_ALIAS_CACHE_SAFE").is_none() {
            assert!(!super::alias_cache_safe());
        }
        let make = |format, width, height| D3D12_RESOURCE_DESC {
            Width: width,
            Height: height,
            Format: format,
            ..Default::default()
        };
        let from_f16 = make(DXGI_FORMAT_R16G16_FLOAT, 256, 256);
        let from_u32 = make(DXGI_FORMAT_R32_UINT, 256, 256);
        let to_e5 = make(DXGI_FORMAT_R9G9B9E5_SHAREDEXP, 256, 256);
        let k1 = super::AliasKey::of(&from_f16, &to_e5, 4);
        let k2 = super::AliasKey::of(&from_f16, &to_e5, 4);
        let k_fmt = super::AliasKey::of(&from_u32, &to_e5, 4);
        let k_parts = super::AliasKey::of(&from_f16, &to_e5, 6);
        let k_size = super::AliasKey::of(&make(DXGI_FORMAT_R16G16_FLOAT, 512, 256), &to_e5, 4);
        assert_eq!(k1, k2);
        assert_ne!(k1, k_fmt, "replacing R16G16_FLOAT source with R32_UINT must invalidate cached Through");
        assert_ne!(k1, k_parts, "changing subresource count must invalidate cached Through");
        assert_ne!(k1, k_size, "changing dimensions must invalidate cached Through");
    }
}

/// Since the last frame-rate line: alias copies recorded through the buffer,
/// straight across, the bytes of all of them, and of them the ones made only
/// because the source was written in the list since the view's last copy
/// (`VICTORY_ALIAS_REFRESH_CHECKED`; the old rule would have skipped them)
/// ([`alias_line`]).
static ALIAS_COPIES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `VICTORY_ALIAS_CAST=1` counters: [0] cast SRVs created (total), [1] cast
/// reads skipping `OwnAlias` copies (per report window), [2] same-draw
/// source-writer conflicts falling back to uncast copy (per report window),
/// [3] persistent cast SRV cache hits (total).
static ALIAS_CAST_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

pub(crate) fn note_alias_cast_srv() {
    ALIAS_CAST_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn note_alias_cast_cache_hit() {
    ALIAS_CAST_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn note_alias_cast_hit() {
    ALIAS_CAST_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn note_alias_cast_conflict() {
    ALIAS_CAST_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn alias_cast_counts() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| ALIAS_CAST_STATS[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// The buffer of a [`Through`] of `bytes`, named after the copy (as before
/// the `Through` could be made without one).
fn alias_buffer(
    host: &crate::host::Host,
    bytes: u64,
    of_from: &D3D12_RESOURCE_DESC,
    of_to: &D3D12_RESOURCE_DESC,
) -> Option<ID3D12Resource> {
    let buffer = host.uav_buffer(bytes)?;
    crate::host::name(&buffer, || {
        format!(
            "alias copy {}x{} f{} to f{}",
            of_from.Width, of_from.Height, of_from.Format.0, of_to.Format.0
        )
    });
    Some(buffer)
}

/// The alias copies per frame for the frame-rate line, when there were any.
pub(crate) fn alias_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [through, straight, bytes, refreshed] = [0, 1, 2, 3].map(|i| ALIAS_COPIES[i].swap(0, Relaxed));
    let cast_srvs = ALIAS_CAST_STATS[0].load(Relaxed);
    let cast_hits = ALIAS_CAST_STATS[1].swap(0, Relaxed);
    let cast_conflicts = ALIAS_CAST_STATS[2].swap(0, Relaxed);
    let cast_cache_hits = ALIAS_CAST_STATS[3].load(Relaxed);
    if frames <= 0.0 || (through + straight == 0 && cast_hits == 0 && cast_conflicts == 0) {
        return;
    }
    if crate::resource::alias_cast_on() {
        let total_lookups = cast_srvs + cast_cache_hits;
        let hit_pct = if total_lookups > 0 {
            cast_cache_hits as f64 * 100.0 / total_lookups as f64
        } else {
            0.0
        };
        tracing::info!(
            "alias copies per frame: {:.1} through a buffer, {:.1} texture to texture (VICTORY_ALIAS_DIRECT), {:.1} MB; {:.2} of them for a source written in the list since the view's last copy (VICTORY_ALIAS_REFRESH_CHECKED); VICTORY_ALIAS_CAST=1: {:.1} cast reads/f ({cast_srvs} cast SRVs created, {cast_cache_hits} cache hits [{hit_pct:.2}%], {:.2} same-draw conflicts/f)",
            through as f64 / frames,
            straight as f64 / frames,
            bytes as f64 / frames / 1048576.0,
            refreshed as f64 / frames,
            cast_hits as f64 / frames,
            cast_conflicts as f64 / frames
        );
    } else {
        tracing::info!(
            "alias copies per frame: {:.1} through a buffer, {:.1} texture to texture (VICTORY_ALIAS_DIRECT), {:.1} MB; {:.2} of them for a source written in the list since the view's last copy (VICTORY_ALIAS_REFRESH_CHECKED)",
            through as f64 / frames,
            straight as f64 / frames,
            bytes as f64 / frames / 1048576.0,
            refreshed as f64 / frames
        );
    }
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: a device-local buffer only lists record copies with.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<crate::host::ByCopy<Arc<Through>>>> = Mutex::new(None);

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way). Recorded the first time
/// the list reads the view
/// and again whenever the list used `source` in another way since (wrote
/// it, or read it itself). Leaves `placed` in the copy destination state,
/// as [`upload`] does. False if the copy cannot be made: the caller fills
/// the texture from title memory, as before.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const TARGET_OR_UNORDERED: u32 = 0x4 | 0x8;
    const SHADER_RESOURCE: u32 = 0x40 | 0x80;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    let restore_mask = if crate::resource::alias_cast_on() {
        TARGET_OR_UNORDERED | SHADER_RESOURCE
    } else {
        TARGET_OR_UNORDERED
    };
    // (All of its levels: the copy is level by level.)
    crate::resource::want_level(placed, 0);
    let (Some(to), Some(from)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
    ) else {
        return false;
    };
    let Some(host) = host() else { return false };
    let cache_safe = alias_cache_safe();
    let placed_copied = crate::resource::placed_copied();
    let now_descs = (cache_safe || placed_copied).then(|| {
        // SAFETY: live textures.
        unsafe { (from.GetDesc(), to.GetDesc()) }
    });
    let now_key = cache_safe.then(|| {
        let (of_from, of_to) = now_descs.as_ref().unwrap();
        let parts = alias_parts(of_from);
        (AliasKey::of(of_from, of_to, parts), parts == alias_parts(of_to))
    });
    let through = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(Default::default);
        if placed_copied {
            let (of_from, of_to) = now_descs.as_ref().unwrap();
            let stale = match map.get(&(placed as usize)) {
                Some(through) if through.fits(of_from, of_to) => None,
                Some(_) => map.remove(&(placed as usize)),
                None => None,
            };
            if let Some(stale) = stale {
                let n = THROUGH_STALE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n <= 8 || n.is_power_of_two() {
                    let formats = |(w, r): &AliasPart| (w.Footprint.Format.0, r.Footprint.Format.0);
                    tracing::info!(
                        times = n,
                        view = ?placed,
                        texture = ?source,
                        parts = stale.parts.len(),
                        made_for = ?stale.parts.first().map(formats),
                        formats_now = ?(of_from.Format.0, of_to.Format.0),
                        parts_now = ?(alias_parts(of_from), alias_parts(of_to)),
                        "an alias copy's layouts were made for other textures: made again"
                    );
                }
            }
        }
        let cached = map.get(&(placed as usize)).and_then(|through| {
            let valid = now_key.is_none_or(|(key, same_parts)| same_parts && through.key == key);
            valid.then(|| through.clone())
        });
        match cached {
            Some(through) => through,
            None => {
                if cache_safe && let Some(old) = map.get(&(placed as usize)) {
                    let n = ALIAS_CACHE_REBUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if n <= 8 || n.is_power_of_two() {
                        tracing::info!(
                            rebuilt = n,
                            view = ?placed,
                            texture = ?source,
                            old_from = old.key.from_format.0,
                            old_to = old.key.to_format.0,
                            new_from = now_descs.as_ref().map_or(0, |(f, _)| f.Format.0),
                            new_to = now_descs.as_ref().map_or(0, |(_, t)| t.Format.0),
                            "rebuilding stale alias copy layout after source/view format or shape change (VICTORY_ALIAS_CACHE_SAFE=1)"
                        );
                    }
                }
                // SAFETY: live textures.
                let (of_from, of_to) = now_descs.unwrap_or_else(|| unsafe { (from.GetDesc(), to.GetDesc()) });
                let parts = alias_parts(&of_from);
                if parts == 0 || parts > ALIAS_PARTS || parts != alias_parts(&of_to) {
                    return false;
                }
                let mut rows = [(); 2]
                    .map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
                let mut bytes = [0u64; 2];
                // SAFETY: plain queries; the out pointers are ours and
                // hold `parts` layouts each.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &of_from,
                        0,
                        parts,
                        0,
                        Some(rows[0].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[0]),
                    );
                    host.device.GetCopyableFootprints(
                        &of_to,
                        0,
                        parts,
                        0,
                        Some(rows[1].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[1]),
                    );
                }
                let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                    let (fa, fb) = (a.Footprint, b.Footprint);
                    a.Offset == b.Offset
                        && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                            == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
                });
                if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
                    return false;
                }
                let straight = copies_straight(of_from.Format, of_to.Format);
                let buffer = std::sync::OnceLock::new();
                if !(straight && alias_direct()) {
                    let Some(made) = alias_buffer(host, bytes[0], &of_from, &of_to) else {
                        return false;
                    };
                    let _ = buffer.set(made);
                }
                tracing::info!(
                    view = ?placed,
                    texture = ?source,
                    width = of_from.Width,
                    height = of_from.Height,
                    parts,
                    written_as = of_from.Format.0,
                    read_as = of_to.Format.0,
                    "a view placed in the memory of a texture the host writes, in another format: read from that texture by a copy on the host"
                );
                let [of_written, of_read] = rows;
                let through = Arc::new(Through {
                    buffer,
                    parts: of_written.into_iter().zip(of_read).collect(),
                    bytes: bytes[0],
                    straight,
                    key: AliasKey::of(&of_from, &of_to, parts),
                });
                map.insert(placed as usize, through.clone());
                through
            }
        }
    };
    // Straight across, or through the buffer (made now if the `Through` was
    // made while the switch was on and it is off since: before anything is
    // recorded, so that the caller can still fill the texture another way).
    // The `Through` is found by the placed view's address; the source behind
    // that address can have been replaced since by a texture of another format
    // with texels as wide (second review rr-alias). So the straight copy is
    // decided by the two textures as they are now, not by the cached flag.
    let direct = if cache_safe {
        through.straight && alias_direct()
    } else {
        through.straight && alias_direct() && {
            // SAFETY: live textures.
            let (now_from, now_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
            copies_straight(now_from.Format, now_to.Format)
        }
    };
    if !direct && through.buffer.get().is_none() {
        // SAFETY: live textures.
        let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
        let Some(made) = alias_buffer(host, through.bytes, &of_from, &of_to) else {
            return false;
        };
        // Another list's thread may have made one meanwhile: then ours goes.
        let _ = through.buffer.set(made);
    }
    let first = list.first_use(placed as usize);
    // The source's first use in the list records nothing (its prelude
    // brings it to the state); a use in another way since the last copy
    // shows as a change of state.
    let before = list.transition(source, COPY_SOURCE).map(|(texture, before)| {
        let state = crate::host::legal_state(texture, COPY_SOURCE);
        let barrier = crate::host::transition(
            texture,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(state as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        before
    });
    let checked = alias_refresh_checked().then(|| list.alias_seen(placed as usize, source));
    if !alias_refreshes(first, before.is_some(), checked) {
        return true;
    }
    if !first && before.is_none() {
        ALIAS_COPIES[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    card_writes(list, placed, to, None);
    crate::list::ensure_state(list, placed, COPY_DEST);
    let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index as u32,
        },
    };
    ALIAS_COPIES[usize::from(direct)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    ALIAS_COPIES[2].fetch_add(through.bytes, std::sync::atomic::Ordering::Relaxed);
    if direct {
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("alias copy of {source:?} into {placed:?} (direct)"));
        list.card_kind(crate::host::card_times::Kind::OwnAlias, 0);
        for index in 0..through.parts.len() {
            // SAFETY: an open list and live textures whose formats the host
            // copies into each other as they are ([`copies_straight`]), part
            // for part alike (the footprints matched when the `Through` was
            // made).
            unsafe {
                list.list
                    .CopyTextureRegion(&part(to, index), 0, 0, 0, &part(from, index), None);
            }
        }
        if let Some(before) = before
            && before & restore_mask != 0
        {
            crate::list::ensure_state(list, source, before);
        }
        return true;
    }
    let Some(buffer) = through.buffer.get() else {
        // Made above when the copy goes through it.
        return false;
    };
    let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {source:?} into {placed:?}"));
    list.card_kind(crate::host::card_times::Kind::OwnAlias, 0);
    // SAFETY: an open list and live resources; the buffer is as big as
    // the footprints and rests in the common state between copies.
    unsafe {
        list.list
            .ResourceBarrier(&[crate::host::transition(buffer, common, written)]);
        for (index, (of_written, _)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&rows(of_written), 0, 0, 0, &part(from, index), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(buffer, written, read)]);
        for (index, (_, of_read)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&part(to, index), 0, 0, 0, &rows(of_read), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(buffer, read, common)]);
    }
    list.keep(buffer);
    // A draw that also writes the source (a view of it handled before
    // this one) needs it in that state again; the next read of the alias
    // then copies once more, as it must after a write.
    if let Some(before) = before
        && before & restore_mask != 0
    {
        crate::list::ensure_state(list, source, before);
    }
    true
}

/// Whether a texture refresh that finds the runtime remapping title memory
/// goes on without waiting for it (`VICTORY_TEXTURE_NO_WAIT=1`; off by
/// default).
///
/// A texture whose memory is all mapped is read in place, under a lock
/// the runtime takes alone while it changes a mapping
/// (`crate::watch::title_memory_reading`), so that no page goes away under
/// the read. While the world streams in the runtime remaps all the time,
/// and each of the frame's 150-360 refreshes waited for it: runs 99-101
/// have 4, 15 and 16 frame lines with over 300 ms of "textures", up to
/// 3,708 ms, and on every one of them the wait for this lock is the whole
/// of it (1,345 of 1,381 ms; 3,630 of 3,708; the write-watch askings 3-12
/// ms, the texture's own lock 0).
///
/// With the switch the refresh asks for the lock without waiting. If the
/// runtime has it, the texture is read through the kernel instead, which
/// needs no lock: it fails if a page is not there, and then the texture is
/// left as it is and read at its next refresh, a frame later. A read
/// through the kernel costs about 0.6 ms a megabyte against 0.3 in place.
///
/// What changes for the picture: a texture that arrives while the runtime
/// is remapping may show a frame later. A staging buffer that holds nothing
/// yet is filled with what is there all the same ([`fill_unlocked`]): a list
/// has recorded the upload from it by then.
fn no_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_NO_WAIT").is_some_and(|v| v == "1"))
}

/// Whether a refresh that does not wait ([`no_wait`]) and finds a page
/// missing fills a staging buffer that was never filled from the pages that
/// are there (`VICTORY_TEXTURE_FILL=0`: it was left as it was made).
///
/// Left for the next refresh, it was uploaded as it was: the upload is
/// recorded before the refresh, and a texture picked by index has no next
/// refresh (its staging buffer goes with the upload). A texture the title
/// holds only the smaller levels of is never all there, so whenever the
/// runtime was remapping at that moment, its levels became zeros on the
/// card, good ones too: of 16,135 textures a recorded frame's slots show,
/// 2,382 had zeros in the first level shown; 137 of that frame's 787 repeated
/// uploads put zeros over a filled level (run pic1-1; 68,700 refreshes left
/// in the 150 s of world of run play1).
fn fill_unlocked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_FILL").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line, with [`no_wait`]: refreshes that read
/// through the kernel because title memory was being remapped, and those
/// left for the next refresh because a page was not there; staging buffers
/// filled from the pages there ([`fill_unlocked`]), and of them those that
/// got less than was mapped (their slots are looked at again).
pub(crate) static UNLOCKED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line, exact refreshes (for a bake) that found
/// the runtime remapping title memory ([`exact_unlocked`]): read whole
/// through the kernel without waiting, and those that had to wait (a page
/// was not there).
pub(crate) static EXACT_UNLOCKED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the last frame-rate line, with `VICTORY_PARTIAL_WRITTEN=1` only:
/// reads of partly mapped textures made because the guards saw a write
/// that the 30-frame rule would have skipped, their bytes, those of them
/// whose bytes had changed (detiled and uploaded), and seen writes left for
/// the next frame (the texture was read already this frame). Never added
/// to with the switch off.
pub(crate) static PARTIAL_SEEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether an exact refresh (the uploads before a bake, `BAKING`) that
/// finds the runtime remapping title memory first reads the texture whole
/// through the kernel, and waits for the remapping to end only if a page of
/// it is not there (`VICTORY_EXACT_NO_WAIT=0`: it always waits, as before).
/// A read through the kernel that succeeds got every byte as title memory
/// holds it at that moment, which is what waiting gave; it fails, rather
/// than reading something else, where a page is away. Waiting made the
/// texture refreshes of a cutscene second 866 ms a frame, 808 of them
/// waiting for title memory to hold still (diag run of 2026-11-26 15:58,
/// with `VICTORY_TEXTURE_NO_WAIT=1`, where only exact refreshes wait).
fn exact_unlocked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXACT_NO_WAIT").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line, of texture refreshes on every thread, in
/// microseconds: waiting for the texture's own lock (another thread is
/// refreshing the same texture), asking the write watch and the guards,
/// waiting for title memory to hold still (the lock the runtime takes
/// alone while it remaps, `crate::watch::title_memory_reading`), and the
/// refreshes in all.
///
/// While the world streams in, the frame line's "textures" is seconds a
/// frame in some runs and tenths in others for the same megabytes (2,566
/// ms for 110 MB in run 93, 314 ms for 132 MB in run 91; before these
/// counters, runs 81, 83, 85 and 94 each had lines of 1.5-2.9 s), and the
/// submitting thread is not running while it lasts (run 93: 240-310 ms of
/// its own time a frame beside 1,100-1,800 ms of "textures"): it waits.
/// These say for what.
pub(crate) static REFRESH_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `f`'s result, its time added to [`REFRESH_WAITS`]' place `slot`.
fn waited<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    REFRESH_WAITS[slot].fetch_add(started.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

/// Asks the write watch about a texture's `[start, end)` as a refresh does:
/// this asking's number, and whether the texture was asked before (`asked`
/// is not 0) and no page of it was found written by an asking after
/// `asked`. Timed as `REFRESH_WAITS[1]`, the asking alone, as before.
///
/// `VICTORY_TEXTURE_NO_JOURNAL=1` asks with [`crate::watch::writes_since`],
/// which answers the same from the same journal without collecting its page
/// records into a list (port of upstream 06ff01a6, "Skip collecting write
/// journal pages for texture refreshes"; upstream gave no measurement). The
/// comparison then runs inside the timed asking, under the journal's read
/// lock the list was collected under. Off by default: the list is collected
/// and compared after the asking, as before. Safe to flip mid-run (in-run
/// A/B): both answer alike and neither keeps state of its own.
fn unwritten_since(start: usize, end: usize, guarded: bool, asked: u64) -> Option<(u64, bool)> {
    if crate::asked_for!("VICTORY_TEXTURE_NO_JOURNAL") || tex_simd_fast() {
        return waited(1, || crate::watch::writes_since(start, end, guarded, asked))
            .map(|(now, changed)| (now, asked != 0 && !changed));
    }
    waited(1, || crate::watch::writes(start, end, guarded))
        .map(|(now, written)| (now, asked != 0 && written.iter().all(|&(_, w)| w <= asked)))
}

#[cfg(test)]
thread_local! {
    static TEX_COPIES_RELEASE_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Off-by-default switch (`VICTORY_TEX_COPIES_RELEASE=1`):
/// 1. Releases CPU-side D3D12 upload buffers (`UploadBuf`) for persistent
///    tabled/movie-plane `Staging` entries immediately after GPU
///    `CopyTextureRegion` finishes (on list reset) instead of pinning upload
///    memory and 64 MiB `pool::STAGING` blocks for the whole run, while keeping
///    lightweight `Staging::last` metadata (~256 B) so unchanged textures never
///    re-detile or re-upload, and reusing up to 2 pooled upload slots for hot
///    small dynamic textures (`<= 512 KiB`, re-detiled within 500 ms, capped at
///    8 MiB total and drained after 2 s idle) to eliminate per-frame alloc/free
///    churn.
/// 2. Caps per-thread `texture::READ` scratch retention at 1 MiB and serves
///    oversized reads (`> 1 MiB`) from a bounded shared pool (<= 2 slots,
///    <= 12 MiB each, <= 16 MiB total, drained after 5 s idle) instead of
///    calling `VirtualAlloc`/`VirtualFree` on every oversized read (which caused
///    a +7,700/s OS page-fault and TLB-shootdown storm) or permanently retaining
///    8-32+ MiB per worker thread.
/// Unset or `0`: exact `rel/v2.2-tester` code path. Zero texture-quality loss.
pub(crate) fn tex_copies_release() -> bool {
    #[cfg(test)]
    if let Some(v) = TEX_COPIES_RELEASE_IN_TEST.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TEX_COPIES_RELEASE").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "VICTORY_TEX_COPIES_RELEASE=1: transient tabled texture upload buffers + hot dynamic ring + bounded oversized READ pool"
            );
        }
        on
    })
}

/// Hot per-thread retention ceiling for `texture::READ` when
/// `VICTORY_TEX_COPIES_RELEASE=1` (1 MiB covers >90% of textures with zero
/// allocations while preventing 8-32+ MiB permanent bloat across 20-30 threads).
const HOT_READ_CAP: usize = 1 << 20;

/// Bounded shared oversized read pool limits (8 slots cover 4-thread
/// `VICTORY_TEXPAR=1` + submit/list threads concurrently without VirtualAlloc/
/// VirtualFree page-fault thrashing, capped at <= 48 MiB active and drained to
/// 0 MiB after 5 s idle; H11).
const OVERSIZED_POOL_MAX_SLOTS: usize = 8;
const OVERSIZED_POOL_MAX_ONE: usize = 12 << 20;
const OVERSIZED_POOL_MAX_TOTAL: usize = 48 << 20;
const OVERSIZED_POOL_IDLE: std::time::Duration = std::time::Duration::from_secs(5);

/// Bounded hot-dynamic transient upload reuse limits (eliminates per-frame
/// pool::STAGING lock + alloc/drop churn for small dynamically-updated tabled
/// textures while keeping static tabled textures at 0 retained upload bytes).
const HOT_TRANSIENT_MAX_BYTES: u64 = 512 << 10;
const HOT_TRANSIENT_WINDOW: std::time::Duration = std::time::Duration::from_millis(500);
const HOT_TRANSIENT_IDLE: std::time::Duration = std::time::Duration::from_secs(2);
const HOT_TRANSIENT_SLOTS: usize = 2;
const HOT_TRANSIENT_BUDGET: u64 = 8 << 20;

struct OversizedReadBuf {
    buf: Vec<u8>,
    last_used: std::time::Instant,
}

static OVERSIZED_READ_POOL: Mutex<Vec<OversizedReadBuf>> = Mutex::new(Vec::new());

/// Bytes currently reserved in `Staging::transient_upload.hot` across all hot
/// dynamic transient textures (capped at [`HOT_TRANSIENT_BUDGET`]).
static HOT_TRANSIENT_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `[transient_allocs, transient_handed, transient_bytes_handed, oversized_os_allocs, oversized_pool_hits, oversized_peak_bytes, hot_reuses]`.
static COPIES_RELEASE_STATS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Pure policy gate for transient upload buffers on `Staging`.
#[inline]
fn should_use_transient(
    release_on: bool,
    prelude_on: bool,
    baking: bool,
    on_demand: bool,
    picking: bool,
    gpu: bool,
) -> bool {
    release_on && prelude_on && !baking && !on_demand && !picking && !gpu
}

/// Action taken by `PreludeUpload::finish_refresh()` for a `transient` staging
/// entry after `claim_upload` returns `Some(first_upload)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TransientFinish {
    /// Submit the detiled buffer sitting in `transient_upload.pending`.
    UsePending,
    /// Legitimate all-zero/unmapped initial title memory on the very first upload
    /// (`!refresh_incomplete`): allocate a zeroed upload buffer once (matching
    /// eager staging's initial zero buffer).
    AllocZeroed,
    /// First upload whose read/`detile()` failed (OOM / `upload_refused` / remap):
    /// restore `uploaded = false, dirty = true` and retry on the next submission
    /// rather than uploading solid black.
    RetryLater,
    /// Already-uploaded texture with no freshly detiled buffer (e.g. re-upload
    /// `detile()` failed): keep the existing valid GPU texture intact rather
    /// than overwriting it with zeros.
    Skip,
}

#[inline]
fn transient_finish_action(has_pending: bool, first_upload: bool, refresh_incomplete: bool) -> TransientFinish {
    if has_pending {
        TransientFinish::UsePending
    } else if first_upload {
        if refresh_incomplete {
            TransientFinish::RetryLater
        } else {
            TransientFinish::AllocZeroed
        }
    } else {
        TransientFinish::Skip
    }
}

fn try_reserve_hot_transient(bytes: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if bytes == 0 || bytes > HOT_TRANSIENT_MAX_BYTES {
        return false;
    }
    let mut cur = HOT_TRANSIENT_BYTES.load(Relaxed);
    loop {
        let Some(next) = cur.checked_add(bytes) else {
            return false;
        };
        if next > HOT_TRANSIENT_BUDGET {
            return false;
        }
        match HOT_TRANSIENT_BYTES.compare_exchange_weak(cur, next, Relaxed, Relaxed) {
            Ok(_) => return true,
            Err(actual) => cur = actual,
        }
    }
}

fn release_hot_transient(bytes: u64) {
    if bytes > 0 {
        HOT_TRANSIENT_BYTES.fetch_sub(bytes, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Pure policy: whether an oversized buffer of `cap` bytes may be retained in
/// [`OVERSIZED_READ_POOL`] given current slot count and pooled capacity.
#[inline]
fn oversized_pool_can_keep(cap: usize, slots: usize, total_cap: usize) -> bool {
    cap <= OVERSIZED_POOL_MAX_ONE
        && slots < OVERSIZED_POOL_MAX_SLOTS
        && total_cap.saturating_add(cap) <= OVERSIZED_POOL_MAX_TOTAL
}

struct OversizedReadGuard {
    buf: Vec<u8>,
}

impl OversizedReadGuard {
    fn acquire(size: usize) -> Self {
        use std::sync::atomic::Ordering::Relaxed;
        COPIES_RELEASE_STATS[5].fetch_max(size as u64, Relaxed);
        let popped = {
            let mut pool = OVERSIZED_READ_POOL.lock().unwrap_or_else(|e| e.into_inner());
            if pool.is_empty() {
                None
            } else {
                // Best-fit among buffers with capacity >= size; otherwise grow
                // the largest pooled buffer rather than churning VirtualAlloc.
                let pick = pool
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| e.buf.capacity() >= size)
                    .min_by_key(|(_, e)| e.buf.capacity())
                    .map(|(i, _)| i)
                    .or_else(|| {
                        pool.iter()
                            .enumerate()
                            .max_by_key(|(_, e)| e.buf.capacity())
                            .map(|(i, _)| i)
                    });
                pick.map(|i| pool.swap_remove(i).buf)
            }
        };
        let buf = match popped {
            Some(mut b) => {
                if b.len() < size {
                    b.resize(size, 0);
                }
                COPIES_RELEASE_STATS[4].fetch_add(1, Relaxed);
                b
            }
            None => {
                COPIES_RELEASE_STATS[3].fetch_add(1, Relaxed);
                vec![0u8; size]
            }
        };
        Self { buf }
    }
}

impl Drop for OversizedReadGuard {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        let cap = buf.capacity();
        if cap == 0 || cap > OVERSIZED_POOL_MAX_ONE {
            return;
        }
        let overflow = {
            let mut pool = OVERSIZED_READ_POOL.lock().unwrap_or_else(|e| e.into_inner());
            let total: usize = pool.iter().map(|e| e.buf.capacity()).sum();
            if oversized_pool_can_keep(cap, pool.len(), total) {
                pool.push(OversizedReadBuf {
                    buf,
                    last_used: std::time::Instant::now(),
                });
                None
            } else {
                Some(buf)
            }
        };
        // Drop any rejected buffer outside the pool mutex.
        drop(overflow);
    }
}

/// Drains oversized read buffers idle for at least `max_idle` as of `now`,
/// freeing them outside the pool lock. Returns how many buffers were drained.
fn drain_oversized_read_pool_at(now: std::time::Instant, max_idle: std::time::Duration) -> usize {
    let mut dropped = Vec::new();
    {
        let mut pool = OVERSIZED_READ_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let mut i = 0;
        while i < pool.len() {
            if now.saturating_duration_since(pool[i].last_used) >= max_idle {
                dropped.push(pool.swap_remove(i).buf);
            } else {
                i += 1;
            }
        }
    }
    let n = dropped.len();
    drop(dropped);
    n
}

fn drain_oversized_read_pool() {
    drain_oversized_read_pool_at(std::time::Instant::now(), OVERSIZED_POOL_IDLE);
}

/// 5-second telemetry line when `VICTORY_TEX_COPIES_RELEASE=1` (no-op when unset).
pub(crate) fn log_copies_release() {
    if !tex_copies_release() {
        return;
    }
    use std::sync::atomic::Ordering::Relaxed;
    let allocs = COPIES_RELEASE_STATS[0].swap(0, Relaxed);
    let handed = COPIES_RELEASE_STATS[1].swap(0, Relaxed);
    let bytes = COPIES_RELEASE_STATS[2].swap(0, Relaxed);
    let os_allocs = COPIES_RELEASE_STATS[3].swap(0, Relaxed);
    let pool_hits = COPIES_RELEASE_STATS[4].swap(0, Relaxed);
    let tls_pk = COPIES_RELEASE_STATS[5].swap(0, Relaxed);
    let hot_reuses = COPIES_RELEASE_STATS[6].swap(0, Relaxed);
    let live_n = STAGED[0].load(Relaxed);
    let live_b = STAGED[1].load(Relaxed);
    let hot_b = HOT_TRANSIENT_BYTES.load(Relaxed);
    if allocs + handed + os_allocs + pool_hits + hot_reuses > 0 || live_n > 0 {
        tracing::info!(
            "texture copies release (VICTORY_TEX_COPIES_RELEASE=1, 5s): transient allocs={allocs}, hot_reuses={hot_reuses}, handed={handed} ({:.1} MB), live_staging={live_n} ({:.1} MB, hot {:.2} MB), oversized_pool_hits={pool_hits}, oversized_os_allocs={os_allocs} (peak {:.1} MB)",
            bytes as f64 / 1048576.0,
            live_b as f64 / 1048576.0,
            hot_b as f64 / 1048576.0,
            tls_pk as f64 / 1048576.0,
        );
    }
}

thread_local! {
    /// Room to read a texture's memory into: one buffer per submitting
    /// thread. Each texture kept its own, a second copy in memory of every
    /// write-watched or partly mapped texture ever sampled, for the run.
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Calls `f` with `size` bytes of this thread's read buffer (their
/// contents are whatever the last texture left).
fn with_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    if tex_copies_release() && size > HOT_READ_CAP {
        let mut guard = OversizedReadGuard::acquire(size);
        return f(&mut guard.buf[..size]);
    }
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        f(&mut read[..size])
    })
}

/// Whether a texture all of whose memory is mapped is read through the
/// kernel's copy instead of in place (`VICTORY_TEXTURE_COPY=1`; off by
/// default). Round 3 of the memory work read every such texture that way
/// to be safe from pages taken away under the read; it cost 0.6 ms per MB
/// against 0.3 in place (90-105 ms a frame while the world streams in, runs
/// 72 and 73, against 20-40), and both runs with it lost the graphics
/// device, for a reason not found. The read in place is safe now for
/// another reason (`crate::watch::title_memory_reading`); this switch is
/// left to tell whether the copy was what lost the device.
fn through_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_COPY").is_some_and(|v| v == "1"))
}

/// Calls `f` with the `size` bytes of title memory at `memory`, read
/// through the kernel into this thread's read buffer; pages that are not
/// there read as zeros. The bytes are those a read in place would see.
fn with_title<R>(memory: *const u8, size: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    with_read(size, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), memory, size, false);
        f(read)
    })
}

/// In-flight GPU upload submissions for newly grown `HostTexture` copies
/// (`copy.serial -> ready_after_submission`, where `u64::MAX` means recorded on
/// a command list not yet submitted). Prevents back-to-back `VICTORY_HELD_LEVELS`
/// (`want_level`) mip step-ups from exposing an unuploaded zeroed `HostTexture`
/// during `texture_slots_flip` or `texture_views_remade` (F03).
static COPY_UPLOADS: std::sync::LazyLock<Mutex<std::collections::HashMap<u64, u64>>> =
    std::sync::LazyLock::new(Default::default);
static COPY_UPLOADS_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Records that `HostTexture` `serial`'s upload will be visible on the GPU once
/// submission `after` finishes (`u64::MAX`: recorded, awaiting submission).
pub(crate) fn note_copy_upload_after(serial: u64, after: u64) {
    let finished = crate::host::submissions().1;
    let mut map = COPY_UPLOADS.lock().unwrap_or_else(|e| e.into_inner());
    if map.len() >= 64 {
        map.retain(|_, &mut a| a > finished);
    }
    if after > finished {
        map.insert(serial, after);
    } else {
        map.remove(&serial);
    }
    COPY_UPLOADS_LEN.store(map.len(), std::sync::atomic::Ordering::Release);
}

pub(super) fn clear_copy_upload(serial: u64) {
    if COPY_UPLOADS_LEN.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let mut map = COPY_UPLOADS.lock().unwrap_or_else(|e| e.into_inner());
    if map.remove(&serial).is_some() {
        COPY_UPLOADS_LEN.store(map.len(), std::sync::atomic::Ordering::Release);
    }
}

/// Whether `HostTexture` `serial` still has a grown-copy upload pending or in
/// flight as of completed submission `finished`.
pub(crate) fn copy_upload_in_flight(serial: u64, finished: u64) -> bool {
    if COPY_UPLOADS_LEN.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    let mut map = COPY_UPLOADS.lock().unwrap_or_else(|e| e.into_inner());
    match map.get(&serial).copied() {
        Some(after) if after > finished => true,
        Some(_) => {
            map.remove(&serial);
            COPY_UPLOADS_LEN.store(map.len(), std::sync::atomic::Ordering::Release);
            false
        }
        None => false,
    }
}

/// RAII token keeping a recorded non-prelude grown-copy upload marked in-flight
/// between `upload_from` (record time) and `defer_host` (submit time); if the
/// command list is reset/dropped before submission, restores `copy.grown` and
/// clears the pending entry so the texture never wedges.
struct RecordedGrownUpload {
    copy: std::sync::Arc<crate::resource::HostTexture>,
    submitted: std::sync::atomic::AtomicBool,
}

impl RecordedGrownUpload {
    fn mark_submitted(&self, after: u64) {
        self.submitted.store(true, std::sync::atomic::Ordering::Release);
        note_copy_upload_after(self.copy.serial, after);
    }
}

impl Drop for RecordedGrownUpload {
    fn drop(&mut self) {
        if !self.submitted.load(std::sync::atomic::Ordering::Acquire) {
            self.copy.grown.store(true, std::sync::atomic::Ordering::Release);
            clear_copy_upload(self.copy.serial);
        }
    }
}

/// Pure decision policy for `Staging::fill` under `VICTORY_TEXTURE_NO_WAIT=1`
/// (F03 + F05): never detiles/uploads zero-holed short reads (`got < target`),
/// and never locks out retries for 30 frames via `last.partial` when a remap
/// was active during the read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FillReadOutcome {
    /// Complete read under a clean (even, unchanged) remap epoch.
    Complete,
    /// Full byte count read, but remap epoch was odd or changed mid-read:
    /// detile provisionally without setting `last.partial` so next frame re-verifies.
    MidRemapComplete,
    /// Zero or short read (`got < target`): do NOT detile zeroed holes; mark
    /// incomplete and retry cleanly without setting `last.partial`.
    Incomplete,
}

#[inline]
fn classify_fill_read(got: u64, target: u64, epoch_clean: bool) -> FillReadOutcome {
    if got == 0 || got < target {
        FillReadOutcome::Incomplete
    } else if epoch_clean {
        FillReadOutcome::Complete
    } else {
        FillReadOutcome::MidRemapComplete
    }
}

/// Staging buffers alive (also those only a list still holds) and their
/// bytes.
static STAGED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) fn live_staging_bytes() -> u64 {
    STAGED[1].load(std::sync::atomic::Ordering::Relaxed)
}

impl Drop for Staging {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.has_hot_uploads.swap(false, Relaxed) {
            let mut t = self.transient_upload.lock().unwrap_or_else(|e| e.into_inner());
            let freed: u64 = t.hot.iter().map(|b| b.bytes).sum();
            t.hot.clear();
            release_hot_transient(freed);
        }
        if let Some(gpu) = &self.gpu
            && gpu.pooled != 0
        {
            let mut all = SPARE_LINEAR.lock().unwrap_or_else(|e| e.into_inner());
            if all.1 + gpu.pooled <= LINEAR_POOL_MOST {
                all.1 += gpu.pooled;
                all.0.entry(gpu.pooled).or_default().push(SpareLinear(gpu.linear.clone()));
            }
        }
    }
}

/// For the memory line: staging buffers alive, their bytes, and how many
/// of them their texture still has (the others wait for a list's reset).
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    let kept = STAGING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |map| map.len() as u64);
    [STAGED[0].load(Relaxed), STAGED[1].load(Relaxed), kept]
}

/// Staging buffers let go as idle since the start, and their bytes.
static LET_GO: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line: staging buffers let go as idle, and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [LET_GO[0].load(Relaxed), LET_GO[1].load(Relaxed)]
}

/// Lets go of the staging buffers no list recorded a use of for `IDLE_MS`
/// and `IDLE_FRAMES` frames and no list holds: a staging buffer is system memory the size of its
/// texture, kept so that an unchanged texture is not uploaded again, and
/// those of textures no longer sampled were kept for the run (2,246 of
/// them, 2.1 GB, at the end of run 24). The next list that samples such a
/// texture makes a staging buffer anew, detiles and uploads once more.
/// Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    if tex_copies_release() {
        drain_oversized_read_pool();
    }
    let mut drained_hot: Vec<Arc<UploadBuf>> = Vec::new();
    let (went, bytes) = {
        let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = map.as_mut() else {
            return;
        };
        if map.is_empty() {
            return;
        }
        let idle_ms = crate::host::ram_idle_ms(crate::residency::headroom());
        // A list that recorded an upload or a check holds the staging until it
        // is reset: one only the table holds is named by no list, recorded or
        // running.
        let (mut went, mut bytes) = (0u64, 0u64);
        map.retain(|_, s| {
            let keep = Arc::strong_count(s) > 1
                || !crate::host::long_ago(s.used.load(Relaxed), idle_ms, IDLE_FRAMES);
            if !keep {
                let held_bytes = if s.transient { 0 } else { s.bytes };
                LET_GO[0].fetch_add(1, Relaxed);
                LET_GO[1].fetch_add(held_bytes, Relaxed);
                went += 1;
                bytes += held_bytes;
            }
            keep
        });
        if tex_copies_release() && HOT_TRANSIENT_BYTES.load(Relaxed) > 0 {
            let now = std::time::Instant::now();
            for s in map.values() {
                if !s.has_hot_uploads.load(Relaxed) {
                    continue;
                }
                let mut t = s.transient_upload.lock().unwrap_or_else(|e| e.into_inner());
                let expired = t
                    .last_detile
                    .is_none_or(|ts| now.saturating_duration_since(ts) >= HOT_TRANSIENT_IDLE);
                if expired && !t.hot.is_empty() {
                    let freed: u64 = t.hot.iter().map(|b| b.bytes).sum();
                    drained_hot.extend(t.hot.drain(..));
                    s.has_hot_uploads.store(false, Relaxed);
                    release_hot_transient(freed);
                }
            }
        }
        (went, bytes)
    };
    drop(drained_hot);
    if went > 0 {
        crate::host::trail(|| format!("sweep: {went} staging buffers of textures let go ({} KiB), held by no list", bytes >> 10));
    }
}

/// Textures the host GPU wrote by a copy or resolve: their contents are on
/// the host, not in title memory, which stays as it was.
static HOST_WRITTEN: Mutex<Option<crate::host::FastSet<usize>>> = Mutex::new(None);

/// A host copy or resolve writes `resource`.
pub(crate) fn host_written(resource: This) {
    let new = {
        let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        set.get_or_insert_with(Default::default).insert(resource as usize)
    };
    // Diagnostics (run 177): where its title memory is, for placed views
    // the title reads that memory through ([`placed_in_host_written`]).
    if new && let Some((at, desc)) = crate::resource::texture_memory(resource) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
        if !at.is_null() && bytes > 0 {
            HOST_WRITTEN_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(at as u64, (bytes, words[4], words[6], words[7], words[8], resource as usize));
        }
    }
}

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format).
static HOST_WRITTEN_AT: Mutex<std::collections::BTreeMap<u64, (u64, u32, u32, u32, u32, usize)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// The title texture the host copied into whose memory starts at `address`
/// and that is laid out as description words `desc` say (width, height,
/// layers and levels, a format of the same family): a view the title places
/// there reads what the copy wrote ([`crate::resource::texture_at`]).
pub(crate) fn host_written_like(address: u64, desc: &[u32; 14]) -> Option<This> {
    let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
    let &(_, width, height, layers_levels, format, resource) = map.get(&address)?;
    let family = |f: u32| crate::resource::family(crate::resource::pc_format(f));
    (desc[5] == 0
        && (desc[4], desc[6], desc[7]) == (width, height, layers_levels)
        && family(desc[8]) == family(format))
        .then_some(resource as This)
}

/// Views made after the host copied into the texture at their memory, of
/// another block format (`crate::resource::texture_at`): by view, the texture
/// their levels are taken from at their first use ([`seed_pending`]).
static SEEDS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

/// Exact entry count in [`SEEDS`], avoiding mutex acquisition on the common
/// empty hot path when `VICTORY_PLACED_COPIED=1`.
static SEEDS_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Fast check whether `view` is currently queued in [`SEEDS`] (used by
/// `VICTORY_TEXPAR=1` batch collection so pending seeds always run serially).
pub(crate) fn has_seed_pending(view: This) -> bool {
    if !crate::resource::placed_copied() || SEEDS_LEN.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return false;
    }
    SEEDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|seeds| seeds.contains_key(&(view as usize)))
}

/// A title texture the host copied into at `address` whose levels a view with
/// description words `desc` can take: the same width, height and layers, the
/// same bytes per element or block, no fewer levels.
pub(crate) fn host_written_block_like(address: u64, desc: &[u32; 14]) -> Option<This> {
    let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
    let &(_, width, height, layers_levels, format, resource) = map.get(&address)?;
    let block = |f: u32| crate::resource::element(crate::resource::pc_format(f));
    (desc[5] == 0
        && (desc[4], desc[6]) == (width, height)
        && desc[7] & 0xFFFF == layers_levels & 0xFFFF
        && (1..=layers_levels >> 16).contains(&(desc[7] >> 16))
        && block(desc[8]).is_some()
        && block(desc[8]) == block(format))
    .then_some(resource as This)
}

/// View resource `view` takes its levels from `source` at its first use, and
/// never from title memory (which the host's copies into `source` did not
/// reach). Later copies into `source` reach it too (`crate::resource::placed_twins`).
pub(crate) fn seed_later(view: This, source: This) {
    {
        let mut seeds = SEEDS.lock().unwrap_or_else(|e| e.into_inner());
        let map = seeds.get_or_insert_with(HashMap::new);
        map.insert(view as usize, source as usize);
        SEEDS_LEN.store(map.len(), std::sync::atomic::Ordering::Relaxed);
    }
    host_written(view);
    tracing::info!(view = ?view, source = ?source, "a view over a texture the host copied into takes its levels from it");
}

/// If `view` is waiting for its levels ([`seed_later`]): they are copied now,
/// through a buffer (the formats differ: a BC3 texture's blocks read as BC7).
/// Offsets source levels by held-level bases (`523485ba2`). Whether something
/// was recorded.
pub(crate) fn seed_pending(list: &HostList, view: This) -> bool {
    if !crate::resource::placed_copied() || SEEDS_LEN.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return false;
    }
    let source = {
        let mut seeds = SEEDS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(seeds) = seeds.as_mut() else { return false };
        if seeds.is_empty() {
            SEEDS_LEN.store(0, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        match seeds.remove(&(view as usize)) {
            Some(s) => {
                SEEDS_LEN.store(seeds.len(), std::sync::atomic::Ordering::Relaxed);
                s as This
            }
            None => return false,
        }
    };
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    crate::resource::want_level(view, 0);
    let (Some(to), Some(from), Some(host)) =
        (crate::resource::host_resource(view), crate::resource::host_resource(source), host())
    else {
        return false;
    };
    // SAFETY: live textures.
    let (of_to, of_from) = unsafe { (to.GetDesc(), from.GetDesc()) };
    let layers = u32::from(of_to.DepthOrArraySize.max(1));
    let (levels_to, levels_from) = (u32::from(of_to.MipLevels.max(1)), u32::from(of_from.MipLevels.max(1)));
    // Either host copy may begin at a later level than the title's (held
    // levels): the view's level k is title level k + its base, the source's
    // level of that is title level - its base (`523485ba2`).
    let base = |r: This| crate::resource::made_copy(r).map_or(0, |c| c.base);
    let (base_to, base_from) = (base(view), base(source));
    let Some(shift) = base_to.checked_sub(base_from) else { return false };
    if levels_to + shift > levels_from || layers != u32::from(of_from.DepthOrArraySize.max(1)) {
        return false;
    }
    let mut parts = Vec::new();
    let mut at = 0u64;
    for layer in 0..layers {
        for level in 0..levels_to {
            let (mut a, mut b) = (D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(), D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default());
            let (mut rows, mut total) = (0u32, 0u64);
            let (sf, st) = (level + shift + layer * levels_from, level + layer * levels_to);
            // SAFETY: plain queries of one subresource each.
            unsafe {
                host.device.GetCopyableFootprints(&of_from, sf, 1, 0, Some(&mut a), Some(&mut rows), None, Some(&mut total));
                host.device.GetCopyableFootprints(&of_to, st, 1, 0, Some(&mut b), None, None, None);
            }
            let (fa, fb) = (a.Footprint, b.Footprint);
            if (fa.Width, fa.Height, fa.Depth, fa.RowPitch) != (fb.Width, fb.Height, fb.Depth, fb.RowPitch) {
                return false;
            }
            at = at.next_multiple_of(512);
            a.Offset = at;
            b.Offset = at;
            parts.push((sf, st, a, b));
            at += u64::from(fa.RowPitch) * u64::from(rows) * u64::from(fa.Depth.max(1));
        }
    }
    let Some(buffer) = host.uav_buffer(at.max(512)) else { return false };
    list.keep(&buffer);
    crate::list::ensure_state(list, source, COPY_SOURCE);
    crate::list::ensure_state(list, view, COPY_DEST);
    let location = |r: &ID3D12Resource, kind: D3D12_TEXTURE_COPY_TYPE, any: D3D12_TEXTURE_COPY_LOCATION_0| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: kind,
        Anonymous: any,
    };
    // SAFETY: an open list; live resources in the states set above; the
    // buffer (common, promoted to a copy destination) holds every part.
    unsafe {
        for &(sf, _, a, _) in &parts {
            let into = location(&buffer, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: a });
            let out = location(from, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sf });
            list.list.CopyTextureRegion(&into, 0, 0, 0, &out, None);
        }
        let barrier = crate::host::transition(&buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list.list.ResourceBarrier(&[barrier]);
        for &(_, st, _, b) in &parts {
            let into = location(to, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: st });
            let out = location(&buffer, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: b });
            list.list.CopyTextureRegion(&into, 0, 0, 0, &out, None);
        }
    }
    true
}

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so once if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is filled from title
/// memory, which the copy never reached: the copied texels are on the
/// card in the other texture, where no shader that reads this view finds
/// them.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    let hit = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.range(..=address)
            .next_back()
            .filter(|(at, d)| address < **at + d.0)
            .map(|(at, d)| (*at, *d))
    };
    if let Some((at, (bytes, width, height, layers_levels, format, _))) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::warn!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = bytes,
                copied_width = width,
                copied_height = height,
                copied_layers_levels = format_args!("{layers_levels:#x}"),
                copied_format = format,
                "HERO LEAD: a placed texture view lies in the memory of a texture the host copied into: it is filled from title memory, which the copy never reached"
            );
        }
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory.
pub(crate) fn host_wrote(resource: usize) -> bool {
    HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&resource))
}

/// Live title textures (staging made, not yet released or freed/unmapped),
/// indexed by `(memory_start, resource)` plus per-resource start address and
/// placed-texture flag. Maintained only while `VICTORY_STREAM_BOUND=1`
/// (`crate::shadow::stream_bound`). Read-write locked because recording threads
/// query it on every root SRV while writes occur only when a texture is staged,
/// released, evicted, or its memory goes.
/// Hand-ported from FoxHound `0aab0c5` + `9210cdf` (`readmet3xt-lab`, after
/// `VIctory-SandBar` `e4142045` by `SandBar-developer`, GPL-3.0).
const DORMANT_PLACED_CAP: usize = 65_536;
/// Cache-line-padded epoch bumped under `LIVE.write()` on every live-set change,
/// validating zero-lock thread-local interval queries in `next_texture_after`.
static LIVE_EPOCH: crate::pipeline::PaddedAtomicU64 = crate::pipeline::PaddedAtomicU64::new(1);

struct LiveIndex {
    set: std::collections::BTreeSet<(usize, usize)>,
    /// Subset of `set` holding only committed (non-placed) textures, queried by
    /// geometry/vehicle stages under `VICTORY_VEHICLE_STREAM_SAFE=1` so aliased
    /// streaming-heap placed textures can never truncate vehicle vertex blocks.
    committed: std::collections::BTreeSet<(usize, usize)>,
    starts: Option<HashMap<usize, (usize, bool)>>,
    /// Placed textures whose last bindless descriptor slot was cleared under
    /// `VICTORY_VEHICLE_STREAM_SAFE=1`: kept out of `set` so in-place streaming
    /// heap reuse cannot truncate vertex blocks, restored immediately if a new
    /// bindless slot re-binds the already-uploaded texture without re-staging,
    /// and pruned in `O(log N)` on `live_freed` / `live_remove_evicted` / `forget`.
    dormant: std::collections::BTreeMap<usize, Vec<usize>>,
    dormant_res: Option<HashMap<usize, usize>>,
}

impl LiveIndex {
    const fn new() -> Self {
        Self {
            set: std::collections::BTreeSet::new(),
            committed: std::collections::BTreeSet::new(),
            starts: None,
            dormant: std::collections::BTreeMap::new(),
            dormant_res: None,
        }
    }

    fn dormant_len(&self) -> usize {
        self.dormant_res.as_ref().map_or(0, HashMap::len)
    }

    fn remove_dormant_res(&mut self, resource: usize) -> bool {
        let Some(start) = self.dormant_res.as_mut().and_then(|m| m.remove(&resource)) else {
            return false;
        };
        if let Some(list) = self.dormant.get_mut(&start) {
            list.retain(|&r| r != resource);
            if list.is_empty() {
                self.dormant.remove(&start);
            }
        }
        true
    }

    fn remove_dormant_start(&mut self, start: usize) -> usize {
        let Some(list) = self.dormant.remove(&start) else {
            return 0;
        };
        let n = list.len();
        if let Some(rev) = self.dormant_res.as_mut() {
            for r in list {
                rev.remove(&r);
            }
        }
        n
    }

    fn insert(&mut self, resource: usize, start: usize, placed: bool) {
        self.remove_dormant_res(resource);
        if let Some((old, old_placed)) = self.starts.get_or_insert_with(HashMap::new).insert(resource, (start, placed)) {
            self.set.remove(&(old, resource));
            if !old_placed {
                self.committed.remove(&(old, resource));
            }
        }
        self.set.insert((start, resource));
        if !placed {
            self.committed.insert((start, resource));
        }
    }

    fn remove(&mut self, resource: usize) -> Option<usize> {
        let removed_start = self
            .starts
            .as_mut()
            .and_then(|m| m.remove(&resource))
            .map(|(start, placed)| {
                self.set.remove(&(start, resource));
                if !placed {
                    self.committed.remove(&(start, resource));
                }
                start
            });
        self.remove_dormant_res(resource);
        removed_start
    }

    fn free_range(&mut self, at: usize, len: usize) {
        if len == 0 {
            return;
        }
        let end = at.saturating_add(len);
        let gone: Vec<(usize, usize)> = self.set.range((at, 0)..(end, 0)).copied().collect();
        for (start, resource) in gone {
            self.set.remove(&(start, resource));
            self.committed.remove(&(start, resource));
            if let Some(m) = self.starts.as_mut() {
                m.remove(&resource);
            }
        }
        if !self.dormant.is_empty() {
            let stale: Vec<usize> = self.dormant.range(at..end).map(|(&s, _)| s).collect();
            for s in stale {
                self.remove_dormant_start(s);
            }
        }
    }

    fn has_placed_at(&self, start: usize) -> bool {
        let Some(starts) = self.starts.as_ref() else {
            return false;
        };
        self.set
            .range((start, 0)..=(start, usize::MAX))
            .any(|&(_, res)| starts.get(&res).is_some_and(|&(_, placed)| placed))
    }

    fn has_dormant_at(&self, start: usize) -> bool {
        self.dormant.contains_key(&start)
    }

    fn has_placed_or_dormant_at(&self, start: usize) -> bool {
        self.has_placed_at(start) || self.has_dormant_at(start)
    }

    fn move_placed_to_dormant(&mut self, start: usize) -> usize {
        let Some(starts) = self.starts.as_mut() else {
            return 0;
        };
        let placed: Vec<usize> = self
            .set
            .range((start, 0)..=(start, usize::MAX))
            .map(|&(_, res)| res)
            .filter(|res| starts.get(res).is_some_and(|&(_, is_placed)| is_placed))
            .collect();
        if placed.is_empty() {
            return 0;
        }
        for &res in &placed {
            self.set.remove(&(start, res));
            starts.remove(&res);
        }
        let moved = placed.len();
        if self.dormant_len() < DORMANT_PLACED_CAP {
            let list = self.dormant.entry(start).or_default();
            let rev = self.dormant_res.get_or_insert_with(HashMap::new);
            for res in placed {
                if !list.contains(&res) {
                    list.push(res);
                }
                rev.insert(res, start);
            }
        }
        moved
    }

    fn restore_placed(&mut self, start: usize) -> usize {
        let Some(list) = self.dormant.remove(&start) else {
            return 0;
        };
        if let Some(rev) = self.dormant_res.as_mut() {
            for &res in &list {
                rev.remove(&res);
            }
        }
        let n = list.len();
        let starts = self.starts.get_or_insert_with(HashMap::new);
        for res in list {
            if let Some((old, _)) = starts.insert(res, (start, true)) {
                self.set.remove(&(old, res));
            }
            self.set.insert((start, res));
        }
        n
    }

    fn remove_unmapped_placed(&mut self, start: usize) -> usize {
        let mut dropped = 0;
        if let Some(starts) = self.starts.as_mut() {
            let placed: Vec<usize> = self
                .set
                .range((start, 0)..=(start, usize::MAX))
                .map(|&(_, res)| res)
                .filter(|res| starts.get(res).is_some_and(|&(_, is_placed)| is_placed))
                .collect();
            for res in placed {
                self.set.remove(&(start, res));
                starts.remove(&res);
                dropped += 1;
            }
        }
        dropped + self.remove_dormant_start(start)
    }

    fn remove_evicted(&mut self, resource: usize, unmapped: bool) -> bool {
        let had_active = self.starts.as_ref().is_some_and(|m| m.contains_key(&resource));
        let dormant_start = self.dormant_res.as_ref().and_then(|m| m.get(&resource).copied());
        let active_start = self.remove(resource);
        let mut removed = had_active || dormant_start.is_some();
        if unmapped
            && let Some(start) = active_start.or(dormant_start)
            && self.remove_unmapped_placed(start) > 0
        {
            removed = true;
        }
        removed
    }
}

static LIVE: std::sync::RwLock<LiveIndex> = std::sync::RwLock::new(LiveIndex::new());
static DORMANT_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// `VICTORY_VEHICLE_STREAM_SAFE=1` LIVE cleanup counters:
/// `[evicted_idle, placed_dormant, placed_restored, unmapped_dropped]`.
static VEHICLE_LIVE_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

pub(crate) fn vehicle_live_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| VEHICLE_LIVE_STATS[i].load(std::sync::atomic::Ordering::Relaxed))
}

fn live_add(resource: usize, start: usize) {
    if !crate::shadow::stream_bound() {
        return;
    }
    let placed = crate::resource::is_placed(resource as This);
    // Legacy `VICTORY_STREAM_BOUND_SAFE=1` (keep OFF; use
    // `VICTORY_VEHICLE_STREAM_SAFE=1` instead for zero-bloat placed tracking).
    if crate::shadow::stream_bound_safe() && placed {
        return;
    }
    let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
    live.insert(resource, start, placed);
    DORMANT_COUNT.store(live.dormant_len(), std::sync::atomic::Ordering::Relaxed);
    LIVE_EPOCH.0.fetch_add(1, std::sync::atomic::Ordering::Release);
}

fn live_remove(resource: usize) {
    if !crate::shadow::stream_bound() {
        return;
    }
    let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
    live.remove(resource);
    DORMANT_COUNT.store(live.dormant_len(), std::sync::atomic::Ordering::Relaxed);
    LIVE_EPOCH.0.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// Drops an idle or unmapped texture evicted by `resource::let_go_idle`
/// (`references == 1`, zero live descriptor slots) from `LIVE` under
/// `VICTORY_VEHICLE_STREAM_SAFE=1`. Unlike `texture::unstage` (which runs
/// immediately after every upload to free the CPU staging buffer), this ONLY
/// removes textures whose host copy was actually evicted.
pub(crate) fn live_remove_evicted(resource: usize, unmapped: bool) {
    if !crate::shadow::stream_bound() || !crate::shadow::vehicle_stream_safe() {
        return;
    }
    let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
    if live.remove_evicted(resource, unmapped) {
        VEHICLE_LIVE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        LIVE_EPOCH.0.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    DORMANT_COUNT.store(live.dormant_len(), std::sync::atomic::Ordering::Relaxed);
}

/// Fast read-lock check for whether `LIVE` holds any placed texture at `start`.
pub(crate) fn live_placed_has_start(start: usize) -> bool {
    if !crate::shadow::stream_bound() || !crate::shadow::vehicle_stream_safe() {
        return false;
    }
    let live = LIVE.read().unwrap_or_else(|e| e.into_inner());
    live.has_placed_at(start)
}

/// Moves placed texture entries at `start` out of `LIVE` into `dormant` when
/// the last bindless descriptor slot viewing `start` is cleared or superseded.
pub(crate) fn live_placed_dormant(start: usize) {
    if !crate::shadow::stream_bound() || !crate::shadow::vehicle_stream_safe() {
        return;
    }
    let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
    let moved = live.move_placed_to_dormant(start);
    if moved > 0 {
        VEHICLE_LIVE_STATS[1].fetch_add(moved as u64, std::sync::atomic::Ordering::Relaxed);
        LIVE_EPOCH.0.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    DORMANT_COUNT.store(live.dormant_len(), std::sync::atomic::Ordering::Relaxed);
}

/// Restores dormant placed texture entries at `start` back into `LIVE` when a
/// bindless descriptor slot re-binds `start` (e.g. slot move without re-upload).
pub(crate) fn live_placed_restore(start: usize) {
    if !crate::shadow::stream_bound()
        || !crate::shadow::vehicle_stream_safe()
        || DORMANT_COUNT.load(std::sync::atomic::Ordering::Relaxed) == 0
    {
        return;
    }
    {
        let live = LIVE.read().unwrap_or_else(|e| e.into_inner());
        if !live.has_dormant_at(start) {
            return;
        }
    }
    let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
    let restored = live.restore_placed(start);
    if restored > 0 {
        VEHICLE_LIVE_STATS[2].fetch_add(restored as u64, std::sync::atomic::Ordering::Relaxed);
        LIVE_EPOCH.0.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    DORMANT_COUNT.store(live.dormant_len(), std::sync::atomic::Ordering::Relaxed);
}

/// Drops placed texture entries at `start` when `texture_slot_gone_state`
/// confirms `start` has been unmapped and unmakes its host slot.
pub(crate) fn live_remove_unmapped(start: usize) {
    if !crate::shadow::stream_bound() || !crate::shadow::vehicle_stream_safe() {
        return;
    }
    {
        let live = LIVE.read().unwrap_or_else(|e| e.into_inner());
        if !live.has_placed_or_dormant_at(start) {
            return;
        }
    }
    let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
    let dropped = live.remove_unmapped_placed(start);
    if dropped > 0 {
        VEHICLE_LIVE_STATS[3].fetch_add(dropped as u64, std::sync::atomic::Ordering::Relaxed);
        LIVE_EPOCH.0.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    DORMANT_COUNT.store(live.dormant_len(), std::sync::atomic::Ordering::Relaxed);
}

/// Drops live texture entries whose memory starts in `[at, at + len)` when the
/// title frees, decommits, remaps, or unmaps that memory (even if the resource
/// handle lives on), so stale texture starts cannot truncate vertex streams.
pub(crate) fn live_freed(at: usize, len: usize) {
    if !crate::shadow::stream_bound() || len == 0 {
        return;
    }
    let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
    live.free_range(at, len);
    DORMANT_COUNT.store(live.dormant_len(), std::sync::atomic::Ordering::Relaxed);
    LIVE_EPOCH.0.fetch_add(1, std::sync::atomic::Ordering::Release);
}

mod live_tls {
    use std::cell::UnsafeCell;

    const SLOTS: usize = 16;

    #[derive(Clone, Copy)]
    struct Entry {
        epoch: u64,
        lo: usize,
        hi: usize,
        has_next: bool,
    }

    impl Entry {
        const EMPTY: Self = Self {
            epoch: 0,
            lo: 0,
            hi: 0,
            has_next: false,
        };
    }

    struct Cache {
        entries: [Entry; SLOTS],
        cursor: usize,
    }

    impl Cache {
        const fn new() -> Self {
            Self {
                entries: [Entry::EMPTY; SLOTS],
                cursor: 0,
            }
        }

        #[inline]
        fn lookup(&self, epoch: u64, address: usize, limit: usize) -> Option<Option<usize>> {
            for e in &self.entries {
                if e.epoch == epoch && address >= e.lo && address < e.hi {
                    return Some(e.has_next.then_some(e.hi).filter(|&n| n < limit));
                }
            }
            None
        }

        #[inline]
        fn insert(&mut self, epoch: u64, lo: usize, next: Option<usize>) {
            let (hi, has_next) = match next {
                Some(n) => (n, true),
                None => (usize::MAX, false),
            };
            let idx = self.cursor;
            self.cursor = (idx + 1) & (SLOTS - 1);
            self.entries[idx] = Entry { epoch, lo, hi, has_next };
        }
    }

    thread_local! {
        static TLS: UnsafeCell<Cache> = const { UnsafeCell::new(Cache::new()) };
        static TLS_COMMITTED: UnsafeCell<Cache> = const { UnsafeCell::new(Cache::new()) };
    }

    #[inline]
    pub(super) fn lookup(epoch: u64, address: usize, limit: usize) -> Option<Option<usize>> {
        TLS.with(|cell| {
            // SAFETY: thread-local, non-reentrant pure lookup.
            unsafe { &*cell.get() }.lookup(epoch, address, limit)
        })
    }

    #[inline]
    pub(super) fn insert(epoch: u64, lo: usize, next: Option<usize>) {
        TLS.with(|cell| {
            // SAFETY: thread-local, non-reentrant pure insert.
            unsafe { &mut *cell.get() }.insert(epoch, lo, next);
        });
    }

    #[inline]
    pub(super) fn lookup_committed(epoch: u64, address: usize, limit: usize) -> Option<Option<usize>> {
        TLS_COMMITTED.with(|cell| {
            // SAFETY: thread-local, non-reentrant pure lookup.
            unsafe { &*cell.get() }.lookup(epoch, address, limit)
        })
    }

    #[inline]
    pub(super) fn insert_committed(epoch: u64, lo: usize, next: Option<usize>) {
        TLS_COMMITTED.with(|cell| {
            // SAFETY: thread-local, non-reentrant pure insert.
            unsafe { &mut *cell.get() }.insert(epoch, lo, next);
        });
    }
}

/// Start address of the first live texture above `address` and strictly below
/// `limit` (`crate::shadow::find_stream`).
pub(crate) fn next_texture_after(address: usize, limit: usize) -> Option<usize> {
    if crate::pipeline::pso_lookup_fast() && address < usize::MAX {
        let epoch = LIVE_EPOCH.0.load(std::sync::atomic::Ordering::Acquire);
        if let Some(hit) = live_tls::lookup(epoch, address, limit) {
            return hit;
        }
        let (read_epoch, prev, next) = {
            let live = LIVE.read().unwrap_or_else(|e| e.into_inner());
            // Read epoch WHILE holding `LIVE.read()` so it matches this exact BTreeSet snapshot.
            let read_epoch = LIVE_EPOCH.0.load(std::sync::atomic::Ordering::Acquire);
            let prev = live
                .set
                .range(..=(address, usize::MAX))
                .next_back()
                .map_or(0, |&(s, _)| s);
            let next = live
                .set
                .range((address.saturating_add(1), 0)..)
                .next()
                .map(|&(s, _)| s);
            (read_epoch, prev, next)
        };
        live_tls::insert(read_epoch, prev, next);
        return next.filter(|&n| n < limit);
    }
    let live = LIVE.read().unwrap_or_else(|e| e.into_inner());
    next_after(&live.set, address, limit)
}

/// Start address of the first live committed (non-placed) texture above
/// `address` and strictly below `limit`. Used by geometry/vehicle stages under
/// `VICTORY_VEHICLE_STREAM_SAFE=1` so aliased placed textures in persistent
/// streaming heaps can never truncate vehicle vertex/attribute streams.
pub(crate) fn next_committed_texture_after(address: usize, limit: usize) -> Option<usize> {
    if crate::pipeline::pso_lookup_fast() && address < usize::MAX {
        let epoch = LIVE_EPOCH.0.load(std::sync::atomic::Ordering::Acquire);
        if let Some(hit) = live_tls::lookup_committed(epoch, address, limit) {
            return hit;
        }
        let (read_epoch, prev, next) = {
            let live = LIVE.read().unwrap_or_else(|e| e.into_inner());
            let read_epoch = LIVE_EPOCH.0.load(std::sync::atomic::Ordering::Acquire);
            let prev = live
                .committed
                .range(..=(address, usize::MAX))
                .next_back()
                .map_or(0, |&(s, _)| s);
            let next = live
                .committed
                .range((address.saturating_add(1), 0)..)
                .next()
                .map(|&(s, _)| s);
            (read_epoch, prev, next)
        };
        live_tls::insert_committed(read_epoch, prev, next);
        return next.filter(|&n| n < limit);
    }
    let live = LIVE.read().unwrap_or_else(|e| e.into_inner());
    next_after(&live.committed, address, limit)
}

fn next_after(set: &std::collections::BTreeSet<(usize, usize)>, address: usize, limit: usize) -> Option<usize> {
    set.range((address.saturating_add(1), 0)..).next().map(|&(start, _)| start).filter(|&start| start < limit)
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    live_remove(resource);
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&resource);
    }
    let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(set) = set.as_mut() {
        set.remove(&resource);
    }
    // Its memory may be given to other textures now (run 177: most of the
    // "HERO LEAD" lines were views in memory a released texture had held).
    HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, d| d.5 != resource);
    if upload_guard()
        && WRITE_SUBMITTED_LEN.load(std::sync::atomic::Ordering::Acquire) > 0
        && let Some(set) = WRITE_SUBMITTED.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
    {
        set.remove(&resource);
        WRITE_SUBMITTED_LEN.store(set.len(), std::sync::atomic::Ordering::Release);
    }
    if SEEDS_LEN.load(std::sync::atomic::Ordering::Relaxed) > 0
        && let Some(seeds) = SEEDS.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
    {
        seeds.retain(|&view, source| view != resource && *source != resource);
        SEEDS_LEN.store(seeds.len(), std::sync::atomic::Ordering::Relaxed);
    }
    let mut through = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(through) = through.as_mut() {
        through.remove(&resource);
    }
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// Records, once per list, the copy of `resource`'s staging buffer into
/// its host copy, and the detiling that refreshes the staging buffer at
/// submission if the memory changed. Leaves the texture in the copy
/// destination state.
pub(crate) fn upload(list: &HostList, resource: This, _texture: &ID3D12Resource) {
    upload_from(list, resource, 0);
}

thread_local! {
    /// The thread records uploads for a draw that bakes from them.
    pub(crate) static BAKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The thread records the upload of a texture picked by index, of which
    /// that many bytes were found mapped just now (`u64::MAX`: not asked).
    pub(crate) static PICKING: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Whether a staging buffer made for one upload of a texture picked by index
/// is filled without asking the write watch and the guards
/// (`VICTORY_TEXTURE_ONCE=0`: with, as before). What they say is for the next
/// refresh, and there is none: the buffer goes with the upload. Asking guards
/// the texture's blocks (a change of protection, under the lock every other
/// refresh wants), and the title's next write there faults to open them.
fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_ONCE").is_none_or(|v| v != "0"))
}

/// Faster texture-pass change detection (`VICTORY_TEX_HASH_FAST=1`, off by default):
/// - 4-lane AES-NI 128-bit digest (`digest_aes`, scalar fallback when AES-NI absent),
/// - direct in-place hashing under `title_memory_reading_now()` for mapped physical views
///   (skipping `fill(0)`, `safecopy`, and `shown_runs` allocations),
/// - live unguarded `GetWriteWatch` dirty-page skip (`writes_since_live`) for large `MEM_WRITE_WATCH` textures,
/// - reusing `unchanged`'s verified fingerprint to eliminate the duplicate post-`same` `fingerprint()` call.
/// Unset or `0`: exact `rel/v2.1-rc2` code path.
pub(crate) fn tex_hash_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TEX_HASH_FAST").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "VICTORY_TEX_HASH_FAST=1: fast texture change detection (in-place AES-NI digest, live write-watch skip, fingerprint reuse)"
            );
        }
        on
    })
}

/// Optional fast-path metadata kept alongside a host copy's held digest
/// (populated only when `VICTORY_TEX_HASH_FAST=1`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HeldFast {
    /// Cached `(at, len, print)` fingerprint matching `HeldCopy::hash`.
    pub(crate) print: Option<(u64, u64, u64)>,
    /// Live write-watch asking number (`writes_since_live`) recorded BEFORE the
    /// bytes matching `HeldCopy::hash` were read (`0` = not write-watched / unknown).
    pub(crate) watch_asked: u64,
    /// `crate::watch::alloc_epoch()` when `watch_asked` was recorded.
    pub(crate) alloc_epoch: u64,
}

/// What a host copy was filled with last: the first mip level, the digest of
/// the title memory it was read from, and optional fast-path metadata.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HeldCopy {
    pub(crate) from: u32,
    pub(crate) hash: Digest,
    pub(crate) fast: HeldFast,
}

impl HeldCopy {
    pub(crate) fn new(from: u32, hash: Digest) -> Self {
        Self { from, hash, fast: HeldFast::default() }
    }
}

/// Opt-in AVX2 SIMD texture hashing, dirty-check & detiling (`VICTORY_TEX_SIMD_FAST=1`,
/// strictly OFF when unset -> 100% bit-identical to `rel/v2.2-tester`):
/// - Runtime-dispatched 256-bit AVX2 4-YMM-lane 128-bit digest (`digest_avx2`, with
///   100% bit-identical scalar fallback `digest_avx2_scalar`),
/// - Runtime-dispatched AVX2 early-out all-zero check (`is_all_zero_simd`),
/// - Zero-alloc write-watch checking (`watch::writes_since`), same-frame guarded
///   rehash dedup (`hashed_this_frame`), and O(1) `inplace::shown_bytes` committed
///   check under `_mapped` (eliminating per-4KiB-page `K32QueryWorkingSetEx` syscalls
///   inside `Staging::refresh_held`),
/// - Direct in-place physical-view hashing, live unguarded `GetWriteWatch` dirty-page
///   early-out (`writes_since_live`), batched `mapped_blocks`, and single-pass
///   `(unchanged, fingerprint)` reuse in `heap_textures` and `VICTORY_TEXPAR=1`,
/// - Runtime-dispatched AVX2 SIMD detiling (`Layout::detile_simd`) across `4KB_S`,
///   `64KB_S`, `64KB_D`, `4KB_D`, `256B_S/D`, `LINEAR`, 3D, and XOR modes.
pub(crate) fn tex_simd_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TEX_SIMD_FAST").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "VICTORY_TEX_SIMD_FAST=1: AVX2 SIMD texture hashing, dirty-page early-out, and detiling"
            );
        }
        on
    })
}

#[inline]
pub(crate) fn hash_fast_active() -> bool {
    tex_simd_fast() || tex_hash_fast()
}

/// A 128-bit digest of `bytes`, to tell a texture's memory changed: four
/// lanes of folded multiplications over 64 bytes at a time (or 256-bit AVX2
/// when `VICTORY_TEX_SIMD_FAST=1`, or 4-lane AES-NI when `VICTORY_TEX_HASH_FAST=1`).
pub(crate) fn digest(bytes: &[u8]) -> Digest {
    if tex_simd_fast() {
        return digest_simd(bytes);
    }
    if tex_hash_fast() {
        return digest_fast(bytes);
    }
    digest_scalar(bytes)
}

#[inline]
fn digest_fast_mode(bytes: &[u8], simd: bool) -> Digest {
    if simd {
        digest_simd(bytes)
    } else {
        digest_fast(bytes)
    }
}

const SIMD_K: [[u64; 4]; 4] = [
    [0xa076_1d64_78bd_642f, 0xe703_7ed1_a0b4_28db, 0x8ebc_6af0_9c88_c6e3, 0x5899_65cc_7537_4cc3],
    [0x1d8e_4e27_c47d_124f, 0xeb44_acca_b455_d165, 0x9e37_79b9_7f4a_7c15, 0xc2b2_ae3d_27d4_eb4f],
    [0x27d4_eb2f_1656_67c5, 0x94d0_49bb_1331_11eb, 0xbf58_476d_1ce4_e5b9, 0x3c79_ac49_2ba7_b653],
    [0x1c69_b3f7_4ac4_ae35, 0x517c_c1b7_2722_0a95, 0x632b_e59b_d9b4_e019, 0x85eb_ca77_c2b2_ae63],
];

#[inline]
fn finalize_avx2_lanes(lanes: [[u64; 4]; 4], len: u64) -> Digest {
    let fold = |a: u64, b: u64| {
        let p = u128::from(a).wrapping_mul(u128::from(b));
        p as u64 ^ (p >> 64) as u64
    };
    let mut s = [0u64; 4];
    for i in 0..4 {
        let l = lanes[i];
        s[i] = fold(l[0] ^ SIMD_K[i][1], l[1] ^ SIMD_K[i][2])
            ^ fold(l[2] ^ SIMD_K[i][3], l[3] ^ len.rotate_left((i as u32) * 13));
    }
    let low = fold(s[0] ^ SIMD_K[0][0], s[1] ^ len) ^ fold(s[2] ^ SIMD_K[1][1], s[3] ^ SIMD_K[2][2]);
    let high = fold(s[0].rotate_left(32) ^ SIMD_K[3][0], s[2] ^ len.rotate_left(29))
        ^ fold(s[1].rotate_left(32) ^ SIMD_K[3][1], s[3] ^ SIMD_K[0][3]);
    Digest(u128::from(low) << 64 | u128::from(high))
}

#[inline]
fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static HAS_AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS_AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Runtime-dispatched 256-bit AVX2 128-bit digest (`VICTORY_TEX_SIMD_FAST=1`)
/// with a 100% bit-identical scalar fallback [`digest_avx2_scalar`].
fn digest_simd(bytes: &[u8]) -> Digest {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: runtime feature check above verified AVX2.
        return unsafe { digest_avx2(bytes) };
    }
    digest_avx2_scalar(bytes)
}

/// Bit-exact scalar reference implementation of [`digest_avx2`].
fn digest_avx2_scalar(bytes: &[u8]) -> Digest {
    let len = bytes.len() as u64;
    let len_arr = [len, len.rotate_left(17), len.rotate_left(33), len.rotate_left(49)];
    let mut acc = [[0u64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            acc[i][j] = SIMD_K[i][j] ^ len_arr[j];
        }
    }
    #[inline(always)]
    fn step_lane(acc: [u64; 4], x: [u64; 4], k: [u64; 4]) -> [u64; 4] {
        // Matches `_mm256_shuffle_epi32::<0x39>(acc)` within each 128-bit half.
        let rot = [
            (acc[0] >> 32) | ((acc[1] & 0xffff_ffff) << 32),
            (acc[1] >> 32) | ((acc[0] & 0xffff_ffff) << 32),
            (acc[2] >> 32) | ((acc[3] & 0xffff_ffff) << 32),
            (acc[3] >> 32) | ((acc[2] & 0xffff_ffff) << 32),
        ];
        let mut out = [0u64; 4];
        for j in 0..4 {
            let d = x[j] ^ k[j];
            let prod = (d & 0xffff_ffff).wrapping_mul(d >> 32);
            out[j] = rot[j].wrapping_add(prod) ^ x[j];
        }
        out
    }
    #[inline(always)]
    fn load4(chunk: &[u8]) -> [u64; 4] {
        [
            u64::from_le_bytes(chunk[0..8].try_into().unwrap()),
            u64::from_le_bytes(chunk[8..16].try_into().unwrap()),
            u64::from_le_bytes(chunk[16..24].try_into().unwrap()),
            u64::from_le_bytes(chunk[24..32].try_into().unwrap()),
        ]
    }

    let mut chunks = bytes.chunks_exact(128);
    for block in &mut chunks {
        acc[0] = step_lane(acc[0], load4(&block[0..32]), SIMD_K[0]);
        acc[1] = step_lane(acc[1], load4(&block[32..64]), SIMD_K[1]);
        acc[2] = step_lane(acc[2], load4(&block[64..96]), SIMD_K[2]);
        acc[3] = step_lane(acc[3], load4(&block[96..128]), SIMD_K[3]);
    }
    let mut rem = chunks.remainder();
    if rem.len() >= 32 {
        acc[0] = step_lane(acc[0], load4(&rem[..32]), SIMD_K[0]);
        rem = &rem[32..];
    }
    if rem.len() >= 32 {
        acc[1] = step_lane(acc[1], load4(&rem[..32]), SIMD_K[1]);
        rem = &rem[32..];
    }
    if rem.len() >= 32 {
        acc[2] = step_lane(acc[2], load4(&rem[..32]), SIMD_K[2]);
        rem = &rem[32..];
    }
    if !rem.is_empty() {
        let mut tail = [0u8; 32];
        tail[..rem.len()].copy_from_slice(rem);
        acc[3] = step_lane(acc[3], load4(&tail), SIMD_K[3]);
    }
    finalize_avx2_lanes(acc, len)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn digest_avx2(bytes: &[u8]) -> Digest {
    use std::arch::x86_64::*;

    let len = bytes.len();
    let len_u64 = len as u64;
    let len_arr = [
        len_u64,
        len_u64.rotate_left(17),
        len_u64.rotate_left(33),
        len_u64.rotate_left(49),
    ];

    // SAFETY: `SIMD_K[i]` and `len_arr` are valid 32-byte arrays.
    let (k0, k1, k2, k3, len_vec) = unsafe {
        (
            _mm256_loadu_si256(SIMD_K[0].as_ptr().cast()),
            _mm256_loadu_si256(SIMD_K[1].as_ptr().cast()),
            _mm256_loadu_si256(SIMD_K[2].as_ptr().cast()),
            _mm256_loadu_si256(SIMD_K[3].as_ptr().cast()),
            _mm256_loadu_si256(len_arr.as_ptr().cast()),
        )
    };

    let mut v0 = _mm256_xor_si256(k0, len_vec);
    let mut v1 = _mm256_xor_si256(k1, len_vec);
    let mut v2 = _mm256_xor_si256(k2, len_vec);
    let mut v3 = _mm256_xor_si256(k3, len_vec);

    macro_rules! step_ymm {
        ($acc:expr, $x:expr, $k:expr) => {{
            let x = $x;
            let d = _mm256_xor_si256(x, $k);
            let hi = _mm256_srli_epi64::<32>(d);
            let prod = _mm256_mul_epu32(d, hi);
            let rot = _mm256_shuffle_epi32::<0x39>($acc);
            $acc = _mm256_xor_si256(_mm256_add_epi64(rot, prod), x);
        }};
    }

    let mut ptr = bytes.as_ptr();
    let mut rem = len;

    while rem >= 256 {
        // SAFETY: `rem >= 256` guarantees 256 readable bytes starting at `ptr`.
        unsafe {
            let x0 = _mm256_loadu_si256(ptr.cast());
            let x1 = _mm256_loadu_si256(ptr.add(32).cast());
            let x2 = _mm256_loadu_si256(ptr.add(64).cast());
            let x3 = _mm256_loadu_si256(ptr.add(96).cast());
            step_ymm!(v0, x0, k0);
            step_ymm!(v1, x1, k1);
            step_ymm!(v2, x2, k2);
            step_ymm!(v3, x3, k3);

            let x4 = _mm256_loadu_si256(ptr.add(128).cast());
            let x5 = _mm256_loadu_si256(ptr.add(160).cast());
            let x6 = _mm256_loadu_si256(ptr.add(192).cast());
            let x7 = _mm256_loadu_si256(ptr.add(224).cast());
            step_ymm!(v0, x4, k0);
            step_ymm!(v1, x5, k1);
            step_ymm!(v2, x6, k2);
            step_ymm!(v3, x7, k3);

            ptr = ptr.add(256);
        }
        rem -= 256;
    }

    while rem >= 128 {
        // SAFETY: `rem >= 128` guarantees 128 readable bytes starting at `ptr`.
        unsafe {
            let x0 = _mm256_loadu_si256(ptr.cast());
            let x1 = _mm256_loadu_si256(ptr.add(32).cast());
            let x2 = _mm256_loadu_si256(ptr.add(64).cast());
            let x3 = _mm256_loadu_si256(ptr.add(96).cast());
            step_ymm!(v0, x0, k0);
            step_ymm!(v1, x1, k1);
            step_ymm!(v2, x2, k2);
            step_ymm!(v3, x3, k3);
            ptr = ptr.add(128);
        }
        rem -= 128;
    }

    if rem >= 32 {
        // SAFETY: `rem >= 32` guarantees 32 readable bytes at `ptr`.
        unsafe {
            step_ymm!(v0, _mm256_loadu_si256(ptr.cast()), k0);
            ptr = ptr.add(32);
        }
        rem -= 32;
    }
    if rem >= 32 {
        // SAFETY: `rem >= 32` guarantees 32 readable bytes at `ptr`.
        unsafe {
            step_ymm!(v1, _mm256_loadu_si256(ptr.cast()), k1);
            ptr = ptr.add(32);
        }
        rem -= 32;
    }
    if rem >= 32 {
        // SAFETY: `rem >= 32` guarantees 32 readable bytes at `ptr`.
        unsafe {
            step_ymm!(v2, _mm256_loadu_si256(ptr.cast()), k2);
            ptr = ptr.add(32);
        }
        rem -= 32;
    }
    if rem > 0 {
        let mut tail = [0u8; 32];
        // SAFETY: `rem < 32` and `ptr` has `rem` readable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(ptr, tail.as_mut_ptr(), rem);
            step_ymm!(v3, _mm256_loadu_si256(tail.as_ptr().cast()), k3);
        }
    }

    let mut out = [[0u64; 4]; 4];
    // SAFETY: `out` is 4 × 32 writable bytes.
    unsafe {
        _mm256_storeu_si256(out[0].as_mut_ptr().cast(), v0);
        _mm256_storeu_si256(out[1].as_mut_ptr().cast(), v1);
        _mm256_storeu_si256(out[2].as_mut_ptr().cast(), v2);
        _mm256_storeu_si256(out[3].as_mut_ptr().cast(), v3);
    }
    finalize_avx2_lanes(out, len_u64)
}

/// Fast all-zero byte check: dispatches to AVX2 128-byte early-out scan when
/// `VICTORY_TEX_SIMD_FAST=1`, else scalar byte loop.
#[inline]
fn is_all_zero(bytes: &[u8]) -> bool {
    if tex_simd_fast() {
        return is_all_zero_simd(bytes);
    }
    bytes.iter().all(|&b| b == 0)
}

fn is_all_zero_simd(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: runtime feature check above verified AVX2.
        return unsafe { is_all_zero_avx2(bytes) };
    }
    bytes.iter().all(|&b| b == 0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn is_all_zero_avx2(bytes: &[u8]) -> bool {
    use std::arch::x86_64::*;

    let mut ptr = bytes.as_ptr();
    let mut rem = bytes.len();
    while rem >= 128 {
        // SAFETY: `rem >= 128` guarantees 128 readable bytes starting at `ptr`.
        let nonzero = unsafe {
            let a = _mm256_loadu_si256(ptr.cast());
            let b = _mm256_loadu_si256(ptr.add(32).cast());
            let c = _mm256_loadu_si256(ptr.add(64).cast());
            let d = _mm256_loadu_si256(ptr.add(96).cast());
            let acc = _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d));
            _mm256_testz_si256(acc, acc) == 0
        };
        if nonzero {
            return false;
        }
        // SAFETY: `rem >= 128`.
        ptr = unsafe { ptr.add(128) };
        rem -= 128;
    }
    while rem >= 32 {
        // SAFETY: `rem >= 32` guarantees 32 readable bytes at `ptr`.
        let nonzero = unsafe {
            let a = _mm256_loadu_si256(ptr.cast());
            _mm256_testz_si256(a, a) == 0
        };
        if nonzero {
            return false;
        }
        // SAFETY: `rem >= 32`.
        ptr = unsafe { ptr.add(32) };
        rem -= 32;
    }
    // SAFETY: `rem` remaining readable bytes at `ptr`.
    let tail = unsafe { std::slice::from_raw_parts(ptr, rem) };
    tail.iter().all(|&b| b == 0)
}

/// Baseline scalar 128-bit digest (`rel/v2.1-rc2`).
fn digest_scalar(bytes: &[u8]) -> Digest {
    const K: [u64; 8] = [
        0xa076_1d64_78bd_642f,
        0xe703_7ed1_a0b4_28db,
        0x8ebc_6af0_9c88_c6e3,
        0x5899_65cc_7537_4cc3,
        0x1d8e_4e27_c47d_124f,
        0xeb44_acca_b455_d165,
        0x9e37_79b9_7f4a_7c15,
        0xc2b2_ae3d_27d4_eb4f,
    ];
    let fold = |a: u64, b: u64| {
        let p = u128::from(a) * u128::from(b);
        p as u64 ^ (p >> 64) as u64
    };
    let word = |b: &[u8]| {
        let mut w = [0; 8];
        w[..b.len()].copy_from_slice(b);
        u64::from_le_bytes(w)
    };
    let mut lanes = [K[0], K[1], K[2], K[3]];
    let mut step = |block: &[u8; 64]| {
        for (i, lane) in lanes.iter_mut().enumerate() {
            let a = word(&block[16 * i..16 * i + 8]);
            let b = word(&block[16 * i + 8..16 * i + 16]);
            // (What went in is added again: a product with a factor of zero
            // forgets neither the lane nor the block.)
            *lane = fold(a ^ K[4 + i], b ^ *lane).wrapping_add(a.rotate_left(23) ^ lane.rotate_left(41)) ^ b;
        }
    };
    let mut blocks = bytes.chunks_exact(64);
    for block in &mut blocks {
        step(block.try_into().unwrap_or(&[0; 64]));
    }
    let rest = blocks.remainder();
    let mut last = [0u8; 64];
    last[..rest.len()].copy_from_slice(rest);
    step(&last);
    let len = bytes.len() as u64;
    let low = fold(lanes[0] ^ K[1], lanes[1] ^ len) ^ fold(lanes[2] ^ K[3], lanes[3] ^ K[5]);
    let high = fold(lanes[0].rotate_left(32) ^ K[6], lanes[2] ^ len) ^ fold(lanes[1].rotate_left(32) ^ K[7], lanes[3] ^ K[2]);
    Digest(u128::from(low) << 64 | u128::from(high))
}

/// Fast hardware-accelerated 128-bit digest (4-lane AES-NI when supported,
/// scalar fallback otherwise).
fn digest_fast(bytes: &[u8]) -> Digest {
    #[cfg(target_arch = "x86_64")]
    {
        static HAS_AES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *HAS_AES.get_or_init(|| {
            std::arch::is_x86_feature_detected!("aes") && std::arch::is_x86_feature_detected!("sse4.1")
        }) {
            // SAFETY: runtime feature check above verified AES-NI and SSE4.1.
            return unsafe { digest_aes(bytes) };
        }
    }
    digest_scalar(bytes)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes,sse4.1")]
unsafe fn digest_aes(bytes: &[u8]) -> Digest {
    use std::arch::x86_64::*;

    let k0 = _mm_set_epi64x(0xa076_1d64_78bd_642f_u64 as i64, 0xe703_7ed1_a0b4_28db_u64 as i64);
    let k1 = _mm_set_epi64x(0x8ebc_6af0_9c88_c6e3_u64 as i64, 0x5899_65cc_7537_4cc3_u64 as i64);
    let k2 = _mm_set_epi64x(0x1d8e_4e27_c47d_124f_u64 as i64, 0xeb44_acca_b455_d165_u64 as i64);
    let k3 = _mm_set_epi64x(0x9e37_79b9_7f4a_7c15_u64 as i64, 0xc2b2_ae3d_27d4_eb4f_u64 as i64);

    let len = bytes.len();
    let len_vec = _mm_set_epi64x(len as i64, (len as u64).rotate_left(32) as i64);
    let mut v0 = _mm_xor_si128(k0, len_vec);
    let mut v1 = _mm_xor_si128(k1, len_vec);
    let mut v2 = _mm_xor_si128(k2, len_vec);
    let mut v3 = _mm_xor_si128(k3, len_vec);

    let mut ptr = bytes.as_ptr();
    let mut rem = len;

    while rem >= 128 {
        // SAFETY: `rem >= 128` guarantees 128 readable bytes starting at `ptr`.
        unsafe {
            let b0 = _mm_loadu_si128(ptr.cast());
            let b1 = _mm_loadu_si128(ptr.add(16).cast());
            let b2 = _mm_loadu_si128(ptr.add(32).cast());
            let b3 = _mm_loadu_si128(ptr.add(48).cast());
            v0 = _mm_aesenc_si128(v0, b0);
            v1 = _mm_aesenc_si128(v1, b1);
            v2 = _mm_aesenc_si128(v2, b2);
            v3 = _mm_aesenc_si128(v3, b3);

            let b4 = _mm_loadu_si128(ptr.add(64).cast());
            let b5 = _mm_loadu_si128(ptr.add(80).cast());
            let b6 = _mm_loadu_si128(ptr.add(96).cast());
            let b7 = _mm_loadu_si128(ptr.add(112).cast());
            v0 = _mm_aesenc_si128(v0, b4);
            v1 = _mm_aesenc_si128(v1, b5);
            v2 = _mm_aesenc_si128(v2, b6);
            v3 = _mm_aesenc_si128(v3, b7);

            ptr = ptr.add(128);
        }
        rem -= 128;
    }

    while rem >= 64 {
        // SAFETY: `rem >= 64` guarantees 64 readable bytes starting at `ptr`.
        unsafe {
            let b0 = _mm_loadu_si128(ptr.cast());
            let b1 = _mm_loadu_si128(ptr.add(16).cast());
            let b2 = _mm_loadu_si128(ptr.add(32).cast());
            let b3 = _mm_loadu_si128(ptr.add(48).cast());
            v0 = _mm_aesenc_si128(v0, b0);
            v1 = _mm_aesenc_si128(v1, b1);
            v2 = _mm_aesenc_si128(v2, b2);
            v3 = _mm_aesenc_si128(v3, b3);
            ptr = ptr.add(64);
        }
        rem -= 64;
    }

    if rem >= 16 {
        // SAFETY: `rem >= 16` guarantees 16 readable bytes at `ptr`.
        unsafe {
            v0 = _mm_aesenc_si128(v0, _mm_loadu_si128(ptr.cast()));
            ptr = ptr.add(16);
        }
        rem -= 16;
    }
    if rem >= 16 {
        // SAFETY: `rem >= 16` guarantees 16 readable bytes at `ptr`.
        unsafe {
            v1 = _mm_aesenc_si128(v1, _mm_loadu_si128(ptr.cast()));
            ptr = ptr.add(16);
        }
        rem -= 16;
    }
    if rem >= 16 {
        // SAFETY: `rem >= 16` guarantees 16 readable bytes at `ptr`.
        unsafe {
            v2 = _mm_aesenc_si128(v2, _mm_loadu_si128(ptr.cast()));
            ptr = ptr.add(16);
        }
        rem -= 16;
    }
    if rem > 0 {
        let mut tail = [0u8; 16];
        // SAFETY: `rem < 16` and `ptr` has `rem` readable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(ptr, tail.as_mut_ptr(), rem);
            v3 = _mm_aesenc_si128(v3, _mm_loadu_si128(tail.as_ptr().cast()));
        }
    }

    let a = _mm_aesenc_si128(v0, _mm_aesenc_si128(v1, k0));
    let b = _mm_aesenc_si128(v2, _mm_aesenc_si128(v3, k1));
    let mut h = _mm_aesenc_si128(a, b);
    h = _mm_aesenc_si128(h, len_vec);
    h = _mm_aesenc_si128(h, k2);
    h = _mm_aesenc_si128(h, k3);

    let mut out = [0u8; 16];
    // SAFETY: `out` is 16 writable bytes.
    unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), h) };
    Digest(u128::from_le_bytes(out))
}

/// See [`digest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Digest(u128);

/// [`upload`] of the levels from `first` on, the ones a view shows: of a
/// texture the title placed there may be no memory of the larger ones, and
/// what lies there is another texture's. (After victory-amd 4436f8f1.)
/// Whether `list` has recorded [`upload_from`]'s upload of `resource`
/// from level `first` (or been asked to: see [`UPLOAD_STAGED`]).
pub(crate) fn upload_listed(list: &HostList, resource: This, first: u32) -> bool {
    let first = if crate::resource::held_only() { first } else { 0 };
    list.used(upload_key(resource, first))
}

/// The key [`upload_from`] asks `HostList::first_use` with.
fn upload_key(resource: This, first: u32) -> usize {
    1 << 63 | (resource as usize) << 4 | first as usize & 15
}

thread_local! {
    /// Set by [`upload_from`] when it found or made the texture's staging
    /// buffer (its upload is recorded or checked at submission): for a
    /// caller that must know the upload happened.
    pub(crate) static UPLOAD_STAGED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn upload_from(list: &HostList, resource: This, first: u32) {
    let first = if crate::resource::held_only() { first } else { 0 };
    let host_written = HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&(resource as usize)));
    // shortcut: a texture the host copied into keeps the host's contents
    // even if the title later writes its memory too.
    if host_written {
        return;
    }
    // Once a list for each first level; not again for one that the list's
    // upload of larger ones held too.
    if !list.first_use(upload_key(resource, first)) {
        return;
    }
    if !list.first_use(resource as usize) && staged_from(resource) <= first {
        return;
    }
    let Some(copy) = crate::resource::host_copy(resource) else {
        return;
    };
    let texture = &copy.texture;
    ahead::listed(&copy);
    let Some(staging) = staging(resource, &copy, first) else {
        return;
    };
    UPLOAD_STAGED.set(true);
    use std::sync::atomic::Ordering::Relaxed;
    let baking = BAKING.get();
    if baking {
        staging.exact.store(true, Relaxed);
    }
    let picking = PICKING.get();
    if picking.is_none() {
        // A draw samples it through a table: kept and checked from here on.
        staging.once.store(false, Relaxed);
    }
    staging.used.store(crate::host::moment(), Relaxed);
    // Levels on demand: a view of the texture now starts at another
    // level, or another texture now starts inside its span, with no byte
    // of its memory changed. The levels are judged anew: detiled again at
    // this list's submission, and uploaded by this list.
    if staging.on_demand && staging.judgement() != staging.judged() {
        staging.forget();
        staging.dirty.store(true, Relaxed);
    }
    // Levels on demand: the last upload left a held level without tiles
    // (the card had no room, or no heap could be had), and nothing else
    // would record an upload again until the title writes the texture: the
    // level stayed empty, the texture blurred or black. Asked again about
    // once a second, and only when the card has room; the staging buffer
    // still holds the level's bytes.
    if staging.on_demand {
        let since = staging.waiting.load(Relaxed);
        if since != 0 && crate::host::long_ago(since, 1000, 2) {
            if crate::resource::room_lately() {
                staging.waiting.store(0, Relaxed);
                staging.dirty.store(true, Relaxed);
                crate::tiles::STATS[10].fetch_add(1, Relaxed);
            } else {
                staging.waiting.store(crate::host::moment().max(1), Relaxed);
            }
        }
    }
    // The video decoder cycles CPU-written linear plane buffers. Keep a
    // dedicated per-list upload buffer through the list's GPU fence so
    // concurrent frames never overwrite each other or stall on staging hashes.
    if staging.movie_plane() {
        let (at, len) = staging.memory();
        let footprint = staging.footprints[0].Footprint;
        let pitch = footprint.RowPitch as usize;
        let bytes = pitch * staging.rows[0] as usize;
        let plane = staging.clone();
        let Some(source) = list.plane_upload(bytes as u64, (at, len), move |dst| {
            fill_plane(&plane.layout, at, len, dst, bytes, pitch);
        }) else {
            once!("no upload buffer for a CPU-written movie plane");
            return;
        };
        record_upload(list, resource, texture, &staging, &source, 0);
        staging.uploaded.store(true, Relaxed);
        return;
    }
    // With `VICTORY_PRELUDE_UPLOADS=1`: whether to upload is decided when
    // the list is submitted, after the check that refreshes the staging
    // buffer, and the copy goes on the list's prelude ([`PreludeUpload`]).
    // (`VICTORY_THIN_UPLOAD_ORDER=1` takes it too: an upload a texture pass
    // records is also claimed by the next submission, [`hoist`].)
    if (prelude_uploads() || hoist::on()) && !baking {
        if no_wait() && fill_unlocked() {
            let there = match picking {
                Some(there) if there != u64::MAX => there,
                _ => mapped_bytes(staging.memory, staging.read),
            };
            staging.expected.store(there, Relaxed);
        }
        let on_demand = if staging.on_demand { crate::resource::host_tiled(resource) } else { None };
        let hoisted = (hoist::on() && crate::descriptor::IN_TEXTURE_PASS.get())
            .then(|| Arc::new(std::sync::atomic::AtomicBool::new(false)));
        let upload = PreludeUpload { staging, copy, on_demand, resource: resource as usize, hoisted };
        if upload.hoisted.is_some() {
            hoist::push(upload.clone());
        }
        list.defer_prelude_upload(upload);
        return;
    }
    // The host texture has the staging buffer's contents: only the check
    // at submission is left, and what it finds changed the next list that
    // samples the texture uploads (a frame late where every list of the
    // frame was recorded before that check). During a one-shot bake we
    // always record the copy so any change found at submission lands in
    // VRAM before the bake draw executes.
    if !baking && staging.uploaded.load(Relaxed) && !staging.dirty.load(Relaxed) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexSkipped, 1);
        list.defer_texture(staging);
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::TexUploads, 1);
    if no_wait() && fill_unlocked() {
        let there = match picking {
            Some(there) if there != u64::MAX => there,
            _ => mapped_bytes(staging.memory, staging.read),
        };
        staging.expected.store(there, Relaxed);
    }
    record_upload(list, resource, texture, &staging, staging.copy_source(), staging.copy_base());
    // On the card's way: the list's prelude detiles the staging buffer into
    // the buffer the copies above read, at submission.
    if staging.gpu.is_some() {
        list.detile_first(staging.clone());
    }
    // When the list is submitted, its copy takes what the staging buffer
    // holds by then: noted before the check below, which sets `dirty`
    // again if it detiles (the next list then uploads once more).
    {
        let staging = staging.clone();
        let copy_serial = copy.serial;
        list.defer_host(move || {
            staging.uploaded.store(true, Relaxed);
            staging.dirty.store(false, Relaxed);
            if COPY_UPLOADS_LEN.load(Relaxed) > 0 {
                note_copy_upload_after(copy_serial, crate::host::submissions().0);
            }
        });
    }
    // A host copy that took the place of one with fewer levels: the slots
    // that show that one are made again once this upload has run. Mark the
    // serial in-flight BEFORE clearing `copy.grown` so concurrent flips/remakes
    // never expose the unuploaded zeroed replacement (F03).
    if staging.first == staging.level0 && copy.grown.load(Relaxed) {
        note_copy_upload_after(copy.serial, u64::MAX);
        if copy.grown.swap(false, std::sync::atomic::Ordering::AcqRel) {
            let start = staging.memory as u64;
            let guard = RecordedGrownUpload {
                copy: copy.clone(),
                submitted: std::sync::atomic::AtomicBool::new(false),
            };
            list.defer_host(move || {
                guard.mark_submitted(crate::host::submissions().0);
                crate::descriptor::host::levels_changed_after(start);
            });
        } else {
            clear_copy_upload(copy.serial);
        }
    }
    let noted = staging.clone();
    // Levels on demand (`crate::tiles`): after the check below, in the
    // order of this list's steps, and before the list is executed, the
    // levels the staging buffer holds as the title's are given the card's
    // memory if they have none. The list copies every level, so each one
    // given here is written whole by it (the rest are copies into no
    // memory, which the card drops).
    let on_demand = if staging.on_demand { crate::resource::host_tiled(resource) } else { None };
    let Some(on_demand) = on_demand else {
        // Once per submission however many of its lists sample the texture.
        list.defer_texture(staging);
        // Then what the list's copy puts in the host copy is known.
        list.defer_host(move || noted.note_held());
        return;
    };
    list.defer_texture(staging.clone());
    list.defer_host(move || {
        let waiting = on_demand.uploaded(staging.detiled.load(Relaxed), staging.memory as u64);
        staging.waiting.store(if waiting { crate::host::moment().max(1) } else { 0 }, Relaxed);
        // A texture picked by index has no staging buffer after this
        // upload: its slots are made due again by the texture pass.
        if waiting {
            crate::descriptor::host::levels_waiting(staging.memory as u64);
        }
    });
}

/// Whether title textures that lists sample are uploaded on each list's
/// prelude at submission, when the check that refreshes the staging buffer
/// has run, if it changed or was never uploaded (`VICTORY_PRELUDE_UPLOADS=1`;
/// off: the list records the upload when it samples the texture, if the
/// staging buffer was changed then, as before; bakes and movie planes keep
/// that either way).
///
/// Ported from Belobug/VIctory-Belobug-AMD 5d6bd84 ("Upload title textures
/// in submission prelude to fix frame-order & flickering"), where it is the
/// only way. Recorded when the list samples a texture, an upload is left out
/// if the staging buffer held what the host copy holds at that moment; the
/// check at submission may then find the memory changed and detile it, and
/// only the next list that samples the texture uploads that: a frame late
/// when every list of the frame was recorded before the check (a ring of
/// video buffers then shows an old picture, a texture streamed in shows the
/// last one for a frame). Decided at submission, the copy takes what the
/// check found, in the submission that samples it. A candidate of the
/// flicker at scene loads (analysis 6.12).
pub(crate) fn prelude_uploads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRELUDE_UPLOADS").is_some_and(|v| v == "1"))
}

/// Whether the prelude of the list being submitted records the upload into
/// a host texture ([`PreludeUpload::finish_refresh`]): `Some(first upload)`
/// when it was never uploaded or its staging buffer was detiled since the
/// last upload; `None` when the host texture holds what the staging buffer
/// holds. (Ported from Belobug/VIctory-Belobug-AMD 5d6bd84.)
fn claim_upload(uploaded: &std::sync::atomic::AtomicBool, dirty: &std::sync::atomic::AtomicBool) -> Option<bool> {
    use std::sync::atomic::Ordering::AcqRel;
    let was_uploaded = uploaded.swap(true, AcqRel);
    let was_dirty = dirty.swap(false, AcqRel);
    (!was_uploaded || was_dirty).then_some(!was_uploaded)
}

/// A title texture a list samples, its upload decided at the list's
/// submission ([`prelude_uploads`]): its staging buffer, its host copy (both
/// held by the list until it is reset), and its levels on demand. (Ported
/// from Belobug/VIctory-Belobug-AMD 5d6bd84, without its texture store's
/// prefill, which this tree does not have.)
#[derive(Clone)]
pub(crate) struct PreludeUpload {
    staging: Arc<Staging>,
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    on_demand: Option<crate::resource::OnDemand>,
    /// The title's texture, for the check at submission that the host has
    /// not written it since the list was recorded ([`host_written`]).
    resource: usize,
    /// Recorded by a texture pass and queued for the next submission
    /// ([`hoist`]): set once a submission claimed it through there.
    hoisted: Option<Arc<std::sync::atomic::AtomicBool>>,
}

/// Whether a host copy or resolve has written the title's texture `resource`.
fn is_host_written(resource: usize) -> bool {
    HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|set| set.contains(&resource))
}

/// `VICTORY_PRELUDE_RECHECK=0`: a prelude upload is not checked again at
/// submission for a host write made after its list was recorded (as before).
fn prelude_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRELUDE_RECHECK").is_none_or(|v| v != "0"))
}

impl PreludeUpload {
    /// The staging buffer, for the submission's check (`Step::Texture`).
    pub(crate) fn staging(&self) -> Arc<Staging> {
        self.staging.clone()
    }

    /// Claimed by a submission through [`hoist`], ahead of its own list.
    pub(crate) fn note_hoisted(&self) {
        if let Some(hoisted) = &self.hoisted {
            hoisted.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Whether a submission claimed it through [`hoist`].
    pub(crate) fn was_hoisted(&self) -> bool {
        self.hoisted.as_ref().is_some_and(|h| h.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// On the submitting thread, once the check that refreshes the staging
    /// buffer has run for this submission: `Some((first upload, transient upload buf))`
    /// if the list's prelude records the copy into the host texture, with what the
    /// list's own upload noted when it was recorded (a host copy grown, the
    /// levels on demand given memory, what the host copy holds).
    pub(crate) fn finish_refresh(&self) -> Option<(bool, Option<Arc<UploadBuf>>)> {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        // The host wrote the texture (a bake's copy into it) after this list
        // was recorded, on another recording thread: its title memory holds
        // what it held before, often another texture's bytes, and copying it
        // over the host's contents left them there for good (no later list
        // uploads a host-written texture): a character's baked skin drawn as
        // coloured specks or a blue face for a whole scene, in about half the
        // runs (the diner's bartender).
        if prelude_recheck() && is_host_written(self.resource) {
            if self.staging.transient {
                self.staging.clear_pending_upload();
            }
            static SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SKIPPED.fetch_add(1, Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                // SAFETY: a live texture.
                let desc = unsafe { self.copy.texture.GetDesc() };
                tracing::warn!(
                    n,
                    resource = format_args!("{:#x}", self.resource),
                    width = desc.Width,
                    height = desc.Height,
                    format = desc.Format.0,
                    "prelude upload left out: the host wrote the texture after the list that samples it was recorded"
                );
            }
            return None;
        }
        if self.staging.is_refresh_incomplete() {
            if !self.staging.uploaded.load(Relaxed) {
                note_copy_upload_after(self.copy.serial, u64::MAX);
            }
            crate::descriptor::host::read_incomplete(self.staging.memory as u64);
            return None;
        }
        let Some(first_upload) = claim_upload(&self.staging.uploaded, &self.staging.dirty) else {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexSkipped, 1);
            return None;
        };
        let upload_buf = if self.staging.transient {
            let pending = self.staging.take_pending_upload();
            let incomplete = self.staging.is_refresh_incomplete();
            let buf = match transient_finish_action(pending.is_some(), first_upload, incomplete) {
                TransientFinish::UsePending => pending,
                TransientFinish::AllocZeroed => self.staging.alloc_zeroed_upload(),
                TransientFinish::RetryLater => None,
                TransientFinish::Skip => return None,
            };
            let Some(buf) = buf else {
                // OOM / upload refused / failed detile: leave dirty (and
                // un-uploaded on first upload) and notify `INCOMPLETE` so a
                // later submission retries instead of uploading solid black.
                self.staging.dirty.store(true, Release);
                if first_upload {
                    self.staging.uploaded.store(false, Release);
                    note_copy_upload_after(self.copy.serial, u64::MAX);
                }
                crate::descriptor::host::read_incomplete(self.staging.memory as u64);
                return None;
            };
            COPIES_RELEASE_STATS[1].fetch_add(1, Relaxed);
            COPIES_RELEASE_STATS[2].fetch_add(buf.bytes, Relaxed);
            Some(buf)
        } else {
            None
        };
        if first_upload {
            note_copy_upload_after(self.copy.serial, crate::host::submissions().0);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexUploads, 1);
        // A host copy that took the place of one with fewer levels: the slots
        // that show that one are made again once this upload has run. Record
        // the submission fence BEFORE clearing `copy.grown` so concurrent
        // flips/remakes never bind an unuploaded replacement (F03).
        if self.staging.first == self.staging.level0 && self.copy.grown.load(Relaxed) {
            note_copy_upload_after(self.copy.serial, crate::host::submissions().0);
            if self.copy.grown.swap(false, std::sync::atomic::Ordering::AcqRel) {
                crate::descriptor::host::levels_changed_after(self.staging.memory as u64);
            }
        }
        // Levels on demand (`crate::tiles`): the held levels the staging
        // buffer holds as the title's are given the card's memory before the
        // prelude copies into them; else what the host copy now holds is
        // noted.
        match &self.on_demand {
            Some(on_demand) => {
                let waiting = on_demand.uploaded(self.staging.detiled.load(Relaxed), self.staging.memory as u64);
                self.staging.waiting.store(if waiting { crate::host::moment().max(1) } else { 0 }, Relaxed);
                // A texture picked by index has no staging buffer after this
                // upload: its slots are made due again by the texture pass.
                if waiting {
                    crate::descriptor::host::levels_waiting(self.staging.memory as u64);
                }
            }
            None => self.staging.note_held(),
        }
        Some((first_upload, upload_buf))
    }

    /// Records the copy of the staging buffer into the host texture on
    /// `list` (the prelude), the host texture in the copy destination state.
    pub(crate) fn record(&self, list: &ID3D12GraphicsCommandList, upload_buf: Option<&UploadBuf>) {
        let texture = &self.copy.texture;
        let (source, base) = match upload_buf {
            Some(buf) => (&buf.buffer, buf.base),
            None => (self.staging.copy_source(), self.staging.copy_base()),
        };
        // The staging buffer lives as long as `self.staging` (or `upload_buf`
        // kept in `HostList`'s deferred storage until the list is reset).
        for (i, footprint) in self.staging.footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: self.staging.first - self.staging.level0 + i as u32,
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(source) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: base + footprint.Offset,
                        ..*footprint
                    },
                },
            };
            // SAFETY: an open list; both locations name live resources.
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
}

fn record_upload(
    list: &HostList,
    resource: This,
    texture: &ID3D12Resource,
    staging: &Staging,
    source: &ID3D12Resource,
    base: u64,
) {
    use std::sync::atomic::Ordering::Relaxed;
    const COPY_DEST: u32 = 0x400;
    list.card_kind(crate::host::card_times::Kind::OwnTexUpload, 0);
    // A texture cut from a block may lie where another did: what the card
    // holds of that one is done with before the first upload into this one.
    if !staging.uploaded.load(Relaxed) && crate::pool::is_pooled(texture) {
        let aliasing = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    // SAFETY: a borrowed pointer the barrier never releases.
                    pResourceAfter: unsafe { std::mem::transmute_copy(texture) },
                }),
            },
        };
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[aliasing]) };
    }
    crate::list::ensure_state(list, resource, COPY_DEST);
    let guarded = guard_upload(list, resource);
    // The staging/plane upload buffer lives until the list is reset.
    for (i, footprint) in staging.footprints.iter().enumerate() {
        #[cfg(feature = "diagnostics")]
        {
            let f = footprint.Footprint;
            // SAFETY: live resources.
            let (gpu, d) = unsafe { (source.GetGPUVirtualAddress(), texture.GetDesc()) };
            let len = u64::from(f.RowPitch) * u64::from(staging.rows[i]) * u64::from(f.Depth);
            list.note_read(
                || {
                    format!(
                        "texture upload {resource:?} ({}x{}x{} f{} mips {}) sub {i} of {} from staging {gpu:#x}+{:#x}: offset {:#x} {}x{}x{} pitch {}",
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.Format.0,
                        d.MipLevels,
                        staging.footprints.len(),
                        staging.size,
                        base + footprint.Offset,
                        f.Width,
                        f.Height,
                        f.Depth,
                        f.RowPitch
                    )
                },
                (gpu + base + footprint.Offset, len),
            );
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: staging.first - staging.level0 + i as u32,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(source) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: base + footprint.Offset,
                    ..*footprint
                },
            },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    if guarded {
        // SAFETY: an open list; no predicate from here on (the title's lists
        // set none: the engine does not pass SetPredication on).
        unsafe { list.list.SetPredication(None, 0, D3D12_PREDICATION_OP_EQUAL_ZERO) };
    }
}

/// Textures a host copy or resolve wrote, by a list already submitted
/// ([`host_write_listed`]).
static WRITE_SUBMITTED: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);
/// Lock-free count of entries in [`WRITE_SUBMITTED`], avoiding mutex locks on
/// `victory-submit` whenever no host texture writes are tracked.
static WRITE_SUBMITTED_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Uploads from title memory found, at their list's submission, to come after
/// a host write of the same texture submitted before them: `[found, skipped]`.
pub(crate) static UPLOADS_OVER_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// A list records a host copy or resolve into `resource`: noted at its
/// submission when `VICTORY_UPLOAD_GUARD` is active.
pub(crate) fn host_write_listed(list: &HostList, resource: This) {
    if !upload_guard() {
        return;
    }
    let r = resource as usize;
    list.defer_host(move || {
        let mut guard = WRITE_SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
        let set = guard.get_or_insert_with(Default::default);
        set.insert(r);
        WRITE_SUBMITTED_LEN.store(set.len(), std::sync::atomic::Ordering::Release);
    });
}

fn write_submitted(resource: usize) -> bool {
    upload_guard()
        && WRITE_SUBMITTED_LEN.load(std::sync::atomic::Ordering::Acquire) > 0
        && WRITE_SUBMITTED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|set| set.contains(&resource))
}

fn over_write(resource: usize, skipped: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let n = UPLOADS_OVER_WRITES[0].fetch_add(1, Relaxed) + 1;
    if skipped {
        UPLOADS_OVER_WRITES[1].fetch_add(1, Relaxed);
    }
    if n <= 50 || n.is_multiple_of(500) {
        tracing::warn!(
            resource = format_args!("{resource:#x}"),
            found = n,
            skipped,
            frame = crate::frame::current(),
            "UPLOAD OVER HOST WRITE: a list holds an upload of a texture from title memory and is submitted after another list wrote it on the host GPU"
        );
    }
}

#[cfg(test)]
thread_local! {
    static UPLOAD_GUARD_FOR_TESTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn upload_guard_for_with_rt(value: Option<&std::ffi::OsStr>, hw_rt: bool) -> bool {
    value.is_some_and(|v| v == "1" || (hw_rt && v.eq_ignore_ascii_case("rt")))
}

#[cfg(test)]
fn upload_guard_for(value: Option<&std::ffi::OsStr>) -> bool {
    upload_guard_for_with_rt(value, false)
}

/// Whether uploads from title memory that would run after a host write of the
/// same texture are skipped via a D3D12 predicate (`VICTORY_UPLOAD_GUARD=1`, or
/// `=rt` under `VICTORY_HW_RT=1`; off when unset). Ported from upstream
/// `e530c0034` (`aventureroestelar-source`).
pub(crate) fn upload_guard() -> bool {
    #[cfg(test)]
    if let Some(on) = UPLOAD_GUARD_FOR_TESTS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        upload_guard_for_with_rt(
            std::env::var_os("VICTORY_UPLOAD_GUARD").as_deref(),
            crate::hwrt::requested(),
        )
    })
}

struct Predicates {
    buffer: ID3D12Resource,
    at: usize,
}
// SAFETY: the buffer is a COM object safe across threads; `at` is its
// persistent mapping, written one 64-bit value per slot.
unsafe impl Send for Predicates {}
unsafe impl Sync for Predicates {}
const PREDICATE_SLOTS: u64 = 1 << 18;

fn predicates() -> Option<&'static Predicates> {
    static P: std::sync::OnceLock<Option<Predicates>> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let (buffer, at) = host()?.upload_buffer(PREDICATE_SLOTS * 8)?;
        Some(Predicates { buffer, at: at as usize })
    })
    .as_ref()
}

/// Opens the guard of one upload of `resource` recorded in `list`: a predicate
/// set to run, turned to skip at the list's submission if a host write of the
/// texture was submitted before. Whether the list is predicated now.
fn guard_upload(list: &HostList, resource: This) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if !upload_guard() {
        return false;
    }
    let Some(p) = predicates() else { return false };
    let r = resource as usize;
    let slot = NEXT.fetch_add(1, Relaxed) % PREDICATE_SLOTS;
    let value = p.at + slot as usize * 8;
    // SAFETY: a slot of the mapped buffer; the GPU reads it only when the list
    // runs, after its submission.
    unsafe { (value as *mut u64).write_volatile(0) };
    // SAFETY: an open list and a live upload buffer (GENERIC_READ holds PREDICATION).
    unsafe { list.list.SetPredication(&p.buffer, slot * 8, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO) };
    list.defer_host(move || {
        if write_submitted(r) {
            // SAFETY: as above; the list is being submitted, not run yet.
            unsafe { (value as *mut u64).write_volatile(1) };
            over_write(r, true);
        }
    });
    true
}

fn fill_plane(
    layout: &victory_formats::texture::Layout,
    at: usize,
    len: usize,
    dst: usize,
    bytes: usize,
    pitch: usize,
) {
    let _pin = crate::watch::title_memory_reading();
    // SAFETY: the list owns this full upload allocation until its GPU work completes.
    let out = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, bytes) };
    let mip = &layout.mips[0];
    if mip.offset == 0
        && mip.pitch as usize * layout.desc.element_bytes as usize == pitch
        && bytes <= len
        && crate::host::read_into(at as *const _, out)
    {
        return;
    }
    with_read(len, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), at as *const u8, len, false);
        let res = if tex_simd_fast() {
            layout.detile_simd(read, 0, 0, out, pitch, bytes)
        } else {
            layout.detile(read, 0, 0, out, pitch, bytes)
        };
        if let Err(error) = res {
            out.fill(0);
            once!("could not copy the linear plane into the list's upload buffer: {error:?}");
        }
    });
}

/// Levels on demand: the levels a list claimed for its zeros
/// (`crate::tiles::Tiled::claim`), held by the list's submission-time
/// step. A list that is reset without having been submitted gives the
/// claim up, or the next list that writes those levels would send no zeros
/// and what its write does not cover would be what the tiles' last owner
/// left.
struct Claimed {
    on_demand: crate::resource::OnDemand,
    fresh: u32,
    ran: std::sync::atomic::AtomicBool,
}

impl Drop for Claimed {
    fn drop(&mut self) {
        if self.fresh != 0
            && !*self.ran.get_mut()
            && let Some(tiled) = self.on_demand.tiled()
        {
            tiled.unclaim(self.fresh);
        }
    }
}

/// Records copies of zeros into every subresource of `texture`, which is in
/// the copy destination state.
pub(crate) fn zeros(list: &HostList, host: &crate::host::Host, texture: &ID3D12Resource) {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize) };
    let count = u32::from(d.MipLevels) * layers;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut bytes = 0u64;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device
            .GetCopyableFootprints(&d, 0, count, 0, Some(footprints.as_mut_ptr()), None, None, Some(&mut bytes));
    }
    if bytes == 0 || bytes == u64::MAX {
        return;
    }
    let Some((buffer, data)) = list.upload(host, bytes) else {
        return;
    };
    // SAFETY: a mapped buffer of `bytes` bytes, just made.
    unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above; the list holds the buffer until it is reset.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        list.card_kind(crate::host::card_times::Kind::OwnTexUpload, 0);
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
}

/// Levels on demand (`crate::tiles`): the card itself is about to write
/// title texture `resource` in `list` (a copy or a resolve into level
/// `level`, or into every level). If its host copy `texture` was made
/// without memory, the levels written get theirs when the list is
/// submitted, ahead of it on the queue; the ones that have none yet are
/// first written with zeros, here in the same list, so that what the
/// card's write does not cover is not what the tiles' last owner left.
/// To be called before the list is brought to the state of that write.
/// shortcut: two lists that write the same new level, submitted in the
/// other order than recorded, lose the first one's write under the zeros
/// of the other; so does an upload recorded and not yet submitted.
pub(crate) fn card_writes(list: &HostList, resource: This, texture: &ID3D12Resource, level: Option<u32>) {
    let Some(on_demand) = crate::resource::host_tiled(resource) else {
        return;
    };
    let Some(tiled) = on_demand.tiled() else {
        return;
    };
    let levels = match level {
        Some(level) => tiled.with_level(level),
        None => tiled.every_level(),
    };
    if levels == 0 {
        return;
    }
    let fresh = tiled.claim(levels);
    // Of them, the ones whose zeros could not be recorded.
    let mut unzeroed = if host().is_none() { fresh } else { 0 };
    if fresh != 0
        && let Some(host) = host()
    {
        const COPY_DEST: u32 = 0x400;
        crate::list::ensure_state(list, resource, COPY_DEST);
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        for level in (0..u32::from(d.MipLevels).min(32)).filter(|&level| fresh & (1u32 << level) != 0) {
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut bytes = 0u64;
            // SAFETY: outputs for one subresource.
            unsafe {
                host.device
                    .GetCopyableFootprints(&d, level, 1, 0, Some(&mut footprint), None, None, Some(&mut bytes));
            }
            let Some((buffer, data)) = list.upload(host, bytes) else {
                // (With the levels that share its tiles, if it is one of
                // the small ones.)
                unzeroed |= tiled.with_level(level);
                continue;
            };
            // SAFETY: a mapped buffer of `bytes` bytes, just made.
            unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: level },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above; the list holds the buffer until it is reset.
                pResource: unsafe { std::mem::transmute_copy(&buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            list.card_kind(crate::host::card_times::Kind::OwnTexUpload, 0);
            // SAFETY: an open list; both locations name live resources.
            unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
    // A new level without its zeros gets no tiles from this list: the
    // card's write into it is lost (the level reads zeros, as before the
    // write), which is less wrong than a part write over what the tiles'
    // last owner left. The next list that writes it claims it again.
    unzeroed &= fresh;
    if unzeroed != 0 {
        tiled.unclaim(unzeroed);
    }
    let levels = levels & !unzeroed;
    if levels == 0 {
        return;
    }
    let memory = crate::resource::texture_memory(resource).map_or(0, |(memory, _)| memory as u64);
    let step = Claimed {
        on_demand,
        fresh: fresh & !unzeroed,
        ran: std::sync::atomic::AtomicBool::new(false),
    };
    list.defer_host(move || {
        step.ran.store(true, std::sync::atomic::Ordering::Relaxed);
        step.on_demand.card_wrote(levels, memory);
    });
}

/// Bink writes its luma plane as `R8_UNORM` (already recognised exactly) and
/// its alpha plane as `A8_UNORM`. The alpha plane is still a one-byte CPU
/// decoder plane whose still letterbox edges frame generation would move, so
/// it extends the movie gate even though its upload path stays as it was.
/// This is the format of the 22:12:09 near-miss in the 2026-11-27 log
/// (`format=65`, 2048x2048), where only the Bink signal held the gate.
fn movie_alpha_plane_format(format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> bool {
    format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_A8_UNORM
}

#[cfg(test)]
mod movie_plane_tests {
    use super::movie_alpha_plane_format;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_A8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8_UINT};

    #[test]
    fn only_binks_alpha_plane_extends_the_gate() {
        assert!(movie_alpha_plane_format(DXGI_FORMAT_A8_UNORM));
        assert!(!movie_alpha_plane_format(DXGI_FORMAT_R8_UNORM));
        assert!(!movie_alpha_plane_format(DXGI_FORMAT_R8_UINT));
    }
}

impl Staging {
    /// Levels on demand: what says, beside the mapping, which levels of
    /// the texture are the title's now. First the lowest level a live view
    /// of the texture shows (0 without a view that says): the title's own
    /// word, a texture it holds from level 3 on is viewed from level 3.
    /// Then where the next texture placed in this one's span starts, in
    /// bytes from this one's start (`u64::MAX`: none does): for a texture
    /// viewed from level 0 although a neighbour sits where its large
    /// levels would be.
    fn judgement(&self) -> [u64; 2] {
        let start = self.memory as u64;
        let first = crate::descriptor::host::first_viewed(start).map_or(0, u64::from);
        let limit = crate::descriptor::host::next_start(start, start.saturating_add(self.layout.size))
            .map_or(u64::MAX, |at| at - start);
        [first, limit]
    }

    /// What [`Staging::judgement`] said at the last detiling.
    fn judged(&self) -> [u64; 2] {
        use std::sync::atomic::Ordering::Relaxed;
        [self.judged[0].load(Relaxed), self.judged[1].load(Relaxed)]
    }

    /// Levels on demand: the levels that are the title's now, a bit a
    /// level. A level is held if no view starts above it, its bytes end
    /// before the next texture starts, and all of them are mapped. The
    /// smallest levels share the texture's first block and are held
    /// together. (The console layout: that block first, then the other
    /// levels from the smallest up, level 0 last:
    /// `victory_formats::texture::Layout`.) A texture this cannot tell
    /// the levels of holds them all.
    fn held_levels(&self, [first, limit]: [u64; 2]) -> u32 {
        let mips = &self.layout.mips;
        if self.layout.slices != 1 || mips.is_empty() || mips.len() > 32 {
            return u32::MAX;
        }
        let tail = (self.layout.first_tail_mip as usize).min(mips.len());
        let there = |from: u64, to: u64| {
            to > from && to <= limit && committed(self.memory.wrapping_add(from as usize), (to - from) as usize)
        };
        let mut held = 0u32;
        for (level, m) in mips.iter().enumerate().take(tail) {
            let end = if level == 0 { self.layout.slice_size } else { mips[level - 1].offset };
            if level as u64 >= first && there(m.offset, end) {
                held |= 1 << level;
            }
        }
        if tail < mips.len() && there(0, self.layout.alignment.min(self.layout.slice_size)) {
            for level in tail..mips.len() {
                if level as u64 >= first {
                    held |= 1 << level;
                }
            }
        }
        held
    }

    /// Forgets what the staging buffer was last filled from: the next
    /// refresh detiles anew, whether the memory changed or not.
    fn forget(&self) {
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Last::default();
    }

    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        (self.memory as usize, self.read)
    }

    /// The title's level and the array slice of the staging buffer's part
    /// `i`.
    fn part(&self, i: usize) -> (u32, u32) {
        let mips = self.mips - self.first;
        (self.first + i as u32 % mips, i as u32 / mips)
    }

    /// The host copy holds what the staging buffer was filled from
    /// ([`unchanged`]).
    fn note_held(&self) {
        let hash = self.last.lock().unwrap_or_else(|e| e.into_inner()).hash;
        *self.holds.lock().unwrap_or_else(|e| e.into_inner()) = hash.map(|hash| HeldCopy::new(self.first, hash));
    }

    /// Zeroes deferred reused upload memory before detiling on a background
    /// `UPLOAD_AHEAD` worker. No-op if already zeroed on allocation.
    pub(crate) fn zero_if_needed(&self) {
        if self.needs_zero.swap(false, std::sync::atomic::Ordering::AcqRel)
            && let Some(buf) = &self.eager
        {
            // SAFETY: detached ahead staging belongs solely to its worker
            // until the copy runs; `buf.bytes` fits within the mapped piece.
            unsafe { std::ptr::write_bytes(buf.data, 0, buf.bytes as usize) };
        }
    }

    /// Borrowed eager upload buffer and base offset (used by `texture::ahead`,
    /// which always allocates an eager detached staging buffer).
    pub(super) fn eager_source(&self) -> (&ID3D12Resource, u64) {
        let buf = self.eager.as_ref().expect("ahead staging always has an eager upload buffer");
        (&buf.buffer, buf.base)
    }

    /// Whether the most recent `refresh()` failed to read or detile title memory
    /// so callers must defer upload and retry instead of uploading zeros.
    pub(crate) fn is_refresh_incomplete(&self) -> bool {
        self.refresh_incomplete.load(std::sync::atomic::Ordering::Acquire)
    }

    fn mark_refresh_incomplete(&self, incomplete: bool) {
        self.refresh_incomplete.store(incomplete, std::sync::atomic::Ordering::Release);
    }

    fn clear_pending_upload(&self) {
        self.transient_upload
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending = None;
    }

    /// Takes the transient upload buffer written by `detile()`, if any.
    fn take_pending_upload(&self) -> Option<Arc<UploadBuf>> {
        self.transient_upload
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending
            .take()
    }

    /// Allocates a fresh zeroed upload buffer for a first upload whose title
    /// memory was legitimately all-zero / unmapped (matching eager staging).
    fn alloc_zeroed_upload(&self) -> Option<Arc<UploadBuf>> {
        alloc_upload_buf(self.bytes, self.resource_id, true, false).map(|(buf, _)| buf)
    }

    /// Acquires a transient upload buffer for `detile()`: reuses a free slot
    /// from the 2-slot hot ring for small dynamic tabled textures (zero
    /// `pool::STAGING` lock / alloc / WC-zeroing), or allocates a fresh raw
    /// upload buffer (`zero_now = false` since `detile()` overwrites every
    /// subresource) for static textures.
    ///
    /// Preserves any existing `t.pending` buffer if allocation fails (OOM /
    /// `upload_refused`) so a failed refresh never destroys valid detiled data.
    fn acquire_transient_upload(&self) -> Option<Arc<UploadBuf>> {
        use std::sync::atomic::Ordering::Relaxed;
        let hot_eligible = {
            let mut t = self.transient_upload.lock().unwrap_or_else(|e| e.into_inner());
            let now = std::time::Instant::now();
            let hot = self.bytes <= HOT_TRANSIENT_MAX_BYTES
                && t.last_detile
                    .is_some_and(|prev| now.saturating_duration_since(prev) <= HOT_TRANSIENT_WINDOW);
            t.last_detile = Some(now);
            if hot {
                let reusable = t
                    .hot
                    .iter()
                    .find(|b| {
                        let sc = Arc::strong_count(b);
                        sc == 1 || (sc == 2 && t.pending.as_ref().is_some_and(|p| Arc::ptr_eq(b, p)))
                    })
                    .cloned();
                if let Some(reused) = reusable {
                    if t.pending.as_ref().is_some_and(|p| Arc::ptr_eq(&reused, p)) {
                        t.pending = None;
                    }
                    COPIES_RELEASE_STATS[6].fetch_add(1, Relaxed);
                    return Some(reused);
                }
            }
            hot
        };
        let (buf, _) = alloc_upload_buf(self.bytes, self.resource_id, false, false)?;
        COPIES_RELEASE_STATS[0].fetch_add(1, Relaxed);
        if hot_eligible {
            let mut t = self.transient_upload.lock().unwrap_or_else(|e| e.into_inner());
            if t.hot.len() < HOT_TRANSIENT_SLOTS && try_reserve_hot_transient(buf.bytes) {
                t.hot.push(buf.clone());
                self.has_hot_uploads.store(true, Relaxed);
            }
        }
        Some(buf)
    }

    /// Detiles the texture memory into the staging buffer if it changed
    /// since the last time (and is mapped at all).
    pub(crate) fn refresh(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let _texture = crate::timeline::span("a texture's refresh");
        let read = self.refresh_now();
        if crate::refresh_split::on() {
            crate::refresh_split::item(started, crate::refresh_split::Kind::Texture, read);
        }
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
    }

    fn movie_plane(&self) -> bool {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8_UNORM;
        let desc = &self.layout.desc;
        let first = self.footprints.first();
        let plane = !self.on_demand
            && desc.dimension == victory_formats::texture::Dimension::Tex2d
            && desc.swizzle.0 == 0
            && desc.depth == 1
            && desc.mips == 1
            && desc.samples == 1
            && first.is_some_and(|f| f.Offset == 0 && f.Footprint.Format == DXGI_FORMAT_R8_UNORM);
        if plane {
            return true;
        }
        // Do not widen the upload path on a guess. A close match keeps its
        // old upload; only Bink's alpha plane is known to be a real decoder
        // plane, so it extends the movie gate on its own (the 2026-11-27
        // 22:12:09 near-miss was A8_UNORM and had only the Bink signal).
        let near = desc.dimension == victory_formats::texture::Dimension::Tex2d
            && desc.swizzle.0 == 0
            && desc.element_bytes == 1
            && desc.block == 1
            && first.is_some();
        if near {
            let f = first.expect("a first footprint");
            if movie_alpha_plane_format(f.Footprint.Format) {
                // Only an open Bink movie's alpha plane is a movie plane.
                // Ordinary CPU-written A8 UI textures refresh every frame and
                // would otherwise keep the four-present lease renewed forever
                // (and, through `note_movie_plane`, the 1,200-present Bink idle
                // lease too), leaving frame generation retired after a movie.
                crate::streamline::note_alpha_plane();
                once!(
                    format = f.Footprint.Format.0,
                    size = ?[desc.width, desc.height],
                    "a CPU-written alpha movie plane was recognised by the movie gate"
                );
            } else {
                once!(
                    on_demand = self.on_demand,
                    depth = desc.depth,
                    mips = desc.mips,
                    samples = desc.samples,
                    footprints = self.footprints.len(),
                    offset = f.Offset,
                    format = f.Footprint.Format.0,
                    size = ?[desc.width, desc.height],
                    "a CPU-written plane nearly matched the movie plane upload; frame generation is held off only by the Bink signal"
                );
            }
        }
        false
    }

    /// Returns the bytes of title memory read.
    fn refresh_now(&self) -> usize {
        let whole = std::time::Instant::now();
        let read = self.refresh_timed();
        REFRESH_WAITS[3].fetch_add(whole.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        read
    }

    fn refresh_timed(&self) -> usize {
        let mut last = waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()));
        if !crate::refresh_split::on() {
            return self.refresh_held(&mut last, None);
        }
        // `VICTORY_REFRESH_SPLIT`: why it was read, and whether its hash
        // changed.
        let was = last.hash;
        let mut why = crate::refresh_split::Why::Unguarded;
        let read = self.refresh_held(&mut last, Some(&mut why));
        let changed = last.hash != was;
        crate::refresh_split::texture(why, read, changed, &mut last.hashed_in);
        read
    }

    /// [`Staging::refresh_timed`] with `last` held; `why`, with
    /// `VICTORY_REFRESH_SPLIT`: told why the memory was read.
    fn refresh_held(&self, last: &mut Last, mut why: Option<&mut crate::refresh_split::Why>) -> usize {
        let size = self.read;
        let start = self.memory as usize;
        let exact = self.exact.swap(false, std::sync::atomic::Ordering::Relaxed);
        if exact && let Some(why) = why.as_deref_mut() {
            *why = crate::refresh_split::Why::Exact;
        }
        let alone = self.once.load(std::sync::atomic::Ordering::Relaxed);
        if alone && !exact && last.hash.is_some() {
            return 0;
        }
        if !alone && let Some((now, unwritten)) = unwritten_since(start, start + size, false, last.asked) {
            if !exact && unwritten {
                return 0;
            }
            if let Some(why) = why.as_deref_mut() {
                *why = crate::refresh_split::Why::Watched;
            }
            let prev_asked = last.asked;
            last.asked = now;
            // Read through the copy, which stands unmapped pages: memory of
            // big pools is too slow to ask page by page.
            let ok = with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                self.detile(read)
            });
            if !ok {
                last.asked = prev_asked;
                self.mark_refresh_incomplete(true);
                return 0;
            }
            // Invalidate any stale digest recorded during an earlier `once=true`
            // (PICKING) upload so `note_held()` never publishes a mismatched
            // `HeldCopy::hash` for `VICTORY_TEXTURE_SAME` (F05).
            last.hash = None;
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexWatched, size as u64);
            return size;
        }
        // View memory has no write-watch, and a texture there was hashed
        // whole at every check: 229 MB and 51 ms a frame in a gameplay view
        // where two textures change (run 58). It is guarded now, as buffers
        // in view memory are: a write of the title's to it faults once and
        // is noted, a mapping is announced by the runtime. While neither
        // happened the texture is as it was. What the guard cannot see (a
        // write to the same pages through another view) is still found by
        // the hash, which is taken every eighth frame only, by the
        // texture's address, so the textures take turns.
        // `VICTORY_TEXTURE_GUARD=0` hashes at every check, as before.
        static GUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // The guard saw no write: a change the hash finds came another way.
        let mut blind = false;
        // The guard saw a write since the last check.
        let mut seen = false;
        if !alone
            && *GUARD.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_GUARD").is_none_or(|v| v != "0"))
            && let Some((now, unwritten)) = unwritten_since(start, start + size, true, last.asked)
        {
            const HASH_EVERY: u64 = 8;
            last.asked = now;
            let frame = crate::frame::current();
            let turn = frame
                .wrapping_add((start >> 16) as u64)
                .is_multiple_of(HASH_EVERY);
            // A texture starts hot: one written that way from its first
            // frames on changes before the hash has ever caught it.
            if last.hot_until == 0 {
                last.hot_until = frame + HOT_FRAMES;
            }
            let hot = hot_textures() && frame < last.hot_until;
            if let Some(why) = why.as_deref_mut() {
                let reason =
                    crate::refresh_split::hash_reason(exact, !unwritten, frame, start, last.hot_until, hot_textures());
                debug_assert_eq!(reason.is_none(), !exact && unwritten && !turn && !hot);
                *why = reason.unwrap_or(crate::refresh_split::Why::Unguarded);
            }
            if !exact && unwritten && !turn && !hot {
                return 0;
            }
            // `VICTORY_HASH_ONCE` / `VICTORY_TEX_SIMD_FAST`: hashed whole already in
            // this frame, and nothing told of a write since.
            if (hash_once() || tex_simd_fast())
                && hashed_this_frame(exact, unwritten, hot, hot_textures(), last.hashed, frame)
            {
                if why.is_some() {
                    crate::refresh_split::texture_passed(size);
                }
                return 0;
            }
            blind = unwritten;
            seen = !unwritten && partial_written();
        }
        // A change the guard did not see: hashed at every check for a while.
        let found_blind = |last: &mut Last| {
            if blind && hot_textures() {
                last.hot_until = crate::frame::current() + HOT_FRAMES;
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHot, 1);
            }
        };
        // From here on the texture's memory may be read in place. Held until
        // that read is done: the runtime changes what title memory shows
        // only with this taken alone, so what `committed` finds mapped
        // stays mapped (see `crate::watch::title_memory_reading`; without
        // it a page went between the asking and the read in runs 71 and
        // 74).
        static LOCKLESS: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var_os("VICTORY_REFRESH_LOCKLESS").is_some_and(|v| v == "1")
        });
        if *LOCKLESS {
            let epoch = crate::watch::changes();
            if epoch.is_multiple_of(2) && with_read(size, |bytes| {
                if !crate::host::read_into(self.memory, bytes) || epoch != crate::watch::changes() {
                    return false;
                }
                let hash = digest(bytes);
                if last.hash != Some(hash) {
                    // Streamed mip selection still needs the mapping guard.
                    if self.on_demand {
                        return false;
                    }
                    if self.detile(bytes) {
                        last.hash = Some(hash);
                        found_blind(last);
                    }
                }
                hashed_now(last);
                true
            }) {
                return size;
            }
        }
        let _mapped = if no_wait() && !exact {
            // Not waited for: while the runtime remaps title memory the
            // texture is read through the kernel instead, whole or not at
            // all (`no_wait`).
            let Some(mapped) = crate::watch::title_memory_reading_now() else {
                let (bytes, changed) = self.refresh_unlocked(last, size);
                if changed {
                    found_blind(last);
                }
                return bytes;
            };
            mapped
        } else if exact && exact_unlocked() {
            match crate::watch::title_memory_reading_now() {
                Some(mapped) => mapped,
                None => match self.refresh_exact_unlocked(last, size) {
                    Some(read) => {
                        if read {
                            found_blind(last);
                        }
                        return size;
                    }
                    None => waited(2, crate::watch::title_memory_reading),
                },
            }
        } else {
            waited(2, crate::watch::title_memory_reading)
        };
        // With `VICTORY_TEX_SIMD_FAST=1`, check physical-view coverage directly under
        // `_mapped` (`inplace::shown_bytes`, ~50 ns) instead of querying every 4 KiB
        // page via `K32QueryWorkingSetEx` (`committed`). Check per-range soft views
        // so `VICTORY_SOFT_VIEWS=copies` does not poison non-soft textures (H04/H11).
        let fast_committed = if tex_simd_fast() && can_read_in_place_range(start, size) && by_views() {
            match crate::inplace::shown_bytes(start, size) {
                Some(there) if there >= size as u64 => Some(true),
                Some(_) if !mixed_gaps() => Some(false),
                _ => None,
            }
        } else {
            None
        };
        if !fast_committed.unwrap_or_else(|| committed(self.memory, size)) {
            // Partly mapped: a streamed texture with only some mips' pages
            // there, the usual state while it streams in. Read through the
            // copy, which stands unmapped pages (zeros), and upload what
            // is there; nothing at all mapped changes nothing.
            // shortcut: read again at most every 30 frames while the guards
            // see no write ([`partial_due`]): a change they miss shows up
            // to 30 frames late.
            let frame = crate::frame::current();
            if !exact && !partial_due(last.partial, frame, seen) {
                if seen {
                    // Read in the next frame: the write is not forgotten.
                    last.asked = 0;
                    PARTIAL_SEEN[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                return 0;
            }
            // Read only because of the write the guards saw (never off).
            let early = seen && !exact && !partial_due(last.partial, frame, false);
            if early {
                PARTIAL_SEEN[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                PARTIAL_SEEN[1].fetch_add(size as u64, std::sync::atomic::Ordering::Relaxed);
            }
            let prev_partial = last.partial;
            last.partial = Some(frame);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            let changed = with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                let hash = digest(read);
                hashed_now(last);
                if last.hash == Some(hash) {
                    self.mark_refresh_incomplete(false);
                    return false;
                }
                if is_all_zero(read) {
                    last.hash = Some(hash);
                    self.mark_refresh_incomplete(false);
                    return false;
                }
                if !self.detile(read) {
                    last.partial = prev_partial;
                    last.asked = 0;
                    return false;
                }
                last.hash = Some(hash);
                last.hash = Some(hash);
                true
            });
            #[cfg(feature = "diagnostics")]
            if changed {
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
            }
            if changed {
                found_blind(last);
            }
            if early && changed {
                PARTIAL_SEEN[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            return size;
        }
        // (A texture with pages in views the runtime keeps in its books
        // alone, `VICTORY_SOFT_VIEWS`, has no memory to read in place: its
        // bytes come from the pages, through the copy. `_mapped` is held: no
        // view becomes one of those before the read in place below is done.)
        if fast_committed != Some(true)
            && (through_copy() || !crate::watch::soft_runs(start, size).is_empty())
        {
            return with_title(self.memory, size, |tiled| {
                let hash = digest(tiled);
                hashed_now(last);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if last.hash == Some(hash) {
                    self.mark_refresh_incomplete(false);
                    return size;
                }
                if self.detile(tiled) {
                    last.hash = Some(hash);
                    found_blind(last);
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                } else {
                    last.asked = 0;
                }
                size
            });
        }
        // SAFETY: committed memory of the texture's layout size, and it
        // stays committed while `_mapped` is held.
        let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
        let hash = digest(tiled);
        hashed_now(last);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
        if last.hash == Some(hash) {
            self.mark_refresh_incomplete(false);
            return size;
        }
        if self.detile(tiled) {
            last.hash = Some(hash);
            found_blind(last);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
        } else {
            last.asked = 0;
        }
        size
    }

    /// A refresh while the runtime is remapping title memory ([`no_wait`]):
    /// the texture is read through the kernel, which fails if a page of it
    /// is not there at this moment. Then a staging buffer that was filled
    /// before keeps what it holds and the texture is looked at again at its
    /// next refresh (what was learnt about writes to it is forgotten, so
    /// that it is not passed over as unwritten); one never filled takes the
    /// pages that are there ([`Staging::fill`]). Returns the bytes read.
    fn refresh_unlocked(&self, last: &mut Last, size: usize) -> (usize, bool) {
        use std::sync::atomic::Ordering::Relaxed;
        // Streamed mip selection (`LEVELS_ON_DEMAND`) requires the mapping guard,
        // matching `*LOCKLESS` (F05).
        if self.on_demand {
            UNLOCKED[1].fetch_add(1, Relaxed);
            last.asked = 0;
            self.mark_refresh_incomplete(true);
            crate::descriptor::host::read_incomplete(self.memory as u64);
            return (0, false);
        }
        let mut changed = false;
        let read = with_read(size, |read| {
            let epoch = crate::watch::changes();
            if !crate::host::read_into(self.memory, read) {
                return false;
            }
            let clean_epoch = epoch.is_multiple_of(2) && crate::watch::changes() == epoch;
            let hash = digest(read);
            if clean_epoch {
                hashed_now(last);
            } else {
                // Read occurred while a remap was active (odd/changing epoch):
                // treat as provisional (do not suppress post-remap verification
                // via `hashed_now`, and keep `last.asked = 0`; F05).
                last.asked = 0;
            }
            if last.hash == Some(hash) {
                self.mark_refresh_incomplete(false);
            } else if self.detile(read) {
                last.hash = Some(hash);
                changed = true;
            } else {
                last.asked = 0;
            }
            true
        });
        if read {
            UNLOCKED[0].fetch_add(1, Relaxed);
            (size, changed)
        } else if last.hash.is_none() && fill_unlocked() {
            (self.fill(last, size), false)
        } else {
            UNLOCKED[1].fetch_add(1, Relaxed);
            last.asked = 0;
            self.mark_refresh_incomplete(true);
            crate::descriptor::host::read_incomplete(self.memory as u64);
            (0, false)
        }
    }

    /// An exact refresh (for a bake) that finds the runtime remapping
    /// title memory ([`exact_unlocked`]): the texture is read whole through
    /// the kernel, which needs no lock and fails if a page of it is not
    /// there; read, it is what title memory holds now, as a read under the
    /// lock would be. `Some(changed)` if read (and detiled if it changed),
    /// `None` if a page was missing: then the refresh waits for the lock
    /// as before.
    fn refresh_exact_unlocked(&self, last: &mut Last, size: usize) -> Option<bool> {
        use std::sync::atomic::Ordering::Relaxed;
        let mut changed = false;
        let read = with_read(size, |read| {
            if !crate::host::read_into(self.memory, read) {
                return false;
            }
            let hash = digest(read);
            if last.hash != Some(hash) && self.detile(read) {
                last.hash = Some(hash);
                changed = true;
            }
            true
        });
        EXACT_UNLOCKED[usize::from(!read)].fetch_add(1, Relaxed);
        read.then_some(changed)
    }

    /// The first filling of the staging buffer while the runtime is
    /// remapping title memory, of a texture not all of which can be read:
    /// with the pages that are there, zeros for the others, as a partly
    /// mapped texture is filled under the lock. Pages that are away only
    /// for the moment of a change (the runtime unmaps the rest of a view to
    /// change one page of it) are read when that change is over. If less
    /// was read than was mapped when the upload was recorded, or is mapped
    /// now, the texture's slots are looked at again.
    fn fill(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let start = self.memory as u64;
        // Wait for any active `unmap` before the first `read_there` so a
        // transiently stripped `inplace::VIEWS`/`LAZY` does not fool
        // `mapped_bytes()` into accepting a zero-patched short fill (F05).
        if !crate::watch::changes().is_multiple_of(2) {
            crate::watch::change_over();
        }
        let mut outcome = FillReadOutcome::Incomplete;
        let mut detiled_ok = false;
        with_read(size, |read| {
            let mut got = 0u64;
            let mut target = 0u64;
            let mut epoch_clean = false;
            for _ in 0..4 {
                let epoch = crate::watch::changes();
                got = crate::host::read_there(self.memory, read) as u64;
                let there = mapped_bytes(self.memory, size);
                target = there.max(self.expected.load(Relaxed));
                epoch_clean = epoch.is_multiple_of(2) && crate::watch::changes() == epoch;
                if got >= target && epoch_clean {
                    break;
                }
                crate::watch::change_over();
            }
            outcome = classify_fill_read(got, target, epoch_clean);
            // Never detile/upload zero-holed short reads (`got < target`, F03/F05).
            if outcome != FillReadOutcome::Incomplete && self.detile(read) {
                last.hash = Some(digest(read));
                detiled_ok = true;
            }
        });
        UNLOCKED[2].fetch_add(1, Relaxed);
        if outcome == FillReadOutcome::Incomplete || !detiled_ok {
            UNLOCKED[3].fetch_add(1, Relaxed);
            last.asked = 0;
            // Never set `last.partial` on incomplete/short fills so the next
            // frame retries immediately instead of locking out for 30 frames (F05).
            last.partial = None;
            self.mark_refresh_incomplete(true);
            crate::descriptor::host::read_incomplete(start);
            return 0;
        }
        match outcome {
            FillReadOutcome::Complete => {
                last.partial = Some(crate::frame::current());
                crate::descriptor::host::read_all(start);
            }
            FillReadOutcome::MidRemapComplete => {
                UNLOCKED[3].fetch_add(1, Relaxed);
                last.asked = 0;
                last.partial = None;
                crate::descriptor::host::read_short(start);
            }
            FillReadOutcome::Incomplete => unreachable!(),
        }
        size
    }

    /// Whether this staging buffer is detiled on the card (`VICTORY_GPU_DETILE`).
    pub(super) fn is_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    /// The buffer the list copies the texture's subresources from.
    fn copy_source(&self) -> &ID3D12Resource {
        self.gpu.as_ref().map_or_else(
            || &self.eager.as_ref().expect("non-transient staging has eager upload buffer").buffer,
            |g| &g.linear,
        )
    }

    /// Offset in [`Staging::copy_source`] where the footprints begin.
    fn copy_base(&self) -> u64 {
        if self.gpu.is_some() {
            0
        } else {
            self.eager.as_ref().expect("non-transient staging has eager upload buffer").base
        }
    }

    /// On the card's way: records in `list` (the prelude of a list of
    /// submission `submission`) the detiling of the staging buffer, unless
    /// a prelude of the same submission already did. False if nothing was
    /// recorded.
    pub(crate) fn record_detile(&self, list: &ID3D12GraphicsCommandList, submission: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let (Some(gpu), Some(detiler)) = (&self.gpu, crate::gpudetile::detiler()) else {
            return false;
        };
        if gpu.recorded.swap(submission, Relaxed) == submission {
            return false;
        }
        let src = &self.eager.as_ref().expect("gpu detile staging has eager upload buffer").buffer;
        crate::gpudetile::record(list, detiler, src, &gpu.linear, &gpu.jobs);
        crate::gpudetile::STATS[0].fetch_add(1, Relaxed);
        crate::gpudetile::STATS[1].fetch_add(gpu.jobs.len() as u64, Relaxed);
        true
    }

    /// Detiles `tiled` (the texture's memory) into the staging buffer.
    /// Returns `false` only if allocating a transient upload buffer failed.
    fn detile(&self, tiled: &[u8]) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let transient_buf = if self.transient {
            let Some(buf) = self.acquire_transient_upload() else {
                self.mark_refresh_incomplete(true);
                return false;
            };
            Some(buf)
        } else {
            None
        };
        let dst_data = match &transient_buf {
            Some(buf) => buf.data,
            None => self.eager.as_ref().expect("non-transient staging has eager upload buffer").data,
        };
        // Levels on demand: which levels are the title's is judged here,
        // once, for what the staging buffer holds from now on. The step
        // that gives levels their memory goes by this answer.
        let held = if self.on_demand {
            let judged = self.judgement();
            self.judged[0].store(judged[0], Relaxed);
            self.judged[1].store(judged[1], Relaxed);
            let held = self.held_levels(judged);
            self.detiled.store(held, Relaxed);
            held
        } else {
            u32::MAX
        };
        #[cfg(feature = "diagnostics")]
        if is_all_zero(tiled) {
            tracing::debug!(
                memory = ?self.memory,
                desc = ?self.layout.desc,
                "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
            );
        }
        let started = std::time::Instant::now();
        let size = (self.layout.size as usize).min(tiled.len());
        if let Some(mode) = BY_MODE.get(self.layout.desc.swizzle.0 as usize) {
            mode.fetch_add(size as u64, Relaxed);
        }
        if let Some(gpu) = &self.gpu {
            // The card's way: the bytes as they are, and which levels are
            // the title's; the prelude's shader does the rest.
            // SAFETY: the staging buffer's mapping holds `gpu.raw.bytes`
            // (the layout's size, then the mask and the tables), written
            // only here, under `last`'s lock.
            unsafe {
                std::ptr::copy_nonoverlapping(tiled.as_ptr(), dst_data, size);
                crate::gpudetile::write_mask(&gpu.raw, dst_data, held);
            }
            crate::gpudetile::STATS[2].fetch_add(size as u64, Relaxed);
            crate::gpudetile::STATS[3].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
            self.mark_refresh_incomplete(false);
            self.dirty.store(true, Relaxed);
            return true;
        }
        DETILED[1].fetch_add(size as u64, Relaxed);
        DETILED[2].fetch_add(1, Relaxed);
        let _timed = DetileTimed(started);
        for (i, (footprint, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
            let (mip, slice) = self.part(i);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            // The last row of the last subresource is not padded to its pitch
            // (VIctory 4fc9d70): to the end of the buffer at most, where a
            // block of the pool goes on with another texture's.
            let len = (pitch * rows as usize * f.Depth as usize)
                .min(self.bytes.saturating_sub(footprint.Offset) as usize);
            // SAFETY: the subresource's part of the mapped staging buffer.
            let linear = unsafe {
                std::slice::from_raw_parts_mut(dst_data.add(footprint.Offset as usize), len)
            };
            if mip < 32 && held & (1 << mip) == 0 {
                // Not the title's: zeros, not what lies in that memory.
                linear.fill(0);
                continue;
            }
            let res = if tex_simd_fast() {
                self.layout
                    .detile_simd(tiled, mip, slice, linear, pitch, pitch * rows as usize)
            } else {
                self.layout
                    .detile(tiled, mip, slice, linear, pitch, pitch * rows as usize)
            };
            if let Err(e) = res {
                tracing::warn!(?e, mip, slice, "texture not detiled");
                if transient_buf.is_some() {
                    // Since transient raw buffers skip eager WC zeroing, zero
                    // this and any remaining subresources on a detile error so
                    // stale pool memory is never copied to the host texture.
                    linear.fill(0);
                    for (rem_fp, &rem_rows) in self.footprints[i + 1..].iter().zip(&self.rows[i + 1..]) {
                        let rf = rem_fp.Footprint;
                        let rlen = (rf.RowPitch as usize * rem_rows as usize * rf.Depth as usize)
                            .min(self.bytes.saturating_sub(rem_fp.Offset) as usize);
                        // SAFETY: remaining subresource slice within the upload buffer.
                        unsafe {
                            std::ptr::write_bytes(dst_data.add(rem_fp.Offset as usize), 0, rlen);
                        }
                    }
                }
                if let Some(buf) = transient_buf {
                    self.transient_upload
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .pending = Some(buf);
                }
                self.mark_refresh_incomplete(false);
                self.dirty.store(true, Relaxed);
                return true;
            }
        }
        if let Some(buf) = transient_buf {
            self.transient_upload
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pending = Some(buf);
        }
        self.mark_refresh_incomplete(false);
        self.dirty.store(true, Relaxed);
        true
    }
}

/// Adds the time since its start to [`DETILED`] when dropped (the PC's
/// detile returns early on a refused subresource).
struct DetileTimed(std::time::Instant);

impl Drop for DetileTimed {
    fn drop(&mut self) {
        DETILED[0].fetch_add(self.0.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Lets go of a title texture's staging buffer (lists that recorded an
/// upload from it hold it until they have run); the next upload makes one
/// anew.
pub(crate) fn unstage(resource: This) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&(resource as usize));
    }
}

/// Where a staged title texture's memory is: address and bytes.
pub(crate) fn staged_memory(resource: This) -> Option<(u64, u64)> {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let (at, len) = map.as_ref()?.get(&(resource as usize))?.memory();
    Some((at as u64, len as u64))
}

/// A fingerprint of the title memory `[at, at + len)`, never 0: of all of
/// it up to 48 KiB, else of 16 KiB at its start, its middle and its end
/// (a texture streams in whole mips; the small ones lie first). Read
/// through the kernel, so pages not there count as zeros.
pub(crate) fn fingerprint(at: u64, len: u64) -> u64 {
    if hash_fast_active() {
        return fingerprint_fast_classified_mode(at, len, tex_simd_fast()).0;
    }
    fingerprint_baseline(at, len)
}

/// Baseline fingerprint (`rel/v2.1-rc2`, used verbatim when `VICTORY_TEX_HASH_FAST` is unset).
fn fingerprint_baseline(at: u64, len: u64) -> u64 {
    const WINDOW: usize = 16 << 10;
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let len = len as usize;
    let mut print = 0u128;
    READ.with(|read| {
        let mut read = read.borrow_mut();
        read.resize(3 * WINDOW, 0);
        let mut take = |from: usize, bytes: usize| {
            read[..bytes].fill(0);
            crate::host::copy_mapped(read.as_mut_ptr(), (at as usize + from) as *const u8, bytes, false);
            print = print.rotate_left(37) ^ digest_scalar(&read[..bytes]).0;
        };
        if len <= 3 * WINDOW {
            take(0, len);
        } else {
            take(0, WINDOW);
            take((len / 2) & !0xfff, WINDOW);
            take(len - WINDOW, WINDOW);
        }
    });
    let first = (print as u64 ^ (print >> 64) as u64).to_le_bytes();
    u64::from_le_bytes(first) | 1
}

/// Fingerprint of an already-readable slice, bit-for-bit identical to
/// [`fingerprint_fast_classified_mode`] over the same bytes.
fn fingerprint_from_slice_mode(slice: &[u8], simd: bool) -> u64 {
    const WINDOW: usize = 16 << 10;
    let len = slice.len();
    let mut print = 0u128;
    let mut take = |from: usize, bytes: usize| {
        print = print.rotate_left(37) ^ digest_fast_mode(&slice[from..from + bytes], simd).0;
    };
    if len <= 3 * WINDOW {
        take(0, len);
    } else {
        take(0, WINDOW);
        take((len / 2) & !0xfff, WINDOW);
        take(len - WINDOW, WINDOW);
    }
    (print as u64 ^ (print >> 64) as u64) | 1
}

#[cfg(test)]
fn fingerprint_from_slice(slice: &[u8]) -> u64 {
    fingerprint_from_slice_mode(slice, tex_simd_fast())
}

#[inline]
fn can_read_in_place_range(start: usize, len: usize) -> bool {
    !through_copy() && !crate::watch::has_virtual_views_in(start, len)
}

fn zero_window_digest_mode(bytes: usize, simd: bool) -> Digest {
    const WINDOW: usize = 16 << 10;
    static FULL_ZERO_AES: std::sync::OnceLock<Digest> = std::sync::OnceLock::new();
    static FULL_ZERO_SIMD: std::sync::OnceLock<Digest> = std::sync::OnceLock::new();
    static ZEROS: [u8; 3 * WINDOW] = [0u8; 3 * WINDOW];
    if bytes == WINDOW {
        if simd {
            *FULL_ZERO_SIMD.get_or_init(|| digest_simd(&ZEROS[..WINDOW]))
        } else {
            *FULL_ZERO_AES.get_or_init(|| digest_fast(&ZEROS[..WINDOW]))
        }
    } else {
        digest_fast_mode(&ZEROS[..bytes], simd)
    }
}

/// Fast fingerprint (`VICTORY_TEX_HASH_FAST=1` / `VICTORY_TEX_SIMD_FAST=1`):
/// hashes mapped physical views directly in place under `title_memory_reading_now()`
/// (no `fill(0)`, no `copy_mapped`), avoids `fill(0)` on readable non-view memory,
/// and uses `zero_window_digest_mode` for unmapped view windows.
/// Returns `(fingerprint, is_physical_view)`.
#[cfg(test)]
fn fingerprint_fast_classified(at: u64, len: u64) -> (u64, bool) {
    fingerprint_fast_classified_mode(at, len, tex_simd_fast())
}

fn fingerprint_fast_classified_mode(at: u64, len: u64, simd: bool) -> (u64, bool) {
    const WINDOW: usize = 16 << 10;
    let len_usize = len as usize;
    let start = at as usize;
    let windows_buf: [(usize, usize); 3];
    let windows: &[(usize, usize)] = if len_usize <= 3 * WINDOW {
        windows_buf = [(0, len_usize), (0, 0), (0, 0)];
        &windows_buf[..1]
    } else {
        windows_buf = [
            (0, WINDOW),
            ((len_usize / 2) & !0xfff, WINDOW),
            (len_usize - WINDOW, WINDOW),
        ];
        &windows_buf[..3]
    };

    if let Some(_pin) = crate::watch::title_memory_reading_now()
        && can_read_in_place_range(start, len_usize)
        && let Some(there) = crate::inplace::shown_bytes(start, len_usize)
    {
        let mut print = 0u128;
        if there >= len {
            for &(from, bytes) in windows {
                // SAFETY: `_pin` prevents unmapping/remapping of physical views,
                // `can_read_in_place()` guarantees views are mapped in host memory,
                // and `shown_bytes(start, len_usize) >= len` covers `[start + from, +bytes)`.
                let slice = unsafe { std::slice::from_raw_parts((start + from) as *const u8, bytes) };
                print = print.rotate_left(37) ^ digest_fast_mode(slice, simd).0;
            }
            return (((print as u64 ^ (print >> 64) as u64) | 1), true);
        }
        // Partially mapped view: hash mapped windows in place, zero-digest empty ones,
        // fall back to `read_window_digest_fast_mode` only for a straddling window.
        let mixed = mixed_gaps();
        for &(from, bytes) in windows {
            let win_at = start + from;
            let d = match crate::inplace::shown_bytes(win_at, bytes) {
                Some(w) if w >= bytes as u64 => {
                    // SAFETY: `_pin` is held and `shown_bytes` covers the whole window.
                    let slice = unsafe { std::slice::from_raw_parts(win_at as *const u8, bytes) };
                    digest_fast_mode(slice, simd)
                }
                None if !mixed => zero_window_digest_mode(bytes, simd),
                _ => read_window_digest_fast_mode(win_at as *const u8, bytes, simd),
            };
            print = print.rotate_left(37) ^ d.0;
        }
        return (((print as u64 ^ (print >> 64) as u64) | 1), true);
    }

    // Fallback: ordinary `VirtualAlloc` memory, soft/lazy views, or remapping in flight.
    let mut print = 0u128;
    for &(from, bytes) in windows {
        let d = read_window_digest_fast_mode((start + from) as *const u8, bytes, simd);
        print = print.rotate_left(37) ^ d.0;
    }
    (((print as u64 ^ (print >> 64) as u64) | 1), false)
}

fn read_window_digest_fast_mode(src: *const u8, bytes: usize, simd: bool) -> Digest {
    const WINDOW: usize = 16 << 10;
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    if bytes == 0 {
        return digest_fast_mode(&[], simd);
    }
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < 3 * WINDOW {
            read.resize(3 * WINDOW, 0);
        }
        let buf = &mut read[..bytes];
        // Fast path: try `read_into` without zeroing `buf` first (saves 48 KiB of
        // wasted zero-writes whenever all pages of the window are readable).
        if crate::host::read_into(src, buf) {
            return digest_fast_mode(buf, simd);
        }
        buf.fill(0);
        crate::host::copy_mapped(buf.as_mut_ptr(), src, bytes, false);
        digest_fast_mode(buf, simd)
    })
}

/// Whether a title texture has a staging buffer: a list recorded its
/// upload, and the lists that sample it check it at submission.
/// For the frame listing: whether a list has uploaded `resource`'s staging
/// buffer, and whether it was detiled since. None: it has none.
#[cfg(feature = "diagnostics")]
pub(crate) fn staged_state(resource: This) -> Option<(bool, bool)> {
    use std::sync::atomic::Ordering::Relaxed;
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let staging = map.as_ref()?.get(&(resource as usize))?;
    Some((staging.uploaded.load(Relaxed), staging.dirty.load(Relaxed)))
}

/// The first level a title texture's staging buffer holds; `u32::MAX`
/// without one.
fn staged_from(resource: This) -> u32 {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref()
        .and_then(|map| map.get(&(resource as usize)))
        .map_or(u32::MAX, |s| s.first)
}

fn texture_same_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SAME").is_none_or(|v| v != "0"))
}

/// Whether the levels from `first` on of `resource`'s host copy were filled
/// from the bytes title memory holds now: an upload would bring nothing new.
/// (Of 787 repeated uploads of a frame that streams 398 were equal in every
/// byte, and a texture uploaded again costs a staging buffer, a detiling and
/// a copy more than this look.) `VICTORY_TEXTURE_SAME=0`: not asked.
pub(crate) fn unchanged(resource: This, first: u32) -> bool {
    if hash_fast_active() {
        return unchanged_fast(resource, first, false, false).0;
    }
    if !texture_same_enabled() {
        return false;
    }
    let Some(copy) = crate::resource::made_copy(resource) else {
        return false;
    };
    let Some(held) = *copy.holds.lock().unwrap_or_else(|e| e.into_inner()) else {
        return false;
    };
    let (from, held) = (held.from, held.hash);
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else {
        return false;
    };
    let Some(layout) = crate::resource::texture_layout(&desc) else {
        return false;
    };
    let layout = &layout.planes[0].layout;
    if from > crate::resource::read_from(layout, first).max(copy.base) {
        return false;
    }
    let size = layout.bytes_from(from) as usize;
    with_read(size, |read| {
        if crate::host::read_there(memory, read) == 0 {
            return false;
        }
        digest_scalar(read) == held
    })
}

/// Fast `unchanged` check (`VICTORY_TEX_HASH_FAST=1`): returns `(same, cached_print)`
/// where `cached_print` (when `need_print` is true) is `Some((at, span_len, print))`
/// ready for `Told::Recheck`, eliminating the duplicate post-`same` `fingerprint()` call.
pub(crate) fn unchanged_fast(
    resource: This,
    first: u32,
    need_print: bool,
    recheck_changed: bool,
) -> (bool, Option<(u64, u64, u64)>) {
    if !texture_same_enabled() {
        return (false, None);
    }
    let Some(copy) = crate::resource::made_copy(resource) else {
        return (false, None);
    };
    let Some(held_copy) = *copy.holds.lock().unwrap_or_else(|e| e.into_inner()) else {
        return (false, None);
    };
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else {
        return (false, None);
    };
    let Some(layout) = crate::resource::texture_layout(&desc) else {
        return (false, None);
    };
    let layout = &layout.planes[0].layout;
    let view_from = crate::resource::read_from(layout, first);
    if held_copy.from > view_from.max(copy.base) {
        return (false, None);
    }
    let size = layout.bytes_from(held_copy.from) as usize;
    let span_len = layout.bytes_from(view_from);
    let mut fast = held_copy.fast;
    let (same, print, updated) = check_memory_unchanged_mode(
        memory,
        size,
        span_len,
        held_copy.hash,
        &mut fast,
        need_print,
        recheck_changed,
        tex_simd_fast(),
    );
    if same && updated {
        let mut guard = copy.holds.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cur) = guard.as_mut()
            && cur.from == held_copy.from
            && cur.hash == held_copy.hash
        {
            cur.fast = fast;
        }
    }
    (same, print)
}

/// Core memory-verification engine for [`unchanged_fast`], factored out so unit
/// tests and microbenchmarks can exercise every path (in-place physical views,
/// live `MEM_WRITE_WATCH` dirty-page skip, partial mappings, and live writes)
/// without requiring a D3D12 device.
#[cfg(test)]
fn check_memory_unchanged(
    memory: *const u8,
    size: usize,
    span_len: u64,
    held: Digest,
    fast: &mut HeldFast,
    need_print: bool,
    recheck_changed: bool,
) -> (bool, Option<(u64, u64, u64)>, bool) {
    check_memory_unchanged_mode(
        memory,
        size,
        span_len,
        held,
        fast,
        need_print,
        recheck_changed,
        tex_simd_fast(),
    )
}

#[allow(clippy::too_many_arguments)]
fn check_memory_unchanged_mode(
    memory: *const u8,
    size: usize,
    span_len: u64,
    held: Digest,
    fast: &mut HeldFast,
    need_print: bool,
    recheck_changed: bool,
    simd: bool,
) -> (bool, Option<(u64, u64, u64)>, bool) {
    const WATCH_MIN_BYTES: usize = 64 << 10;
    let at = memory as u64;
    let start = memory as usize;
    let end = start.saturating_add(size);

    let matching_print = |p: Option<(u64, u64, u64)>| -> Option<(u64, u64, u64)> {
        if !need_print {
            return None;
        }
        p.filter(|&(pa, pl, _)| pa == at && pl == span_len)
    };

    // 1. Live write-watch dirty-page skip for large `MEM_WRITE_WATCH` textures:
    //    `writes_since_live` always polls `GetWriteWatch` directly (bypassing any
    //    standing `j.ahead` snapshot whose `j.ahead_asked` can advance on unrelated
    //    `wrote()` / `ask_rest()` calls) and notes dirty pages into `Journal`.
    if !recheck_changed
        && size >= WATCH_MIN_BYTES
        && fast.watch_asked != 0
        && fast.alloc_epoch == crate::watch::alloc_epoch()
        && let Some((now, changed)) = crate::watch::writes_since_live(start, end, fast.watch_asked)
        && !changed
        && now > fast.watch_asked
    {
        let mut updated = false;
        let print = if need_print {
            match matching_print(fast.print) {
                Some(p) => Some(p),
                None => {
                    let p = (at, span_len, fingerprint_fast_classified_mode(at, span_len, simd).0);
                    fast.print = Some(p);
                    updated = true;
                    Some(p)
                }
            }
        } else {
            None
        };
        return (true, print, updated);
    }

    // 2. Direct in-place hash for mapped physical views under `title_memory_reading_now()`:
    //    eliminates `fill(0)`, `safecopy`, and `shown_runs` Vec allocation (4x -> 1x traffic).
    //    Physical views are always hashed live (plain CPU writes do not bump runtime epochs).
    if let Some(_pin) = crate::watch::title_memory_reading_now()
        && can_read_in_place_range(start, size)
        && let Some(there) = crate::inplace::shown_bytes(start, size)
    {
        if there >= size as u64 {
            // SAFETY: `_pin` prevents view unmapping/remapping while held,
            // `can_read_in_place()` guarantees host-mapped views, and
            // `shown_bytes(start, size) >= size` covers `[memory, memory + size)`.
            let slice = unsafe { std::slice::from_raw_parts(memory, size) };
            if digest_fast_mode(slice, simd) != held {
                return (false, None, false);
            }
            let mut updated = false;
            let print = if need_print {
                match matching_print(fast.print) {
                    Some(p) => Some(p),
                    None if span_len as usize <= size => {
                        let p = (at, span_len, fingerprint_from_slice_mode(&slice[..span_len as usize], simd));
                        fast.print = Some(p);
                        updated = true;
                        Some(p)
                    }
                    None => None,
                }
            } else {
                None
            };
            return (true, print, updated);
        }
        // Partially mapped physical view: fall back to `read_there` (still using fast digest
        // and computing `fingerprint_from_slice_mode` from the buffer we already filled).
        drop(_pin);
        let (ok, computed_print) = with_read(size, |read| {
            if crate::host::read_there(memory, read) == 0 {
                return (false, None);
            }
            if digest_fast_mode(read, simd) != held {
                return (false, None);
            }
            let p = if need_print && span_len as usize <= size {
                Some((at, span_len, fingerprint_from_slice_mode(&read[..span_len as usize], simd)))
            } else {
                None
            };
            (true, p)
        });
        if !ok {
            return (false, None, false);
        }
        let mut updated = false;
        let print = if let Some(p) = computed_print {
            if fast.print != Some(p) {
                fast.print = Some(p);
                updated = true;
            }
            Some(p)
        } else {
            matching_print(fast.print)
        };
        return (true, print, updated);
    }

    // 3. Non-view memory (e.g. `MEM_WRITE_WATCH` `VirtualAlloc`), virtual views,
    //    or remapping in flight: record a live write-watch token BEFORE reading,
    //    and try `read_into` directly before falling back to `read_there` (avoids `fill(0)`).
    let alloc_epoch = crate::watch::alloc_epoch();
    let before_watch = if size >= WATCH_MIN_BYTES && !crate::watch::has_virtual_views_in(start, size) {
        crate::watch::writes_since_live(start, end, 0).map(|(now, _)| now)
    } else {
        None
    };

    let (ok, computed_print) = with_read(size, |read| {
        if !crate::host::read_into(memory, read) && crate::host::read_there(memory, read) == 0 {
            return (false, None);
        }
        if digest_fast_mode(read, simd) != held {
            return (false, None);
        }
        let p = if need_print {
            match matching_print(fast.print) {
                Some(p) => Some(p),
                None if span_len as usize <= size => {
                    Some((at, span_len, fingerprint_from_slice_mode(&read[..span_len as usize], simd)))
                }
                None => None,
            }
        } else {
            None
        };
        (true, p)
    });
    if !ok {
        return (false, None, false);
    }
    let mut updated = false;
    if let Some(asked) = before_watch
        && (fast.watch_asked != asked || fast.alloc_epoch != alloc_epoch)
    {
        fast.watch_asked = asked;
        fast.alloc_epoch = alloc_epoch;
        updated = true;
    }
    if let Some(p) = computed_print
        && fast.print != Some(p)
    {
        fast.print = Some(p);
        updated = true;
    }
    (true, computed_print.or_else(|| matching_print(fast.print)), updated)
}

/// Where the levels from `first` on of a title texture are: address and
/// bytes.
pub(crate) fn title_span(resource: This, first: u32) -> Option<(u64, u64)> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let layout = crate::resource::texture_layout(&desc)?;
    let layout = &layout.planes[0].layout;
    Some((memory as u64, layout.bytes_from(crate::resource::read_from(layout, first))))
}

pub(crate) fn is_staged(resource: This) -> bool {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref().is_some_and(|map| map.contains_key(&(resource as usize)))
}

/// The bytes of a title texture's memory, and whether all of it is mapped,
/// if the texture has been staged for upload.
/// (Whether it is mapped is asked only if `ask`; else it counts as mapped.)
/// Only of a texture at an address the title mapped
/// ([`crate::resource::at_title_address`]): the memory of any other is all
/// there while it lives. The pass over textures picked by index asked it of
/// every texture object it took, 20,000-57,000 every 5 seconds, most of them
/// read through tables (a question per 256 pages: 18-111 us for 1-16 MB,
/// milliseconds when the pages had left the working set, and each such page
/// read back into it), for 66 found not all there in a whole run
/// (coolfox-20261126-223059); the pass's unattributed time went with their
/// count, 13 us each. Of one at a title address, the runtime's views of
/// physical pages answer where they cover the memory ([`all_there`]: one
/// look, under a microsecond), as they do for placed textures
/// ([`mapped_bytes`]). `VICTORY_STAGED_ASK_ALL=1`: Windows is asked of every
/// texture, as before.
pub(crate) fn is_whole(resource: This, memory: *const u8, read: usize) -> bool {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ALL.get_or_init(|| std::env::var_os("VICTORY_STAGED_ASK_ALL").is_some_and(|v| v == "1")) {
        committed(memory, read)
    } else {
        !crate::resource::at_title_address(resource) || all_there(memory, read)
    }
}

pub(crate) fn staged(resource: This, ask: bool) -> Option<(u64, bool)> {
    let s = {
        let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref()?.get(&(resource as usize))?.clone()
    };
    let whole = !ask || is_whole(resource, s.memory, s.read);
    Some((s.read as u64, whole))
}

pub(crate) static MIXED_GAPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn mixed_gaps() -> bool {
    crate::asked_for!("VICTORY_TEX_MIXED_GAPS")
}

/// Physical views can prove full coverage. Check ordinary committed
/// memory as well when the views do not cover the range.
fn all_there(at: *const u8, len: usize) -> bool {
    all_there_with(at, len, mixed_gaps())
}

fn all_there_with(at: *const u8, len: usize, mixed: bool) -> bool {
    match by_views().then(|| crate::inplace::shown_bytes(at as usize, len)).flatten() {
        Some(there) if there >= len as u64 => true,
        Some(_) if !mixed => false,
        Some(_) => {
            MIXED_GAPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            committed(at, len)
        }
        None => committed(at, len),
    }
}

/// Whether how much of title memory is mapped is asked of the runtime's
/// views of physical pages first (`VICTORY_MAPPED_BY_VIEWS=0`: of Windows).
fn by_views() -> bool {
    static BY_VIEWS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BY_VIEWS.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_VIEWS").is_none_or(|v| v != "0"))
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if crate::watch::soft().is_some() {
        // Views the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`)
        // are committed as far as the title goes, and stay as they are;
        // Windows is asked about what lies between them.
        let runs = crate::watch::soft_runs(at as usize, len);
        if runs.is_empty() {
            return committed_there(at, len);
        }
        let (mut from, end) = (at as usize, at as usize + len);
        for (run, bytes) in runs {
            if run > from && !committed_there(from as *const u8, run - from) {
                return false;
            }
            from = run + bytes;
        }
        return from >= end || committed_there(from as *const u8, end - from);
    }
    // Memory the runtime mapped lazily is committed as far as the title
    // goes: made real before Windows is asked.
    crate::watch::materialize(at as usize, len);
    committed_there(at, len)
}

/// [`committed`], of memory the host has mapped or has not.
fn committed_there(at: *const u8, len: usize) -> bool {
    if by_query() {
        return committed_by_query(at, len);
    }
    if len == 0 {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

/// Whether the two questions above and below are put to `VirtualQuery`, as
/// they were (`VICTORY_COMMITTED_QUERY=1`). `VirtualQuery` answers with the
/// length of the run of pages in the same state, which it finds by walking
/// the page tables to the run's end: 8.8 ms for one question in the title's
/// 1.1 GB block (round 6). The pass over the heap's views asks three or
/// more of them for every texture slot that is due, 3,000 slots a frame
/// when the card has no room (run 75): that pass then ran 208-264 ms, and
/// while it ran the submitting thread's write-watch askings waited behind
/// the walks (run 76: 8-22 askings a frame of 6-21 ms each, 46-172 ms).
fn by_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMMITTED_QUERY").is_some_and(|v| v == "1"))
}

const KERNEL_PAGE: usize = 4096;

#[cfg(test)]
thread_local! {
    static MAPPED_BATCH_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether `mapped_bytes` batches 64 KiB block working-set probes into one
/// `K32QueryWorkingSetEx` call per 256 blocks (`VICTORY_MAPPED_BATCH=1`; off
/// when unset = baseline per-block `readable(lo, 1, true)` loop; port of
/// upstream `6a0cbe685` by Matheus and `421804a43` by ghptc).
fn mapped_batch() -> bool {
    #[cfg(test)]
    if let Some(v) = MAPPED_BATCH_IN_TEST.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BATCH").is_some_and(|v| v == "1"))
}

fn query_working_set(info: &mut [PSAPI_WORKING_SET_EX_INFORMATION]) -> bool {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a valid nonempty slice of the structures the query fills, in our own process.
    unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), info.as_mut_ptr().cast(), size_of_val(info) as u32) != 0 }
}

fn working_set_page_readable(entry: &PSAPI_WORKING_SET_EX_INFORMATION, asked: bool) -> bool {
    // SAFETY: bit 0 of the flags says whether the query found the page resident.
    let resident = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
    resident || crate::host::read_into(entry.VirtualAddress.cast(), &mut [0])
}

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        let asked = query_working_set(&mut info[..n]);
        for entry in &info[..n] {
            if working_set_page_readable(entry, asked) {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

/// A texture poll samples one kernel page per 64 KiB block. Batch the
/// same sparse addresses, and clip the first and last blocks to the span.
fn mapped_blocks(start: usize, end: usize) -> u64 {
    const BLOCK: usize = 64 << 10;
    let (mut block, mut there) = (start & !(BLOCK - 1), 0);
    // SAFETY: plain input/output data for the query.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    while block < end {
        let count = (1 + (end - 1 - block) / BLOCK).min(info.len());
        let entries = &mut info[..count];
        for (i, entry) in entries.iter_mut().enumerate() {
            let lo = (block + i * BLOCK).max(start);
            entry.VirtualAddress = (lo & !(KERNEL_PAGE - 1)) as *mut _;
        }
        let asked = query_working_set(entries);
        for entry in entries {
            let lo = block.max(start);
            let hi = block.saturating_add(BLOCK).min(end);
            // A failed batch may still be answerable one page at a time.
            let mapped = if asked || count == 1 {
                working_set_page_readable(entry, asked)
            } else {
                readable(lo, 1, true).0 == 1
            };
            if mapped {
                there += (hi - lo) as u64;
            }
            block = block.saturating_add(BLOCK);
        }
    }
    there
}

fn committed_by_query(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut p = at as usize;
    let end = p + len;
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT {
            return false;
        }
        p = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries for the
/// slots whose texture is away, which are asked again and again).
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    // Streamed textures lie in views of physical pages, of which the runtime
    // knows which are there: one look, where the host was asked for every
    // 64 KiB of the texture (and once more for each that is not there).
    // `VICTORY_MAPPED_BY_VIEWS=0`: the host is asked, as before.
    if by_views()
        && let Some(there) = crate::inplace::shown_bytes(start, len)
    {
        return there;
    }
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }
    if !by_query() {
        static BY_PAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *BY_PAGE.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_PAGE").is_some_and(|v| v == "1")) {
            // By page, without the walk: whole pages, cut to the range.
            let (there, _) = readable(start, len, false);
            return (there as u64 * 4096).min(len as u64);
        }
        // By 64 KiB block, one page asked of each: the title's memory is
        // mapped in blocks of that size (the console's page), and the
        // answer is a measure of how much of a texture has arrived, not a
        // promise that every byte can be read (the upload reads through the
        // kernel). By page, a texture half there cost a failed kernel read
        // for each of its missing pages, every frame it stayed due: 1,663
        // textures "uploaded in part" kept the pass over the heap's views at
        // 90-160 ms a frame (run 81). `VICTORY_MAPPED_BY_PAGE=1`: by page.
        if mapped_batch() || tex_simd_fast() {
            return mapped_blocks(start, end);
        }
        const BLOCK: usize = 64 << 10;
        let mut there = 0u64;
        let mut block = start & !(BLOCK - 1);
        while block < end {
            let (lo, hi) = (block.max(start), block.saturating_add(BLOCK).min(end));
            if readable(lo, 1, true).0 == 1 {
                there += (hi - lo) as u64;
            }
            block = block.saturating_add(BLOCK);
        }
        return there;
    }
    let (mut p, mut there) = (start, 0u64);
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
        if n == 0 || next <= p {
            break;
        }
        if info.State == MEM_COMMIT {
            there += (next - p) as u64;
        }
        p = next;
    }
    there
}

/// Allocates one mapped D3D12 upload buffer (from `pool::STAGING` when it fits,
/// else a standalone upload buffer) and increments `STAGED[0..1]`.
fn alloc_upload_buf(
    upload_bytes: u64,
    resource_id: usize,
    zero_now: bool,
    speculative: bool,
) -> Option<(Arc<UploadBuf>, bool)> {
    let host = host()?;
    let pooled_piece = if zero_now {
        crate::pool::staging(host, upload_bytes).map(|(p, b, s, d)| (p, b, s, d, false))
    } else {
        crate::pool::staging_raw(host, upload_bytes)
    };
    let (piece, buffer, base, data, needs_zero) = match pooled_piece {
        Some((piece, buffer, base, data, needs_zero)) => (Some(piece), buffer, base, data, needs_zero),
        None => {
            if crate::residency::upload_refused()
                || (speculative && !crate::residency::allow_staging_growth(false))
            {
                crate::residency::note_staging_deferred();
                return None;
            }
            let (buffer, data) = host.upload_buffer(upload_bytes)?;
            crate::host::name(&buffer, || format!("staging of {resource_id:#x} ({upload_bytes} B)"));
            (None, buffer, 0, data, false)
        }
    };
    STAGED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    STAGED[1].fetch_add(upload_bytes, std::sync::atomic::Ordering::Relaxed);
    Some((
        Arc::new(UploadBuf {
            buffer,
            base,
            _piece: piece,
            data,
            bytes: upload_bytes,
        }),
        needs_zero,
    ))
}

/// The staging state of a title texture, made on first use.
fn staging(resource: This, copy: &crate::resource::HostTexture, first: u32) -> Option<Arc<Staging>> {
    // Asked before the table is locked: the sweep lets go of a staging
    // buffer with its texture's host side locked, in that order.
    let on_demand = crate::resource::host_tiled(resource).is_some();
    let want_transient = should_use_transient(
        tex_copies_release(),
        prelude_uploads(),
        BAKING.get(),
        on_demand,
        PICKING.get().is_some(),
        false,
    );
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(Default::default);
    if let Some(s) = map.get(&(resource as usize))
        && s.first <= first.max(copy.base)
        && s.serial == copy.serial
        && (!s.transient || want_transient)
    {
        return Some(s.clone());
    }
    let s = make_staging(resource, copy, first, on_demand, true, want_transient)?;
    let memory = s.memory as usize;
    map.insert(resource as usize, s.clone());
    live_add(resource as usize, memory);
    Some(s)
}

/// Detached staging state for a one-shot `UPLOAD_AHEAD` job
/// (`VICTORY_UPLOAD_AHEAD_MORE=1`): bypasses the global `STAGING` map and
/// `LIVE` index, and defers reused upload-memory zeroing to the background
/// copy-queue worker ([`Staging::zero_if_needed`]).
pub(crate) fn staging_detached(resource: This, copy: &crate::resource::HostTexture, first: u32) -> Option<Arc<Staging>> {
    if crate::resource::host_tiled(resource).is_some() {
        return None;
    }
    make_staging(resource, copy, first, false, false, false)
}

fn make_staging(
    resource: This,
    copy: &crate::resource::HostTexture,
    first: u32,
    on_demand: bool,
    zero_now: bool,
    want_transient: bool,
) -> Option<Arc<Staging>> {
    let texture = &copy.texture;
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone())
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if layout.desc.swizzle.xor() {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let level0 = copy.base;
    let mips = level0 + u32::from(d.MipLevels);
    let first = crate::resource::read_from(&layout, first).max(level0).min(mips - 1);
    let read = layout.bytes_from(first) as usize;
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        mips - first
    } else {
        (mips - first) * u32::from(d.DepthOrArraySize)
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            first - level0,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    // On the card's way (`VICTORY_GPU_DETILE`): the dispatches, if every
    // subresource can be detiled so, and the buffer they write. Only full
    // textures starting at mip 0 use the GPU path so `footprints` matches
    // `0..mips` per slice and the upload buffer begins at GPU offset 0.
    let gpu = if first == 0 && level0 == 0 && crate::gpudetile::on() && crate::gpudetile::detiler().is_some() {
        let raw = crate::gpudetile::raw_layout(&layout);
        let jobs = crate::gpudetile::jobs(&layout, &footprints, &rows, mips, &raw);
        let linear = jobs.as_ref().and_then(|_| linear_buffer(host, total));
        match (jobs, linear) {
            (Some(jobs), Some((linear, pooled))) => {
                crate::gpudetile::STATS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Some(Gpu { linear, pooled, raw, jobs, recorded: std::sync::atomic::AtomicU64::new(0) })
            }
            _ => {
                crate::gpudetile::STATS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                None
            }
        }
    } else {
        None
    };
    let upload_bytes = gpu.as_ref().map_or(total, |g| g.raw.bytes);
    let transient = want_transient && gpu.is_none();
    let (eager, needs_zero) = if transient {
        (None, false)
    } else {
        let pooled_piece = if gpu.is_some() {
            None
        } else if zero_now {
            crate::pool::staging(host, upload_bytes).map(|(p, b, s, d)| (p, b, s, d, false))
        } else {
            crate::pool::staging_raw(host, upload_bytes)
        };
        let (piece, buffer, base, data, needs_zero) = match pooled_piece {
            Some((piece, buffer, base, data, needs_zero)) => (Some(piece), buffer, base, data, needs_zero),
            None => {
                let speculative = PICKING.get().is_some() && !BAKING.get();
                if crate::residency::upload_refused()
                    || (speculative && !crate::residency::allow_staging_growth(false))
                {
                    crate::residency::note_staging_deferred();
                    return None;
                }
                let (buffer, data) = host.upload_buffer(upload_bytes)?;
                crate::host::name(&buffer, || {
                    format!(
                        "staging of {resource:?} {}x{}x{} f{}",
                        d.Width, d.Height, d.DepthOrArraySize, d.Format.0
                    )
                });
                (None, buffer, 0, data, false)
            }
        };
        if let Some(gpu) = &gpu {
            // SAFETY: a new staging buffer of `raw.bytes` (all zeros: the
            // texture reads as zeros until its first detiling, as on the PC's
            // way) that nothing else holds.
            unsafe { crate::gpudetile::write_tables(&layout, &gpu.raw, data) };
        }
        STAGED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        STAGED[1].fetch_add(upload_bytes, std::sync::atomic::Ordering::Relaxed);
        (
            Some(Arc::new(UploadBuf {
                buffer,
                base,
                _piece: piece,
                data,
                bytes: upload_bytes,
            })),
            needs_zero,
        )
    };
    tracing::debug!(?desc, total, transient, "texture contents uploaded from title memory");
    Some(Arc::new(Staging {
        eager,
        transient_upload: Mutex::default(),
        has_hot_uploads: std::sync::atomic::AtomicBool::new(false),
        transient,
        resource_id: resource as usize,
        #[cfg(feature = "diagnostics")]
        size: upload_bytes,
        footprints,
        rows,
        layout,
        mips,
        first,
        level0,
        read,
        serial: copy.serial,
        holds: copy.holds.clone(),
        once: std::sync::atomic::AtomicBool::new(once() && !on_demand && PICKING.get().is_some()),
        bytes: upload_bytes,
        memory,
        last: Mutex::default(),
        dirty: std::sync::atomic::AtomicBool::new(true),
        uploaded: std::sync::atomic::AtomicBool::new(false),
        used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        expected: std::sync::atomic::AtomicU64::new(0),
        on_demand,
        detiled: std::sync::atomic::AtomicU32::new(0),
        judged: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
        waiting: std::sync::atomic::AtomicU64::new(0),
        exact: std::sync::atomic::AtomicBool::new(BAKING.get()),
        gpu,
        needs_zero: std::sync::atomic::AtomicBool::new(needs_zero),
        refresh_incomplete: std::sync::atomic::AtomicBool::new(false),
    }))
}

/// Read-only pre-check matching [`unchanged`] for parallel texture-pass workers
/// (`VICTORY_TEXPAR`): returns `Some((copy_serial, is_unchanged))` only when
/// `resource` already has a host copy covering `first` (so `want_level` +
/// `host_resource_for_upload` will not grow it to a finer mip). Returns `None`
/// when the check must run serially after `host_resource_for_upload`.
pub(crate) fn unchanged_precheck(resource: This, first: u32) -> Option<(u64, bool)> {
    let copy = crate::resource::made_copy(resource)?;
    let (_, desc) = crate::resource::texture_memory(resource)?;
    let layout = crate::resource::texture_layout(&desc)?;
    let need = crate::resource::read_from(&layout.planes[0].layout, first);
    if copy.base > need {
        return None;
    }
    let serial = copy.serial;
    Some((serial, unchanged(resource, first)))
}

/// Combined read-only pre-check for `VICTORY_TEXPAR=1` + `VICTORY_TEX_SIMD_FAST=1`:
/// verifies whether `resource` is unchanged AND returns its cached/computed
/// `(at, span_len, fingerprint)` in a single pass, avoiding the duplicate
/// `fingerprint()` read/hash in `texture::par::prepare_one`.
pub(crate) fn unchanged_precheck_with_print(
    resource: This,
    first: u32,
    need_print: bool,
    recheck_changed: bool,
) -> Option<(u64, bool, Option<(u64, u64, u64)>)> {
    let copy = crate::resource::made_copy(resource)?;
    let (_, desc) = crate::resource::texture_memory(resource)?;
    let layout = crate::resource::texture_layout(&desc)?;
    let need = crate::resource::read_from(&layout.planes[0].layout, first);
    if copy.base > need {
        return None;
    }
    let serial = copy.serial;
    let (same, print) = unchanged_fast(resource, first, need_print, recheck_changed);
    Some((serial, same, print))
}

/// Builds a detached [`Staging`] buffer (layout, `GetCopyableFootprints`,
/// optional GPU detile tables, and pooled/committed upload memory allocation +
/// zeroing) without holding the global `STAGING` mutex. Intended for parallel
/// worker preparation in `VICTORY_TEXPAR`; returns `(staging, deferred)`.
pub(crate) fn build_staging_detached(
    resource: This,
    copy: &crate::resource::HostTexture,
    first: u32,
    picking: Option<u64>,
    baking: bool,
) -> (Option<Arc<Staging>>, bool) {
    struct ThreadState {
        picking: Option<u64>,
        baking: bool,
    }
    impl Drop for ThreadState {
        fn drop(&mut self) {
            PICKING.set(self.picking);
            BAKING.set(self.baking);
        }
    }
    let _guard = ThreadState { picking: PICKING.replace(picking), baking: BAKING.replace(baking) };
    let _ = crate::residency::take_staging_deferred();
    let made = build_staging_detached_inner(resource, copy, first);
    let deferred = crate::residency::take_staging_deferred();
    (made, deferred)
}

fn build_staging_detached_inner(
    resource: This,
    copy: &crate::resource::HostTexture,
    first: u32,
) -> Option<Arc<Staging>> {
    let texture = &copy.texture;
    let on_demand = crate::resource::host_tiled(resource).is_some();
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone()) else {
        once!(?desc, "texture contents without a console layout not uploaded");
        return None;
    };
    if layout.desc.swizzle.xor() {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let level0 = copy.base;
    let mips = level0 + u32::from(d.MipLevels);
    let first = crate::resource::read_from(&layout, first).max(level0).min(mips - 1);
    let read = layout.bytes_from(first) as usize;
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        mips - first
    } else {
        (mips - first) * u32::from(d.DepthOrArraySize)
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources; `GetCopyableFootprints` is free-threaded.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            first - level0,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    let gpu = if first == 0 && level0 == 0 && crate::gpudetile::on() && crate::gpudetile::detiler().is_some() {
        let raw = crate::gpudetile::raw_layout(&layout);
        let jobs = crate::gpudetile::jobs(&layout, &footprints, &rows, mips, &raw);
        let linear = jobs.as_ref().and_then(|_| linear_buffer(host, total));
        match (jobs, linear) {
            (Some(jobs), Some((linear, pooled))) => {
                crate::gpudetile::STATS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Some(Gpu { linear, pooled, raw, jobs, recorded: std::sync::atomic::AtomicU64::new(0) })
            }
            _ => {
                crate::gpudetile::STATS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                None
            }
        }
    } else {
        None
    };
    let upload_bytes = gpu.as_ref().map_or(total, |g| g.raw.bytes);
    let pooled_piece = if gpu.is_some() { None } else { crate::pool::staging(host, upload_bytes) };
    let (piece, buffer, base, data) = match pooled_piece {
        Some((piece, buffer, base, data)) => (Some(piece), buffer, base, data),
        None => {
            let speculative = PICKING.get().is_some() && !BAKING.get();
            if crate::residency::upload_refused()
                || (speculative && !crate::residency::allow_staging_growth(false))
            {
                crate::residency::note_staging_deferred();
                return None;
            }
            let (buffer, data) = host.upload_buffer(upload_bytes)?;
            crate::host::name(&buffer, || {
                format!("staging of {resource:?} {}x{}x{} f{}", d.Width, d.Height, d.DepthOrArraySize, d.Format.0)
            });
            (None, buffer, 0, data)
        }
    };
    if let Some(gpu) = &gpu {
        // SAFETY: a fresh staging buffer owned exclusively by this detached `Staging`.
        unsafe { crate::gpudetile::write_tables(&layout, &gpu.raw, data) };
    }
    tracing::debug!(?desc, total, "texture contents staged in parallel from title memory");
    STAGED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    STAGED[1].fetch_add(upload_bytes, std::sync::atomic::Ordering::Relaxed);
    Some(Arc::new(Staging {
        eager: Some(Arc::new(UploadBuf {
            buffer,
            base,
            _piece: piece,
            data,
            bytes: upload_bytes,
        })),
        transient_upload: Mutex::default(),
        has_hot_uploads: std::sync::atomic::AtomicBool::new(false),
        transient: false,
        resource_id: resource as usize,
        #[cfg(feature = "diagnostics")]
        size: upload_bytes,
        footprints,
        rows,
        layout,
        mips,
        first,
        level0,
        read,
        serial: copy.serial,
        holds: copy.holds.clone(),
        once: std::sync::atomic::AtomicBool::new(once() && !on_demand && PICKING.get().is_some()),
        bytes: upload_bytes,
        memory,
        last: Mutex::default(),
        dirty: std::sync::atomic::AtomicBool::new(true),
        uploaded: std::sync::atomic::AtomicBool::new(false),
        used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        expected: std::sync::atomic::AtomicU64::new(0),
        on_demand,
        detiled: std::sync::atomic::AtomicU32::new(0),
        judged: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
        waiting: std::sync::atomic::AtomicU64::new(0),
        exact: std::sync::atomic::AtomicBool::new(BAKING.get()),
        gpu,
        needs_zero: std::sync::atomic::AtomicBool::new(false),
        refresh_incomplete: std::sync::atomic::AtomicBool::new(false),
    }))
}

/// Installs a worker-prepared [`Staging`] into `STAGING` if `resource` is not
/// already staged for `first`/`copy.serial`. Returns `true` if installed (and
/// `false` if another path already staged it, in which case `prepared` drops).
pub(crate) fn install_prepared_staging(
    resource: This,
    copy: &crate::resource::HostTexture,
    first: u32,
    prepared: Arc<Staging>,
) -> bool {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(Default::default);
    if let Some(s) = map.get(&(resource as usize))
        && s.first <= first.max(copy.base)
        && s.serial == copy.serial
    {
        return false;
    }
    let mem = prepared.memory as usize;
    map.insert(resource as usize, prepared);
    live_add(resource as usize, mem);
    true
}

#[cfg(test)]
mod title_memory_tests {
    use super::with_title;

    struct BatchGuard(Option<bool>);

    impl BatchGuard {
        fn set(on: bool) -> Self {
            Self(super::MAPPED_BATCH_IN_TEST.replace(Some(on)))
        }
    }

    impl Drop for BatchGuard {
        fn drop(&mut self) {
            super::MAPPED_BATCH_IN_TEST.set(self.0);
        }
    }

    #[test]
    fn mapped_blocks_matches_individual_reads_across_batches() {
        use super::{KERNEL_PAGE, mapped_blocks, readable};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE,
            VirtualAlloc, VirtualFree,
        };
        const BLOCK: usize = 64 << 10;
        const SIZE: usize = 258 * BLOCK;
        // SAFETY: this reservation belongs to the test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        assert!(base.is_multiple_of(BLOCK));
        let start = base + KERNEL_PAGE + 17;
        let end = base + SIZE - BLOCK + 23;
        let pages = [base + KERNEL_PAGE, base + 4 * BLOCK, base + 256 * BLOCK, base + 257 * BLOCK];
        for page in pages {
            // SAFETY: each page lies inside our reservation.
            assert_eq!(unsafe { VirtualAlloc(page as *const _, KERNEL_PAGE, MEM_COMMIT, PAGE_READWRITE) } as usize, page);
        }
        let reference = || {
            (base..end).step_by(BLOCK).map(|block| {
                let lo = block.max(start);
                if readable(lo, 1, true).0 == 1 {
                    (block + BLOCK).min(end) - lo
                } else {
                    0
                }
            }).sum::<usize>() as u64
        };
        let expected = (3 * BLOCK - KERNEL_PAGE - 17 + 23) as u64;
        assert_eq!(mapped_blocks(start, end), expected);
        assert_eq!(mapped_blocks(start, end), reference());
        // Verify `mapped_bytes` with switch OFF vs ON returns identical byte counts.
        {
            let _off = BatchGuard::set(false);
            let off_val = super::mapped_bytes(start as *const u8, end - start);
            drop(_off);
            let _on = BatchGuard::set(true);
            let on_val = super::mapped_bytes(start as *const u8, end - start);
            assert_eq!(off_val, expected);
            assert_eq!(on_val, off_val);
        }
        // SAFETY: the page and the entire reservation are still ours.
        unsafe {
            assert_ne!(VirtualFree(pages[2] as *mut _, KERNEL_PAGE, MEM_DECOMMIT), 0);
            assert_eq!(mapped_blocks(start, end), expected - BLOCK as u64);
            assert_eq!(mapped_blocks(start, end), reference());
            assert_ne!(VirtualFree(base as *mut _, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn mapped_bytes_counts_sparse_blocks_across_batches() {
        use windows_sys::Win32::System::Memory::*;
        const BLOCK: usize = 64 << 10;
        const BLOCKS: usize = 270;
        let _on = BatchGuard::set(true);
        // SAFETY: our own reservation; committed blocks are freed below.
        unsafe {
            let base =
                VirtualAlloc(std::ptr::null(), BLOCKS * BLOCK, MEM_RESERVE, PAGE_NOACCESS)
                    .cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(super::mapped_bytes(base, BLOCKS * BLOCK), 0);

            for idx in [0, 130, 265] {
                let ptr = base.add(idx * BLOCK);
                assert_eq!(
                    VirtualAlloc(ptr.cast(), BLOCK, MEM_COMMIT, PAGE_READWRITE),
                    ptr.cast()
                );
                if idx == 130 {
                    ptr.write(1);
                }
            }
            let skip = 123usize;
            let cut = 500usize;
            assert_eq!(
                super::mapped_bytes(base.add(skip), BLOCKS * BLOCK - skip - cut),
                (3 * BLOCK - skip) as u64
            );
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// CPU microbenchmark: batched `mapped_blocks` vs baseline per-64 KiB
    /// `readable(lo, 1, true)` loop on a 16 MiB (256-block) committed texture.
    #[test]
    #[ignore]
    fn bench_mapped_blocks_vs_individual() {
        use windows_sys::Win32::System::Memory::*;
        const BLOCK: usize = 64 << 10;
        const BLOCKS: usize = 256; // 16 MiB texture
        const ITERS: usize = 1_000;
        // SAFETY: our own allocation, freed at the end.
        let base = unsafe {
            let p = VirtualAlloc(std::ptr::null(), BLOCKS * BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>();
            assert!(!p.is_null());
            for b in 0..BLOCKS {
                p.add(b * BLOCK).write(b as u8);
            }
            p
        };
        let len = BLOCKS * BLOCK;
        let t_off = {
            let _g = BatchGuard::set(false);
            let t0 = std::time::Instant::now();
            let mut sum = 0u64;
            for _ in 0..ITERS {
                sum += super::mapped_bytes(base, len);
            }
            assert_eq!(sum, (ITERS as u64) * (len as u64));
            t0.elapsed()
        };
        let t_on = {
            let _g = BatchGuard::set(true);
            let t0 = std::time::Instant::now();
            let mut sum = 0u64;
            for _ in 0..ITERS {
                sum += super::mapped_bytes(base, len);
            }
            assert_eq!(sum, (ITERS as u64) * (len as u64));
            t0.elapsed()
        };
        eprintln!(
            "bench_mapped_blocks_vs_individual (16 MiB / 256 blocks, {ITERS} iters):\n  OFF (per-block): {:.2} ms ({:.2} us/call)\n  ON  (batched):   {:.2} ms ({:.2} us/call)\n  speedup: {:.2}x",
            t_off.as_secs_f64() * 1e3,
            t_off.as_secs_f64() * 1e6 / ITERS as f64,
            t_on.as_secs_f64() * 1e3,
            t_on.as_secs_f64() * 1e6 / ITERS as f64,
            t_off.as_secs_f64() / t_on.as_secs_f64().max(1e-9),
        );
        // SAFETY: our allocation.
        unsafe { assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0) };
    }

    /// Whether memory is all there is answered by the runtime's views of
    /// physical pages where they lie, and by Windows where none does.
    #[test]
    fn all_there_asks_the_views_where_they_lie() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const BLOCK: usize = 64 << 10;
        // SAFETY: a reservation of our own, its first two blocks committed.
        let at = unsafe {
            let at = VirtualAlloc(std::ptr::null(), 4 * BLOCK, MEM_RESERVE, PAGE_READWRITE);
            VirtualAlloc(at, 2 * BLOCK, MEM_COMMIT, PAGE_READWRITE);
            at as usize
        };
        let there = |len| super::all_there(at as *const u8, len);
        assert!(there(2 * BLOCK));
        assert!(!there(3 * BLOCK));
        // The runtime's views of the first two blocks answer for them.
        for block in 0..2 {
            crate::title_memory_view(at + block * BLOCK, BLOCK, 9, 0);
        }
        assert!(there(2 * BLOCK));
        assert!(!there(3 * BLOCK));
        crate::inplace::views_gone(at, 4 * BLOCK);
        // SAFETY: our reservation, released whole.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn sparse_read_keeps_committed_bytes_outside_registered_views() {
        use windows_sys::Win32::System::Memory::*;
        const BLOCK: usize = 64 << 10;
        // SAFETY: this test owns the reservation and only writes committed blocks.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), 5 * BLOCK, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!at.is_null());
            for (block, value) in [(0, 0x11), (2, 0x22), (3, 0x33), (4, 0x44)] {
                let page = at.add(block * BLOCK);
                assert_eq!(VirtualAlloc(page.cast(), BLOCK, MEM_COMMIT, PAGE_READWRITE), page.cast());
                page.write_bytes(value, BLOCK);
            }
            crate::title_memory_view(at as usize + 2 * BLOCK, BLOCK, at as usize, 0);
            crate::title_memory_view(at as usize + 4 * BLOCK, BLOCK, at as usize, BLOCK as u64);
            let mut out = vec![0xee; 5 * BLOCK];
            assert_eq!(crate::host::read_there_with(at, &mut out, false), 2 * BLOCK);
            let got = crate::host::read_there_with(at, &mut out, true);
            let all_there = super::all_there_with(at.add(2 * BLOCK), 3 * BLOCK, true);
            let with_hole = super::all_there_with(at, 5 * BLOCK, true);
            crate::inplace::views_gone(at as usize, 5 * BLOCK);
            assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);

            assert_eq!(got, 4 * BLOCK);
            for (part, value) in out.chunks_exact(BLOCK).zip([0x11, 0, 0x22, 0x33, 0x44]) {
                assert!(part.iter().all(|&byte| byte == value));
            }
            assert!(all_there);
            assert!(!with_hole);
        }
    }

    /// Title memory whose tail is reserved and not committed reads through
    /// the copy as its bytes and then zeros, without a fault; so does
    /// memory a page of which is taken away between two reads, and the
    /// zeros are zeros whatever the read buffer held before.
    #[test]
    fn an_uncommitted_tail_reads_as_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const HEAD: usize = 0xb_0000;
        const SIZE: usize = 0x20_0000;
        // SAFETY: a private reservation of our own; only committed pages
        // are written in place, and nothing else reads them in place.
        unsafe {
            // The read buffer holds something else first.
            let other = vec![0x77u8; SIZE];
            with_title(other.as_ptr(), SIZE, |bytes| assert!(bytes.iter().all(|&b| b == 0x77)));
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(VirtualAlloc(base.cast(), HEAD, MEM_COMMIT, PAGE_READWRITE), base.cast());
            base.write_bytes(0x5a, HEAD);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..HEAD].iter().all(|&b| b == 0x5a), "what is mapped");
                assert!(bytes[HEAD..].iter().all(|&b| b == 0), "what is not: zeros");
            });
            // The title takes a page in the middle away: zeros from then
            // on, the rest as before.
            assert_ne!(VirtualFree(base.add(0x4_0000).cast(), 0x1_0000, MEM_DECOMMIT), 0);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..0x4_0000].iter().all(|&b| b == 0x5a));
                assert!(bytes[0x4_0000..0x5_0000].iter().all(|&b| b == 0));
                assert!(bytes[0x5_0000..HEAD].iter().all(|&b| b == 0x5a));
                assert!(bytes[HEAD..].iter().all(|&b| b == 0));
            });
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// The texture both device-loss runs named last (16 texels wide, 4 or 8
    /// high, format 10, layout 0x100, console flags 0x300000; its memory
    /// began 0x300 into a page in run 73 and 0x700 in run 72, and here also
    /// 0xf00, so that a page line runs through it): what the detiling is
    /// given and what it writes are the same read in place and read through
    /// the copy, and the rows it writes end where the staging buffer the
    /// host sizes for it ends (896 bytes for 4 rows of 128 bytes 256 apart,
    /// 1,920 for 8).
    #[test]
    fn the_small_texture_of_runs_72_and_73_detiles_the_same_both_ways() {
        use windows_sys::Win32::System::Memory::*;
        for (height, within) in [(4u32, 0x300usize), (8, 0x700), (4, 0xf00), (8, 0xf00)] {
            // The description as the log printed it, word for word.
            let words: [u32; 14] = [3, 0, 0, 0, 16, 0, height, 65537, 10, 1, 0, 256, 3_145_728, 0];
            // SAFETY: fourteen words are a resource description (56 bytes,
            // plain numbers).
            let desc: crate::resource::ResourceDesc = unsafe { std::mem::transmute(words) };
            let layout = crate::resource::texture_layout(&desc)
                .expect("a console layout")
                .planes[0]
                .layout
                .clone();
            let size = layout.size as usize;
            let (row, pitch) = (16 * 8, 256usize);
            assert!(size >= row * height as usize, "the layout holds every texel");
            // Committed pages and a reserved one after them; the texture
            // begins `within` bytes into the first, as the title placed it.
            // SAFETY: our own reservation; the committed part is written
            // and read in place, by this thread alone.
            unsafe {
                let pages = size.div_ceil(4096) + 1;
                let base = VirtualAlloc(std::ptr::null(), (pages + 1) * 4096, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
                assert!(!base.is_null());
                assert_eq!(VirtualAlloc(base.cast(), pages * 4096, MEM_COMMIT, PAGE_READWRITE), base.cast());
                for i in 0..pages * 4096 {
                    base.add(i).write((i * 7 + i / 251) as u8);
                }
                let memory = base.add(within);
                let in_place = std::slice::from_raw_parts(memory, size);
                // The bytes: the same in place and through the copy.
                with_title(memory, size, |copied| assert_eq!(copied, in_place));
                // What the detiling writes: the same, and inside the bytes
                // the host's staging buffer for this texture has.
                let staged = (height as usize - 1) * pitch + row;
                assert_eq!(staged, if height == 4 { 896 } else { 1920 });
                let detile = |tiled: &[u8]| {
                    // The slice `Staging::detile` hands over: whole rows.
                    let mut linear = vec![0xeeu8; pitch * height as usize];
                    layout
                        .detile(tiled, 0, 0, &mut linear, pitch, pitch * height as usize)
                        .expect("detiled");
                    linear
                };
                let direct = detile(in_place);
                let through = with_title(memory, size, |copied| detile(copied));
                assert_eq!(direct, through);
                for y in 0..height as usize {
                    assert!(direct[y * pitch..][..row].iter().any(|&b| b != 0xee), "row {y} written");
                    assert!(direct[y * pitch + row..(y + 1) * pitch].iter().all(|&b| b == 0xee), "nothing past row {y}");
                }
                // A buffer of exactly the staged bytes is enough.
                let mut exact = vec![0u8; staged];
                layout
                    .detile(in_place, 0, 0, &mut exact, pitch, pitch * height as usize)
                    .expect("the staging buffer's bytes are enough");
                assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
            }
        }
    }
}

/// [`claim_upload`] (ported from Belobug/VIctory-Belobug-AMD 5d6bd84).
#[cfg(test)]
mod prelude_upload_tests {
    use super::claim_upload;
    use std::sync::atomic::{AtomicBool, Ordering::Release};

    /// The first upload is claimed, a second list of the submission skips,
    /// an unchanged texture skips, a changed one is claimed in the same
    /// submission, every time it changes.
    #[test]
    fn first_upload_clean_skip_and_immediate_same_frame_reupload() {
        let uploaded = AtomicBool::new(false);
        let dirty = AtomicBool::new(true);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(true));
        assert_eq!(claim_upload(&uploaded, &dirty), None);
        assert_eq!(claim_upload(&uploaded, &dirty), None);
        dirty.store(true, Release);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(false));
        dirty.store(true, Release);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(false));
    }

    /// A ring of three buffers written in turn (a video's) never shows a
    /// picture older than the one its buffer holds, a held picture
    /// included.
    #[test]
    fn three_buffer_ring_never_displays_stale_frame() {
        let ring: [(AtomicBool, AtomicBool); 3] = std::array::from_fn(|_| (AtomicBool::new(false), AtomicBool::new(true)));
        let mut shown = [0u32; 3];
        let schedule = [
            (0, 1, true),
            (1, 2, true),
            (2, 3, true),
            (0, 4, true),
            (1, 5, true),
            (1, 5, false),
            (2, 6, true),
            (0, 7, true),
            (1, 8, true),
            (2, 9, true),
            (0, 10, true),
            (1, 11, true),
        ];
        for (slot, picture, changed) in schedule {
            let (uploaded, dirty) = &ring[slot];
            if changed {
                dirty.store(true, Release);
            }
            if claim_upload(uploaded, dirty).is_some() {
                shown[slot] = picture;
            }
            assert_eq!(shown[slot], picture, "slot {slot} shows picture {} instead of {picture}", shown[slot]);
        }
    }
}

/// How long this PC's card takes to make the allocations a staged texture needs, for
/// `cargo test -p victory-gpu allocation_costs -- --ignored --nocapture`.
#[cfg(test)]
mod allocation_costs {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn texture(size: u32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size),
            Height: size,
            DepthOrArraySize: 1,
            MipLevels: 0,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    fn buffer(size: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        }
    }

    fn committed(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, flags: D3D12_HEAP_FLAGS, desc: &D3D12_RESOURCE_DESC) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let state = if kind == D3D12_HEAP_TYPE_UPLOAD { D3D12_RESOURCE_STATE_GENERIC_READ } else { D3D12_RESOURCE_STATE_COMMON };
        let mut out = None;
        // SAFETY: plain creation.
        unsafe { device.CreateCommittedResource(&heap, flags, desc, state, None, &mut out) }.expect("committed");
        out.unwrap()
    }

    fn timed(what: &str, n: usize, threads: usize, make: &(dyn Fn(usize) -> ID3D12Resource + Sync)) {
        let began = std::time::Instant::now();
        let all: Vec<_> = std::thread::scope(|s| {
            (0..threads)
                .map(|t| s.spawn(move || (t..n).step_by(threads).map(make).collect::<Vec<_>>()))
                .collect::<Vec<_>>()
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        let took = began.elapsed().as_secs_f64() * 1e3;
        println!("{what}, {threads} thread(s): {n} in {took:.1} ms, {:.0} us each", took * 1e3 / n as f64);
        drop(all);
    }

    /// What a look at how much of a texture is there costs: by questions to
    /// the host, and by the runtime's record of its views.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn look_costs() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const BLOCK: usize = 64 << 10;
        for (name, blocks, there) in [("350 KB, all there", 6, 6), ("22 MB, all there", 350, 350), ("22 MB, 1 MB there", 350, 16)] {
            let make = || {
                // SAFETY: a reservation of our own, of which the first part
                // is committed and touched.
                unsafe {
                    let at = VirtualAlloc(std::ptr::null(), blocks * BLOCK, MEM_RESERVE, PAGE_READWRITE);
                    VirtualAlloc(at, there * BLOCK, MEM_COMMIT, PAGE_READWRITE);
                    std::ptr::write_bytes(at.cast::<u8>(), 1, there * BLOCK);
                    at as usize
                }
            };
            let (asked, noted) = (make(), make());
            for block in 0..there {
                crate::title_memory_view(noted + block * BLOCK, BLOCK, 9, 0);
            }
            for (how, at) in [("asking the host", asked), ("by the views", noted)] {
                const N: u32 = 200;
                let began = std::time::Instant::now();
                for _ in 0..N {
                    assert_eq!(super::mapped_bytes(at as *const u8, blocks * BLOCK), (there * BLOCK) as u64);
                }
                println!("{name}, {how}: {:.1} us a look", began.elapsed().as_secs_f64() * 1e6 / f64::from(N));
            }
            crate::inplace::views_gone(noted, blocks * BLOCK);
        }
    }

    /// What the pass over textures picked by index pays per slot outside its
    /// timed parts (2026-11-26): asking whether a staged texture's memory is
    /// all there (`staged(_, true)`, a question per 256 pages), and the
    /// fingerprint of 48 KiB made after each upload and each texture found
    /// the same. For `cargo test -p victory-gpu --release --lib pass_costs --
    /// --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn pass_costs() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        use windows_sys::Win32::System::ProcessStatus::K32EmptyWorkingSet;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        for mb in [1usize, 4, 16] {
            let len = mb << 20;
            // SAFETY: memory of our own, committed and touched.
            let at = unsafe {
                let at = VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
                std::ptr::write_bytes(at.cast::<u8>(), 1, len);
                at as usize
            };
            const N: u32 = 200;
            let began = std::time::Instant::now();
            for _ in 0..N {
                assert!(super::committed(at as *const u8, len));
            }
            println!("{mb} MB, all in the working set: whether it is all there, {:.1} us", began.elapsed().as_secs_f64() * 1e6 / f64::from(N));
            // Pages out of the working set (trimmed, as Windows does to a
            // process under pressure) are asked again by a read of a byte.
            let mut worst = 0f64;
            for _ in 0..5 {
                // SAFETY: our own process.
                unsafe { K32EmptyWorkingSet(GetCurrentProcess()) };
                let began = std::time::Instant::now();
                assert!(super::committed(at as *const u8, len));
                worst = worst.max(began.elapsed().as_secs_f64() * 1e6);
            }
            println!("{mb} MB, just trimmed from the working set: {worst:.1} us");
            let began = std::time::Instant::now();
            for _ in 0..N {
                std::hint::black_box(super::fingerprint(at as u64, len as u64));
            }
            println!("{mb} MB: a fingerprint, {:.1} us", began.elapsed().as_secs_f64() * 1e6 / f64::from(N));
        }
    }

    /// The digest tells every length and every changed byte apart, zeros
    /// among them.
    #[test]
    fn a_digest_tells_bytes_apart() {
        use super::digest;
        let zeros = [0u8; 400];
        let mut seen: Vec<super::Digest> = (0..400).map(|n| digest(&zeros[..n])).collect();
        for at in 0..400 {
            for value in [1u8, 0x80, 0xff] {
                let mut bytes = zeros;
                bytes[at] = value;
                seen.push(digest(&bytes));
            }
        }
        let text: Vec<u8> = (0..400u32).map(|i| ((i * 37) >> 2) as u8).collect();
        for at in 0..399 {
            let mut bytes = text.clone();
            bytes.swap(at, at + 1);
            if bytes != text {
                seen.push(digest(&bytes));
            }
        }
        seen.push(digest(&text));
        let n = seen.len();
        seen.sort_unstable_by_key(|d| d.0);
        seen.dedup();
        assert_eq!(seen.len(), n);
        assert_eq!(digest(&text), digest(&text.clone()));
    }

    /// What a texture met for the first time costs, by step, in
    /// milliseconds a megabyte on one thread: for whether a store of
    /// detiled copies on disk could be worth it (its key is a hash of the
    /// title's bytes, so reading and hashing them stay; `VICTORY_BENCH_FILE`
    /// is a big file to read past the system's cache).
    #[test]
    #[ignore = "a measurement, not a check"]
    fn cold_texture_costs() {
        let Some(host) = crate::host::host() else { return };
        let desc = [3u32, 0, 0, 0, 1024, 0, 1024, 0xb_0001, 98, 1, 0, 0x105, 0, 0];
        // SAFETY: 56 bytes in the description's layout.
        let desc = unsafe { desc.as_ptr().cast::<crate::resource::ResourceDesc>().read_unaligned() };
        let layout = crate::resource::texture_layout(&desc).unwrap().planes[0].layout.clone();
        let size = layout.size as usize;
        let title: Vec<u8> = (0..size).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let (_buffer, up) = host.upload_buffer(2 * layout.size).unwrap();
        // SAFETY: the mapping.
        let up = unsafe { std::slice::from_raw_parts_mut(up, 2 * size) };
        let mut read = vec![0u8; size];
        const N: u32 = 200;
        let per_mb = |t: std::time::Duration| t.as_secs_f64() * 1e3 / (f64::from(N) * size as f64 / 1e6);
        let timed = |what: &str, f: &mut dyn FnMut()| {
            f();
            let started = std::time::Instant::now();
            (0..N).for_each(|_| f());
            println!("{what}: {:.3} ms/MB", per_mb(started.elapsed()));
        };
        timed("read through the kernel or a safe copy", &mut || {
            std::hint::black_box(crate::host::read_into(title.as_ptr(), &mut read));
        });
        timed("blake3", &mut || {
            std::hint::black_box(blake3::hash(&title));
        });
        timed("digest", &mut || {
            std::hint::black_box(super::digest(&title));
        });
        timed("detiled into upload memory", &mut || {
            let mut at = 0;
            for (mip, m) in layout.mips.iter().enumerate() {
                let pitch = (m.width as usize * 16).next_multiple_of(256);
                let len = pitch * m.height as usize;
                layout.detile(&title, mip as u32, 0, &mut up[at..at + len], pitch, len).unwrap();
                at += len.next_multiple_of(512);
            }
        });
        timed("copied into upload memory", &mut || up[..size].copy_from_slice(&title));
        if let Some(file) = std::env::var_os("VICTORY_BENCH_FILE") {
            use std::os::windows::fs::{FileExt, OpenOptionsExt};
            const NO_BUFFERING: u32 = 0x2000_0000;
            let file = std::fs::OpenOptions::new().read(true).custom_flags(NO_BUFFERING).open(file).unwrap();
            let len = file.metadata().unwrap().len();
            let mut block = vec![0u8; size + 4096];
            let skew = block.as_ptr().align_offset(4096);
            let n = size / 4096 * 4096;
            let mut at = 0u64;
            timed("read from the disk, one request at a time", &mut || {
                at = (at + 7919 * 4096 * 64) % (len - n as u64) / 4096 * 4096;
                file.seek_read(&mut block[skew..skew + n], at).unwrap();
            });
        }
    }

    #[test]
    #[ignore = "a measurement, not a check"]
    fn allocation_costs() {
        let Some(host) = crate::host::host() else { return };
        let device = &host.device;
        let not_zeroed = D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
        const N: usize = 1000;
        for size in [128u32, 512, 1024] {
            let (t, b) = (texture(size), buffer(u64::from(size * size) * 4 / 3 + 65536));
            println!("-- BC7 {size}x{size}");
            for threads in [1, 4, 8] {
                timed("texture committed", N, threads, &|_| committed(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, &t));
                timed("texture committed not zeroed", N, threads, &|_| committed(device, D3D12_HEAP_TYPE_DEFAULT, not_zeroed, &t));
                let mapped = |flags| {
                    let b = &b;
                    move |_| {
                        let r = committed(device, D3D12_HEAP_TYPE_UPLOAD, flags, b);
                        let mut data = std::ptr::null_mut();
                        // SAFETY: a live upload buffer.
                        unsafe { r.Map(0, None, Some(&mut data)) }.unwrap();
                        // SAFETY: the first byte of the mapping (its first touch).
                        unsafe { data.cast::<u8>().write_volatile(1) };
                        r
                    }
                };
                timed("staging committed and mapped", N, threads, &mapped(D3D12_HEAP_FLAG_NONE));
                timed("staging committed and mapped, not zeroed", N, threads, &mapped(not_zeroed));
            }
            // SAFETY: plain query.
            let info = unsafe { device.GetResourceAllocationInfo(0, &[t]) };
            let per_heap = ((64u64 << 20) / info.SizeInBytes).max(1) as usize;
            let heaps: Vec<ID3D12Heap> = (0..N.div_ceil(per_heap))
                .map(|_| {
                    let desc = D3D12_HEAP_DESC {
                        SizeInBytes: per_heap as u64 * info.SizeInBytes,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | not_zeroed,
                        ..Default::default()
                    };
                    let mut heap = None;
                    // SAFETY: plain creation.
                    unsafe { device.CreateHeap(&desc, &mut heap) }.expect("heap");
                    heap.unwrap()
                })
                .collect();
            let place = |i: usize| {
                let mut out: Option<ID3D12Resource> = None;
                let at = (i % per_heap) as u64 * info.SizeInBytes;
                // SAFETY: a part of a live heap no other texture has.
                unsafe { device.CreatePlacedResource(&heaps[i / per_heap], at, &t, D3D12_RESOURCE_STATE_COMMON, None, &mut out) }.expect("placed");
                out.unwrap()
            };
            timed("texture placed in 64 MB heaps", N, 1, &place);
            timed("texture placed in 64 MB heaps", N, 8, &place);
        }
    }
}

#[cfg(test)]
mod alias_copy_tests {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    const WIDTH: u64 = 37;
    const HEIGHT: u32 = 19;
    const LEVELS: u16 = 3;
    const LAYERS: u16 = 2;
    const PARTS: usize = (LEVELS * LAYERS) as usize;

    fn texture(
        device: &ID3D12Device,
        format: DXGI_FORMAT,
        flags: D3D12_RESOURCE_FLAGS,
    ) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: WIDTH,
            Height: HEIGHT,
            DepthOrArraySize: LAYERS,
            MipLevels: LEVELS,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: flags,
            ..Default::default()
        };
        let mut texture = None;
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut texture,
                )
                .unwrap();
        }
        texture.unwrap()
    }

    fn buffer(
        device: &ID3D12Device,
        heap: D3D12_HEAP_TYPE,
        bytes: u64,
        state: D3D12_RESOURCE_STATES,
        flags: D3D12_RESOURCE_FLAGS,
    ) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut buffer = None;
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: heap,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut buffer,
                )
                .unwrap();
        }
        buffer.unwrap()
    }

    fn subresource(texture: &ID3D12Resource, index: usize) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index as u32,
            },
        }
    }

    fn placed(
        buffer: &ID3D12Resource,
        row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    ) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: *row,
            },
        }
    }

    /// Every word a different one, the first few the edges of the shared
    /// exponent format (exponent 0 and 31, all mantissas set, the top bit).
    fn word(part: usize, texel: usize) -> u32 {
        const EDGES: [u32; 8] = [
            0,
            u32::MAX,
            0xf800_0000,
            0x07ff_ffff,
            0x8000_0000,
            0x0000_01ff,
            0x0003_fe00,
            0x07fc_0000,
        ];
        if part == 0 && texel < EDGES.len() {
            return EDGES[texel];
        }
        let mut x = (part as u64) << 32 | texel as u64;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (x ^ (x >> 31)) as u32
    }

    /// Fills a `written` texture with [`word`]s, copies it into a `read`
    /// one as [`super::alias`] does, straight across or through a buffer,
    /// and reads every level and layer of the result back.
    fn copied(
        written: (DXGI_FORMAT, D3D12_RESOURCE_FLAGS),
        read: (DXGI_FORMAT, D3D12_RESOURCE_FLAGS),
        direct: bool,
    ) -> Vec<Vec<u32>> {
        let host = crate::host::host().unwrap();
        let device = &host.device;
        let from = texture(device, written.0, written.1);
        let to = texture(device, read.0, read.1);
        let mut rows = [[D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); PARTS]; 2];
        let mut bytes = [0u64; 2];
        unsafe {
            for (i, texture) in [&from, &to].into_iter().enumerate() {
                device.GetCopyableFootprints(
                    &texture.GetDesc(),
                    0,
                    PARTS as u32,
                    0,
                    Some(rows[i].as_mut_ptr()),
                    None,
                    None,
                    Some(&mut bytes[i]),
                );
            }
        }
        assert_eq!(bytes[0], bytes[1]);
        for (a, b) in rows[0].iter().zip(&rows[1]) {
            assert_eq!(a.Offset, b.Offset);
            let (a, b) = (a.Footprint, b.Footprint);
            assert_eq!((a.Width, a.Height, a.RowPitch), (b.Width, b.Height, b.RowPitch));
        }
        let rows = rows[0];
        let bytes = bytes[0];
        let upload = buffer(device, D3D12_HEAP_TYPE_UPLOAD, bytes, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
        let back = buffer(device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
        let between = buffer(device, D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        unsafe {
            let mut data = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut data)).unwrap();
            for (part, row) in rows.iter().enumerate() {
                let f = row.Footprint;
                for y in 0..f.Height as usize {
                    let line = data.cast::<u8>().add(row.Offset as usize + y * f.RowPitch as usize).cast::<u32>();
                    for x in 0..f.Width as usize {
                        line.add(x).write_unaligned(word(part, y * f.Width as usize + x));
                    }
                }
            }
            upload.Unmap(0, None);
        }
        let list = host.new_list().unwrap();
        let cmds = &list.list;
        let (copy_dest, copy_source, common) = (
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        unsafe {
            for (part, row) in rows.iter().enumerate() {
                cmds.CopyTextureRegion(&subresource(&from, part), 0, 0, 0, &placed(&upload, row), None);
            }
            cmds.ResourceBarrier(&[crate::host::transition(&from, copy_dest, copy_source)]);
            if direct {
                for part in 0..PARTS {
                    cmds.CopyTextureRegion(&subresource(&to, part), 0, 0, 0, &subresource(&from, part), None);
                }
            } else {
                cmds.ResourceBarrier(&[crate::host::transition(&between, common, copy_dest)]);
                for (part, row) in rows.iter().enumerate() {
                    cmds.CopyTextureRegion(&placed(&between, row), 0, 0, 0, &subresource(&from, part), None);
                }
                cmds.ResourceBarrier(&[crate::host::transition(&between, copy_dest, copy_source)]);
                for (part, row) in rows.iter().enumerate() {
                    cmds.CopyTextureRegion(&subresource(&to, part), 0, 0, 0, &placed(&between, row), None);
                }
            }
            cmds.ResourceBarrier(&[crate::host::transition(&to, copy_dest, copy_source)]);
            for (part, row) in rows.iter().enumerate() {
                cmds.CopyTextureRegion(&placed(&back, row), 0, 0, 0, &subresource(&to, part), None);
            }
        }
        list.close();
        host.execute(&[&list]);
        unsafe { device.GetDeviceRemovedReason().unwrap() };
        let mut parts = Vec::new();
        unsafe {
            let mut data = std::ptr::null_mut();
            back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: bytes as usize }), Some(&mut data)).unwrap();
            for row in &rows {
                let f = row.Footprint;
                let mut words = Vec::new();
                for y in 0..f.Height as usize {
                    let line = data.cast::<u8>().add(row.Offset as usize + y * f.RowPitch as usize).cast::<u32>();
                    words.extend((0..f.Width as usize).map(|x| line.add(x).read_unaligned()));
                }
                parts.push(words);
            }
            back.Unmap(0, None);
        }
        parts
    }

    /// A copy straight across between the alias formats must leave the
    /// same bits as the copy through a buffer, in both directions, from a
    /// texture the host writes as a render target or with a shader too.
    #[test]
    fn a_direct_alias_copy_keeps_every_bit() {
        if crate::host::host().is_none() {
            eprintln!("skipping alias copy readback: no D3D12 device");
            return;
        }
        let none = D3D12_RESOURCE_FLAG_NONE;
        let shared = DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
        let cases = [
            ((DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), (shared, none)),
            ((DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), (shared, none)),
            ((DXGI_FORMAT_R32_SINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), (shared, none)),
            ((shared, none), (DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)),
            ((shared, none), (DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)),
            ((shared, none), (DXGI_FORMAT_R32_SINT, none)),
        ];
        for (written, read) in cases {
            let direct = copied(written, read, true);
            let through = copied(written, read, false);
            let mut texels = 0;
            for (part, (direct, through)) in direct.iter().zip(&through).enumerate() {
                for (texel, (&d, &t)) in direct.iter().zip(through).enumerate() {
                    let want = word(part, texel);
                    assert_eq!(t, want, "through a buffer, {written:?} to {read:?}, part {part} texel {texel}");
                    assert_eq!(d, want, "straight across, {written:?} to {read:?}, part {part} texel {texel}");
                }
                texels += direct.len();
            }
            assert_eq!(texels, (37 * 19 + 18 * 9 + 9 * 4) * LAYERS as usize);
        }
    }

    /// Only the word and shared-exponent formats copy straight across, either
    /// way; every alias view of our runs is R32_UINT (42) written, R9G9B9E5 (67) read.
    #[test]
    fn only_word_and_shared_exponent_copy_straight() {
        use super::copies_straight;
        let shared = DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
        assert_eq!(DXGI_FORMAT_R32_UINT.0, 42);
        assert_eq!(shared.0, 67);
        assert!(copies_straight(DXGI_FORMAT_R32_UINT, shared));
        assert!(copies_straight(DXGI_FORMAT_R32_SINT, shared));
        assert!(copies_straight(shared, DXGI_FORMAT_R32_UINT));
        assert!(copies_straight(shared, DXGI_FORMAT_R32_SINT));
        assert!(!copies_straight(DXGI_FORMAT_R32_FLOAT, shared));
        assert!(!copies_straight(DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R11G11B10_FLOAT));
        assert!(!copies_straight(DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32_UINT));
        assert!(!copies_straight(shared, shared));
    }
}

#[cfg(test)]
mod partial_tests {
    use super::partial_due;

    /// A partly mapped texture read with the bytes its pages held before
    /// its texels landed is read again the frame after the guards see the
    /// write, not 30 frames later; with no write, every 30th frame.
    #[test]
    fn a_partly_mapped_texture_is_read_again_after_a_write() {
        assert!(partial_due(None, 100, false));
        assert!(partial_due(None, 100, true));
        assert!(!partial_due(Some(100), 100, true));
        assert!(partial_due(Some(100), 101, true));
        assert!(!partial_due(Some(100), 101, false));
        assert!(!partial_due(Some(100), 129, false));
        assert!(partial_due(Some(100), 130, false));
    }

    #[test]
    fn fill_short_reads_and_copy_upload_in_flight_guards() {
        use super::{FillReadOutcome, classify_fill_read, clear_copy_upload, copy_upload_in_flight, note_copy_upload_after};

        // F03/F05: short/zero reads must classify as Incomplete (never detiled into VRAM).
        assert_eq!(classify_fill_read(0, 65536, true), FillReadOutcome::Incomplete);
        assert_eq!(classify_fill_read(32768, 65536, true), FillReadOutcome::Incomplete);
        assert_eq!(classify_fill_read(32768, 65536, false), FillReadOutcome::Incomplete);
        // Full read during active remap must stay MidRemapComplete (no 30-frame partial_due lockout).
        assert_eq!(classify_fill_read(65536, 65536, false), FillReadOutcome::MidRemapComplete);
        // Full read under clean epoch is Complete.
        assert_eq!(classify_fill_read(65536, 65536, true), FillReadOutcome::Complete);

        // F03: grown HostTexture serial stays in-flight until GPU completes `after`.
        let serial = u64::MAX - 42;
        clear_copy_upload(serial);
        assert!(!copy_upload_in_flight(serial, 0));
        note_copy_upload_after(serial, u64::MAX);
        assert!(copy_upload_in_flight(serial, 1_000_000));
        note_copy_upload_after(serial, 500);
        assert!(copy_upload_in_flight(serial, 499));
        assert!(!copy_upload_in_flight(serial, 500));
        assert!(!copy_upload_in_flight(serial, 501));
    }
}

#[cfg(test)]
mod spare_linear_tests {
    use super::*;

    /// The spare detile pool empties when the pressure sweep trims it:
    /// a pooled buffer of its own making goes in, and nothing stays.
    #[test]
    fn the_spare_detile_pool_trims_whole() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        let Some((buffer, pooled)) = linear_buffer(host, 1 << 20) else {
            return;
        };
        assert!(pooled != 0, "a 1 MiB detile target is pooled");
        let pool = Mutex::new(LinearPool::default());
        {
            let mut all = pool.lock().unwrap_or_else(|e| e.into_inner());
            all.1 += pooled;
            all.0.entry(pooled).or_default().push(SpareLinear(buffer));
        }
        assert_eq!(drain_spare_linear(&pool, true), 0, "room available");
        assert_eq!(drain_spare_linear(&pool, false), pooled);
        assert_eq!(drain_spare_linear(&pool, false), 0, "already drained");
        let all = pool.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(all.1, 0, "bytes stayed after the trim");
        assert!(all.0.values().all(Vec::is_empty), "buffers stayed after the trim");
    }
}

#[cfg(test)]
mod live_tests {
    use super::{LiveIndex, next_after};
    use std::collections::{BTreeSet, HashMap};

    /// The next texture in use above an address, below a limit; one that starts at the address
    /// itself (memory both read as a stream and sampled) does not end the stream.
    #[test]
    fn the_next_texture_above_an_address_ends_its_stream() {
        let set: BTreeSet<(usize, usize)> = [(0x1000, 1), (0x5000, 2), (0x5000, 3), (0x9000, 4)].into();
        assert_eq!(next_after(&set, 0x2000, 0x10000), Some(0x5000));
        assert_eq!(next_after(&set, 0x1000, 0x10000), Some(0x5000));
        assert_eq!(next_after(&set, 0x5000, 0x10000), Some(0x9000));
        assert_eq!(next_after(&set, 0x5000, 0x9000), None, "not at the limit");
        assert_eq!(next_after(&set, 0x9000, usize::MAX), None);
        assert_eq!(next_after(&set, usize::MAX, usize::MAX), None);
    }

    /// Adding, relocating, removing, and range-freeing live textures keeps set and start map in sync.
    #[test]
    fn live_index_updates_on_add_move_remove_and_free_range() {
        let mut idx = LiveIndex::new();
        idx.insert(1, 0x2000, false);
        idx.insert(2, 0x5000, true);
        idx.insert(3, 0x8000, true);
        assert_eq!(next_after(&idx.set, 0x1000, 0x10000), Some(0x2000));
        // Relocating resource 1 drops its old start 0x2000.
        idx.insert(1, 0x6000, false);
        assert_eq!(next_after(&idx.set, 0x1000, 0x10000), Some(0x5000));
        assert_eq!(next_after(&idx.set, 0x5000, 0x10000), Some(0x6000));
        // Freeing [0x5000, 0x8000) drops resources 2 and 1, keeping 3 at exact end 0x8000.
        idx.free_range(0x5000, 0x3000);
        assert_eq!(next_after(&idx.set, 0x1000, 0x10000), Some(0x8000));
        assert_eq!(idx.starts.as_ref().map(HashMap::len), Some(1));
        // Releasing resource 3 empties both structures.
        idx.remove(3);
        assert!(idx.set.is_empty());
        assert!(idx.starts.as_ref().is_some_and(HashMap::is_empty));
    }
}

#[cfg(test)]
mod vehicle_stream_live_tests {
    use super::{DORMANT_PLACED_CAP, LiveIndex, next_after};

    /// A placed texture whose last bindless slot is cleared moves out of `LIVE`
    /// into `dormant` so an in-place 2.4-4.0 MiB vehicle vertex block reusing
    /// that persistent heap region is NOT truncated, while a committed texture
    /// at the same address is untouched and a slot move restores immediately.
    #[test]
    fn vehicle_stream_placed_dormant_and_restore_lifecycle() {
        let mut idx = LiveIndex::new();
        let van_addr = 0x2000_0000usize;
        let stale_placed = van_addr + (256 << 10); // 256 KiB into a 2.4 MiB van block
        let real_next = van_addr + (3 << 20);      // genuine live texture 3 MiB on
        let committed_res = 0x9001usize;
        let placed_res = 0x1001usize;
        let real_res = 0x1002usize;

        idx.insert(placed_res, stale_placed, true);
        idx.insert(real_res, real_next, true);
        idx.insert(committed_res, van_addr + (3584 << 10), false);

        // Before slot clear: stale_placed would truncate the 2.4 MiB van at 256 KiB!
        assert_eq!(next_after(&idx.set, van_addr, van_addr + (4 << 20)), Some(stale_placed));
        assert!(idx.has_placed_at(stale_placed));
        assert!(!idx.has_placed_at(van_addr + (3584 << 10)), "committed texture is not flagged placed");

        // Clearing the last bindless slot moves ONLY the placed texture to dormant.
        assert_eq!(idx.move_placed_to_dormant(stale_placed), 1);
        assert!(!idx.has_placed_at(stale_placed));
        assert!(idx.has_dormant_at(stale_placed));
        assert_eq!(idx.dormant_len(), 1);
        // The 2.4 MiB van vertex block now reaches all the way to the genuine live texture 3 MiB on!
        assert_eq!(next_after(&idx.set, van_addr, van_addr + (4 << 20)), Some(real_next));

        // Committed texture cannot be deactivated by move_placed_to_dormant.
        assert_eq!(idx.move_placed_to_dormant(van_addr + (3584 << 10)), 0);
        assert_eq!(next_after(&idx.set, real_next, van_addr + (4 << 20)), Some(van_addr + (3584 << 10)));

        // If the placed texture was merely moved to another descriptor slot (cleared A, wrote B),
        // restore_placed puts it right back into LIVE without needing a re-upload!
        assert_eq!(idx.restore_placed(stale_placed), 1);
        assert_eq!(idx.dormant_len(), 0);
        assert_eq!(next_after(&idx.set, van_addr, van_addr + (4 << 20)), Some(stale_placed));
    }

    /// Idle/unmapped eviction (`resource::let_go_idle`), confirmed unmapped slot
    /// unmake (`texture_slot_gone_state`), and `live_freed` (`watch.rs`) purge
    /// BOTH active and dormant placed entries so ghosts can never resurface.
    #[test]
    fn vehicle_stream_eviction_unmapped_and_free_range_purge_active_and_dormant() {
        let mut idx = LiveIndex::new();
        let base = 0x3000_0000usize;
        let a = base + (128 << 10);
        let b = base + (512 << 10);
        let c = base + (1024 << 10);
        let d = base + (2048 << 10);
        idx.insert(1, a, true);
        idx.insert(2, b, true);
        idx.insert(3, c, true);
        idx.insert(4, d, true);

        // 1. `let_go_idle` evicts resource 1 directly from LIVE.
        assert!(idx.remove_evicted(1, false));
        assert_eq!(next_after(&idx.set, base, base + (4 << 20)), Some(b));

        // 2. Move resource 2 to dormant, then `texture_slot_gone_state` confirms unmapped:
        //    purges dormant entry permanently so restore_placed is a no-op.
        assert_eq!(idx.move_placed_to_dormant(b), 1);
        assert_eq!(idx.remove_unmapped_placed(b), 1);
        assert_eq!(idx.restore_placed(b), 0);
        assert_eq!(idx.dormant_len(), 0);

        // 3. Move resource 3 to dormant, then `live_freed` frees [base, base + 1.5 MiB):
        //    purges dormant resource 3 in O(log N) while keeping resource 4 at 2 MiB alive.
        assert_eq!(idx.move_placed_to_dormant(c), 1);
        assert_eq!(idx.dormant_len(), 1);
        idx.free_range(base, 1536 << 10);
        assert_eq!(idx.dormant_len(), 0);
        assert_eq!(idx.restore_placed(c), 0);
        assert_eq!(next_after(&idx.set, base, base + (4 << 20)), Some(d));

        // 4. `remove_evicted(..., unmapped=true)` removes active + any sibling at same start.
        idx.insert(5, d, true);
        assert!(idx.remove_evicted(4, true));
        assert_eq!(next_after(&idx.set, base, base + (4 << 20)), None);
        assert!(idx.set.is_empty());
    }

    /// Re-staging a dormant placed texture via `insert` removes it cleanly from
    /// `dormant` and keeps `dormant_len` accurate (never double-counted).
    #[test]
    fn vehicle_stream_restaging_clears_dormant_and_cap_bounds_growth() {
        let mut idx = LiveIndex::new();
        let addr = 0x4000_1000usize;
        idx.insert(7, addr, true);
        assert_eq!(idx.move_placed_to_dormant(addr), 1);
        assert_eq!(idx.dormant_len(), 1);
        // Re-staging puts it back in active LIVE and clears dormant.
        idx.insert(7, addr, true);
        assert_eq!(idx.dormant_len(), 0);
        assert!(idx.has_placed_at(addr));
        assert!(!idx.has_dormant_at(addr));
        // Sanity: cap constant is strictly bounded.
        assert_eq!(DORMANT_PLACED_CAP, 65_536);
    }
}

#[cfg(test)]
mod tex_hash_fast_tests {
    use super::*;

    /// When `VICTORY_TEX_HASH_FAST` is unset, `tex_hash_fast()` is false and
    /// `digest` / `fingerprint` run the exact `rel/v2.1-rc2` baseline functions.
    #[test]
    fn unset_switch_uses_exact_baseline_path() {
        if std::env::var_os("VICTORY_TEX_HASH_FAST").is_some_and(|v| v == "1") {
            return;
        }
        assert!(!tex_hash_fast());
        for len in [0usize, 17, 16 << 10, 48 << 10, (48 << 10) + 1, 256 << 10] {
            let buf: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(2654435761) >> 17) as u8).collect();
            assert_eq!(digest(&buf), digest_scalar(&buf), "digest mismatch at len={len}");
            assert_eq!(
                fingerprint(buf.as_ptr() as u64, len as u64),
                fingerprint_baseline(buf.as_ptr() as u64, len as u64),
                "fingerprint mismatch at len={len}"
            );
        }
    }

    /// `digest_fast` distinguishes every length (including all-zero prefixes),
    /// every single-byte change across short and large buffers, and every
    /// adjacent byte swap.
    #[test]
    fn fast_digest_tells_every_length_and_byte_apart() {
        let zeros = [0u8; 400];
        let mut seen: Vec<Digest> = (0..400).map(|n| digest_fast(&zeros[..n])).collect();
        for at in 0..400 {
            for value in [1u8, 0x80, 0xff] {
                let mut bytes = zeros;
                bytes[at] = value;
                seen.push(digest_fast(&bytes));
            }
        }
        let text: Vec<u8> = (0..400u32).map(|i| ((i * 37) >> 2) as u8).collect();
        for at in 0..399 {
            let mut bytes = text.clone();
            bytes.swap(at, at + 1);
            if bytes != text {
                seen.push(digest_fast(&bytes));
            }
        }
        seen.push(digest_fast(&text));
        let n = seen.len();
        seen.sort_unstable_by_key(|d| d.0);
        seen.dedup();
        assert_eq!(seen.len(), n);
        assert_eq!(digest_fast(&text), digest_fast(&text.clone()));

        // Large buffer (256 KiB + unaligned tail): single-bit flips at start,
        // 128-byte loop boundaries, middle, and final tail bytes.
        let mut big: Vec<u8> = (0usize..(256 << 10) + 77)
            .map(|i| (i.wrapping_mul(1103515245).wrapping_add(12345) >> 16) as u8)
            .collect();
        let base = digest_fast(&big);
        for &pos in &[0usize, 15, 16, 63, 64, 127, 128, 129, 128 << 10, (256 << 10) - 1, 256 << 10, big.len() - 1] {
            big[pos] ^= 1;
            assert_ne!(digest_fast(&big), base, "missed single-bit flip at pos={pos}");
            big[pos] ^= 1;
        }
        assert_eq!(digest_fast(&big), base);
    }

    /// `fingerprint_fast_classified` matches `fingerprint_from_slice` bit-for-bit
    /// on both ordinary memory and mapped physical views, treats unmapped holes
    /// as zeros, and detects single-byte mutations in every window.
    #[test]
    fn fast_fingerprint_matches_slice_and_catches_writes() {
        crate::watch::without_virtual_views_in_test(|| {
        use windows_sys::Win32::System::Memory::*;
        const BLOCK: usize = 64 << 10;
        const SIZE: usize = 4 * BLOCK;
        // SAFETY: private allocation owned by this test.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>();
            assert!(!base.is_null());
            let slice = std::slice::from_raw_parts_mut(base, SIZE);
            for (i, b) in slice.iter_mut().enumerate() {
                *b = ((i * 131 + i / 257) ^ 0x5a) as u8;
            }

            // Ordinary memory (non-view): matches `fingerprint_from_slice` for all lengths.
            for len in [0usize, 1, 4096, 48 << 10, (48 << 10) + 1, SIZE] {
                let (fp, is_view) = fingerprint_fast_classified(base as u64, len as u64);
                assert!(!is_view);
                assert_ne!(fp, 0);
                assert_eq!(fp, fingerprint_from_slice(&slice[..len]), "non-view len={len}");
            }

            // Registered physical views (4 x 64 KiB blocks, matching XMem): in-place path
            // matches `fingerprint_from_slice` bit-for-bit and catches a single-byte write
            // in start, middle, and end windows.
            for b in 0..4 {
                crate::inplace::title_memory_view(
                    base as usize + b * BLOCK,
                    BLOCK,
                    base as usize,
                    (b * BLOCK) as u64,
                );
            }
            let (orig_fp, is_view) = fingerprint_fast_classified(base as u64, SIZE as u64);
            assert!(is_view);
            assert_eq!(orig_fp, fingerprint_from_slice(slice));

            let mid = (SIZE / 2) & !0xfff;
            for &pos in &[0usize, 4095, mid + 7, SIZE - 1] {
                slice[pos] ^= 0x80;
                let (changed_fp, _) = fingerprint_fast_classified(base as u64, SIZE as u64);
                assert_ne!(changed_fp, orig_fp, "view fingerprint missed write at pos={pos}");
                slice[pos] ^= 0x80;
            }
            assert_eq!(fingerprint_fast_classified(base as u64, SIZE as u64).0, orig_fp);

            // Partial view (middle 64 KiB unmapped): missing window reads as zeros.
            crate::inplace::views_gone(base as usize + 2 * BLOCK, BLOCK);
            let mut expected = slice.to_vec();
            expected[2 * BLOCK..3 * BLOCK].fill(0);
            let (partial_fp, is_view_partial) = fingerprint_fast_classified(base as u64, SIZE as u64);
            assert!(is_view_partial);
            assert_eq!(partial_fp, fingerprint_from_slice(&expected));

            crate::inplace::views_gone(base as usize, SIZE);
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
        });
    }

    /// `MEM_WRITE_WATCH` dirty-page skip avoids re-hashing unwritten textures
    /// and catches every single-byte write immediately (start, middle, end),
    /// as well as `alloc_epoch` invalidation and `recheck_changed` overrides.
    #[test]
    fn write_watch_skip_catches_every_written_byte() {
        crate::watch::without_virtual_views_in_test(|| {
        use windows_sys::Win32::System::Memory::*;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const SIZE: usize = 256 << 10;
        // SAFETY: private write-watched allocation owned by this test.
        unsafe {
            let base = VirtualAlloc(
                std::ptr::null(),
                SIZE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
            .cast::<u8>();
            assert!(!base.is_null());
            let slice = std::slice::from_raw_parts_mut(base, SIZE);
            for (i, b) in slice.iter_mut().enumerate() {
                *b = (i.wrapping_mul(73) >> 3) as u8;
            }
            let held = digest_fast(slice);
            let expected_fp = fingerprint_from_slice(slice);
            let mut fast = HeldFast::default();

            // 1. First check: hashes, verifies unchanged, records `watch_asked` and `print`.
            let (same, print, updated) =
                check_memory_unchanged(base, SIZE, SIZE as u64, held, &mut fast, true, false);
            assert!(same);
            assert!(updated);
            assert_eq!(print, Some((base as u64, SIZE as u64, expected_fp)));
            assert_ne!(fast.watch_asked, 0, "write-watch token must be recorded");
            let saved_asked = fast.watch_asked;

            // 2. Second check with no writes: hits the live GetWriteWatch clean-skip path.
            let (same, print, updated) =
                check_memory_unchanged(base, SIZE, SIZE as u64, held, &mut fast, true, false);
            assert!(same);
            assert!(!updated);
            assert_eq!(print, Some((base as u64, SIZE as u64, expected_fp)));
            assert_eq!(fast.watch_asked, saved_asked);

            // 3. Single-byte writes at start, middle, and last byte MUST all be caught immediately.
            for &pos in &[0usize, 4096, SIZE / 2 + 13, SIZE - 1] {
                slice[pos] ^= 0x01;
                let (same, print, _) =
                    check_memory_unchanged(base, SIZE, SIZE as u64, held, &mut fast, true, false);
                assert!(!same, "write-watch skip missed 1-byte write at pos={pos}");
                assert!(print.is_none());

                // Revert byte: dirty page forces live re-hash, matches again, refreshes `watch_asked`.
                slice[pos] ^= 0x01;
                let (same, print, updated) =
                    check_memory_unchanged(base, SIZE, SIZE as u64, held, &mut fast, true, false);
                assert!(same);
                assert!(updated, "re-hash after dirty page should refresh watch_asked");
                assert_eq!(print, Some((base as u64, SIZE as u64, expected_fp)));
                assert!(fast.watch_asked > saved_asked);
            }

            // 4. `title_memory_freed` bumps `alloc_epoch` -> invalidates `watch_asked` -> re-hashes.
            let old_epoch = fast.alloc_epoch;
            crate::watch::title_memory_freed(base as usize, SIZE);
            assert_ne!(crate::watch::alloc_epoch(), old_epoch);
            let (same, _, updated) =
                check_memory_unchanged(base, SIZE, SIZE as u64, held, &mut fast, true, false);
            assert!(same);
            assert!(updated);
            assert_eq!(fast.alloc_epoch, crate::watch::alloc_epoch());

            // 5. `recheck_changed = true` bypasses write-watch skip and catches writes.
            slice[12345] ^= 0x40;
            let (same, _, _) =
                check_memory_unchanged(base, SIZE, SIZE as u64, held, &mut fast, true, true);
            assert!(!same);

            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
        });
    }

    /// Regression test for review HIGH #1 (`e1c3154ff`): when a submission has a
    /// standing `watch::ask_once` covering a `>= 64 KiB` `MEM_WRITE_WATCH` texture
    /// and an unrelated `watch::wrote(other)` bumps `j.ahead_asked` without
    /// re-polling `GetWriteWatch`, a live CPU write to the texture MUST STILL be
    /// caught (fails on old `watch::writes_since` path that trusted `j.ahead`).
    #[test]
    fn write_watch_skip_catches_write_under_standing_ask_once_and_wrote() {
        crate::watch::without_virtual_views_in_test(|| {
        use windows_sys::Win32::System::Memory::*;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const SIZE: usize = 256 << 10;
        const OTHER_SIZE: usize = 64 << 10;
        struct AskOnceGuard;
        impl Drop for AskOnceGuard {
            fn drop(&mut self) {
                crate::watch::ask_once_end();
            }
        }
        // SAFETY: private write-watched allocations owned by this test.
        unsafe {
            let base = VirtualAlloc(
                std::ptr::null(),
                SIZE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
            .cast::<u8>();
            let other = VirtualAlloc(
                std::ptr::null(),
                OTHER_SIZE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
            .cast::<u8>();
            assert!(!base.is_null() && !other.is_null());
            let slice = std::slice::from_raw_parts_mut(base, SIZE);
            for (i, b) in slice.iter_mut().enumerate() {
                *b = ((i * 53 + 11) & 0xff) as u8;
            }
            let held = digest_fast(slice);
            let mut fast = HeldFast::default();

            // Establish a standing `j.ahead` covering `[base, base + SIZE)`.
            let _guard = AskOnceGuard;
            crate::watch::ask_once(&[(base as usize, base as usize + SIZE)]);

            // Record `watch_asked` while `j.ahead` is standing.
            let (same, _, updated) =
                check_memory_unchanged(base, SIZE, SIZE as u64, held, &mut fast, true, false);
            assert!(same && updated && fast.watch_asked != 0);

            // Title CPU writes a byte to the texture while `j.ahead` is standing,
            // and an unrelated buffer copy bumps `j.ahead_asked` via `watch::wrote`.
            slice[8192] ^= 0x01;
            crate::watch::wrote(other as usize, OTHER_SIZE);

            // Live `GetWriteWatch` (`writes_since_live`) must bypass `j.ahead` and catch the write!
            let (same, print, _) =
                check_memory_unchanged(base, SIZE, SIZE as u64, held, &mut fast, true, false);
            assert!(
                !same,
                "missed 1-byte write under standing watch::ask_once + unrelated watch::wrote"
            );
            assert!(print.is_none());

            drop(_guard);
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
            assert_ne!(VirtualFree(other.cast(), 0, MEM_RELEASE), 0);
        }
        });
    }

    /// Regression test for review HIGH #2 (`e1c3154ff`): plain title CPU writes
    /// into mapped physical views bump neither `watch::changes()` nor any runtime
    /// write epoch. A write outside the 3x16 KiB `fingerprint` windows MUST still
    /// be caught immediately on the next `check_memory_unchanged` call (with
    /// `recheck_changed = false`), and a write inside a window MUST be caught
    /// immediately on the next `fingerprint_fast_classified` call.
    #[test]
    fn physical_view_catches_plain_cpu_write_without_epoch_bump() {
        use windows_sys::Win32::System::Memory::*;
        const SIZE: usize = 256 << 10;
        // SAFETY: private allocation registered as a physical view for this test.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>();
            assert!(!base.is_null());
            let slice = std::slice::from_raw_parts_mut(base, SIZE);
            for (i, b) in slice.iter_mut().enumerate() {
                *b = ((i * 29 + 7) & 0xff) as u8;
            }
            crate::inplace::title_memory_view(base as usize, SIZE, base as usize, 0);

            let held = digest_fast(slice);
            let expected_fp = fingerprint_from_slice(slice);
            let mut fast = HeldFast::default();

            // Slot A: in-place hash, verifies unchanged and populates `fast.print`.
            let (same, print, updated) =
                check_memory_unchanged(base, SIZE, SIZE as u64, held, &mut fast, true, false);
            assert!(same && updated);
            assert_eq!(print, Some((base as u64, SIZE as u64, expected_fp)));

            // Plain CPU write OUTSIDE all three 16 KiB fingerprint windows
            // (windows are [0..16 KiB), [128 KiB..144 KiB), [240 KiB..256 KiB)):
            // NO `kernel_writing`, NO `title_memory_remapped`, NO `recheck_changed`.
            let outside_pos = (64 << 10) + 17;
            slice[outside_pos] ^= 0xff;
            let (same, print, _) =
                check_memory_unchanged(base, SIZE, SIZE as u64, held, &mut fast, true, false);
            assert!(
                !same,
                "missed plain CPU write at offset {outside_pos} outside fingerprint windows"
            );
            assert!(print.is_none());

            // Restore and verify `fingerprint_fast_classified` also catches a plain
            // CPU write immediately without any epoch bump.
            slice[outside_pos] ^= 0xff;
            assert_eq!(fingerprint_fast_classified(base as u64, SIZE as u64).0, expected_fp);
            slice[1024] ^= 0x55;
            assert_ne!(
                fingerprint_fast_classified(base as u64, SIZE as u64).0,
                expected_fp,
                "missed plain CPU write in fingerprint window"
            );

            crate::inplace::views_gone(base as usize, SIZE);
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// CPU microbenchmark comparing baseline vs `VICTORY_TEX_HASH_FAST=1` across
    /// `digest`, `fingerprint` (`looks` + `prints`), and `unchanged` + post-`same` `fingerprint`.
    /// Run with: `cargo test -p victory-gpu --release --lib texhash_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement, not a check"]
    fn texhash_bench() {
        use windows_sys::Win32::System::Memory::*;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;

        println!("=== 1. Digest throughput (scalar vs AES-NI vs blake3) ===");
        for &size in &[16usize << 10, 48 << 10, 256 << 10, 1 << 20, 4 << 20] {
            let buf: Vec<u8> = (0..size).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
            let iters: u32 = ((64 << 20) / size).clamp(32, 4000) as u32;
            let run = |f: &mut dyn FnMut()| -> (f64, f64) {
                f();
                let t = std::time::Instant::now();
                for _ in 0..iters {
                    f();
                }
                let secs = t.elapsed().as_secs_f64();
                let us = secs * 1e6 / f64::from(iters);
                let gbs = (size as f64 * f64::from(iters)) / (secs * 1e9);
                (us, gbs)
            };
            let (s_us, s_gbs) = run(&mut || { std::hint::black_box(digest_scalar(&buf)); });
            let (f_us, f_gbs) = run(&mut || { std::hint::black_box(digest_fast(&buf)); });
            let (b_us, b_gbs) = run(&mut || { std::hint::black_box(blake3::hash(&buf)); });
            println!(
                "  {:>4} KiB: scalar {:6.2} us ({:5.1} GB/s) | aes {:6.2} us ({:5.1} GB/s, {:.2}x) | blake3 {:6.2} us ({:5.1} GB/s)",
                size >> 10, s_us, s_gbs, f_us, f_gbs, s_us / f_us, b_us, b_gbs
            );
        }

        println!("=== 2. Fingerprint (`looks` + `prints`) on physical view vs baseline ===");
        for &size in &[48 << 10, 256 << 10, 1 << 20, 4 << 20] {
            // SAFETY: private allocation registered as a physical view for this bench.
            unsafe {
                let base = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>();
                assert!(!base.is_null());
                let slice = std::slice::from_raw_parts_mut(base, size);
                for (i, b) in slice.iter_mut().enumerate() {
                    *b = (i.wrapping_mul(1103515245) >> 16) as u8;
                }
                crate::inplace::title_memory_view(base as usize, size, base as usize, 0);
                const N: u32 = 2000;
                std::hint::black_box(fingerprint_baseline(base as u64, size as u64));
                let t0 = std::time::Instant::now();
                for _ in 0..N {
                    std::hint::black_box(fingerprint_baseline(base as u64, size as u64));
                }
                let base_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(N);

                std::hint::black_box(fingerprint_fast_classified(base as u64, size as u64));
                let t1 = std::time::Instant::now();
                for _ in 0..N {
                    std::hint::black_box(fingerprint_fast_classified(base as u64, size as u64));
                }
                let fast_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(N);

                println!(
                    "  {:>4} KiB: baseline {:6.2} us | in-place aes {:6.2} us ({:.2}x)",
                    size >> 10, base_us, fast_us, base_us / fast_us
                );
                crate::inplace::views_gone(base as usize, size);
                assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
            }
        }

        println!("=== 3. `same` + post-`same` `fingerprint` (baseline vs view in-place vs live write-watch skip) ===");
        for &size in &[256 << 10, 1 << 20, 4 << 20] {
            let iters: u32 = ((64 << 20) / size).clamp(32, 500) as u32;
            // SAFETY: private view + write-watch allocations owned by this bench.
            unsafe {
                // Physical-view allocation
                let vbase = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>();
                assert!(!vbase.is_null());
                let vslice = std::slice::from_raw_parts_mut(vbase, size);
                for (i, b) in vslice.iter_mut().enumerate() {
                    *b = (i.wrapping_mul(2654435761) >> 15) as u8;
                }
                crate::inplace::title_memory_view(vbase as usize, size, vbase as usize, 0);
                let held_scalar = digest_scalar(vslice);
                let held_fast = digest_fast(vslice);

                // Baseline: `with_read(read_there + digest_scalar)` + post-`same` `fingerprint_baseline`
                let mut baseline_once = || {
                    let same = with_read(size, |read| {
                        crate::host::read_there(vbase, read) != 0 && digest_scalar(read) == held_scalar
                    });
                    assert!(same);
                    std::hint::black_box(fingerprint_baseline(vbase as u64, size as u64));
                };
                baseline_once();
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    baseline_once();
                }
                let base_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters);

                // Fast view in-place + reused fingerprint (always hashed live)
                let mut fast = HeldFast::default();
                let (ok, fp, _) = check_memory_unchanged(vbase, size, size as u64, held_fast, &mut fast, true, false);
                assert!(ok && fp.is_some());
                let t1 = std::time::Instant::now();
                for _ in 0..iters {
                    let (ok, fp, _) = check_memory_unchanged(vbase, size, size as u64, held_fast, &mut fast, true, false);
                    std::hint::black_box((ok, fp));
                }
                let view_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(iters);

                crate::inplace::views_gone(vbase as usize, size);
                assert_ne!(VirtualFree(vbase.cast(), 0, MEM_RELEASE), 0);

                // Write-watched allocation (live `GetWriteWatch` clean skip)
                let wbase = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE).cast::<u8>();
                assert!(!wbase.is_null());
                let wslice = std::slice::from_raw_parts_mut(wbase, size);
                for (i, b) in wslice.iter_mut().enumerate() {
                    *b = (i.wrapping_mul(2654435761) >> 15) as u8;
                }
                let mut wfast = HeldFast::default();
                let (ok, fp, _) = check_memory_unchanged(wbase, size, size as u64, held_fast, &mut wfast, true, false);
                assert!(ok && fp.is_some() && wfast.watch_asked != 0);
                let t3 = std::time::Instant::now();
                for _ in 0..iters {
                    let (ok, fp, _) = check_memory_unchanged(wbase, size, size as u64, held_fast, &mut wfast, true, false);
                    std::hint::black_box((ok, fp));
                }
                let watch_us = t3.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
                assert_ne!(VirtualFree(wbase.cast(), 0, MEM_RELEASE), 0);

                println!(
                    "  {:>4} KiB: base {:7.2} us | view-inplace {:6.2} us ({:5.2}x) | live-watch-skip {:6.2} us ({:6.1}x)",
                    size >> 10, base_us, view_us, base_us / view_us, watch_us, base_us / watch_us
                );
            }
        }
    }

    pub(super) static LIVE_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn pso_live_next_after_interval_cache_exact() {
        let _lock = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut rng = 0xfeed_face_cafe_beefu64;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng >> 32
        };

        const BASE: usize = 0x6000_0000_0000;
        const RES_BASE: usize = 0xDEAD_1000;
        let mut live_ids: Vec<usize> = Vec::new();

        for round in 0..50usize {
            // Mutate LIVE across inserts, relocations, duplicate starts, removals, and range frees.
            {
                let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
                match round % 5 {
                    0 | 1 => {
                        for k in 0..8usize {
                            let res = RES_BASE + round * 16 + k;
                            // Deliberately allow duplicate start addresses (`% 64`).
                            let start = BASE + ((next() as usize) % 64) * 0x1000;
                            live.insert(res, start, false);
                            live_ids.push(res);
                        }
                    }
                    2 => {
                        // Relocate existing resources to new start addresses.
                        for &res in live_ids.iter().take(6) {
                            let start = BASE + ((next() as usize) % 64) * 0x1000;
                            live.insert(res, start, false);
                        }
                    }
                    3 => {
                        // Remove several individual resources.
                        for _ in 0..4 {
                            if let Some(res) = live_ids.pop() {
                                live.remove(res);
                            }
                        }
                    }
                    _ => {
                        // Sweep a range.
                        let at = BASE + ((next() as usize) % 48) * 0x1000;
                        live.free_range(at, 16 * 0x1000);
                    }
                }
                LIVE_EPOCH.0.fetch_add(1, std::sync::atomic::Ordering::Release);
            }

            // Verify 200+ random & boundary queries match OFF bit-for-bit.
            let boundaries = [
                (0usize, usize::MAX),
                (BASE - 1, BASE + 0x10_0000),
                (BASE, BASE + 0x10_0000),
                (BASE + 1, BASE + 0x10_0000),
                (BASE + 0x4_0000, BASE + 0x4_0000), // limit == address
                (BASE + 0x4_0000, BASE + 0x2_0000), // limit < address
                (usize::MAX - 1, usize::MAX),
                (usize::MAX, usize::MAX),
            ];
            for &(addr, limit) in &boundaries {
                let off = crate::pipeline::with_pso_lookup_fast(false, || next_texture_after(addr, limit));
                let on1 = crate::pipeline::with_pso_lookup_fast(true, || next_texture_after(addr, limit));
                let on2 = crate::pipeline::with_pso_lookup_fast(true, || next_texture_after(addr, limit));
                assert_eq!(on1, off, "round {round} boundary miss addr={addr:#x} limit={limit:#x}");
                assert_eq!(on2, off, "round {round} boundary hit addr={addr:#x} limit={limit:#x}");
            }
            for _ in 0..200 {
                let addr = BASE + ((next() as usize) % 70) * 0x800;
                let limit = BASE + ((next() as usize) % 70) * 0x1000;
                let off = crate::pipeline::with_pso_lookup_fast(false, || next_texture_after(addr, limit));
                let on = crate::pipeline::with_pso_lookup_fast(true, || next_texture_after(addr, limit));
                assert_eq!(on, off, "round {round} random query addr={addr:#x} limit={limit:#x}");
            }
        }

        // Clean up all synthetic entries.
        {
            let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
            live.free_range(BASE, 0x100_0000);
            for res in live_ids {
                live.remove(res);
            }
            LIVE_EPOCH.0.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }
}

#[cfg(test)]
pub(crate) fn bench_live_next_after_12w() {
    use std::hint::black_box;
    use std::time::Instant;

    let _lock = tex_hash_fast_tests::LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const WORKERS: usize = 12;
    const FRAMES: usize = 200;
    const QUERIES_PER_WORKER_FRAME: usize = 1_000;
    const BASE: usize = 0x7000_0000_0000;
    const RES_BASE: usize = 0xCAFE_0000;
    const COUNT: usize = 512;

    {
        let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
        for i in 0..COUNT {
            live.insert(RES_BASE + i, BASE + i * 0x10_0000, false);
        }
        LIVE_EPOCH.0.fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    let run = |fast: bool| -> f64 {
        let barrier = Arc::new(std::sync::Barrier::new(WORKERS));
        let t0 = Instant::now();
        std::thread::scope(|scope| {
            for tid in 0..WORKERS {
                let barrier = barrier.clone();
                scope.spawn(move || {
                    crate::pipeline::with_pso_lookup_fast(fast, || {
                        // Warm 8 hot root-SRV buffer intervals per worker.
                        for slot in 0..8usize {
                            let addr = BASE + ((tid * 16 + slot) % COUNT) * 0x10_0000 + 0x1000;
                            let _ = black_box(next_texture_after(addr, addr + 0x20_0000));
                        }
                        barrier.wait();
                        let mut rng = (tid as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                        let mut acc = 0usize;
                        for _ in 0..(FRAMES * QUERIES_PER_WORKER_FRAME) {
                            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            let slot = ((rng >> 33) as usize) & 7;
                            let addr = BASE + ((tid * 16 + slot) % COUNT) * 0x10_0000 + 0x1000 + (((rng >> 40) as usize) & 0xFFF);
                            if let Some(n) = next_texture_after(addr, addr + 0x20_0000) {
                                acc ^= n;
                            }
                        }
                        black_box(acc);
                    });
                });
            }
        });
        t0.elapsed().as_secs_f64() * 1000.0 / (FRAMES as f64)
    };

    let off_ms = run(false);
    let on_ms = run(true);
    println!(
        "[BENCH] live_next_after_12w (12000 queries/f): legacy={:.4} ms/f | fast={:.4} ms/f | speedup={:.2}x",
        off_ms,
        on_ms,
        off_ms / on_ms.max(1e-9)
    );

    {
        let mut live = LIVE.write().unwrap_or_else(|e| e.into_inner());
        for i in 0..COUNT {
            live.remove(RES_BASE + i);
        }
        LIVE_EPOCH.0.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

#[cfg(test)]
mod tex_simd_fast_tests {
    use super::*;

    /// When `VICTORY_TEX_SIMD_FAST` is unset, `tex_simd_fast()` is strictly false
    /// and `digest`, `fingerprint`, and `is_all_zero` run the exact baseline path.
    #[test]
    fn tex_simd_unset_switch_matches_baseline() {
        if std::env::var_os("VICTORY_TEX_SIMD_FAST").is_some_and(|v| v == "1") {
            return;
        }
        assert!(!tex_simd_fast());
        if !tex_hash_fast() {
            for len in [0usize, 17, 16 << 10, 48 << 10, (48 << 10) + 1] {
                let buf: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(2654435761) >> 17) as u8).collect();
                assert_eq!(digest(&buf), digest_scalar(&buf), "unset digest mismatch len={len}");
                assert_eq!(
                    fingerprint(buf.as_ptr() as u64, len as u64),
                    fingerprint_baseline(buf.as_ptr() as u64, len as u64),
                    "unset fingerprint mismatch len={len}"
                );
            }
        }
    }

    /// Proves 100% bit-exact parity between `digest_avx2` and `digest_avx2_scalar`,
    /// 100% bit-exact parity between `is_all_zero_avx2` and scalar, and full
    /// collision/avalanche sensitivity across lengths, single-bit flips, adjacent
    /// byte swaps, and swapped 32B..4096B stripes.
    #[test]
    fn tex_simd_avx2_hash_bit_exact_scalar_parity_and_avalanche() {
        // 1. Exact AVX2 vs scalar parity for every length 0..=513 and unaligned offsets 1..31.
        let mut backing = vec![0u8; 600];
        for (i, b) in backing.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(2654435761) >> 16) ^ (i * 131)) as u8;
        }
        for len in 0..=513 {
            let off = len % 31;
            let slice = &backing[off..off + len];
            assert_eq!(
                digest_simd(slice),
                digest_avx2_scalar(slice),
                "AVX2 vs scalar digest mismatch at len={len} off={off}"
            );
        }
        for &big_len in &[4096usize, 16 << 10, 48 << 10, (256 << 10) + 77, 1 << 20] {
            let big: Vec<u8> = (0..big_len)
                .map(|i| ((i.wrapping_mul(1103515245).wrapping_add(12345)) >> 16) as u8)
                .collect();
            assert_eq!(digest_simd(&big), digest_avx2_scalar(&big), "big parity len={big_len}");
        }

        // 2. All 400 zero lengths, single-byte mutations, and adjacent swaps are distinct.
        let zeros = [0u8; 400];
        let mut seen: Vec<Digest> = (0..400).map(|n| digest_simd(&zeros[..n])).collect();
        for at in 0..400 {
            for value in [1u8, 0x80, 0xff] {
                let mut bytes = zeros;
                bytes[at] = value;
                let h = digest_simd(&bytes);
                assert_eq!(h, digest_avx2_scalar(&bytes));
                seen.push(h);
            }
        }
        let text: Vec<u8> = (0..400u32).map(|i| ((i * 37 + 11) >> 2) as u8).collect();
        for at in 0..399 {
            let mut bytes = text.clone();
            bytes.swap(at, at + 1);
            if bytes != text {
                seen.push(digest_simd(&bytes));
            }
        }
        seen.push(digest_simd(&text));
        let n = seen.len();
        seen.sort_unstable_by_key(|d| d.0);
        seen.dedup();
        assert_eq!(seen.len(), n, "collision detected in digest_simd");

        // 3. Non-commutativity: swapping any two 32/64/128/256/512/4096-byte stripes changes hash.
        let base_buf: Vec<u8> = (0usize..16384)
            .map(|i| (i.wrapping_mul(2654435761) >> 17) as u8)
            .collect();
        let base_h = digest_simd(&base_buf);
        for &stride in &[32usize, 64, 128, 256, 512, 1024, 4096] {
            let mut swapped = base_buf.clone();
            let (left, right) = swapped.split_at_mut(stride);
            left[..stride].swap_with_slice(&mut right[..stride]);
            assert_ne!(digest_simd(&swapped), base_h, "missed stripe swap stride={stride}");
        }

        // 4. `is_all_zero_simd` exact parity across lengths 0..=300 and 256 KiB boundary probes.
        for len in 0..=300 {
            let mut z = vec![0u8; len];
            assert!(is_all_zero_simd(&z), "false nonzero at len={len}");
            if len > 0 {
                for &pos in &[0usize, len / 2, len - 1] {
                    z[pos] = 1;
                    assert!(!is_all_zero_simd(&z), "missed nonzero at len={len} pos={pos}");
                    z[pos] = 0;
                }
            }
        }
        let mut big_z = vec![0u8; 256 << 10];
        assert!(is_all_zero_simd(&big_z));
        for &pos in &[0usize, 31, 32, 127, 128, 129, 65536, (256 << 10) - 1] {
            big_z[pos] = 0x80;
            assert!(!is_all_zero_simd(&big_z), "missed nonzero in 256K at pos={pos}");
            big_z[pos] = 0;
        }
    }

    /// Verifies AVX2 SIMD fingerprint, physical-view in-place hashing (plain CPU
    /// write detection outside fingerprint windows), and live `MEM_WRITE_WATCH`
    /// dirty-page early-out (including under standing `ask_once` + `wrote`).
    #[test]
    fn tex_simd_fingerprint_and_write_watch_dirty_early_out() {
        crate::watch::without_virtual_views_in_test(|| {
            use windows_sys::Win32::System::Memory::*;
            const MEM_WRITE_WATCH: u32 = 0x20_0000;
            const BLOCK: usize = 64 << 10;
            const SIZE: usize = 4 * BLOCK;

            // SAFETY: private test allocations owned and freed inside this test.
            unsafe {
                // A. Physical view: in-place AVX2 fingerprint + plain CPU write detection.
                let vbase = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>();
                assert!(!vbase.is_null());
                let vslice = std::slice::from_raw_parts_mut(vbase, SIZE);
                for (i, b) in vslice.iter_mut().enumerate() {
                    *b = ((i * 131 + i / 257) ^ 0x5a) as u8;
                }
                for b in 0..4 {
                    crate::inplace::title_memory_view(
                        vbase as usize + b * BLOCK,
                        BLOCK,
                        vbase as usize,
                        (b * BLOCK) as u64,
                    );
                }
                let held = digest_simd(vslice);
                let expected_fp = fingerprint_from_slice_mode(vslice, true);
                let (fp, is_view) = fingerprint_fast_classified_mode(vbase as u64, SIZE as u64, true);
                assert!(is_view);
                assert_eq!(fp, expected_fp);

                let mut fast = HeldFast::default();
                let (same, print, updated) =
                    check_memory_unchanged_mode(vbase, SIZE, SIZE as u64, held, &mut fast, true, false, true);
                assert!(same && updated);
                assert_eq!(print, Some((vbase as u64, SIZE as u64, expected_fp)));

                // Plain CPU write OUTSIDE all three 16 KiB fingerprint windows must be caught!
                vslice[BLOCK + 17] ^= 0xff;
                let (same, print, _) =
                    check_memory_unchanged_mode(vbase, SIZE, SIZE as u64, held, &mut fast, true, false, true);
                assert!(!same && print.is_none());
                vslice[BLOCK + 17] ^= 0xff;

                // Partial physical view (block 2 unmapped -> zero window digest parity).
                crate::inplace::views_gone(vbase as usize + 2 * BLOCK, BLOCK);
                let mut expected = vslice.to_vec();
                expected[2 * BLOCK..3 * BLOCK].fill(0);
                let (partial_fp, is_partial_view) =
                    fingerprint_fast_classified_mode(vbase as u64, SIZE as u64, true);
                assert!(is_partial_view);
                assert_eq!(partial_fp, fingerprint_from_slice_mode(&expected, true));

                crate::inplace::views_gone(vbase as usize, SIZE);
                assert_ne!(VirtualFree(vbase.cast(), 0, MEM_RELEASE), 0);

                // B. Write-watched allocation: clean skip + 1-byte write detection + ask_once+wrote.
                let wbase = VirtualAlloc(
                    std::ptr::null(),
                    SIZE,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                )
                .cast::<u8>();
                let other = VirtualAlloc(
                    std::ptr::null(),
                    BLOCK,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                )
                .cast::<u8>();
                assert!(!wbase.is_null() && !other.is_null());
                let wslice = std::slice::from_raw_parts_mut(wbase, SIZE);
                for (i, b) in wslice.iter_mut().enumerate() {
                    *b = ((i * 53 + 11) & 0xff) as u8;
                }
                let wheld = digest_simd(wslice);
                let wfp = fingerprint_from_slice_mode(wslice, true);
                let mut wfast = HeldFast::default();

                let (same, print, updated) =
                    check_memory_unchanged_mode(wbase, SIZE, SIZE as u64, wheld, &mut wfast, true, false, true);
                assert!(same && updated && wfast.watch_asked != 0);
                assert_eq!(print, Some((wbase as u64, SIZE as u64, wfp)));

                // Second check hits live GetWriteWatch clean early-out (zero re-hash!).
                let (same, print, updated) =
                    check_memory_unchanged_mode(wbase, SIZE, SIZE as u64, wheld, &mut wfast, true, false, true);
                assert!(same && !updated);
                assert_eq!(print, Some((wbase as u64, SIZE as u64, wfp)));

                // Mutate under standing `ask_once` + unrelated `wrote`.
                struct AskOnceGuard;
                impl Drop for AskOnceGuard {
                    fn drop(&mut self) {
                        crate::watch::ask_once_end();
                    }
                }
                let _g = AskOnceGuard;
                crate::watch::ask_once(&[(wbase as usize, wbase as usize + SIZE)]);
                wslice[8192] ^= 1;
                crate::watch::wrote(other as usize, BLOCK);
                let (same, print, _) =
                    check_memory_unchanged_mode(wbase, SIZE, SIZE as u64, wheld, &mut wfast, true, false, true);
                assert!(!same && print.is_none());
                drop(_g);

                assert_ne!(VirtualFree(wbase.cast(), 0, MEM_RELEASE), 0);
                assert_ne!(VirtualFree(other.cast(), 0, MEM_RELEASE), 0);
            }
        });
    }

    /// Release microbenchmark proving real multi-x speedups (GB/s) for AVX2 SIMD
    /// hashing, AVX2 all-zero detection, in-place physical-view checks, and live
    /// write-watch dirty-page early-out.
    #[test]
    fn tex_simd_hash_and_zero_microbench() {
        use windows_sys::Win32::System::Memory::*;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;

        println!("=== HASH & CHECK BENCH (avx2={}) ===", has_avx2());
        for &size in &[16usize << 10, 48 << 10, 256 << 10, 1 << 20, 4 << 20] {
            let buf: Vec<u8> = (0..size).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
            let iters: u32 = ((64 << 20) / size).clamp(24, 2000) as u32;
            let run = |f: &mut dyn FnMut()| -> (f64, f64) {
                f();
                let t = std::time::Instant::now();
                for _ in 0..iters {
                    f();
                }
                let secs = t.elapsed().as_secs_f64();
                (secs * 1e6 / f64::from(iters), (size as f64 * f64::from(iters)) / (secs * 1e9))
            };
            let (s_us, s_gb) = run(&mut || { std::hint::black_box(digest_scalar(&buf)); });
            let (a_us, a_gb) = run(&mut || { std::hint::black_box(digest_simd(&buf)); });
            println!(
                "  digest {:>4}K: scalar {:6.2}us ({:5.1} GB/s) | avx2 {:6.2}us ({:5.1} GB/s) | {:.2}x",
                size >> 10, s_us, s_gb, a_us, a_gb, s_us / a_us
            );
        }

        // All-zero check microbenchmark (4 MiB).
        let zeros = vec![0u8; 4 << 20];
        let z_iters = 32u32;
        std::hint::black_box(zeros.iter().all(|&b| b == 0));
        let tz0 = std::time::Instant::now();
        for _ in 0..z_iters {
            std::hint::black_box(zeros.iter().all(|&b| b == 0));
        }
        let zs = tz0.elapsed().as_secs_f64();
        std::hint::black_box(is_all_zero_simd(&zeros));
        let tz1 = std::time::Instant::now();
        for _ in 0..z_iters {
            std::hint::black_box(is_all_zero_simd(&zeros));
        }
        let za = tz1.elapsed().as_secs_f64();
        let zgb = (zeros.len() as f64 * f64::from(z_iters)) / 1e9;
        println!(
            "  zero   4096K: scalar {:6.2}us ({:5.1} GB/s) | avx2 {:6.2}us ({:5.1} GB/s) | {:.2}x",
            zs * 1e6 / f64::from(z_iters), zgb / zs, za * 1e6 / f64::from(z_iters), zgb / za, zs / za
        );

        // End-to-end `same` + post-`same` `fingerprint` (baseline vs AVX2 in-place vs live write-watch skip).
        crate::watch::without_virtual_views_in_test(|| {
            for &size in &[256usize << 10, 1 << 20, 4 << 20] {
                let iters: u32 = ((48 << 20) / size).clamp(24, 256) as u32;
                // SAFETY: private allocations owned and freed inside this bench.
                unsafe {
                    let vbase = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>();
                    assert!(!vbase.is_null());
                    let vslice = std::slice::from_raw_parts_mut(vbase, size);
                    for (i, b) in vslice.iter_mut().enumerate() {
                        *b = (i.wrapping_mul(2654435761) >> 15) as u8;
                    }
                    crate::inplace::title_memory_view(vbase as usize, size, vbase as usize, 0);
                    let h_scalar = digest_scalar(vslice);
                    let h_simd = digest_simd(vslice);

                    let mut base_once = || {
                        let same = with_read(size, |read| {
                            crate::host::read_there(vbase, read) != 0 && digest_scalar(read) == h_scalar
                        });
                        assert!(same);
                        std::hint::black_box(fingerprint_baseline(vbase as u64, size as u64));
                    };
                    base_once();
                    let t0 = std::time::Instant::now();
                    for _ in 0..iters {
                        base_once();
                    }
                    let base_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters);

                    let mut fast = HeldFast::default();
                    let (ok, fp, _) =
                        check_memory_unchanged_mode(vbase, size, size as u64, h_simd, &mut fast, true, false, true);
                    assert!(ok && fp.is_some());
                    let t1 = std::time::Instant::now();
                    for _ in 0..iters {
                        let (ok, fp, _) = check_memory_unchanged_mode(
                            vbase, size, size as u64, h_simd, &mut fast, true, false, true,
                        );
                        std::hint::black_box((ok, fp));
                    }
                    let view_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
                    crate::inplace::views_gone(vbase as usize, size);
                    assert_ne!(VirtualFree(vbase.cast(), 0, MEM_RELEASE), 0);

                    let wbase = VirtualAlloc(
                        std::ptr::null(),
                        size,
                        MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                        PAGE_READWRITE,
                    )
                    .cast::<u8>();
                    assert!(!wbase.is_null());
                    let wslice = std::slice::from_raw_parts_mut(wbase, size);
                    for (i, b) in wslice.iter_mut().enumerate() {
                        *b = (i.wrapping_mul(2654435761) >> 15) as u8;
                    }
                    let mut wfast = HeldFast::default();
                    let (ok, fp, _) = check_memory_unchanged_mode(
                        wbase, size, size as u64, h_simd, &mut wfast, true, false, true,
                    );
                    assert!(ok && fp.is_some() && wfast.watch_asked != 0);
                    let t2 = std::time::Instant::now();
                    for _ in 0..iters {
                        let (ok, fp, _) = check_memory_unchanged_mode(
                            wbase, size, size as u64, h_simd, &mut wfast, true, false, true,
                        );
                        std::hint::black_box((ok, fp));
                    }
                    let watch_us = t2.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
                    assert_ne!(VirtualFree(wbase.cast(), 0, MEM_RELEASE), 0);

                    println!(
                        "  check  {:>4}K: base {:6.1}us | avx2-view {:5.1}us ({:4.1}x) | watch-skip {:4.1}us ({:5.1}x)",
                        size >> 10, base_us, view_us, base_us / view_us, watch_us, base_us / watch_us
                    );
                }
            }
        });
    }
}

#[cfg(test)]
mod hitch_polish_tex_copies_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    static POOL_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct SwitchGuard(Option<bool>);
    impl SwitchGuard {
        fn set(v: Option<bool>) -> Self {
            Self(TEX_COPIES_RELEASE_IN_TEST.replace(v))
        }
    }
    impl Drop for SwitchGuard {
        fn drop(&mut self) {
            TEX_COPIES_RELEASE_IN_TEST.set(self.0);
        }
    }

    #[test]
    fn hitch_polish_tex_copies_default_off() {
        let _g = SwitchGuard::set(None);
        if std::env::var_os("VICTORY_TEX_COPIES_RELEASE").is_none() {
            assert!(!tex_copies_release(), "switch must default OFF when unset");
        }
        assert!(!should_use_transient(false, true, false, false, false, false));
    }

    #[test]
    fn hitch_polish_tex_copies_policy_and_oom_rollback() {
        assert!(should_use_transient(true, true, false, false, false, false));
        assert!(!should_use_transient(false, true, false, false, false, false));
        assert!(!should_use_transient(true, false, false, false, false, false));
        assert!(!should_use_transient(true, true, true, false, false, false));
        assert!(!should_use_transient(true, true, false, true, false, false));
        assert!(!should_use_transient(true, true, false, false, true, false));
        assert!(!should_use_transient(true, true, false, false, false, true));

        let reuse = |cached_transient: bool, want_transient: bool| !cached_transient || want_transient;
        assert!(reuse(false, false));
        assert!(reuse(false, true));
        assert!(reuse(true, true));
        assert!(!reuse(true, false));

        let uploaded = AtomicBool::new(false);
        let dirty = AtomicBool::new(true);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(true));
        assert_eq!(claim_upload(&uploaded, &dirty), None);
        dirty.store(true, Ordering::Release);
        uploaded.store(false, Ordering::Release);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(true));
        dirty.store(true, Ordering::Release);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(false));
        assert_eq!(claim_upload(&uploaded, &dirty), None);
    }

    #[test]
    fn hitch_polish_tex_copies_oversized_pool_zero_churn_and_drain() {
        let _lock = POOL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        OVERSIZED_READ_POOL.lock().unwrap_or_else(|e| e.into_inner()).clear();

        let bounded = std::thread::spawn(|| {
            let _g = SwitchGuard::set(Some(true));
            let small = with_read(64 << 10, |b| {
                b.fill(0x5A);
                b.len()
            });
            assert_eq!(small, 64 << 10);
            let cap_after_small = READ.with(|r| r.borrow().capacity());
            assert!(cap_after_small >= (64 << 10) && cap_after_small <= HOT_READ_CAP);

            let os_before = COPIES_RELEASE_STATS[3].load(Ordering::Relaxed);
            let hits_before = COPIES_RELEASE_STATS[4].load(Ordering::Relaxed);

            // First 5.2 MiB read allocates once; next 20 reads reuse from pool
            // with ZERO extra OS allocations (zero VirtualAlloc/page-fault churn).
            let big_size = 5_452_595; // ~5.2 MiB (HEAVY peak oversized read)
            for iter in 0..21usize {
                let got = with_read(big_size, |b| {
                    assert_eq!(b.len(), big_size);
                    b[0] = iter as u8;
                    b[big_size - 1] = (iter ^ 0xA5) as u8;
                    (b[0], b[big_size - 1])
                });
                assert_eq!(got, (iter as u8, (iter ^ 0xA5) as u8));
            }
            let os_delta = COPIES_RELEASE_STATS[3].load(Ordering::Relaxed) - os_before;
            let hits_delta = COPIES_RELEASE_STATS[4].load(Ordering::Relaxed) - hits_before;
            assert_eq!(os_delta, 1, "repeated 5.2 MiB reads must allocate once, not per read");
            assert_eq!(hits_delta, 20, "all 20 follow-up reads must hit OVERSIZED_READ_POOL");

            let cap_after_big = READ.with(|r| r.borrow().capacity());
            assert!(cap_after_big <= HOT_READ_CAP, "TLS READ cap {cap_after_big} > {HOT_READ_CAP}");
            assert_eq!(OVERSIZED_READ_POOL.lock().unwrap_or_else(|e| e.into_inner()).len(), 1);

            // A huge >12 MiB read is not retained in the pool on drop, and total
            // pooled capacity stays bounded at OVERSIZED_POOL_MAX_TOTAL (48 MiB) / 8 slots.
            assert_eq!(OVERSIZED_POOL_MAX_SLOTS, 8);
            assert!(!oversized_pool_can_keep(OVERSIZED_POOL_MAX_ONE + 1, 0, 0));
            assert!(!oversized_pool_can_keep(4 << 20, OVERSIZED_POOL_MAX_SLOTS, 0));
            assert!(oversized_pool_can_keep(4 << 20, OVERSIZED_POOL_MAX_SLOTS - 1, 0));
            assert!(!oversized_pool_can_keep(8 << 20, 1, OVERSIZED_POOL_MAX_TOTAL - (4 << 20)));

            // Idle drain frees the pooled buffer after OVERSIZED_POOL_IDLE (5 s).
            let future = std::time::Instant::now() + OVERSIZED_POOL_IDLE + std::time::Duration::from_secs(1);
            let drained = drain_oversized_read_pool_at(future, OVERSIZED_POOL_IDLE);
            assert_eq!(drained, 1);
            assert!(OVERSIZED_READ_POOL.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
        });
        bounded.join().expect("bounded oversized pool thread passed");

        // Unset parity: switch OFF keeps exact legacy TLS READ growth.
        let legacy = std::thread::spawn(|| {
            let _g = SwitchGuard::set(Some(false));
            let big_size = 2 << 20;
            let len = with_read(big_size, |b| b.len());
            assert_eq!(len, big_size);
            let cap = READ.with(|r| r.borrow().capacity());
            assert!(cap >= big_size, "unset path must keep legacy TLS READ retention");
        });
        legacy.join().expect("legacy parity thread passed");
    }

    #[test]
    fn hitch_polish_tex_copies_hot_budget_and_concurrent_pool() {
        let _lock = POOL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        OVERSIZED_READ_POOL.lock().unwrap_or_else(|e| e.into_inner()).clear();

        // Hot dynamic transient budget enforcement.
        assert!(!try_reserve_hot_transient(0));
        assert!(!try_reserve_hot_transient(HOT_TRANSIENT_MAX_BYTES + 1));
        let mut reserved = 0u64;
        while try_reserve_hot_transient(HOT_TRANSIENT_MAX_BYTES) {
            reserved += HOT_TRANSIENT_MAX_BYTES;
            assert!(reserved <= HOT_TRANSIENT_BUDGET);
        }
        assert!(reserved > 0);
        assert!(!try_reserve_hot_transient(HOT_TRANSIENT_MAX_BYTES));
        release_hot_transient(reserved);

        // Concurrent 8-thread oversized reads stay bounded in both TLS and pool.
        let handles: Vec<_> = (0..8)
            .map(|tid| {
                std::thread::spawn(move || {
                    let _g = SwitchGuard::set(Some(true));
                    for iter in 0..8usize {
                        let small = with_read(32 << 10, |b| {
                            b[0] = (tid ^ iter) as u8;
                            b[0]
                        });
                        assert_eq!(small, (tid ^ iter) as u8);
                        let big = with_read(3 << 20, |b| {
                            b[0] = tid as u8;
                            b[(3 << 20) - 1] = iter as u8;
                            (b[0], b[(3 << 20) - 1])
                        });
                        assert_eq!(big, (tid as u8, iter as u8));
                    }
                    let cap = READ.with(|r| r.borrow().capacity());
                    assert!(cap <= HOT_READ_CAP, "worker {tid} TLS READ cap {cap} > {HOT_READ_CAP}");
                })
            })
            .collect();
        for h in handles {
            h.join().expect("concurrent worker passed");
        }
        let pool = OVERSIZED_READ_POOL.lock().unwrap_or_else(|e| e.into_inner());
        assert!(pool.len() <= OVERSIZED_POOL_MAX_SLOTS);
        let total_cap: usize = pool.iter().map(|e| e.buf.capacity()).sum();
        assert!(total_cap <= OVERSIZED_POOL_MAX_TOTAL);
        drop(pool);
        OVERSIZED_READ_POOL.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    #[test]
    fn ram_stack_tex_copies_release_suite() {
        hitch_polish_tex_copies_default_off();
        hitch_polish_tex_copies_policy_and_oom_rollback();
        hitch_polish_tex_copies_oversized_pool_zero_churn_and_drain();
        hitch_polish_tex_copies_hot_budget_and_concurrent_pool();
    }

    /// Regression test for BUG #2: when `Staging::refresh()` fails to read
    /// title memory (e.g. `VICTORY_TEXTURE_NO_WAIT=1` during a remap / 83% SSD
    /// paging, or transient upload-buffer OOM under `VICTORY_TEX_COPIES_RELEASE=1`),
    /// `PreludeUpload::finish_refresh()` must NOT upload all-zero staging bytes
    /// or permanently mark `uploaded = true`; once the next refresh succeeds,
    /// `finish_refresh()` must claim and upload cleanly.
    #[test]
    fn refresh_incomplete_blocks_zero_upload_and_recovers_on_retry() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(_host) = crate::host::host() else { return };
        let desc = [3u32, 0, 0, 0, 128, 0, 128, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: test-owned committed memory kept for the process.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: `whole` committed bytes at `at`.
        unsafe { std::ptr::write_bytes(at, 0x6B, whole) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        PICKING.set(Some(u64::MAX));
        let staging = staging_detached(texture, &copy, 0).expect("detached staging");
        PICKING.set(None);
        let prelude = PreludeUpload {
            staging: staging.clone(),
            copy,
            on_demand: None,
            resource: texture as usize,
            hoisted: None,
        };

        // Simulate incomplete refresh (remap / paging failure / transient alloc OOM).
        staging.mark_refresh_incomplete(true);
        assert!(staging.is_refresh_incomplete());
        assert!(
            prelude.finish_refresh().is_none(),
            "incomplete refresh must not upload zero-filled staging bytes"
        );
        assert!(
            !staging.uploaded.load(Relaxed),
            "incomplete refresh must leave uploaded=false so the next frame retries"
        );

        // Next frame: memory is readable again and refresh detiles cleanly.
        staging.refresh();
        assert!(!staging.is_refresh_incomplete(), "successful refresh clears refresh_incomplete");
        let claimed = prelude.finish_refresh();
        assert!(claimed.is_some(), "retry after successful refresh must upload");
        assert!(staging.uploaded.load(Relaxed), "successful upload sets uploaded=true");
    }

    /// Ensures `VICTORY_TEX_COPIES_RELEASE=1` never uploads an all-zero black
    /// buffer when transient `detile()` fails under tight 16 GB RAM / OOM, and
    /// never overwrites an already-uploaded valid GPU texture with zeros.
    #[test]
    fn ram_boat_fix_transient_finish_never_overwrites_black_on_oom() {
        use TransientFinish::*;
        // Whenever a detiled buffer sits in `pending`, always submit it.
        for first in [false, true] {
            for failed in [false, true] {
                assert_eq!(transient_finish_action(true, first, failed), UsePending);
            }
        }
        // First upload with legitimately all-zero/unmapped memory (`!refresh_incomplete`):
        // allocates a zeroed upload buffer once (matching eager staging).
        assert_eq!(transient_finish_action(false, true, false), AllocZeroed);
        // First upload whose read/`detile()` failed (OOM / `upload_refused` / remap):
        // MUST retry later rather than marking solid black as uploaded.
        assert_eq!(transient_finish_action(false, true, true), RetryLater);
        // Already-uploaded texture with no freshly detiled buffer:
        // MUST skip and keep the existing valid GPU texture intact.
        assert_eq!(transient_finish_action(false, false, true), Skip);
        assert_eq!(transient_finish_action(false, false, false), Skip);

        // Full state-machine replay: OOM on first detile -> RetryLater -> recovery ->
        // re-upload OOM -> Skip (GPU texture stays valid) -> recovery -> UsePending.
        let uploaded = AtomicBool::new(false);
        let dirty = AtomicBool::new(true);
        let incomplete = AtomicBool::new(true); // frame 1: OOM during detile()
        let first = claim_upload(&uploaded, &dirty).expect("first upload claimed");
        assert!(first);
        assert_eq!(transient_finish_action(false, first, incomplete.load(Ordering::Acquire)), RetryLater);
        dirty.store(true, Ordering::Release);
        uploaded.store(false, Ordering::Release);

        // Frame 2: memory recovers, detile() succeeds and populates pending.
        incomplete.store(false, Ordering::Release);
        let first2 = claim_upload(&uploaded, &dirty).expect("retry claimed as first upload");
        assert!(first2);
        assert_eq!(transient_finish_action(true, first2, incomplete.load(Ordering::Acquire)), UsePending);
        assert!(uploaded.load(Ordering::Acquire) && !dirty.load(Ordering::Acquire));

        // Frame 3: texture modified, re-upload detile() hits OOM (`pending` empty).
        dirty.store(true, Ordering::Release);
        incomplete.store(true, Ordering::Release);
        let reup = claim_upload(&uploaded, &dirty).expect("re-upload claimed");
        assert!(!reup);
        assert_eq!(transient_finish_action(false, reup, incomplete.load(Ordering::Acquire)), Skip);
        assert!(uploaded.load(Ordering::Acquire) && !dirty.load(Ordering::Acquire));

        // Frame 4: memory recovers, next refresh re-hashes & detiles -> UsePending.
        incomplete.store(false, Ordering::Release);
        dirty.store(true, Ordering::Release);
        let reup2 = claim_upload(&uploaded, &dirty).expect("recovered re-upload claimed");
        assert!(!reup2);
        assert_eq!(transient_finish_action(true, reup2, incomplete.load(Ordering::Acquire)), UsePending);

        // Verify full existing tex_copies_release suite stays green.
        ram_stack_tex_copies_release_suite();
    }
}

#[cfg(test)]
mod faces_fix_alias_layout_tests {
    use super::{AliasPart, through_fits};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn texture(format: DXGI_FORMAT, levels: u16) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: levels,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    fn layouts(written: &D3D12_RESOURCE_DESC, read: &D3D12_RESOURCE_DESC) -> Vec<AliasPart> {
        let part = |d: &D3D12_RESOURCE_DESC, level: u32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: d.Format,
                Width: (d.Width >> level) as u32,
                Height: d.Height >> level,
                Depth: 1,
                RowPitch: 1024,
            },
        };
        (0..u32::from(written.MipLevels))
            .map(|level| (part(written, level), part(read, level)))
            .collect()
    }

    /// Alias copy layouts hold while both textures match what they were built
    /// for, and invalidate when the written texture changes format (same width)
    /// or either side changes mip count (`2a6376178`).
    #[test]
    fn alias_layouts_are_made_again_for_other_textures() {
        let written = texture(DXGI_FORMAT_R32_UINT, 3);
        let read = texture(DXGI_FORMAT_R9G9B9E5_SHAREDEXP, 3);
        let parts = layouts(&written, &read);
        assert!(through_fits(&parts, true, &written, &read));
        let other = texture(DXGI_FORMAT_R16G16_FLOAT, 3);
        assert!(!through_fits(&parts, true, &other, &read));
        let fewer = texture(DXGI_FORMAT_R32_UINT, 2);
        assert!(!through_fits(&parts, true, &fewer, &read));
        let held = texture(DXGI_FORMAT_R9G9B9E5_SHAREDEXP, 1);
        assert!(!through_fits(&parts, true, &written, &held));
        assert!(!through_fits(&parts, false, &written, &read));
        assert!(!through_fits(&[], true, &written, &read));
    }
}

#[cfg(test)]
mod faces_fix_upload_guard_tests {
    use super::*;
    use std::ffi::OsStr;
    use std::sync::atomic::Ordering::Relaxed;

    fn with_guard<T>(on: bool, f: impl FnOnce() -> T) -> T {
        struct Reset(Option<bool>);
        impl Drop for Reset {
            fn drop(&mut self) {
                UPLOAD_GUARD_FOR_TESTS.with(|c| c.set(self.0));
            }
        }
        let _reset = Reset(UPLOAD_GUARD_FOR_TESTS.with(|c| c.replace(Some(on))));
        f()
    }

    #[test]
    fn upload_guard_unset_is_off_and_respects_env_values() {
        assert!(!upload_guard_for(None));
        assert!(!upload_guard_for(Some(OsStr::new(""))));
        assert!(!upload_guard_for(Some(OsStr::new("0"))));
        assert!(upload_guard_for(Some(OsStr::new("1"))));
    }

    #[test]
    fn zero_stutter_upload_guard_rt_switch_respects_hw_rt() {
        assert!(!upload_guard_for_with_rt(None, true));
        assert!(!upload_guard_for_with_rt(Some(OsStr::new("0")), true));
        assert!(!upload_guard_for_with_rt(Some(OsStr::new("rt")), false));
        assert!(upload_guard_for_with_rt(Some(OsStr::new("rt")), true));
        assert!(upload_guard_for_with_rt(Some(OsStr::new("RT")), true));
        assert!(upload_guard_for_with_rt(Some(OsStr::new("1")), false));
    }

    /// An upload recorded before a host write and submitted after it flips its
    /// predicate to 1 (skipped) and increments `UPLOADS_OVER_WRITES`; an upload
    /// submitted before the host write keeps its predicate at 0 (runs); and
    /// `forget` clears the submitted-write mark for a released resource.
    #[test]
    fn upload_guard_skips_stale_upload_submitted_after_host_write() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let resource = 0xDEAD_BEEF_1234_0000usize as This;

        with_guard(false, || {
            let list = host.new_list().expect("host list");
            host_write_listed(&list, resource);
            assert!(!guard_upload(&list, resource), "guard must stay inactive when off");
            list.run_deferred_host_for_test();
            assert!(!write_submitted(resource as usize));
        });

        with_guard(true, || {
            let p = predicates().expect("predicate upload buffer");
            let found_before = UPLOADS_OVER_WRITES[0].load(Relaxed);
            let skipped_before = UPLOADS_OVER_WRITES[1].load(Relaxed);

            let list_early = host.new_list().expect("list_early");
            assert!(guard_upload(&list_early, resource));
            unsafe { list_early.list.SetPredication(None, 0, D3D12_PREDICATION_OP_EQUAL_ZERO) };

            let list_stale = host.new_list().expect("list_stale");
            assert!(guard_upload(&list_stale, resource));
            unsafe { list_stale.list.SetPredication(None, 0, D3D12_PREDICATION_OP_EQUAL_ZERO) };

            let list_write = host.new_list().expect("list_write");
            host_write_listed(&list_write, resource);

            // 1. Submit list_early before list_write: must NOT skip.
            list_early.run_deferred_host_for_test();
            assert!(!write_submitted(resource as usize));
            assert_eq!(UPLOADS_OVER_WRITES[0].load(Relaxed), found_before);
            assert_eq!(UPLOADS_OVER_WRITES[1].load(Relaxed), skipped_before);

            // 2. Submit list_write: resource is now marked host-written at submission.
            list_write.run_deferred_host_for_test();
            assert!(write_submitted(resource as usize));

            // 3. Submit list_stale after list_write: must flip its predicate to 1 and count skip.
            list_stale.run_deferred_host_for_test();
            assert_eq!(UPLOADS_OVER_WRITES[0].load(Relaxed), found_before + 1);
            assert_eq!(UPLOADS_OVER_WRITES[1].load(Relaxed), skipped_before + 1);
            let saw_skip = (0..PREDICATE_SLOTS.min(64)).any(|i| unsafe {
                ((p.at + i as usize * 8) as *const u64).read_volatile() == 1
            });
            assert!(saw_skip, "predicate buffer slot should be set to 1");

            // 4. Releasing the resource clears WRITE_SUBMITTED so reuse is not falsely skipped.
            forget(resource as usize);
            assert!(!write_submitted(resource as usize));
        });
    }
}

#[cfg(test)]
mod faces_fix_placed_copied_tests {
    use super::*;

    fn with_placed_copied<T>(on: bool, f: impl FnOnce() -> T) -> T {
        struct Reset(Option<bool>);
        impl Drop for Reset {
            fn drop(&mut self) {
                crate::resource::PLACED_COPIED_FOR_TESTS.with(|c| c.set(self.0));
            }
        }
        let _reset = Reset(crate::resource::PLACED_COPIED_FOR_TESTS.with(|c| c.replace(Some(on))));
        f()
    }

    #[test]
    fn placed_copied_off_keeps_seed_and_twins_inactive() {
        let view = 0xCAFE_0001_0000_0000usize as This;
        let source = 0xCAFE_0002_0000_0000usize as This;
        with_placed_copied(false, || {
            assert!(!crate::resource::placed_copied());
            assert!(crate::resource::placed_twins(source).is_empty());
            assert!(!has_seed_pending(view));
            if let Some(host) = crate::host::host() {
                let list = host.new_list().expect("host list");
                assert!(!seed_pending(&list, view));
            }
        });
    }

    #[test]
    fn host_written_like_and_block_like_match_same_and_cross_block_formats() {
        // Synthetic BC3_UNORM (77) 256x256, 1 layer, 9 mips at unique test address.
        let addr: u64 = 0x7FFF_1000_2000_0000;
        let src_res: usize = 0xCAFE_0003_0000_0000;
        let layers_levels: u32 = (9u32 << 16) | 1u32;
        HOST_WRITTEN_AT
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(addr, (65536, 256, 256, layers_levels, 77, src_res));

        // Same family (BC3_UNORM_SRGB = 78): matches host_written_like.
        let mut same_family = [0u32; 14];
        same_family[4] = 256;
        same_family[6] = 256;
        same_family[7] = layers_levels;
        same_family[8] = 78;
        assert_eq!(host_written_like(addr, &same_family), Some(src_res as This));

        // Cross block format with same 16-byte block size (BC7_UNORM = 98, 7 mips <= 9):
        // does NOT match host_written_like, DOES match host_written_block_like.
        let mut bc7_view = [0u32; 14];
        bc7_view[4] = 256;
        bc7_view[6] = 256;
        bc7_view[7] = (7u32 << 16) | 1u32;
        bc7_view[8] = 98;
        assert_eq!(host_written_like(addr, &bc7_view), None);
        assert_eq!(host_written_block_like(addr, &bc7_view), Some(src_res as This));

        // More mips than written source (10 > 9): rejected.
        bc7_view[7] = (10u32 << 16) | 1u32;
        assert_eq!(host_written_block_like(addr, &bc7_view), None);

        // SEEDS + forget updates SEEDS_LEN and has_seed_pending cleanly
        // (insert directly instead of calling `seed_later` with a synthetic
        // pointer, since `host_written` dereferences live `This` via `texture_memory`).
        let view_res = 0xCAFE_0004_0000_0000usize as This;
        with_placed_copied(true, || {
            {
                let mut seeds = SEEDS.lock().unwrap_or_else(|e| e.into_inner());
                let map = seeds.get_or_insert_with(HashMap::new);
                map.insert(view_res as usize, src_res);
                SEEDS_LEN.store(map.len(), std::sync::atomic::Ordering::Relaxed);
            }
            assert!(has_seed_pending(view_res));
            forget(view_res as usize);
            assert!(!has_seed_pending(view_res));
        });

        // Clean up test entry.
        forget(src_res);
    }
}
