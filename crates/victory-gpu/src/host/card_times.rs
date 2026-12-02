//! The card's time by kind of work (`VICTORY_CARD_TIMES=1`, in the release
//! build): the card is busy most of a frame, and this says how that time
//! splits between the title's draws, dispatches, copies and the like and the
//! work the layer adds, on the title's lists and on lists of its own.
//!
//! Each list keeps the kind of work it records now. A site names the kind of
//! the command it is about to record ([`Stamps::kind`]); when that is another
//! kind than the list's, a GPU timestamp goes into the list first and the
//! new kind is noted on our side. One more stamp goes in at the list's close,
//! and one resolve of the list's stamps into a read-back buffer. Draws in a
//! row to the same kind of target add nothing. The time from one stamp to the
//! next belongs to the kind of the first.
//!
//! What the numbers mean: a timestamp is written when the work recorded
//! before it has gone through the end of the card's pipe. Work of
//! consecutive kinds overlaps on the card (the next kind's first commands
//! begin while the last ones of the kind before finish), so an interval is
//! the time the card took to get through that kind's commands after the
//! previous kind's, not the time those commands alone would take. A stamp
//! may also make the card drain the work before it, which adds a little
//! time of its own: fewer stamps, less of that. Idle time inside a list (a
//! wait for a barrier, the card starved of work) counts to the kind before
//! it. Time between lists, and between a list's start and its first kind,
//! is in no kind. Only the drawing (direct) queue is timed: work on the copy
//! and compute queues (`upq`, `texture::ahead`, `awake`, the relay's fetch on
//! the copy queue) is not.
//!
//! The stamps live in one heap, given out in blocks to the lists as they
//! first stamp. A block is read, and given out again, only after the
//! submission that ran its list has completed on the host's fence (never
//! waited for: blocks whose fence is not there yet wait for a later look). A
//! list executed several times between resets is counted once, by its last
//! run.

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use super::Host;

/// The kinds of work, in the order of the line's names ([`NAMES`]).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Kind {
    /// A title draw with no colour target and a depth target: shadow maps,
    /// depth prepasses.
    DrawDepthOnly,
    /// A title draw into a colour target at least [`SCENE_WIDTH`] wide: the
    /// scene, or larger.
    DrawScene,
    /// A title draw into other colour targets (or into none, with no depth).
    #[default]
    DrawSmall,
    /// A title dispatch.
    Dispatch,
    /// A title mesh dispatch, whatever its targets.
    DispatchMesh,
    /// A title indirect execution, recorded directly or merged with others.
    ExecuteIndirect,
    /// Title copies by what from and into (with their bytes).
    CopyBufBuf,
    CopyBufTex,
    CopyTexTex,
    CopyTexBuf,
    /// A title clear of a render target or a depth target.
    Clear,
    /// A title resolve of a multisampled texture.
    Resolve,
    /// The upscaling evaluated on a title list (`crate::streamline`).
    Dlss,
    /// The layer's on title lists: the clamps of indirect arguments, the
    /// zeroing and copying out of their budget.
    OwnClamp,
    /// Texture uploads recorded in the list, zeroing of pooled textures and
    /// of tiled levels the card writes.
    OwnTexUpload,
    /// Copies of a texture into another of its formats (`texture::alias`).
    OwnAlias,
    /// Copies between a depth texture and its colour twin, and the pass that
    /// writes depth from the twin.
    OwnTwin,
    /// Snapshots for placed copies (`place_constant`, `place_source`).
    OwnPlace,
    /// Textures shaders wrote, copied back (`crate::texback`).
    OwnTexBack,
    /// The stand-in passes for ambient light and reflections (`crate::ambient`).
    OwnAmbient,
    /// The copy of the colour without the interface (frame generation).
    OwnHudless,
    /// The layer's own lists: in a list's prelude, the detiling of textures,
    /// the uploads, the twin copies.
    PreludeDetile,
    PreludeUpload,
    PreludeTwin,
    /// The list ahead of a submission that sends title bytes to their copies
    /// in the card's memory and hashes them again (`card_before`).
    SendSync,
    /// The compare behind a submission's lists (`card_before`).
    Compare,
    /// Copies and fills between flights done on the card (`card_steps`).
    CardSteps,
    /// The present list: composite, copies, panel, menu, FSR's preparing.
    Present,
    /// The list of texture uploads made at a pipeline's bake (`crate::draw`).
    BakeList,
    /// The fetch of what shaders wrote, on the drawing queue (`card_back`).
    LandingFetch,
    /// The rest of a list whose block was full, whatever its kinds (their
    /// commands still count to their own kinds).
    Overflowed,
}

/// How many kinds there are.
pub(crate) const KINDS: usize = Kind::Overflowed as usize + 1;

/// The kinds' names, as the line prints them.
const NAMES: [&str; KINDS] = [
    "DrawDepthOnly",
    "DrawScene",
    "DrawSmall",
    "Dispatch",
    "DispatchMesh",
    "ExecuteIndirect",
    "CopyBufBuf",
    "CopyBufTex",
    "CopyTexTex",
    "CopyTexBuf",
    "Clear",
    "Resolve",
    "Dlss",
    "OwnClamp",
    "OwnTexUpload",
    "OwnAlias",
    "OwnTwin",
    "OwnPlace",
    "OwnTexBack",
    "OwnAmbient",
    "OwnHudless",
    "PreludeDetile",
    "PreludeUpload",
    "PreludeTwin",
    "SendSync",
    "Compare",
    "CardSteps",
    "Present",
    "BakeList",
    "LandingFetch",
    "Overflowed",
];

/// The kinds whose bytes the line says.
const WITH_BYTES: [Kind; 4] = [Kind::CopyBufBuf, Kind::CopyBufTex, Kind::CopyTexTex, Kind::CopyTexBuf];

/// The narrowest colour target whose draws are [`Kind::DrawScene`]: the
/// 1280x720 scene and anything larger; the title's smaller targets (bloom,
/// reductions, the interface's) are under it.
pub(crate) const SCENE_WIDTH: u64 = 1200;

/// Stamps in the heap, and in a block: a list stamps at most `BLOCK - 1`
/// kinds (one is kept for its close). Lists live about three frames from
/// their first stamp to the reset after their run, some two hundred a
/// frame: a thousand blocks.
const BLOCK: usize = 256;
const BLOCKS: usize = 1024;
const STAMPS: usize = BLOCK * BLOCKS;

/// The kind of a title draw into colour targets of these widths (host
/// textures' top levels: a view of a lower level counts as the texture's
/// size) and, with no colour target, whether a depth target is bound.
pub(crate) fn draw_kind(widths: impl IntoIterator<Item = u64>, depth: bool) -> Kind {
    let mut any = false;
    for width in widths {
        if width >= SCENE_WIDTH {
            return Kind::DrawScene;
        }
        any = true;
    }
    if !any && depth { Kind::DrawDepthOnly } else { Kind::DrawSmall }
}

/// The bytes a copy of `texture` moves, as the host lays them out for a
/// copy into a buffer: of every subresource (`sub` None), or of one, or of
/// the part of one a box covers (`region`: width, height, depth).
/// Only with the switch on (it asks the device).
pub(crate) fn texture_bytes(texture: &ID3D12Resource, sub: Option<u32>, region: Option<[u32; 3]>) -> u64 {
    let Some(host) = super::host() else {
        return 0;
    };
    // SAFETY: plain queries of a live texture's description and layout.
    unsafe {
        let desc = texture.GetDesc();
        let (first, count) = match sub {
            Some(sub) => (sub, 1),
            None => {
                let arrays = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize) };
                (0, u32::from(desc.MipLevels.max(1)) * arrays.max(1))
            }
        };
        let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        host.device
            .GetCopyableFootprints(&desc, first, count, 0, (count == 1).then_some(&raw mut layout), None, None, Some(&mut total));
        if total == u64::MAX {
            return 0;
        }
        let f = layout.Footprint;
        match region {
            Some([w, h, d]) if count == 1 && f.Width > 0 && f.Height > 0 && f.Depth > 0 => {
                let part = u64::from(w.min(f.Width)) * u64::from(h.min(f.Height)) * u64::from(d.min(f.Depth));
                total * part / (u64::from(f.Width) * u64::from(f.Height) * u64::from(f.Depth))
            }
            _ => total,
        }
    }
}

/// Whether the card's time is measured by kind (`VICTORY_CARD_TIMES=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_TIMES").is_some_and(|v| v == "1"))
}

/// The heap and its mapped read-back buffer, made at the first stamp.
struct Card {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// The mapping of `back`: [`STAMPS`] ticks.
    data: usize,
    ticks_per_ms: f64,
}

// SAFETY: free-threaded D3D12 objects; the mapping is read only behind the
// ring's lock, at blocks whose resolves have completed.
unsafe impl Send for Card {}
unsafe impl Sync for Card {}

static CARD: OnceLock<Option<Card>> = OnceLock::new();

fn card() -> Option<&'static Card> {
    CARD.get_or_init(|| {
        let host = super::host()?;
        host.make_card_times()
            .inspect_err(|e| tracing::warn!(error = %e, "no stamps for the card's time by kind (VICTORY_CARD_TIMES)"))
            .ok()
    })
    .as_ref()
}

/// One list's stamps while it is recorded and until its run is read. None
/// until the list's first kind (and always with the switch off).
#[derive(Default)]
pub(crate) struct Stamps(Option<Box<Inner>>);

#[derive(Default)]
struct Inner {
    /// The block of the heap the stamps go to, from its first stamp on.
    block: Option<u32>,
    /// The kind each stamp begins, in order; the stamp after the last is
    /// the list's close.
    kinds: Vec<Kind>,
    current: Option<Kind>,
    /// The kind of everything the list records, for our own host lists
    /// (the present's, the bake's, `card_steps`'): what their sites name
    /// is counted as it.
    whole: Option<Kind>,
    /// Commands and bytes per kind.
    commands: [u32; KINDS],
    bytes: [u64; KINDS],
    /// Kinds that found the block full (their time went to the last kind).
    overflowed: bool,
    /// Whether no block was free for the list.
    no_block: bool,
    /// Whether the close's stamp and resolve are recorded.
    closed: bool,
    /// The last submission that ran the list, on the host's fence (0: none).
    fence: u64,
}

impl Stamps {
    /// The command about to be recorded into `list` is of `kind` (moving
    /// `bytes`): a stamp first if the list's work so far was of another
    /// kind. Nothing with the switch off.
    pub(crate) fn kind(&mut self, list: &ID3D12GraphicsCommandList, kind: Kind, bytes: u64) {
        // (Without the heap nothing is noted: nothing could read it.)
        if !on() || card().is_none() {
            return;
        }
        let s = self.0.get_or_insert_with(Box::default);
        let kind = s.whole.unwrap_or(kind);
        s.commands[kind as usize] += 1;
        s.bytes[kind as usize] += bytes;
        if s.closed || s.current == Some(kind) || s.no_block || s.overflowed {
            return;
        }
        if s.block.is_none() {
            s.block = take_block();
            if s.block.is_none() {
                s.no_block = true;
                return;
            }
        }
        // The last two kept: one for the rest of the list, when the block is
        // full, so that rest is not given to the kind it was at; one for the close.
        let kind = if s.kinds.len() + 2 >= BLOCK {
            s.overflowed = true;
            Kind::Overflowed
        } else {
            kind
        };
        let (Some(block), Some(card)) = (s.block, card()) else {
            return;
        };
        // SAFETY: an open list; the index lies in the list's block.
        unsafe { list.EndQuery(&card.heap, D3D12_QUERY_TYPE_TIMESTAMP, block * BLOCK as u32 + s.kinds.len() as u32) };
        s.kinds.push(kind);
        s.current = Some(kind);
    }

    /// Everything recorded into `list` from now to its reset is of `kind`
    /// (one of our own host lists): with `now`, the first stamp now, else at
    /// the first command a site names.
    pub(crate) fn whole(&mut self, list: &ID3D12GraphicsCommandList, kind: Kind, now: bool) {
        if !on() {
            return;
        }
        self.0.get_or_insert_with(Box::default).whole = Some(kind);
        if now {
            self.kind(list, kind, 0);
        }
    }

    /// The list is about to close: the last stamp, and the resolve of its
    /// stamps into the read-back buffer.
    pub(crate) fn close(&mut self, list: &ID3D12GraphicsCommandList) {
        let Some(s) = self.0.as_mut() else {
            return;
        };
        if s.closed {
            return;
        }
        s.closed = true;
        let (Some(block), Some(card)) = (s.block, card()) else {
            return;
        };
        if s.kinds.is_empty() {
            return;
        }
        let first = block * BLOCK as u32;
        let count = s.kinds.len() as u32 + 1;
        // SAFETY: an open list; the range lies in the list's block, and in
        // the read-back buffer at the same place.
        unsafe {
            list.EndQuery(&card.heap, D3D12_QUERY_TYPE_TIMESTAMP, first + count - 1);
            list.ResolveQueryData(&card.heap, D3D12_QUERY_TYPE_TIMESTAMP, first, count, &card.back, u64::from(first) * 8);
        }
    }

    /// The list goes to the card in the submission that signals `fence` on
    /// the host's fence.
    pub(crate) fn sent(&mut self, fence: u64) {
        if let Some(s) = self.0.as_mut() {
            s.fence = s.fence.max(fence);
        }
    }

    /// Every run of the list is over or the list is let go (its reset or
    /// drop): its block is read once its last submission has completed, and
    /// given out again.
    pub(crate) fn done(&mut self) {
        let Some(s) = self.0.take() else {
            return;
        };
        // (Named a kind, recorded nothing: the bake's list, often.)
        if s.block.is_none() && s.commands.iter().all(|&c| c == 0) {
            return;
        }
        let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
        ring.pending.push(s);
    }
}

/// The blocks of the heap: free ones, and those of lists let go whose runs
/// are still to be read; what was read, added up.
struct Ring {
    filled: bool,
    free: Vec<u32>,
    /// Lists let go, to read when their fence is reached.
    pending: Vec<Box<Inner>>,
    /// Our own lists recorded under the submission lock, for the fence of
    /// that submission.
    unsent: Vec<Box<Inner>>,
    sums: Sums,
}

static RING: Mutex<Ring> = Mutex::new(Ring {
    filled: false,
    free: Vec::new(),
    pending: Vec::new(),
    unsent: Vec::new(),
    sums: Sums::new(),
});

/// What the lists read add up to since the last line.
#[derive(Debug, Clone, PartialEq)]
struct Sums {
    ticks: [u64; KINDS],
    commands: [u64; KINDS],
    bytes: [u64; KINDS],
    /// Lists read, and their stamps.
    lists: u64,
    stamps: u64,
    /// Lists that ran with no free block, or that had a full one.
    no_block: u64,
    overflowed: u64,
    /// Lists recorded but not sent (or not closed by us), and lists whose
    /// stamps made no sense (backwards, or longer than a second).
    unsent: u64,
    unreadable: u64,
}

impl Sums {
    const fn new() -> Self {
        Self {
            ticks: [0; KINDS],
            commands: [0; KINDS],
            bytes: [0; KINDS],
            lists: 0,
            stamps: 0,
            no_block: 0,
            overflowed: 0,
            unsent: 0,
            unreadable: 0,
        }
    }
}

/// The ticks of one list's stamps as ticks per kind: `ticks[i]` was taken
/// before the commands of `kinds[i]`, the last at the list's close, so the
/// time from stamp `i` to stamp `i + 1` is `kinds[i]`'s. None if the stamps
/// do not fit the kinds, go backwards, are missing (0), or span more than
/// `limit` ticks (stamps of an earlier use of the block, never written over).
fn per_kind(ticks: &[u64], kinds: &[Kind], limit: u64) -> Option<[u64; KINDS]> {
    if kinds.is_empty() || ticks.len() != kinds.len() + 1 || ticks.contains(&0) {
        return None;
    }
    if ticks.windows(2).any(|w| w[1] < w[0]) || ticks[ticks.len() - 1] - ticks[0] > limit {
        return None;
    }
    let mut out = [0; KINDS];
    for (w, kind) in ticks.windows(2).zip(kinds) {
        out[*kind as usize] += w[1] - w[0];
    }
    Some(out)
}

/// A free block, if there is one (blocks whose lists' runs completed are
/// read and freed first when none is).
fn take_block() -> Option<u32> {
    let card = card()?;
    let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    if !ring.filled {
        ring.filled = true;
        ring.free = (0..BLOCKS as u32).rev().collect();
    }
    if ring.free.is_empty() {
        collect(&mut ring, card, completed());
    }
    ring.free.pop()
}

/// The host's fence as the card has reached it (`u64::MAX`: device lost,
/// or no host).
fn completed() -> u64 {
    // SAFETY: a plain query of the fence.
    super::host().map_or(u64::MAX, |host| unsafe { host.fence.GetCompletedValue() })
}

/// The lists let go whose last submission has completed (`completed` on the
/// host's fence) are read into the sums and their blocks freed; lists never
/// sent free theirs unread.
fn collect(ring: &mut Ring, card: &Card, completed: u64) {
    if completed == u64::MAX {
        return;
    }
    let mut i = 0;
    while i < ring.pending.len() {
        let s = &ring.pending[i];
        if s.closed && s.fence != 0 && s.fence > completed {
            i += 1;
            continue;
        }
        let s = ring.pending.swap_remove(i);
        read(ring, card, &s);
    }
}

/// One list's stamps into the sums, its block freed: a list that was sent
/// only once its run has completed.
fn read(ring: &mut Ring, card: &Card, s: &Inner) {
    let sums = &mut ring.sums;
    if !s.closed || s.fence == 0 {
        sums.unsent += 1;
    } else if s.no_block {
        sums.no_block += 1;
    } else if let Some(block) = s.block {
        let first = block as usize * BLOCK;
        let count = s.kinds.len() + 1;
        // SAFETY: the block's range lies in the mapping; the list's resolve
        // completed (its submission's fence was reached, or it was waited
        // for); the CPU never writes the read-back buffer.
        let ticks: Vec<u64> = (0..count)
            .map(|j| unsafe { (card.data as *const u64).add(first + j).read_volatile() })
            .collect();
        match per_kind(&ticks, &s.kinds, (card.ticks_per_ms * 1000.0) as u64) {
            Some(times) => {
                for k in 0..KINDS {
                    sums.ticks[k] += times[k];
                    sums.commands[k] += u64::from(s.commands[k]);
                    sums.bytes[k] += s.bytes[k];
                }
                sums.lists += 1;
                sums.stamps += count as u64;
                sums.overflowed += u64::from(s.overflowed);
            }
            None => sums.unreadable += 1,
        }
    }
    if let Some(block) = s.block {
        ring.free.push(block);
    }
}

/// One of our own lists (a prelude, the lists `card_before` makes),
/// recorded and closed under the submission lock: it goes with the fence of
/// the submission sent next ([`Host::card_times_sent`]).
pub(crate) fn unsent(stamps: Stamps) {
    let Some(s) = stamps.0 else {
        return;
    };
    RING.lock().unwrap_or_else(|e| e.into_inner()).unsent.push(s);
}

/// One of our own lists whose run was waited for (the fetch of what shaders
/// wrote): read now.
pub(crate) fn waited(stamps: Stamps) {
    // (The stamps first: with the switch off they are none, and the heap is
    // never made.)
    let Some(mut s) = stamps.0 else {
        return;
    };
    let Some(card) = card() else {
        return;
    };
    s.fence = s.fence.max(1);
    let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    read(&mut ring, card, &s);
}

impl Host {
    /// The submission of `runs` (with our own lists recorded for it) was
    /// sent, followed by `fence`'s signal: their stamps wait for that fence;
    /// lists let go whose runs completed are read.
    pub(super) fn card_times_sent(&self, runs: &[&super::HostList], fence: u64) {
        for run in runs {
            run.card_times.lock().unwrap_or_else(|e| e.into_inner()).sent(fence);
        }
        let Some(card) = card() else {
            return;
        };
        let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
        let unsent = std::mem::take(&mut ring.unsent);
        for mut s in unsent {
            s.fence = s.fence.max(fence);
            ring.pending.push(s);
        }
        // SAFETY: a plain query of the fence.
        let completed = unsafe { self.fence.GetCompletedValue() };
        collect(&mut ring, card, completed);
    }

    fn make_card_times(&self) -> windows::core::Result<Card> {
        // SAFETY: plain object creation and a persistent mapping of a
        // read-back buffer the CPU only reads.
        unsafe {
            let mut heap: Option<ID3D12QueryHeap> = None;
            self.device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: STAMPS as u32,
                    NodeMask: 0,
                },
                &mut heap,
            )?;
            let heap = heap.ok_or_else(windows::core::Error::empty)?;
            let back = self.read_back_buffer(8 * STAMPS as u64).ok_or_else(windows::core::Error::empty)?;
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data))?;
            Ok(Card {
                heap,
                back,
                data: data as usize,
                ticks_per_ms: self.queue.GetTimestampFrequency()? as f64 / 1000.0,
            })
        }
    }
}

/// For the frame-rate line, every ten seconds: the card's time by kind per
/// frame of the lists read since the last one (they ran some frames ago),
/// divided by the frames the frame-rate line counts, as `spans::line` does.
pub(super) fn line(frames: f64) {
    if !on() {
        return;
    }
    let Some(card) = card() else {
        return;
    };
    let s = {
        let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
        collect(&mut ring, card, completed());
        std::mem::replace(&mut ring.sums, Sums::new())
    };
    let frames = frames.max(1.0);
    let ms = |ticks: u64| ticks as f64 / card.ticks_per_ms / frames;
    let mut order: Vec<usize> = (0..KINDS).filter(|&k| s.ticks[k] > 0 || s.commands[k] > 0).collect();
    order.sort_by(|&a, &b| s.ticks[b].cmp(&s.ticks[a]));
    let mut kinds = String::new();
    for k in order {
        use std::fmt::Write;
        let commands = s.commands[k] as f64 / frames;
        let _ = if WITH_BYTES.iter().any(|w| *w as usize == k) {
            write!(kinds, " {} {:.2} ms ({commands:.0}, {:.1} MB)", NAMES[k], ms(s.ticks[k]), s.bytes[k] as f64 / 1e6 / frames)
        } else {
            write!(kinds, " {} {:.2} ms ({commands:.0})", NAMES[k], ms(s.ticks[k]))
        };
    }
    let total: u64 = s.ticks.iter().sum();
    let per = |n: u64| n as f64 / frames;
    tracing::info!(
        "the card's time by kind per frame (VICTORY_CARD_TIMES):{kinds}; all intervals {:.2} ms; lists timed {:.1}, \
         not timed {:.1} (no free block {:.1}, not sent {:.1}, unreadable {:.2}); stamps {:.0}; overflowed lists {:.2}; \
         the copy and compute queues (uploads ahead, textures ahead, keeping awake, the relay's fetch on the copy queue) not timed",
        ms(total),
        per(s.lists),
        per(s.no_block + s.unsent + s.unreadable),
        per(s.no_block),
        per(s.unsent),
        per(s.unreadable),
        per(s.stamps),
        per(s.overflowed),
    );
}

#[cfg(test)]
mod tests {
    use super::{KINDS, Kind, NAMES, draw_kind, per_kind};

    #[test]
    fn draws_go_by_their_targets() {
        assert_eq!(draw_kind([0u64; 0], true), Kind::DrawDepthOnly);
        assert_eq!(draw_kind([0u64; 0], false), Kind::DrawSmall);
        assert_eq!(draw_kind([1280], true), Kind::DrawScene);
        assert_eq!(draw_kind([640, 1920], false), Kind::DrawScene);
        assert_eq!(draw_kind([640, 360], true), Kind::DrawSmall);
    }

    #[test]
    fn every_kind_has_its_name() {
        assert_eq!(NAMES.len(), KINDS);
        assert_eq!(NAMES[Kind::LandingFetch as usize], "LandingFetch");
        assert_eq!(NAMES[Kind::OwnClamp as usize], "OwnClamp");
        assert_eq!(NAMES[Kind::PreludeDetile as usize], "PreludeDetile");
    }

    #[test]
    fn each_interval_goes_to_the_kind_of_its_first_stamp() {
        let kinds = [Kind::DrawDepthOnly, Kind::OwnClamp, Kind::DrawScene, Kind::DrawDepthOnly];
        let ticks = [100, 130, 131, 200, 210];
        let t = per_kind(&ticks, &kinds, 1_000).unwrap();
        assert_eq!(t[Kind::DrawDepthOnly as usize], 30 + 10);
        assert_eq!(t[Kind::OwnClamp as usize], 1);
        assert_eq!(t[Kind::DrawScene as usize], 69);
        assert_eq!(t.iter().sum::<u64>(), 110);
    }

    #[test]
    fn equal_stamps_give_nothing_and_one_kind_takes_the_whole_list() {
        let t = per_kind(&[5, 5], &[Kind::Clear], 10).unwrap();
        assert_eq!(t.iter().sum::<u64>(), 0);
        let t = per_kind(&[5, 9], &[Kind::Present], 10).unwrap();
        assert_eq!(t[Kind::Present as usize], 4);
    }

    #[test]
    fn stamps_that_make_no_sense_count_for_nothing() {
        // Backwards.
        assert_eq!(per_kind(&[100, 90, 120], &[Kind::Dispatch, Kind::Dlss], 1_000), None);
        // Never written.
        assert_eq!(per_kind(&[0, 90], &[Kind::Dispatch], 1_000), None);
        // Longer than the limit: an older use of the block.
        assert_eq!(per_kind(&[100, 2_000], &[Kind::Dispatch], 1_000), None);
        // Not one more stamp than kinds.
        assert_eq!(per_kind(&[100, 110], &[Kind::Dispatch, Kind::Dlss], 1_000), None);
        assert_eq!(per_kind(&[100], &[], 1_000), None);
    }
}
