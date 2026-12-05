//! Buffers in the card's own memory, used by one recording and then by the
//! next that asks (`VICTORY_CARD_SPARES=1`; off by default: each is made
//! when it is asked for, as before).
//!
//! A buffer of [`Host::uav_buffer`] is a committed resource of its own, and
//! its memory is waited for where it is made ([`resident`], then [`mapped`]):
//! about a third of a millisecond standing and 0.7 ms while the camera turns
//! (run `hitch-hts0d`: some 200 waits a second, 65 to 145 ms of every second,
//! on the threads a frame waits for; 76,000 waits and 32 s in 7.5 minutes of
//! the owner's play, the longest 840 ms, `owner-play-0003`). The ones a
//! recording uses between copies in `place.rs` live for that recording alone,
//! so every frame made them anew.
//!
//! Here such a buffer stays alive after its recording: the store holds a
//! reference of its own to every buffer it handed out, and hands one out
//! again only when that reference is the only one left
//! ([`references`]`== 1`). Nothing is reused that anything still holds:
//!
//! - A list holds what its commands name until it is reset
//!   ([`HostList::keep`], its `Deferred`), which is after its last submission
//!   has run and [`bury_lag`] submissions more; a descriptor slot holds what
//!   it shows (`HostHeap::kept`). The host's own views and commands hold no
//!   reference, so the count is ours all, and a count of one says that no
//!   list recorded, sent or running and no slot names the buffer: the same
//!   moment at which it was destroyed before. The count is read under the
//!   store's lock, and only the store can hand out a buffer that it alone
//!   holds, so it cannot change from one between the look and the taking.
//! - The memory was waited for when the buffer was made (by
//!   [`Host::uav_buffer`], as before) and is never given back while the
//!   store holds it: what is handed out again is resident and mapped, and no
//!   wait is needed. A buffer made for a miss is made exactly as before.
//! - A buffer is in the common state again when the submission that used it
//!   has finished (buffers decay to it after every `ExecuteCommandLists`,
//!   whatever a list moved them to), and one a list recorded and never sent
//!   never left it: the next recording finds it as a new one would be.
//!
//! What differs from a new buffer is its contents: not zeros, but what the
//! last recording left. Callers must write every byte they later read (the
//! intermediate copies in `place.rs` write and consume the same range).
//!
//! Kept are at most [`MOST`] bytes; a buffer nothing took for
//! [`IDLE_MS`] is let go.

use super::*;

/// Whether buffers are taken from the store (see the file).
pub(crate) fn on() -> bool {
    crate::asked_for!("VICTORY_CARD_SPARES")
}

/// Active when either `VICTORY_CARD_SPARES=1` or `VICTORY_RESIDENT_FAST=1`.
pub(crate) fn active() -> bool {
    on() || super::resident_fast()
}

/// The largest buffer kept; larger ones are made as before.
const ITEM_MOST: u64 = 16 << 20;
/// The most bytes the store holds (in use by lists or not).
const MOST: u64 = 128 << 20;
/// A buffer not taken for this long is let go.
const IDLE_MS: u64 = 30_000;
/// How many of a size are looked at for one that nothing holds. They are
/// taken oldest first, so the first is the likeliest.
const LOOKS: usize = 16;

struct Kept(ID3D12Resource, u64);
// SAFETY: a D3D12 object (free-threaded).
unsafe impl Send for Kept {}

#[derive(Default)]
struct Store {
    by_size: std::collections::HashMap<u64, std::collections::VecDeque<Kept>>,
    bytes: u64,
    trimmed: u64,
}

static STORE: Mutex<Option<Store>> = Mutex::new(None);

/// Since the start: buffers handed out again, made (and kept), made and not
/// kept (the store full, or too large), let go idle.
static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The size a buffer of `size` bytes is kept as; `None`: not kept.
fn class(size: u64) -> Option<u64> {
    let class = size.max(64 << 10).next_power_of_two();
    (class <= ITEM_MOST).then_some(class)
}

/// A buffer in the card's own memory of at least `size` bytes that shaders
/// may write, in the common state, alive while the caller (or a list, or a
/// slot) holds it. With the store active its bytes are whatever its last user
/// left; else it is [`Host::uav_buffer`]'s, new and zeroed.
pub(crate) fn buffer(host: &Host, size: u64) -> Option<ID3D12Resource> {
    buffer_marked(host, size).map(|(buf, _)| buf)
}

/// Like [`buffer`], also returning whether the returned buffer was reused
/// (`true`: may contain non-zero bytes from an earlier recording; `false`:
/// freshly created and zero-initialized by D3D12).
pub(crate) fn buffer_marked(host: &Host, size: u64) -> Option<(ID3D12Resource, bool)> {
    if !active() {
        return host.uav_buffer(size).map(|b| (b, false));
    }
    let Some(class) = class(size) else {
        STATS[2].fetch_add(1, Ordering::Relaxed);
        return host.uav_buffer(size).map(|b| (b, false));
    };
    let now = now_ms();
    {
        let mut store = STORE.lock().unwrap_or_else(|e| e.into_inner());
        let store = store.get_or_insert_with(Store::default);
        if now >= store.trimmed + 1000 {
            store.trimmed = now;
            trim(store, now);
        }
        if let Some(kept) = store.by_size.get_mut(&class) {
            for _ in 0..kept.len().min(LOOKS) {
                let Some(Kept(buffer, last)) = kept.pop_front() else { break };
                // Ours alone: no list, recorded or running, and no slot names it.
                if references(&buffer) == 1 {
                    let out = buffer.clone();
                    kept.push_back(Kept(buffer, now));
                    said(STATS[0].fetch_add(1, Ordering::Relaxed) + 1);
                    return Some((out, true));
                }
                kept.push_back(Kept(buffer, last));
            }
        }
    }
    // None free: one is made as before (its memory waited for), outside the
    // lock, and kept if there is room.
    let made = host.uav_buffer(class)?;
    let mut store = STORE.lock().unwrap_or_else(|e| e.into_inner());
    let store = store.get_or_insert_with(Store::default);
    if store.bytes + class <= MOST {
        store.bytes += class;
        store.by_size.entry(class).or_default().push_back(Kept(made.clone(), now));
        STATS[1].fetch_add(1, Ordering::Relaxed);
    } else {
        STATS[2].fetch_add(1, Ordering::Relaxed);
    }
    Some((made, false))
}

/// Lets go of the buffers nothing took for [`IDLE_MS`] and nothing holds:
/// dropped as their last holder dropped them before.
fn trim(store: &mut Store, now: u64) {
    let mut freed = 0;
    for (size, kept) in &mut store.by_size {
        let before = kept.len();
        kept.retain(|Kept(buffer, last)| now < last + IDLE_MS || references(buffer) != 1);
        let gone = (before - kept.len()) as u64;
        freed += gone * size;
        STATS[3].fetch_add(gone, Ordering::Relaxed);
    }
    store.bytes -= freed;
    store.by_size.retain(|_, kept| !kept.is_empty());
}

fn said(taken: u64) {
    if taken == 1 || taken.is_multiple_of(5000) {
        let [_, made, apart, idle] = [0, 1, 2, 3].map(|i| STATS[i].load(Ordering::Relaxed));
        tracing::info!(
            "card buffers of recordings handed out again instead of made (VICTORY_CARD_SPARES=1), since the start: {taken}; \
             made and kept {made}, made and not kept {apart}, let go idle {idle}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_are_kept_by_doubles_up_to_the_most() {
        assert_eq!(class(1), Some(64 << 10));
        assert_eq!(class(64 << 10), Some(64 << 10));
        assert_eq!(class((64 << 10) + 1), Some(128 << 10));
        assert_eq!(class(ITEM_MOST), Some(ITEM_MOST));
        assert_eq!(class(ITEM_MOST + 1), None);
    }
}
