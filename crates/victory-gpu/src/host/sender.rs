//! A submission prepared by one thread and sent by another
//! (`VICTORY_SUBMIT_SPLIT=1`; off by default): the switch, what is handed
//! over, and the thread that sends. [`split_send`] says what holds between
//! the two.

use super::*;

/// Whether a submission's preparing and its sending are done by two threads
/// in a row (opt-in with `VICTORY_SUBMIT_SPLIT=1`; unset or anything else:
/// one thread does both, exactly as before): the line's thread prepares the
/// next submission while [`sender`] sends this one. Only with the relay's
/// second stage, its fetches on the copy queue and the sends taken at
/// preparing (`relay_exact`, `relay_copy` = `VICTORY_RELAY_COPY=1`,
/// `send::own`); without any of those the switch does nothing. The copy
/// queue must really be there ([`Host::relay_copying`]): if the card gave
/// none, the fetches go to the drawing queue, and one of those takes every
/// flight in the line as given to the queue already (`line().target`,
/// [`QUEUE_ORDER`]), which a published one is not until it is sent.
///
/// Ported from Biskwit/VIctory-reloaded (commit d5bd9d8, "perf(host): prepare
/// a submission while one is sent", GPL-3.0-or-later) by way of upstream's
/// ebcb7ce6 and its fixes e4a9e1c6, 290ce3d3, b3b35639, 5b091e7c, 608332a3.
///
/// There one thread did both, 45 of a 47 ms frame (timeline split-tl-1), some
/// 7 ms of it after the submission was prepared: the lists that send to copies
/// in the card's memory and the compare, the wait for the heaps' records,
/// the slots that wait for textures, the lists' sending. Nothing of the next
/// submission's preparing needs those. Measured there, in one run with the
/// switch flipped every 15 s: frame 53.1 to 50.5 ms, that thread 51.9 to 48.9.
/// Here, on an exe built from upstream's tree, standing in the first room
/// (2026-11-29, runs st-absplit and st-absplit2, the switch flipped in the
/// run): that thread prepared 3.80 and 3.45 ms less, the frame rate moved
/// inside its spread. Not measured where that thread is the whole frame.
///
/// The line's thread prepares as before, takes what goes up to copies in the
/// card's memory (`card_take`, numbered in the queue's order) and puts the
/// placed copies' bytes into their references. Then it *publishes* the
/// submission under the submission lock: its fence value, and its flight,
/// bottom-of-pipe writes and declared ranges in [`LINE`]; the rest goes to
/// [`SENDS`]. The sender takes them in that order, records what was taken
/// (`card_record`), gives the flight its compare plan, waits for the heaps'
/// records, sends the lists and signals the fence value.
///
/// What the next submission's preparing may assume of a published one:
/// - It is in the air. Whatever asks what flights write (the line's ranges,
///   the copies done on the card, bottom-of-pipe writes, `writes_pending`)
///   sees it, so the next one waits for it to land where it would have, or
///   has the card read behind it. Such a wait ends: the relay lands it once
///   the card reached its fence, and the sender needs nothing the waiter
///   holds (below).
/// - Its CPU work is done: title memory its steps wrote, its declared ranges
///   and snapshots, its bytes for copies in the card's memory (taken, so the
///   next one's refreshes of those CPU sides do not reach it), its placed
///   copies' references.
/// - Not done: nothing of it is on the queue, its compare plan is not made
///   (only [`Host::relay_land`] reads it, once the card ran it), its slots
///   that wait for textures are not made.
///
/// Order: no submission of ours goes to the queue ahead of a published one.
/// Every other one (waited for, the present's copy) first waits, under the
/// submission lock, until every one published was sent ([`wait_sent`]), and
/// gets a higher fence value. The relay's fetches go to the copy queue and
/// know their order from their plans' numbers, not from the drawing queue.
///
/// Locks: the sender never takes the submission lock nor waits for the
/// line's thread, only for landings of flights ahead of the one it sends
/// (`card_results_low`) and for the heaps' records' thread. So a holder of
/// the submission lock may wait for published flights to land (a title's
/// thread at a blocking fence wait, a submission that is waited for, the
/// line's thread).
///
/// A published submission is sent or the host fails: the sender alone takes
/// from [`SENDS`] and does every one; a failed send or signal, a lost card or
/// a panic on it is [`fail`], as on the one thread before.
///
/// What this tree has beside that ([`kept`] says which submissions stay
/// with the thread that prepared them):
/// - Only what is its own is published. The sender records later, when the
///   next submission's refreshes have written the copies' CPU sides: it may
///   send only bytes that were taken into memory of the submission's own
///   (`send::take`). A submission with changed bytes and no such memory (no
///   pass for the scattered words, no memory) is recorded and sent by the
///   thread that prepared it, once everything published is on the queue: no
///   later refresh has run by then, as on the one thread. Counted on the
///   sender's line; none is expected.
/// - At most [`sends_most`] are published and not sent: each holds its own
///   bytes and a round of the heaps' records. Before the next is taken the
///   preparing thread waits for room.
/// - No wait for the sender is without an end ([`sender_stuck`]): if it has
///   ended, or neither sends nor has the card work off anything for
///   [`fence_stall_s`] seconds, the run ends with that reason.
/// - Nothing is published with a switch that takes the thread that prepares
///   for the one that sends ([`Kept`]).
pub(super) fn split_send() -> bool {
    // With `VICTORY_AB` naming it it goes on and off while the title runs; a
    // submission sent here first waits for those published ([`wait_sent`]).
    crate::asked_for!("VICTORY_SUBMIT_SPLIT") && can_publish()
}

/// Whether `VICTORY_PRESENT_OVERLAP=1` was requested in the environment
/// (strictly OFF when unset or anything other than `"1"`).
pub(crate) fn present_overlap_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PRESENT_OVERLAP").is_ok_and(|v| v.trim() == "1"))
}

/// Whether what publishing a submission or present for [`sender`] needs holds
/// in this run (relay stage 2 with its copy queue, sends taken into memory of
/// their own, and no switch that keeps everything on one thread).
fn can_publish() -> bool {
    // What it needs of the run does not change while the title runs. The
    // copy queue is asked for last: only a run with a publishing switch on
    // makes it here, before the first item is published, and the answer stays
    // (the thread that lands flights takes the same one).
    *READY.get_or_init(|| {
        let relayed = relay_exact() && relay_copy() && send::own() && host_made().is_some_and(|host| host.relay_copying().is_some());
        let refused = kept(&Publishing::now(None));
        if !relayed {
            tracing::warn!(
                "publishing for the sending thread (VICTORY_SUBMIT_SPLIT / VICTORY_PRESENT_OVERLAP) does nothing without the \
                 relay's second stage (VICTORY_RELAY=2), its fetches on a copy queue (VICTORY_RELAY_COPY=1) and sends taken \
                 when a submission is prepared (VICTORY_SEND_OWN): one thread prepares and sends"
            );
        } else if let Some(refused) = refused {
            tracing::warn!(
                "publishing for the sending thread (VICTORY_SUBMIT_SPLIT / VICTORY_PRESENT_OVERLAP) does nothing with {}: one \
                 thread prepares and sends",
                refused.why()
            );
        }
        relayed && refused.is_none()
    })
}

/// Pure guard for [`present_overlap`]: explicitly opted in, not doubled up
/// with `VICTORY_PRESENT_THREAD=1`, and publishing prerequisites hold.
pub(super) fn present_overlap_allowed(asked: bool, present_thread_on: bool, publishable: bool) -> bool {
    asked && !present_thread_on && publishable
}

/// Whether `Present` (and its plain host copy command list) overlaps next-frame
/// CPU preparation on `victory-send` in strict FIFO order
/// (`VICTORY_PRESENT_OVERLAP=1`, off by default).
pub(super) fn present_overlap() -> bool {
    if !present_overlap_asked() {
        return false;
    }
    present_overlap_allowed(true, present_thread(), can_publish())
}

/// Whether `send_late` publishes this submission for [`sender`]: always with
/// [`split_send`], or behind a pending published present ([`present_overlap`]).
pub(super) fn should_publish_submission(split_on: bool, present_on: bool, pending: bool) -> bool {
    split_on || (present_on && pending)
}

/// What the run gives [`can_publish`], asked once, when a publishing switch
/// is first found on.
static READY: OnceLock<bool> = OnceLock::new();

/// Whether a submission may have been published in this run. From then on
/// a take is numbered in the queue's order ([`QUEUE_ORDER`]) when it is
/// prepared, which is before its list is on the queue: the count of takes
/// no longer says what the queue has been given. (Set before the first such
/// numbering: [`split_send`] answers before a submission is prepared to be
/// published, while "anything was ever published" is known only after its
/// take.)
pub(super) fn ever_split() -> bool {
    READY.get().copied().unwrap_or(false)
}

/// For [`Host::card_take`]: the lock of the card's work, held while the
/// buffer of a copy's hashes, made a moment before, becomes the copy's
/// (`Shadow::card_make_before` calls this then, and lets it go at once).
///
/// A record ([`Host::card_record`]) holds that lock from its first look at a
/// copy to its last, and asks more than once whether the copy has that
/// buffer: for the state its sends leave the copy's buffer in (readable by
/// compute shaders only with one, `send::Own::record`), then for the pass
/// that hashes what was sent, then for whether a declared range is compared.
/// The take of the next submission makes the buffer of a copy declared for
/// the first time, and with [`split_send`] it runs while [`sender`] records
/// the submission before. Between two of those asks, the new buffer gave
/// that record a hashing pass over a copy left in the state of its copies or
/// of its stored words (the first review of the port, finding 1; upstream's
/// ebcb7ce6 has the same). Once a copy has such a buffer it keeps it for its
/// life. So every ask of one record has one answer: the buffer was the
/// copy's before the record began, or it is after the record's lists are
/// closed.
///
/// Before 5b091e7c the whole take was under this lock, the making of the
/// buffer with it. Here the lock is taken once in a copy's life, for a
/// store and a count: the buffer is made (and waited for until it is
/// resident) before, so neither [`sender`] nor the thread that lands flights
/// stands behind that. The preparing thread may stand behind one record; a
/// record waits for nothing of that thread's ([`split_send`], "Locks").
/// Order: behind the submission lock and the queue's order, as it was then,
/// and behind the lock of the making (`Shadow::card_make_before` alone
/// takes that one, and nothing calls it with the card's work held).
pub(super) fn hashes_apart() -> std::sync::MutexGuard<'static, Option<CardWork>> {
    CARD_WORK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why a queue's submission is sent by the thread that prepared it although
/// `VICTORY_SUBMIT_SPLIT` asks for the other ([`kept`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kept {
    /// `VICTORY_CARD_TIMES=1`: the stamps of our own lists wait for the fence
    /// of the submission the thread that recorded them sends next
    /// (`card_times::unsent`).
    CardTimes,
    /// `VICTORY_UPCOPY_CHECK=1`: the look at what goes up is recorded from
    /// what the refreshes noted since the last send (`upcheck::record`), and
    /// the next submission's refreshes would be among them.
    Upcheck,
    /// `VICTORY_LEVELS_ON_DEMAND=1`: a step of the submission being prepared
    /// gives a texture's level its tiles on the drawing queue at once
    /// (`crate::tiles`), ahead of that submission's lists and behind every
    /// earlier one's; ahead of a published one's it would not be.
    Levels,
    /// Its changed bytes for copies in the card's memory were not taken into
    /// memory of its own.
    NotOwned,
}

impl Kept {
    fn why(self) -> &'static str {
        match self {
            Kept::CardTimes => "the card's times by kind (VICTORY_CARD_TIMES=1)",
            Kept::Upcheck => "the check of what goes up to the card (VICTORY_UPCOPY_CHECK=1)",
            Kept::Levels => "textures given the card's memory level by level (VICTORY_LEVELS_ON_DEMAND=1)",
            Kept::NotOwned => "bytes for copies in the card's memory that are not its own",
        }
    }
}

/// What [`kept`] goes by.
struct Publishing {
    card_times: bool,
    upcheck: bool,
    levels: bool,
    /// The bytes the submission sends up to copies in the card's memory, and
    /// whether they were taken into memory of its own; `None` before they
    /// are taken.
    taken: Option<(u64, bool)>,
}

impl Publishing {
    /// As the run's switches stand, of a submission that took `taken`.
    fn now(taken: Option<(u64, bool)>) -> Publishing {
        Publishing {
            card_times: card_times::on(),
            upcheck: upcheck::on(),
            levels: crate::tiles::wanted(),
            taken,
        }
    }
}

/// The rule of what is published: why this submission is not, if so. The
/// switches hold for the whole run and are asked before anything is
/// prepared; what was taken is asked once it is.
fn kept(p: &Publishing) -> Option<Kept> {
    if p.card_times {
        Some(Kept::CardTimes)
    } else if p.upcheck {
        Some(Kept::Upcheck)
    } else if p.levels {
        Some(Kept::Levels)
    } else {
        match p.taken {
            Some((bytes, false)) if bytes > 0 => Some(Kept::NotOwned),
            _ => None,
        }
    }
}

/// The changed bytes `take` sends up, and whether they are in memory of the
/// submission's own.
fn taken(take: &CardTake) -> (u64, bool) {
    if super::compare_fetch_fast() {
        if take.own.is_some() {
            return (0, true);
        }
        let has_bytes = take.dirty.iter().any(|(_, ranges)| ranges.iter().any(|&(from, to)| to > from));
        return (u64::from(has_bytes), false);
    }
    let bytes = take.dirty.iter().flat_map(|(_, ranges)| ranges).map(|&(from, to)| to.saturating_sub(from) as u64).sum();
    (bytes, take.own.is_some())
}

/// [`kept`] of a submission that was to be published and took `take` for
/// copies in the card's memory (`None`: it had nothing to take).
pub(super) fn kept_with(take: Option<&CardTake>) -> Option<Kept> {
    take.and_then(|take| kept(&Publishing::now(Some(taken(take)))))
}

/// A published submission ([`split_send`]), for [`sender`].
pub(super) struct Handoff {
    /// Its number among the submissions started, and its fence value.
    pub(super) number: u64,
    pub(super) fence: u64,
    pub(super) lists: Vec<Option<ID3D12CommandList>>,
    /// Where each run's lists begin in `lists`, and the runs at which
    /// another part begins.
    pub(super) firsts: Vec<usize>,
    pub(super) parts: Vec<usize>,
    pub(super) take: Option<CardTake>,
    pub(super) flown: bool,
    pub(super) heaps: crate::descriptor::SyncedHeaps,
    /// Whether it is a submission of a title queue of compute lists
    /// (`two_queues::title_kind`, which the thread that prepares knows), for
    /// the timeline.
    #[cfg(feature = "diagnostics")]
    pub(super) compute: bool,
}

// SAFETY: D3D12 objects are free-threaded; a handoff is touched by the
// thread that publishes it and then by the sender alone.
unsafe impl Send for Handoff {}

/// A present published for [`sender`] ([`present_overlap`]): optional closed
/// present-copy command list + allocated host fence value, swap chain, tearing
/// flag, title frame, Streamline state (with pinned `VALID_UNTIL_PRESENT`
/// resources), plane resources kept alive until `Present` and `present_ends`
/// finish, and the `LANE` backpressure ticket guaranteeing zero extra input lag.
pub(super) struct Showing {
    pub(super) copy: Option<(ID3D12CommandList, u64)>,
    pub(super) chain: IDXGISwapChain3,
    pub(super) tearing: bool,
    pub(super) frame: u64,
    pub(super) presenting: Option<crate::streamline::Presenting>,
    pub(super) _planes: (ID3D12Resource, Option<ID3D12Resource>),
    pub(super) ticket: crate::queue::ShowTicket,
}

// SAFETY: the swap chain is accessed by one thread at a time (`victory-submit`
// drains any prior `Show` via [`wait_before_present`] before touching the chain
// or locking `self.presenter`), D3D12 objects are free-threaded, and Streamline
// `Presenting` is handed over whole to `victory-send`.
unsafe impl Send for Showing {}

/// What the line's thread publishes for [`sender`].
enum Published {
    /// A submission ([`split_send`], or behind a published present).
    Run(Box<Handoff>),
    /// A present ([`present_overlap`]).
    Show(Box<Showing>),
}

/// With [`split_send`] or [`present_overlap`]: what was published and not sent
/// or shown yet, in order ([`sends::Sends`]). A run that never publishes takes
/// no lock of it.
static SENDS: sends::Sends<Published> = sends::Sends::new();

/// Whether any present has ever been published for [`sender`]. When false,
/// [`wait_before_present`] returns in one relaxed atomic load without touching
/// `SENDS` or counters.
static EVER_PRESENT_OVERLAP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Published presents currently queued in `SENDS` or executing on [`sender`].
/// Decremented after `sends.show_done()` so a `0` Acquire load guarantees the
/// previous `Show` (including `Present`, `present_ends`, and `Presenter::shown`)
/// has happened-before.
static SHOW_IN_FLIGHT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Since the last frame-rate line, of [`present_overlap`]:
/// [0] presents published, [1] microseconds in `Present` + post-present markers
/// on `victory-send`, [2] submissions prepared and published while a present was
/// in flight, [3] present copies published inline inside `Showing` (skipping
/// `wait_sent`).
static SHOWN_OVERLAP: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Decrements [`SHOW_IN_FLIGHT`] when a `Show` completes or unwinds.
struct ShowGuard;

impl Drop for ShowGuard {
    fn drop(&mut self) {
        SHOW_IN_FLIGHT.fetch_sub(1, Ordering::Release);
    }
}

/// Whether anything is currently published and not yet sent or shown in
/// [`SENDS`]. Used when `VICTORY_SUBMIT_SPLIT=0` and `VICTORY_PRESENT_OVERLAP=1`
/// so submissions prepared behind an in-flight present publish behind it.
pub(super) fn sends_pending() -> bool {
    !SENDS.never() && SENDS.unsent() > 0
}

/// Since the last frame-rate line, of [`sender`] and of those who wait for
/// it ([`log`] says them): submissions it sent; microseconds it
/// worked, of them waiting for landings; microseconds submissions sent
/// behind it waited until all published were sent ([`wait_sent`]);
/// submissions published; submissions of a queue's kept because their bytes
/// were not their own ([`Kept::NotOwned`]); submissions sent by the thread
/// that prepared them behind published ones (a present's copy, one that is
/// waited for); microseconds the preparing thread waited for room
/// ([`wait_room`]); microseconds of the sender's work waiting for the
/// heaps' records; the most that were published and not sent at once.
static SEND_STATS: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];
const SENT: usize = 0;
const SENDER_WORKED: usize = 1;
const SENDER_WAITED: usize = 2;
const WAITED_SENT: usize = 3;
const PUBLISHED: usize = 4;
const NOT_OWNED: usize = 5;
const SENT_BEHIND: usize = 6;
const WAITED_ROOM: usize = 7;
const SENDER_HEAPS: usize = 8;
const DEEPEST: usize = 9;

/// How many submissions may be published and not sent
/// (`VICTORY_SUBMIT_SPLIT_DEPTH`, 4; 1 at least). Upstream has no bound of
/// its own (256 lists in the air, [`late_most`], and every present waits for
/// all of them). Each one holds its own bytes for the card (35 MB a frame in
/// 17 to 28 flights in a heavy stretch of the owner's play on 2026-11-30)
/// and a round of the heaps' records. Not measured: the sender is expected
/// to keep up, and the frame line says how long the preparing thread waited
/// for room.
/// Pure depth calculation for [`sends_most`]. Default depth is 12 (~60-75% of
/// a frame) so brief GPU/heap-sync bumps do not immediately stall `victory-submit`
/// in [`wait_room`]; with `VICTORY_PRESENT_OVERLAP=1` and no explicit
/// `VICTORY_SUBMIT_SPLIT_DEPTH`, raises depth to 32 (~1 full frame plus
/// headroom) so next-frame CPU preparation overlaps DLSS-G Present cleanly.
pub(super) fn sends_most_for(explicit: Option<u64>, present_overlap_on: bool) -> u64 {
    explicit.unwrap_or(if present_overlap_on { 32 } else { 12 }).max(1)
}

fn sends_most() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| {
        let explicit = std::env::var("VICTORY_SUBMIT_SPLIT_DEPTH").ok().and_then(|v| v.trim().parse().ok());
        sends_most_for(explicit, present_overlap_asked())
    })
}

/// How long a wait for [`sender`] lasts before the run is ended: as long as
/// a host fence may stand still ([`fence_stall_s`]; 0: for ever), in slices
/// of a second, as [`wait_for_fence_value`] counts them.
fn sends_patience() -> sends::Patience {
    sends::Patience {
        slice: Duration::from_secs(1),
        limit: fence_stall_s(),
    }
}

/// What moves while [`sender`] may rightly send nothing: the host's fence,
/// as the card works off what it was given (the sender waits for landings
/// when the compare's results are half taken, [`Host::send_published`]).
fn card_moving() -> u64 {
    // SAFETY: a plain query.
    host_made().map_or(0, |host| unsafe { host.fence.GetCompletedValue() })
}

/// A second of a wait for [`sender`] passed with nothing sent and the card
/// no further: said every five, as the fence waits say theirs.
fn sender_slow(idle_s: u64, unsent: u64) {
    if idle_s.is_multiple_of(5) {
        tracing::warn!(
            unsent,
            "the thread that sends prepared submissions has sent nothing for {idle_s} s, and the card has reached no new fence \
             value (VICTORY_SUBMIT_SPLIT)"
        );
    }
}

/// Ends the run: a wait for [`sender`] has no end to come.
fn sender_stuck(stuck: sends::Stuck) -> ! {
    match stuck {
        sends::Stuck::Ended { unsent } => fail(format_args!(
            "the thread that sends prepared submissions has ended with {unsent} published and not sent (VICTORY_SUBMIT_SPLIT)"
        )),
        sends::Stuck::Stalled { unsent, slices } => fail(format_args!(
            "the thread that sends prepared submissions sent nothing for {slices} s with {unsent} published and not sent, and the \
             card reached no new fence value meanwhile (VICTORY_SUBMIT_SPLIT; VICTORY_FENCE_STALL_S={}; 0 waits for ever)",
            fence_stall_s()
        )),
    }
}

/// Whether the fast zero-alloc sender recording, merged-sync submission,
/// galloping rehash piece extraction, and low-contention ring handoff path
/// is enabled (`VICTORY_SENDER_FAST=1`; strictly off when unset).
pub(super) fn sender_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_SENDER_FAST").is_some_and(|v| v == "1");
        if on {
            tracing::info!("fast sender recording and queue submission on (VICTORY_SENDER_FAST=1)");
        }
        on
    })
}

/// Starts the `victory-send` thread once, on the first published submission
/// or present.
fn start_sender() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-send".into()).spawn(sender) {
            fail(format_args!("no thread to send prepared submissions (VICTORY_SUBMIT_SPLIT): {e}"));
        }
        tracing::info!(
            most = sends_most(),
            present_overlap = present_overlap_asked(),
            "submissions are sent by a thread of their own, the next one prepared meanwhile (VICTORY_SUBMIT_SPLIT); so many may \
             be published and not sent (VICTORY_SUBMIT_SPLIT_DEPTH)"
        );
    });
}

/// A submission is published ([`split_send`], or behind a published present):
/// the sender sends it.
pub(super) fn publish(handoff: Box<Handoff>) {
    start_sender();
    SEND_STATS[PUBLISHED].fetch_add(1, Ordering::Relaxed);
    if SHOW_IN_FLIGHT.load(Ordering::Relaxed) > 0 {
        SHOWN_OVERLAP[2].fetch_add(1, Ordering::Relaxed);
    }
    let fence = handoff.fence;
    let on_head = |head: &Published| {
        if let Published::Run(h) = head {
            crate::descriptor::set_heap_sync_gate(h.heaps.round().unwrap_or(u64::MAX));
        }
    };
    let res = if sender_fast() {
        SENDS.publish_fast_with(Published::Run(handoff), on_head)
    } else {
        SENDS.publish_with(Published::Run(handoff), on_head)
    };
    match res {
        Ok(unsent) => {
            if crate::frame_trace::detailed() {
                crate::frame_trace::mark("send.enqueue", fence, unsent);
            }
            SEND_STATS[DEEPEST].fetch_max(unsent, Ordering::Relaxed)
        }
        Err(stuck) => sender_stuck(stuck),
    };
}

/// A present (and optionally its closed copy command list) is published
/// ([`present_overlap`]): `victory-send` executes it in strict FIFO order
/// behind all submissions of this frame and ahead of all submissions of the
/// next frame, then runs `Presenter::shown`.
pub(super) fn publish_show(showing: Box<Showing>) {
    start_sender();
    EVER_PRESENT_OVERLAP.store(true, Ordering::Relaxed);
    SHOWN_OVERLAP[0].fetch_add(1, Ordering::Relaxed);
    if showing.copy.is_some() {
        SHOWN_OVERLAP[3].fetch_add(1, Ordering::Relaxed);
    }
    SHOW_IN_FLIGHT.fetch_add(1, Ordering::Release);
    let frame = showing.frame;
    match SENDS.publish_show(Published::Show(showing)) {
        Ok(unsent) => {
            if crate::frame_trace::detailed() {
                crate::frame_trace::mark("send.show_enqueue", frame, unsent);
            }
            SEND_STATS[DEEPEST].fetch_max(unsent, Ordering::Relaxed);
        }
        Err(stuck) => {
            SHOW_IN_FLIGHT.fetch_sub(1, Ordering::Release);
            sender_stuck(stuck);
        }
    }
}

/// Before `present_planes` or `drop_presenter` touches the swap chain or
/// locks `self.presenter`: waits ONLY until any previously published `Show`
/// has returned (without waiting for subsequent `Run` submissions queued
/// behind it). With `VICTORY_PRESENT_OVERLAP` unset, returns in one relaxed
/// atomic load without touching `SENDS` or counters.
pub(super) fn wait_before_present() {
    if !EVER_PRESENT_OVERLAP.load(Ordering::Relaxed) {
        return;
    }
    if SHOW_IN_FLIGHT.load(Ordering::Acquire) == 0 {
        return;
    }
    let _wall = crate::cpu_counts::wall::span("previous present");
    let _waiting = crate::timeline::span("waiting for published present to finish");
    match SENDS.wait_shows(sends_patience(), card_moving, sender_slow) {
        Ok(waited) => {
            SEND_STATS[WAITED_SENT].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
        }
        Err(stuck) => sender_stuck(stuck),
    }
}

/// Drains every published item (both `Show` and `Run`) before swap-chain
/// teardown (`drop_presenter`). No-op when nothing was ever published.
pub(super) fn wait_all_sent_for_teardown() {
    if !EVER_PRESENT_OVERLAP.load(Ordering::Relaxed) || SENDS.never() {
        return;
    }
    wait_all_sent();
}

/// Before a submission goes to the queue from the thread that prepared it:
/// waits until [`sender`] has sent every submission published so far. The
/// caller holds the submission lock, so nothing is published meanwhile.
pub(super) fn wait_sent() {
    // (Nothing was ever published: no lock is taken, and nothing counted.)
    if SENDS.never() {
        return;
    }
    SEND_STATS[SENT_BEHIND].fetch_add(1, Ordering::Relaxed);
    wait_all_sent();
}

/// [`wait_sent`]'s wait.
fn wait_all_sent() {
    let fast = sender_fast();
    let unsent = if fast { SENDS.unsent_fast() } else { SENDS.unsent() };
    if unsent == 0 {
        return;
    }
    let _wall = crate::cpu_counts::wall::span("sender sent");
    let _waiting = crate::timeline::span("waiting for published submissions to be sent");
    let res = if fast {
        SENDS.wait_sent_fast(sends_patience(), card_moving, sender_slow)
    } else {
        SENDS.wait_sent(sends_patience(), card_moving, sender_slow)
    };
    match res {
        Ok(waited) => SEND_STATS[WAITED_SENT].fetch_add(waited.as_micros() as u64, Ordering::Relaxed),
        Err(stuck) => sender_stuck(stuck),
    };
}

/// Before a submission's bytes for the card are taken to be published: waits
/// until fewer than [`sends_most`] are published and not sent. How long it
/// waited. The caller holds the submission lock.
pub(super) fn wait_room() -> Duration {
    let fast = sender_fast();
    let most = sends_most();
    let unsent = if fast { SENDS.unsent_fast() } else { SENDS.unsent() };
    if unsent < most {
        return Duration::ZERO;
    }
    let _wall = crate::cpu_counts::wall::span("sender room");
    if crate::frame_trace::detailed() {
        crate::frame_trace::mark("room.full", 0, 0);
    }
    let _waiting = crate::timeline::span("waiting for room among published submissions");
    let res = if fast {
        SENDS.wait_room_fast(most, sends_patience(), card_moving, sender_slow)
    } else {
        SENDS.wait_room(most, sends_patience(), card_moving, sender_slow)
    };
    match res {
        Ok(waited) => {
            if crate::frame_trace::detailed() {
                crate::frame_trace::mark("room.ready", 0, 0);
            }
            SEND_STATS[WAITED_ROOM].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
            waited
        }
        Err(stuck) => sender_stuck(stuck),
    }
}

/// The thread that sends published submissions ([`split_send`]), in order.
fn sender() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
    // (Dropped when this thread ends, in whatever way: whoever waits for it
    // is told, and ends the run; also ungates `victory-heap-sync`.)
    struct UngateOnExit;
    impl Drop for UngateOnExit {
        fn drop(&mut self) {
            crate::descriptor::set_heap_sync_gate(u64::MAX);
        }
    }
    let _ungate = UngateOnExit;
    let sends = SENDS.taker();
    // SAFETY: this thread's own priority.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
    if !super::affinity::prefer_p_cores("victory-send") {
        crate::cores::keep_on_fast_cores("victory-send");
    }
    // It does work the line of the title's submissions waits for.
    crate::queue::no_drain_here();
    let Some(host) = host() else {
        return;
    };
    let fast = sender_fast();
    let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let update_gate = |next: Option<&Published>| {
            let gate = match next {
                Some(Published::Run(h)) => h.heaps.round().unwrap_or(u64::MAX),
                Some(Published::Show(_)) | None => u64::MAX,
            };
            crate::descriptor::set_heap_sync_gate(gate);
        };
        if fast {
            let mut scratch = SenderScratch::default();
            loop {
                let (item, woke_from_idle) = sends.take_fast();
                match item {
                    Published::Run(handoff) => {
                        let fence = handoff.fence;
                        host.send_published_fast(*handoff, &mut scratch, woke_from_idle, &sends);
                        if crate::frame_trace::detailed() {
                            crate::frame_trace::mark("send.end", fence, 0);
                        }
                    }
                    Published::Show(showing) => {
                        let frame = showing.frame;
                        let _guard = ShowGuard;
                        let ticket = host.show_published(*showing);
                        sends.show_done_with(update_gate);
                        drop(_guard);
                        drop(ticket);
                        if crate::frame_trace::detailed() {
                            crate::frame_trace::mark("send.show_end", frame, 0);
                        }
                    }
                }
            }
        } else {
            loop {
                match sends.take() {
                    Published::Run(handoff) => {
                        let fence = handoff.fence;
                        host.send_published(*handoff);
                        sends.sent_with(update_gate);
                        if crate::frame_trace::detailed() {
                            crate::frame_trace::mark("send.end", fence, 0);
                        }
                    }
                    Published::Show(showing) => {
                        let frame = showing.frame;
                        let _guard = ShowGuard;
                        let ticket = host.show_published(*showing);
                        sends.show_done_with(update_gate);
                        drop(_guard);
                        drop(ticket);
                        if crate::frame_trace::detailed() {
                            crate::frame_trace::mark("send.show_end", frame, 0);
                        }
                    }
                }
            }
        }
    }));
    if ended.is_err() {
        // Nothing published would ever be sent, nor land.
        fail(format_args!("the thread that sends prepared submissions panicked (VICTORY_SUBMIT_SPLIT)"));
    }
}

/// As [`relay_wait`], for [`sender`], which does not hold the submission
/// lock: the wait alone. None of that thread's counts are touched, which are
/// the lock holder's and may be moving on its thread at this moment: whether
/// it works or stands ([`WORKING`], the card's clock), the settles and their
/// waits by reason ([`LATE_STATS`], `LATE_WAITED`), the frame line's wait for
/// the card (`SUBMISSION_US`), and what the lock holder last named as the
/// memory it waits for (`blamed`). The sender's wait has its own count
/// ([`SEND_STATS`]).
fn sender_wait(done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    let _wall = crate::cpu_counts::wall::span("sender drain");
    let _waiting = crate::timeline::span("waiting for landings: lists in the air");
    let waiting = std::time::Instant::now();
    let mut said = false;
    while !done(&line) {
        if said {
            line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        // As in [`relay_wait`], the timeout only names a long wait in the
        // log: the thread that lands flights ends a run whose card has
        // stalled ([`wait_host_fence`]), and this wait with it.
        let left = std::time::Duration::from_secs(10).saturating_sub(waiting.elapsed());
        if left.is_zero() {
            said = true;
            tracing::warn!(
                flights = line.line.len(),
                lists = line.lists,
                target = line.target,
                settling = line.settling,
                "the thread that sends prepared submissions waited 10 s for the flights ahead of its own to land; still waiting"
            );
            continue;
        }
        line = LINE_LANDED.wait_timeout(line, left).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// [`SPLIT`]'s parts of a published submission done by the thread that sends
/// it ([`Host::send_published`]), apart from the submitting thread's: what
/// goes up to copies in the card's memory recorded (4), the wait for the
/// heaps' records with the slots after it (15), the lists sent (5).
pub(super) static SEND_SPLIT: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];

impl Host {
    /// A submission that was to be published is kept after all ([`kept`]; it
    /// took `take`): it is recorded here and sent by the thread that
    /// prepared it, as one that never was to be published. Behind every
    /// published one, with room for its compare's results, and before
    /// anything else is prepared: recorded by the sender it would be sent
    /// from the copies' CPU sides after the next submission's refreshes.
    /// (No order of the queue to hold: the fetches are on the copy queue,
    /// [`split_send`].) The caller holds the submission lock, `submitted`.
    pub(super) fn record_kept(&self, take: Option<CardTake>, why: Kept, submitted: &mut u64, flown: bool) -> Option<CardPlan> {
        if why == Kept::NotOwned {
            SEND_STATS[NOT_OWNED].fetch_add(1, Ordering::Relaxed);
        }
        wait_all_sent();
        if flown && self.card_results_low() {
            let began = std::time::Instant::now();
            self.settle(submitted, WHY_MOST);
            super::compare_waited(began.elapsed());
        }
        take.and_then(|take| self.card_record(take, None, flown))
    }

    /// [`sender`]: executes a published present (and its optional closed
    /// present-copy command list) in strict FIFO order on `self.queue`, emits
    /// `PRESENT_START`, calls `swap_chain.Present`, finishes Streamline markers
    /// and state query, drops kept plane/tagged COM refs, and updates
    /// `Presenter::shown` under `self.presenter` without holding `self.submitted`.
    fn show_published(&self, showing: Showing) -> crate::queue::ShowTicket {
        let Showing { copy, chain, tearing, frame, presenting, _planes, ticket } = showing;
        if let Some((copy_cmd, copy_fence)) = copy {
            let _copy_span = crate::timeline::span("sending: present copy");
            // SAFETY: closed host-owned present-copy list; fence value allocated
            // under `self.submitted` in strict FIFO order behind Frame N's runs.
            let signalled = unsafe {
                self.queue.ExecuteCommandLists(&[Some(copy_cmd)]);
                self.queue.Signal(&self.fence, copy_fence)
            };
            if signalled.is_ok() {
                super::last_file::sent(
                    super::last_file::Queue::Direct,
                    super::last_file::Fence::Host,
                    &self.fence,
                    copy_fence,
                    super::last_file::held(1, 0, None),
                );
            }
            awake::sent(&self.device);
            self.card_sent();
            if let Err(e) = signalled {
                fail(format_args!("a present copy sent ahead could not be followed by a signal ({e})"));
            }
        }
        let began = std::time::Instant::now();
        let _span = crate::timeline::span("sending: the host's Present");
        crate::streamline::present_start(&presenting);
        let measured = long_frames::enabled().then(std::time::Instant::now);
        let called = crate::streamline::present_called(&presenting);
        let flags = if tearing { DXGI_PRESENT_ALLOW_TEARING } else { DXGI_PRESENT(0) };
        crate::frame_trace::mark("dxgi.begin", frame, 0);
        // SAFETY: our swap chain; its back buffer was filled by lists executed
        // ahead of this item on `self.queue`.
        let shown = unsafe { chain.Present(0, flags) };
        crate::frame_trace::mark("dxgi.end", frame, 0);
        let retry = (shown.is_err() && tearing).then(|| {
            crate::frame_trace::mark("dxgi.retry.begin", frame, 0);
            // SAFETY: as above.
            let r = unsafe { chain.Present(0, DXGI_PRESENT(0)) };
            crate::frame_trace::mark("dxgi.retry.end", frame, 0);
            r
        });
        long_frames::present(measured);
        crate::streamline::present_returned(called);
        crate::streamline::present_ends(presenting);
        drop(_planes);
        SHOWN_OVERLAP[1].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        let mut presentation = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = presentation.presenter.as_mut() {
            if retry.is_some() {
                tracing::warn!(
                    code = %shown,
                    frame,
                    "a present shown at once was refused; presenting at the next refresh for the rest of the run"
                );
                p.presents_tearing = false;
            } else if shown.is_err() && !p.present_refused {
                p.present_refused = true;
                tracing::warn!(code = %shown, frame, "a present was refused (logged once)");
            }
            p.shown(frame);
        }
        ticket
    }

    /// [`sender`]: the rest of [`Host::submit`] for a published submission
    /// ([`split_send`]), without the submission lock.
    fn send_published(&self, mut h: Handoff) {
        let began = std::time::Instant::now();
        let detailed = crate::frame_trace::detailed();
        let fence = h.fence;
        let trace = |event, value| {
            if detailed {
                crate::frame_trace::mark(event, fence, value);
            }
        };
        if detailed {
            #[cfg(feature = "diagnostics")]
            let kind = if h.compute { "send.compute" } else { "send.direct" };
            #[cfg(not(feature = "diagnostics"))]
            let kind = "send.job";
            trace(kind, h.lists.len() as u64);
            let bytes = h.take.as_ref().map_or(0, |take| take.dirty.iter()
                .flat_map(|(_, ranges)| ranges).map(|&(a, b)| (b - a) as u64).sum());
            trace("send.dirty", bytes);
        }
        let split = Split::begin_sending();
        let mut stage = crate::timeline::span("sending: copies in the card's memory");
        // The compare's results start from the beginning only when no plan
        // is out: until every flight ahead of this one has landed (those
        // published behind it have no plan yet, and only this thread sends
        // them). Ahead of it is every flight with a lower fence value, and
        // each has been sent by now, so the wait ends: the values are given
        // under the submission lock in the order of publishing, this thread
        // sends the published ones in that order, and one sent under the
        // lock (the present's copy, a submission from before the split was
        // switched on) was on the queue before the lock was let go, which is
        // before this one was published. Those hold plans too: left out,
        // their plans stayed out and the results never started again.
        trace("send.results", 0);
        if h.flown && self.card_results_low() {
            let waiting = std::time::Instant::now();
            trace("send.land", 0);
            sender_wait(|line| !line.settling && !line.line.iter().any(|l| matches!(l, Late::Run(f) if f.fence < h.fence)));
            let elapsed = waiting.elapsed();
            super::compare_waited(elapsed);
            SEND_STATS[SENDER_WAITED].fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
        }
        trace("send.record", 0);
        let card = h.take.take().and_then(|take| self.card_record(take, None, h.flown));
        trace("send.held", 0);
        let check_list = card.as_ref().and_then(|c| c.check.clone());
        let mut held = super::last_file::held(0, h.firsts.len(), card.as_ref());
        if let Some(check) = check_list.clone() {
            h.lists.push(Some(check));
        }
        // The plan goes with its flight before the card can reach it.
        if let Some(card) = card {
            trace("send.line", 0);
            let mut line = line();
            match line.line.iter_mut().find_map(|l| match l {
                Late::Run(f) if f.number == h.number => Some(f),
                _ => None,
            }) {
                Some(flight) => flight.card = Some(card),
                None => fail(format_args!("a published submission is not in the line (VICTORY_SUBMIT_SPLIT)")),
            }
        }
        split.part(4);
        stage.next("sending: waiting for the heaps' records");
        trace("send.heaps", 0);
        let heaps_began = std::time::Instant::now();
        // As [`sender_wait`]: the wait has no end of its own (whoever waits
        // for this thread ends the run, [`sender_stuck`], or the thread
        // that lands flights does), and a long one is named in the log.
        h.heaps.wait_saying(Duration::from_secs(10), || {
            tracing::warn!(
                fence,
                "the thread that sends prepared submissions waited 10 s for the heaps' records of the submission it sends; \
                 still waiting"
            )
        });
        SEND_STATS[SENDER_HEAPS].fetch_add(heaps_began.elapsed().as_micros() as u64, Ordering::Relaxed);
        if crate::heap_marks::on() {
            crate::heap_marks::heaps_waited(heaps_began.elapsed().as_nanos() as u64);
        }
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        trace("send.slots", 0);
        crate::descriptor::make_waiting();
        trace("send.prepare", 0);
        split.part(15);
        stage.next("sending: the lists");
        // When it runs on the card, for the timeline.
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            h.lists.insert(0, Some(ahead));
            h.lists.push(Some(behind));
            h.firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        #[cfg(feature = "diagnostics")]
        if let Some([front, behind]) = self.span_lists(h.fence) {
            h.lists.insert(0, Some(front));
            h.lists.push(Some(behind));
            h.firsts.iter_mut().for_each(|first| *first += 1);
        }
        let cuts: Vec<usize> = h.parts.iter().filter_map(|&n| h.firsts.get(n).copied()).collect();
        super::compare_plan::check_list_last(&h.lists, check_list.as_ref());
        // SAFETY: closed lists; the fence is ours, and its value was given
        // under the submission lock, in the order of this thread's sends.
        let signalled = unsafe {
            let mut from = 0;
            for to in cuts.into_iter().chain([h.lists.len()]) {
                trace("send.execute", (to - from) as u64);
                self.queue.ExecuteCommandLists(&h.lists[from..to]);
                from = to;
            }
            trace("send.signal", 0);
            self.queue.Signal(&self.fence, h.fence)
        };
        trace("send.journal", 0);
        if signalled.is_ok() {
            held.lists = h.lists.len();
            super::last_file::sent(super::last_file::Queue::Direct, super::last_file::Fence::Host, &self.fence, h.fence, held);
        }
        trace("send.awake", 0);
        awake::sent(&self.device);
        #[cfg(feature = "diagnostics")]
        crate::timeline::sent(sending, h.fence, stamp, h.compute);
        trace("send.clock", 0);
        self.card_sent();
        if let Err(e) = signalled {
            fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
        }
        trace("send.release", 0);
        split.part(5);
        SEND_STATS[SENT].fetch_add(1, Ordering::Relaxed);
        SEND_STATS[SENDER_WORKED].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// `VICTORY_SENDER_FAST=1`: fast zero-alloc [`Host::card_record`] +
    /// [`Host::send_published`]:
    /// 1. Single brief `CARD_WORK` lock (pops `sync`/`check`, caches immutable
    ///    `CardWork` COM refs + `differs_gpu`, snapshots `has_before`, runs
    ///    zero-alloc `card_plan_fast`, advances `work.taken`/`work.out`) —
    ///    releasing `CARD_WORK` BEFORE all D3D12 command recording so
    ///    `victory-relay` never stalls behind `victory-send`.
    /// 2. O(runs + pairs) byte accounting (`Own::copy_bytes`) and galloping
    ///    O(K log(N/K)) piece-run extraction (`card_runs_gallop_into`) instead
    ///    of scanning/sorting ~120k ranges per frame.
    /// 3. Adjacent `CopyBufferRegion` coalescing, cached `Memory.gpu`, lazy
    ///    `CARD_COMPARE` binding, and zero `shadow.unsure` locks when
    ///    `UNSURE_ADDED == UNSURE_COMPARED`.
    /// 4. Merges `sync` into Part 0's `ExecuteCommandLists` with a single
    ///    batched deduplicated `-> COMMON` transition barrier for all buffers
    ///    touched by `sync`, eliminating ~15 `ExecuteCommandLists` calls/frame
    ///    while preserving every `h.parts` cut boundary and `check_list_last`.
    /// 5. Zero-alloc `cuts` traversal, burst-coalesced `card_sent()`, and
    ///    waking `sends.sent_fast()` strictly after `queue.Signal` and before
    ///    COM/Vec deallocations.
    fn send_published_fast(
        &self,
        mut h: Handoff,
        scratch: &mut SenderScratch,
        woke_from_idle: bool,
        sends: &sends::Taker<'_, Published>,
    ) {
        let began = std::time::Instant::now();
        let detailed = crate::frame_trace::detailed();
        let fence = h.fence;
        let trace = |event, value| {
            if detailed {
                crate::frame_trace::mark(event, fence, value);
            }
        };
        if detailed {
            #[cfg(feature = "diagnostics")]
            let kind = if h.compute { "send.compute" } else { "send.direct" };
            #[cfg(not(feature = "diagnostics"))]
            let kind = "send.job";
            trace(kind, h.lists.len() as u64);
            let bytes = h.take.as_ref().map_or(0, |take| {
                take.dirty
                    .iter()
                    .enumerate()
                    .map(|(i, (_, ranges))| {
                        take.own
                            .as_ref()
                            .and_then(|o| o.copy_bytes(i))
                            .unwrap_or_else(|| ranges.iter().map(|&(a, b)| (b - a) as u64).sum())
                    })
                    .sum()
            });
            trace("send.dirty", bytes);
        }
        let split = Split::begin_sending();
        let mut stage = crate::timeline::span("sending: copies in the card's memory");
        trace("send.results", 0);
        let (card, sync_cmd) = match h.take.take() {
            Some(take) => {
                trace("send.record", 0);
                self.card_record_fast(take, h.flown, h.fence, true, scratch, &trace)
            }
            None => {
                if h.flown && self.card_results_low() {
                    let waiting = std::time::Instant::now();
                    trace("send.land", 0);
                    sender_wait(|line| !line.settling && !line.line.iter().any(|l| matches!(l, Late::Run(f) if f.fence < h.fence)));
                    let elapsed = waiting.elapsed();
                    super::compare_waited(elapsed);
                    SEND_STATS[SENDER_WAITED].fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
                }
                (None, None)
            }
        };
        trace("send.held", 0);
        let check_list = card.as_ref().and_then(|c| c.check.clone());
        let mut held = super::last_file::held(0, h.firsts.len(), card.as_ref());
        if let Some(check) = check_list.clone() {
            h.lists.push(Some(check));
        }
        // The plan goes with its flight before the card can reach it.
        // Scan from the back: newly published flights sit at the tail of `line`.
        if let Some(card) = card {
            trace("send.line", 0);
            let mut line = line();
            match line.line.iter_mut().rev().find_map(|l| match l {
                Late::Run(f) if f.number == h.number => Some(f),
                _ => None,
            }) {
                Some(flight) => flight.card = Some(card),
                None => fail(format_args!("a published submission is not in the line (VICTORY_SUBMIT_SPLIT)")),
            }
        }
        split.part(4);
        stage.next("sending: waiting for the heaps' records");
        trace("send.heaps", 0);
        let heaps_began = std::time::Instant::now();
        h.heaps.wait_saying(Duration::from_secs(10), || {
            tracing::warn!(
                fence,
                "the thread that sends prepared submissions waited 10 s for the heaps' records of the submission it sends; \
                 still waiting"
            )
        });
        SEND_STATS[SENDER_HEAPS].fetch_add(heaps_began.elapsed().as_micros() as u64, Ordering::Relaxed);
        if crate::heap_marks::on() {
            crate::heap_marks::heaps_waited(heaps_began.elapsed().as_nanos() as u64);
        }
        trace("send.slots", 0);
        crate::descriptor::make_waiting();
        trace("send.prepare", 0);
        split.part(15);
        stage.next("sending: the lists");
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            h.lists.insert(0, Some(ahead));
            h.lists.push(Some(behind));
            h.firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        #[cfg(feature = "diagnostics")]
        if let Some([front, behind]) = self.span_lists(h.fence) {
            h.lists.insert(0, Some(front));
            h.lists.push(Some(behind));
            h.firsts.iter_mut().for_each(|first| *first += 1);
        }
        let total_lists = h.lists.len();
        super::compare_plan::check_list_last(&h.lists, check_list.as_ref());
        // SAFETY: closed lists; the fence is ours, and its value was given
        // under the submission lock, in the order of this thread's sends.
        // All `self.queue` operations complete strictly before `sends.sent_fast()`.
        let signalled = unsafe {
            if let Some(sync) = sync_cmd {
                let first_to = first_exec_cut(total_lists, &h.firsts, &h.parts);
                scratch.exec_lists.clear();
                scratch.exec_lists.reserve(1 + first_to);
                scratch.exec_lists.push(Some(sync));
                for slot in &mut h.lists[..first_to] {
                    scratch.exec_lists.push(slot.take());
                }
                trace("send.execute", scratch.exec_lists.len() as u64);
                self.queue.ExecuteCommandLists(&scratch.exec_lists);
                let mut from = first_to;
                for to in remaining_exec_cuts(total_lists, &h.firsts, &h.parts, first_to) {
                    if to > from {
                        trace("send.execute", (to - from) as u64);
                        self.queue.ExecuteCommandLists(&h.lists[from..to]);
                        from = to;
                    }
                }
            } else {
                let mut from = 0usize;
                for to in h.parts.iter().filter_map(|&n| h.firsts.get(n).copied()).chain(std::iter::once(total_lists)) {
                    let to = to.min(total_lists);
                    if to > from {
                        trace("send.execute", (to - from) as u64);
                        self.queue.ExecuteCommandLists(&h.lists[from..to]);
                        from = to;
                    }
                }
            }
            trace("send.signal", 0);
            self.queue.Signal(&self.fence, h.fence)
        };
        trace("send.journal", 0);
        if signalled.is_ok() {
            held.lists = total_lists;
            super::last_file::sent(super::last_file::Queue::Direct, super::last_file::Fence::Host, &self.fence, h.fence, held);
        }
        trace("send.awake", 0);
        awake::sent(&self.device);
        #[cfg(feature = "diagnostics")]
        crate::timeline::sent(sending, h.fence, stamp, h.compute);
        // Coalesce `card_sent()` across interior items of a burst: the first
        // item after waking from idle ends any idle stretch immediately, and
        // the tail item (`!has_pending_fast()`) signals `clock.fence` behind
        // the entire burst. When `VICTORY_LAST_FILE=1`, signal every item.
        if woke_from_idle || !sends.has_pending_fast() || super::last_file::on() {
            trace("send.clock", 0);
            self.card_sent();
        }
        if let Err(e) = signalled {
            fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
        }
        trace("send.release", 0);
        // All queue operations for this handoff are complete and signalled:
        // wake any waiting submitter (`Present` / `wait_room`) BEFORE releasing
        // COM command-list refs and freeing dirty range buffers.
        sends.sent_fast_with(|next| {
            let gate = match next {
                Some(Published::Run(h)) => h.heaps.round().unwrap_or(u64::MAX),
                Some(Published::Show(_)) | None => u64::MAX,
            };
            crate::descriptor::set_heap_sync_gate(gate);
        });
        split.part(5);
        drop(check_list);
        drop((h.lists, h.firsts, h.parts, h.take));
        scratch.clear_deferred_and_trim();
        SEND_STATS[SENT].fetch_add(1, Ordering::Relaxed);
        SEND_STATS[SENDER_WORKED].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// `VICTORY_SENDER_FAST=1`: fast zero-alloc recording of a `CardTake`.
    /// Returns `(Option<CardPlan>, Option<ID3D12CommandList>)` where the second
    /// element is the closed `sync` command list ready to prepend to Part 0
    /// of `ExecuteCommandLists` when `merge_sync` is allowed (or `None` if no
    /// `sync` list was needed or `sync` was executed directly for `upq`/`upcheck`).
    fn card_record_fast(
        &self,
        take: CardTake,
        flown: bool,
        fence: u64,
        allow_merge_sync: bool,
        scratch: &mut SenderScratch,
        trace: &impl Fn(&'static str, u64),
    ) -> (Option<CardPlan>, Option<ID3D12CommandList>) {
        let CardTake {
            declared,
            looked,
            sent_as,
            dirty,
            rehash_only,
            whole,
            own,
        } = take;
        let need_sync = !dirty.is_empty() || !rehash_only.is_empty();
        let marks = crate::write_marks::marks_gpu() != 0;
        let (honour, counting) = (marks && crate::write_marks::honour(), marks && crate::write_marks::check());
        let full_rehash = compare_full_rehash();
        let rehashed = |r: &CardRange| flown && !r.compared && !r.picked && full_rehash && r.shadow.card_has_before();
        let joins = rehash_runs() || own.is_some();

        // Phase 1: Single brief `CARD_WORK` lock.
        // Checks `ring.is_low()`, caches immutable `CardWork` handles once,
        // snapshots `before` for all `dirty` / `rehash_only` shadows, plans
        // compares without heap churn, commits the FIFO ring span, and pops
        // `sync` / `check` preludes — then drops `CARD_WORK` BEFORE all D3D12
        // command recording.
        let (sync_popped, check_popped, plan_ranges, plan_runs, needs_check, any_rehashed, ring_id) = {
            let mut guard = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            if flown
                && guard
                    .as_ref()
                    .is_some_and(|w| {
                        let low = w.ring.is_low();
                        if low && crate::frame_trace::detailed() {
                            crate::frame_trace::mark(
                                "compare.low",
                                w.differs.2,
                                u64::from(w.ring.live_dwords()) * 4,
                            );
                        }
                        low
                    })
            {
                drop(guard);
                let waiting = std::time::Instant::now();
                trace("send.land", 0);
                sender_wait(|line| !line.settling && !line.line.iter().any(|l| matches!(l, Late::Run(f) if f.fence < fence)));
                let elapsed = waiting.elapsed();
                super::compare_waited(elapsed);
                SEND_STATS[SENDER_WAITED].fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
                guard = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            }
            if crate::frame_trace::detailed() {
                crate::frame_trace::mark("record.locked", sent_as, 0);
            }
            let Some(work) = guard.as_mut() else {
                return (None, None);
            };
            let _ = scratch.ensure_cached_work(work);

            // Snapshot `before` presence & GPU address consistently under `CARD_WORK`
            // (preserves `hashes_apart()` invariant across `Own::record_fast`,
            // mode-0 rehash, and `card_plan_fast`).
            scratch.dirty_has_before.clear();
            scratch.dirty_before_gpu.clear();
            scratch.dirty_has_before.reserve(dirty.len());
            scratch.dirty_before_gpu.reserve(dirty.len());
            for (shadow, _) in &dirty {
                let before_gpu = shadow.card_before_gpu();
                scratch.dirty_has_before.push(before_gpu.is_some());
                scratch.dirty_before_gpu.push(before_gpu);
            }
            scratch.rehash_before_gpu.clear();
            scratch.rehash_before_gpu.reserve(rehash_only.len());
            for (shadow, _) in &rehash_only {
                scratch.rehash_before_gpu.push(shadow.card_before_gpu());
            }

            // If ANY shadow in the process currently has unsure pieces, clear
            // pieces that `sync` will hash anew BEFORE `card_plan_fast` checks
            // `shadow.unsure` (exact equivalence with legacy `card_record`).
            let any_unsure_global = crate::write_marks::UNSURE_ADDED.load(Ordering::Relaxed)
                != crate::write_marks::UNSURE_COMPARED.load(Ordering::Relaxed);
            if any_unsure_global && need_sync {
                for (idx, (shadow, ranges)) in dirty.iter().enumerate() {
                    if !scratch.dirty_has_before[idx] {
                        continue;
                    }
                    collect_dirty_rehash_runs(shadow, ranges.as_slice(), &whole, joins, &mut scratch.piece_runs);
                    if !scratch.piece_runs.is_empty() {
                        super::compare_plan::sure_again(
                            shadow,
                            scratch.piece_runs.iter().map(|r| (r.first, r.pieces)),
                        );
                    }
                }
                for (idx, (shadow, ranges)) in rehash_only.iter().enumerate() {
                    if scratch.rehash_before_gpu[idx].is_none() {
                        continue;
                    }
                    collect_unsorted_rehash_runs(shadow, ranges, &mut scratch.piece_runs);
                    if !scratch.piece_runs.is_empty() {
                        super::compare_plan::sure_again(
                            shadow,
                            scratch.piece_runs.iter().map(|r| (r.first, r.pieces)),
                        );
                    }
                }
            }

            let (start, limit) = work.ring.next_window();
            let (plan_ranges, plan_runs, new_end) = card_plan_fast(
                &declared,
                &looked,
                start,
                limit,
                flown,
                honour || counting,
                rehashed,
                scratch,
            );
            let ring_id = work.ring.commit(start, new_end);
            let occupied = u64::from(work.ring.live_dwords()) * 4;
            if occupied > COMPARE_HIGH_BYTES.load(Ordering::Relaxed) {
                COMPARE_HIGH_BYTES.store(occupied, Ordering::Relaxed);
            }
            let mut any_compared = false;
            let mut any_rehashed = false;
            for r in &plan_ranges {
                any_compared |= r.compared;
                if !any_rehashed && rehashed(r) {
                    any_rehashed = true;
                }
            }
            let needs_check = any_compared || any_rehashed;
            let sync_popped = if need_sync { work.sync.pop() } else { None };
            let check_popped = if needs_check { work.check.pop() } else { None };
            (sync_popped, check_popped, plan_ranges, plan_runs, needs_check, any_rehashed, ring_id)
        };

        let cached = scratch
            .cached_work
            .as_ref()
            .expect("cached_work initialized under CARD_WORK");
        let mut used: Vec<(bool, Prelude)> = Vec::with_capacity(usize::from(need_sync) + usize::from(needs_check));
        let mut looks = None;
        let mut upload_slot = None;
        let mut merged_sync_list: Option<ID3D12CommandList> = None;

        // Phase 2: Unlocked `sync` list recording.
        if need_sync {
            let Some(sync) = sync_popped.or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let _recording = crate::timeline::span("copies in the card's memory: the list");
            let (allocator, list) = &sync;
            let mut times = card_times::Stamps::default();
            // SAFETY: the list's last run finished; live buffers, ranges inside them.
            let recorded = unsafe {
                (|| -> windows::core::Result<Option<ID3D12CommandList>> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    times.kind(list, card_times::Kind::SendSync, 0);
                    if upcheck::on() {
                        looks = upcheck::record(self, list, &dirty);
                    }
                    if let Some(own) = &own {
                        if upq::on()
                            && looks.is_none()
                            && let Some((source, used_bytes)) = own.source()
                            && upq::wants(used_bytes)
                        {
                            upload_slot = upq::send(self, &self.queue, source, used_bytes);
                            if upload_slot.is_none() && used_bytes != 0 {
                                upq::fallback();
                            }
                        }
                        own.record_fast(
                            self,
                            list,
                            &dirty,
                            |shadow| looks.as_ref().is_some_and(|l| l.hold(shadow)),
                            upload_slot.as_ref().and_then(upq::Slot::bounce),
                            &scratch.dirty_has_before,
                            &mut scratch.first_barriers,
                            &mut scratch.last_barriers,
                            &mut scratch.own_end_states,
                        );
                        scratch.first_barriers.clear();
                        scratch.last_barriers.clear();
                    } else {
                        scratch.own_end_states.clear();
                        scratch.own_end_states.resize(dirty.len(), None);
                    }

                    let mut total_bytes = 0u64;
                    let mut total_ranges = 0u64;
                    if own.is_none() {
                        scratch.last_barriers.clear();
                        scratch.seen_bufs.clear();
                    }
                    for (dirty_idx, (shadow, ranges)) in dirty.iter().enumerate() {
                        let Some((staging, _, _)) = shadow.card_sides() else {
                            continue;
                        };
                        if own.is_none() && !ranges.is_empty() {
                            send::Own::coalesce_copy_runs(
                                ranges.as_slice().iter().map(|&(a, b)| (0u8, a as u64, a as u64, (b - a) as u64)),
                                |_, dst_off, src_off, len| {
                                    times.kind(list, card_times::Kind::SendSync, 0);
                                    list.CopyBufferRegion(&shadow.buffer, dst_off, staging, src_off, len);
                                },
                            );
                            if scratch.dirty_has_before[dirty_idx] {
                                let raw = shadow.buffer.as_raw() as usize;
                                if !scratch.seen_bufs.contains(&raw) {
                                    scratch.seen_bufs.push(raw);
                                    scratch.last_barriers.push(transition(
                                        &shadow.buffer,
                                        D3D12_RESOURCE_STATE_COPY_DEST,
                                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                    ));
                                }
                                scratch.own_end_states[dirty_idx] =
                                    Some(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                            } else {
                                scratch.own_end_states[dirty_idx] = Some(D3D12_RESOURCE_STATE_COPY_DEST);
                            }
                        }
                        let bytes = own
                            .as_ref()
                            .and_then(|o| o.copy_bytes(dirty_idx))
                            .unwrap_or_else(|| ranges.iter().map(|&(a, b)| (b - a) as u64).sum());
                        total_bytes += bytes;
                        total_ranges += ranges.len() as u64;
                        #[cfg(feature = "diagnostics")]
                        traffic::moved(traffic::UP, shadow.span(), ranges.iter().copied());
                    }
                    if total_bytes != 0 {
                        crate::shadow::CARD_STATS[0].fetch_add(total_bytes, Ordering::Relaxed);
                    }
                    if total_ranges != 0 {
                        crate::shadow::CARD_STATS[1].fetch_add(total_ranges, Ordering::Relaxed);
                    }
                    if own.is_none() && !scratch.last_barriers.is_empty() {
                        list.ResourceBarrier(&scratch.last_barriers);
                        scratch.last_barriers.clear();
                    }

                    // Mode-0 hash passes over dirty + rehash_only (lazy-bind CARD_COMPARE
                    // so submissions with no hashed shadows skip root/PSO/UAV binds).
                    let mut bound: Option<BoundCompare<'_>> = None;
                    let mut total_hash_passes = 0u64;
                    let mut total_hash_pieces = 0u64;
                    let mut dirty_any_hashed = false;
                    scratch.dirty_hashed.clear();
                    scratch.dirty_hashed.resize(dirty.len(), false);
                    for (idx, (shadow, ranges)) in dirty.iter().enumerate() {
                        let Some(before_gpu) = scratch.dirty_before_gpu[idx] else {
                            continue;
                        };
                        collect_dirty_rehash_runs(shadow, ranges.as_slice(), &whole, joins, &mut scratch.piece_runs);
                        if scratch.piece_runs.is_empty() {
                            continue;
                        }
                        dirty_any_hashed = true;
                        scratch.dirty_hashed[idx] = true;
                        let size = shadow.card_hash_size() as u32;
                        let bound = bound.get_or_insert_with(|| {
                            let b = bind_compare(list, &cached.root, &cached.pso, cached.marks_gpu);
                            list.SetComputeRootUnorderedAccessView(3, cached.differs_gpu);
                            b
                        });
                        list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                        list.SetComputeRootUnorderedAccessView(2, before_gpu);
                        total_hash_passes += scratch.piece_runs.len() as u64;
                        for run in &scratch.piece_runs {
                            total_hash_pieces += u64::from(run.pieces);
                            times.kind(list, card_times::Kind::SendSync, 0);
                            card_pass(bound, run, size, 0, 0, crate::write_marks::KIND_FULL, 0);
                        }
                    }
                    if total_hash_passes != 0 {
                        CARD_PASSES[0].fetch_add(total_hash_passes, Ordering::Relaxed);
                        CARD_PASSES[1].fetch_add(total_hash_pieces, Ordering::Relaxed);
                    }

                    scratch.rehash_hashed.clear();
                    scratch.rehash_hashed.resize(rehash_only.len(), false);
                    if !rehash_only.is_empty() {
                        let mut uav_emitted = false;
                        for (idx, (shadow, ranges)) in rehash_only.iter().enumerate() {
                            let Some(before_gpu) = scratch.rehash_before_gpu[idx] else {
                                continue;
                            };
                            collect_unsorted_rehash_runs(shadow, ranges, &mut scratch.piece_runs);
                            if scratch.piece_runs.is_empty() {
                                continue;
                            }
                            if dirty_any_hashed && !uav_emitted {
                                list.ResourceBarrier(&[uav_barrier_all()]);
                                uav_emitted = true;
                            }
                            scratch.rehash_hashed[idx] = true;
                            let size = shadow.card_hash_size() as u32;
                            let bound = bound.get_or_insert_with(|| {
                                let b = bind_compare(list, &cached.root, &cached.pso, cached.marks_gpu);
                                list.SetComputeRootUnorderedAccessView(3, cached.differs_gpu);
                                b
                            });
                            list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                            list.SetComputeRootUnorderedAccessView(2, before_gpu);
                            for run in &scratch.piece_runs {
                                card_pass(bound, run, size, 0, 0, crate::write_marks::KIND_FULL, 0);
                            }
                        }
                    }

                    // Merge `sync` into Part 0's `ExecuteCommandLists` whenever
                    // possible (`looks.is_none() && upload_slot.is_none()`):
                    // emit ONE deduplicated batched `ResourceBarrier` returning
                    // every `shadow.buffer` and `before` touched by `sync` back
                    // to `D3D12_RESOURCE_STATE_COMMON`.
                    let merge_sync = allow_merge_sync && looks.is_none() && upload_slot.is_none();
                    if merge_sync {
                        scratch.end_barriers.clear();
                        scratch.seen_bufs.clear();
                        scratch.seen_befores.clear();
                        let common = D3D12_RESOURCE_STATE_COMMON;
                        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                        for (idx, (shadow, _)) in dirty.iter().enumerate() {
                            let final_state = if scratch.dirty_hashed[idx] {
                                Some(read)
                            } else {
                                scratch.own_end_states[idx]
                            };
                            if let Some(st) = final_state {
                                let raw = shadow.buffer.as_raw() as usize;
                                if !scratch.seen_bufs.contains(&raw) {
                                    scratch.seen_bufs.push(raw);
                                    scratch.end_barriers.push(transition(&shadow.buffer, st, common));
                                }
                            }
                            if scratch.dirty_hashed[idx]
                                && let Some((_, Some(before), _)) = shadow.card_sides()
                            {
                                let raw = before.as_raw() as usize;
                                if !scratch.seen_befores.contains(&raw) {
                                    scratch.seen_befores.push(raw);
                                    scratch.end_barriers.push(transition(before, uav, common));
                                }
                            }
                        }
                        for (idx, (shadow, _)) in rehash_only.iter().enumerate() {
                            if !scratch.rehash_hashed[idx] {
                                continue;
                            }
                            let raw = shadow.buffer.as_raw() as usize;
                            if !scratch.seen_bufs.contains(&raw) {
                                scratch.seen_bufs.push(raw);
                                scratch.end_barriers.push(transition(&shadow.buffer, read, common));
                            }
                            if let Some((_, Some(before), _)) = shadow.card_sides() {
                                let braw = before.as_raw() as usize;
                                if !scratch.seen_befores.contains(&braw) {
                                    scratch.seen_befores.push(braw);
                                    scratch.end_barriers.push(transition(before, uav, common));
                                }
                            }
                        }
                        if !scratch.end_barriers.is_empty() {
                            list.ResourceBarrier(&scratch.end_barriers);
                            scratch.end_barriers.clear();
                        }
                    }

                    times.close(list);
                    list.Close()?;
                    let cmd: ID3D12CommandList = list.cast()?;
                    if merge_sync {
                        Ok(Some(cmd))
                    } else {
                        if crate::frame_trace::detailed() {
                            crate::frame_trace::mark("record.execute", sent_as, 0);
                        }
                        self.queue.ExecuteCommandLists(&[Some(cmd)]);
                        if crate::frame_trace::detailed() {
                            crate::frame_trace::mark("record.executed", sent_as, 0);
                        }
                        Ok(None)
                    }
                })()
            };
            match recorded {
                Ok(cmd) => merged_sync_list = cmd,
                Err(e) => fail(format_args!("host copies in the card's memory could not be brought up to date ({e})")),
            }
            card_times::unsent(times);
            used.push((false, sync));
        }

        // Move `_synced` shadow refs into `CardPlan`, deferring deallocation of
        // heavy `DirtyRanges` / `rehash_only` / `declared` / `looked` / `whole`
        // until AFTER `sends.sent_fast()`.
        let mut synced = Vec::with_capacity(dirty.len() + rehash_only.len());
        for (shadow, ranges) in dirty {
            synced.push(shadow);
            scratch.deferred_dirty.push(ranges);
        }
        for (shadow, ranges) in rehash_only {
            synced.push(shadow);
            scratch.deferred_rehash.push(ranges);
        }
        scratch.deferred_declared.push(declared);
        scratch.deferred_looked.push(looked);
        scratch.deferred_whole.push(whole);

        let mut plan = CardPlan {
            ranges: plan_ranges,
            runs: plan_runs,
            counted: counting,
            check: None,
            _synced: synced,
            lists: used,
            sent_as,
            looks,
            sends: own.map(send::Own::memory),
            upload_slot,
            ring_id,
        };

        // Phase 3: Unlocked `check` list recording.
        if needs_check {
            let Some(check) = check_popped.or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            let (allocator, list) = &check;
            let mut times = card_times::Stamps::default();
            // SAFETY: the list's last run finished; live buffers; compare root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    times.kind(list, card_times::Kind::Compare, 0);
                    list.ResourceBarrier(&[uav_barrier_all()]);
                    let bound = bind_compare(list, &cached.root, &cached.pso, cached.marks_gpu);
                    list.SetComputeRootUnorderedAccessView(3, cached.differs_gpu);
                    let mut last_bound = (0u64, 0u64);
                    let flags = (if honour { super::compare_plan::SKIP } else { 0 })
                        | (if counting { super::compare_plan::COUNT } else { 0 });
                    let mut dispatched = 0u64;
                    for run in &plan.runs {
                        let (Some(before_gpu), size) = (run.shadow.card_before_gpu(), run.shadow.card_hash_size()) else {
                            continue;
                        };
                        let buf_gpu = run.shadow.buffer_gpu();
                        if last_bound != (buf_gpu, before_gpu) {
                            list.SetComputeRootShaderResourceView(1, buf_gpu);
                            list.SetComputeRootUnorderedAccessView(2, before_gpu);
                            last_bound = (buf_gpu, before_gpu);
                        }
                        times.kind(list, card_times::Kind::Compare, 0);
                        let span = crate::shadow::CardSpan {
                            from: 0,
                            to: 0,
                            first: run.first,
                            pieces: run.pieces,
                            skew: (run.shadow.span().0 as u32) & 0xFFFF,
                        };
                        let mark_base = if marks { run.shadow.mark_base().unwrap_or(0) } else { 0 };
                        let kind = if mark_base != 0 { run.kind | flags } else { crate::write_marks::KIND_FULL };
                        card_pass(&bound, &span, size as u32, run.at, run.mode, kind, mark_base);
                        dispatched += 1;
                    }
                    if dispatched != 0 {
                        CARD_PASSES[2].fetch_add(dispatched, Ordering::Relaxed);
                    }
                    if any_rehashed {
                        list.ResourceBarrier(&[uav_barrier_all()]);
                        let mut rehashed_passes = 0u64;
                        for r in plan.ranges.iter().filter(|r| rehashed(r)) {
                            let (Some(before_gpu), size) = (r.shadow.card_before_gpu(), r.shadow.card_hash_size()) else {
                                continue;
                            };
                            let buf_gpu = r.shadow.buffer_gpu();
                            if last_bound != (buf_gpu, before_gpu) {
                                list.SetComputeRootShaderResourceView(1, buf_gpu);
                                list.SetComputeRootUnorderedAccessView(2, before_gpu);
                                last_bound = (buf_gpu, before_gpu);
                            }
                            card_pass(&bound, &r.span, size as u32, 0, 0, crate::write_marks::KIND_FULL, 0);
                            rehashed_passes += 1;
                        }
                        if rehashed_passes != 0 {
                            CARD_FULL_REHASHED.fetch_add(rehashed_passes, Ordering::Relaxed);
                        }
                    }
                    // Complete `marks.Store(0)` and `hashes.Store4` UAV writes
                    // before the next submission's shaders (`marks.Store(1)`) or
                    // mode-0 rehash passes can overlap across `ExecuteCommandLists`.
                    list.ResourceBarrier(&[uav_barrier_all()]);
                    times.close(list);
                    list.Close()?;
                    list.cast()
                })()
            };
            card_times::unsent(times);
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((true, check));
        }

        (Some(plan), merged_sync_list)
    }

    /// With [`relay_copy`]: the card's copy queue and the list that goes to
    /// it, for the fetches of [`Host::relay_card_back`]; `None` if they could
    /// not be made (said once), and the fetches go to the drawing queue.
    /// Made once, by whoever asks first: the thread that lands flights at
    /// its first fetch, as before, or [`split_send`] before anything is
    /// published, which must know that the fetches will not be on the
    /// drawing queue. Only the thread that lands flights uses the list.
    pub(super) fn relay_copying(&self) -> Option<&(Prelude, ID3D12CommandQueue)> {
        self.relay_copying
            .get_or_init(|| {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<(Prelude, ID3D12CommandQueue)> {
                        let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                        let list: ID3D12GraphicsCommandList =
                            self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                        list.Close()?;
                        let queue: ID3D12CommandQueue = self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                            Type: D3D12_COMMAND_LIST_TYPE_COPY,
                            Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                            ..Default::default()
                        })?;
                        Ok(((allocator, list), queue))
                    })()
                };
                made.inspect_err(|e| {
                    tracing::warn!(error = %e, "no copy queue: what shaders wrote to the card's memory is fetched on the drawing queue");
                })
                .ok()
            })
            .as_ref()
    }
}

/// For the frame-rate line: what [`sender`] did since the last one, and who
/// waited for it.
pub(super) fn log(frames: f64) {
    // (The most at once is a count of the whole stretch, not per frame.)
    let deepest = SEND_STATS[DEEPEST].swap(0, Ordering::Relaxed);
    let sends: Vec<f64> = SEND_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let [shows, show_us, behind, copies] = [0, 1, 2, 3].map(|i| SHOWN_OVERLAP[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if shows > 0.0 {
        tracing::info!(
            "presents overlapped on the sending thread, per frame (VICTORY_PRESENT_OVERLAP=1): {shows:.2} ({copies:.2} with \
             published copy), {:.2} ms in Present and post-present; {behind:.1} submissions prepared meanwhile and published \
             behind one",
            show_us / 1000.0
        );
    }
    if sends[PUBLISHED] > 0.0 || sends[SENT] > 0.0 || split_send() {
        tracing::info!(
            "the thread that sends prepared submissions, per frame (VICTORY_SUBMIT_SPLIT): {:.1} published and {:.1} sent by it; \
             sent by the thread that prepared them {:.1} behind published ones (a present's copy, a submission that is waited \
             for) and {:.2} whose bytes for copies in the card's memory were not their own; it worked {:.1} ms, of them {:.1} \
             waiting for landings and {:.1} for the heaps' records; the preparing thread waited {:.2} ms for room (at most \
             {deepest} of {} were published and not sent at once), and submissions sent behind published ones {:.2} ms until \
             all were sent",
            sends[PUBLISHED],
            sends[SENT],
            sends[SENT_BEHIND],
            sends[NOT_OWNED],
            sends[SENDER_WORKED] / 1000.0,
            sends[SENDER_WAITED] / 1000.0,
            sends[SENDER_HEAPS] / 1000.0,
            sends[WAITED_ROOM] / 1000.0,
            sends_most(),
            sends[WAITED_SENT] / 1000.0
        );
        if crate::descriptor::split_heap_sync() {
            let gated = crate::descriptor::SPLIT_HEAP_SYNC_STATS[0].swap(0, Ordering::Relaxed);
            let early_skipped = crate::descriptor::SPLIT_HEAP_SYNC_STATS[1].swap(0, Ordering::Relaxed);
            let coalesced = crate::descriptor::SPLIT_HEAP_SYNC_STATS[2].swap(0, Ordering::Relaxed);
            tracing::info!(
                gated,
                early_skipped,
                coalesced,
                "descriptor heap sync gated behind sender (VICTORY_SPLIT_HEAP_SYNC=1)"
            );
        }
    }
}

/// For the frame-rate line, beside the submitting thread's parts: [`SEND_SPLIT`].
pub(super) fn log_parts(frames: f64) {
    let sent: Vec<f64> = SEND_SPLIT.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames).collect();
    if sent.iter().any(|&ms| ms > 0.0) {
        tracing::info!(
            "the sending thread's part of the preparing per frame (VICTORY_SUBMIT_SPLIT): {:.1} ms recording what goes up to copies in \
             the card's memory, {:.1} ms until the heaps' records were made (and the slots after them), {:.1} ms putting the lists on \
             the queue",
            sent[4],
            sent[15],
            sent[5],
        );
    }
}

/// Immutable `CardWork` handles cached once on `victory-send` (`VICTORY_SENDER_FAST=1`)
/// so `sync` and `check` recording never re-query `differs.GetGPUVirtualAddress()`
/// or hold `CARD_WORK` across D3D12 command list recording.
struct CachedCardWork {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    differs_gpu: u64,
    marks_gpu: u64,
}

/// Thread-private reusable scratch storage owned by `victory-send`
/// (`VICTORY_SENDER_FAST=1`), eliminating per-submission heap allocations while
/// keeping capacities bounded after occasional world-load spikes.
#[derive(Default)]
struct SenderScratch {
    cached_work: Option<CachedCardWork>,
    first_barriers: Vec<D3D12_RESOURCE_BARRIER>,
    last_barriers: Vec<D3D12_RESOURCE_BARRIER>,
    end_barriers: Vec<D3D12_RESOURCE_BARRIER>,
    own_end_states: Vec<Option<D3D12_RESOURCE_STATES>>,
    dirty_has_before: Vec<bool>,
    dirty_before_gpu: Vec<Option<u64>>,
    dirty_hashed: Vec<bool>,
    rehash_before_gpu: Vec<Option<u64>>,
    rehash_hashed: Vec<bool>,
    seen_bufs: Vec<usize>,
    seen_befores: Vec<usize>,
    piece_runs: Vec<crate::shadow::CardSpan>,
    decl_buf: Vec<DeclRange>,
    copies: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    copy_ptrs: Vec<usize>,
    places: ByCopy<usize>,
    asked: Vec<super::compare_plan::PlanRange>,
    sorted: Vec<usize>,
    piece_flags: Vec<u8>,
    unsure_offsets: Vec<(usize, usize)>,
    unsure_flat: Vec<(u32, u32)>,
    exec_lists: Vec<Option<ID3D12CommandList>>,
    deferred_dirty: Vec<crate::shadow::DirtyRanges>,
    deferred_rehash: Vec<Vec<(usize, usize)>>,
    deferred_declared: Vec<Vec<Declared>>,
    deferred_looked: Vec<Vec<crate::picked::Range>>,
    deferred_whole: Vec<Vec<std::sync::Arc<crate::shadow::Shadow>>>,
}

impl SenderScratch {
    fn ensure_cached_work(&mut self, work: &CardWork) -> &CachedCardWork {
        self.cached_work.get_or_insert_with(|| {
            // SAFETY: `work.differs.0` is a live process-lifetime D3D12 buffer.
            let differs_gpu = unsafe { work.differs.0.GetGPUVirtualAddress() };
            CachedCardWork {
                root: work.root.clone(),
                pso: work.pso.clone(),
                differs_gpu,
                marks_gpu: compare_marks_gpu(work),
            }
        })
    }

    fn clear_deferred_and_trim(&mut self) {
        self.exec_lists.clear();
        self.deferred_dirty.clear();
        self.deferred_rehash.clear();
        self.deferred_declared.clear();
        self.deferred_looked.clear();
        self.deferred_whole.clear();
        self.copies.clear();
        fn cap<T>(v: &mut Vec<T>, max: usize) {
            if v.capacity() > max {
                v.shrink_to(max);
            }
        }
        cap(&mut self.first_barriers, 256);
        cap(&mut self.last_barriers, 256);
        cap(&mut self.end_barriers, 256);
        cap(&mut self.own_end_states, 256);
        cap(&mut self.dirty_has_before, 256);
        cap(&mut self.dirty_before_gpu, 256);
        cap(&mut self.dirty_hashed, 256);
        cap(&mut self.rehash_before_gpu, 256);
        cap(&mut self.rehash_hashed, 256);
        cap(&mut self.seen_bufs, 256);
        cap(&mut self.seen_befores, 256);
        cap(&mut self.piece_runs, 1024);
        cap(&mut self.decl_buf, 1024);
        cap(&mut self.copies, 256);
        cap(&mut self.copy_ptrs, 256);
        if self.places.capacity() > 256 {
            self.places.shrink_to(256);
        }
        cap(&mut self.asked, 1024);
        cap(&mut self.sorted, 1024);
        cap(&mut self.piece_flags, 65536);
        cap(&mut self.unsure_offsets, 256);
        cap(&mut self.unsure_flat, 1024);
        cap(&mut self.exec_lists, 256);
        cap(&mut self.deferred_dirty, 256);
        cap(&mut self.deferred_rehash, 256);
        cap(&mut self.deferred_declared, 8);
        cap(&mut self.deferred_looked, 8);
        cap(&mut self.deferred_whole, 8);
    }
}

#[inline]
fn uav_barrier_all() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

/// End index of Part 0 (into `h.lists`) when prepending `sync` to Part 0.
#[inline]
fn first_exec_cut(total_lists: usize, firsts: &[usize], parts: &[usize]) -> usize {
    parts
        .iter()
        .filter_map(|&n| firsts.get(n).copied())
        .next()
        .map_or(total_lists, |c| c.min(total_lists))
}

/// Remaining `ExecuteCommandLists` cut endpoints after Part 0 (`first_to`).
#[inline]
fn remaining_exec_cuts<'a>(
    total_lists: usize,
    firsts: &'a [usize],
    parts: &'a [usize],
    first_to: usize,
) -> impl Iterator<Item = usize> + 'a {
    parts
        .iter()
        .filter_map(move |&n| firsts.get(n).copied())
        .skip(1)
        .map(move |c| c.min(total_lists))
        .chain((first_to < total_lists).then_some(total_lists))
}

/// O(K log(N/K)) galloping piece-run extraction over strictly sorted, disjoint
/// dirty ranges (`VICTORY_SENDER_FAST=1`): jumps past all ranges that stay
/// within the current 64 KiB piece boundary via exponential search + binary
/// search, producing bit-identical `CardSpan`s to `shadow::card_runs_sorted_raw`
/// and `shadow::joined_piece_runs` without heap allocations.
fn card_runs_gallop_into(start: usize, len: usize, ranges: &[(usize, usize)], out: &mut Vec<crate::shadow::CardSpan>) {
    out.clear();
    if ranges.is_empty() || len == 0 {
        return;
    }
    const PIECE: usize = 1 << 16;
    let first_base = start >> 16;
    let skew = (start & (PIECE - 1)) as u32;
    let n = ranges.len();
    let mut i = 0usize;
    while i < n {
        let (a, b) = ranges[i];
        let to = b.min(len);
        let from = a.min(to.saturating_sub(1));
        let p_first = (((start + from) >> 16) - first_base) as u32;
        let p_end = (((start + to.saturating_sub(1)) >> 16) - first_base + 1) as u32;
        let cur_end_addr = match out.last_mut() {
            Some(last) if p_first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(p_end - last.first);
                last.to = last.to.max(to as u32);
                (first_base + last.first as usize + last.pieces as usize) << 16
            }
            _ => {
                let pieces = p_end - p_first;
                out.push(crate::shadow::CardSpan {
                    from: from as u32,
                    to: to as u32,
                    first: p_first,
                    pieces,
                    skew,
                });
                (first_base + p_first as usize + pieces as usize) << 16
            }
        };
        let limit = cur_end_addr.saturating_sub(start);
        let next_start = i + 1;
        if next_start >= n {
            break;
        }
        if ranges[next_start].1.min(len) > limit {
            i = next_start;
            continue;
        }
        let mut lo = next_start;
        let mut step = 1usize;
        let mut hi = (lo + step).min(n);
        while hi < n && ranges[hi].1.min(len) <= limit {
            lo = hi;
            step <<= 1;
            hi = (lo + step).min(n);
        }
        let mut l = lo + 1;
        let mut r = hi;
        while l < r {
            let mid = l + ((r - l) >> 1);
            if ranges[mid].1.min(len) <= limit {
                l = mid + 1;
            } else {
                r = mid;
            }
        }
        if let Some(last) = out.last_mut() {
            last.to = last.to.max(ranges[l - 1].1.min(len) as u32);
        }
        i = l;
    }
}

/// In-place equivalent of `shadow::joined_piece_runs` reusing `runs`.
fn join_piece_runs_in_place(runs: &mut Vec<crate::shadow::CardSpan>) {
    if runs.len() <= 1 {
        return;
    }
    runs.sort_unstable_by_key(|r| r.first);
    let mut w = 0usize;
    for r in 1..runs.len() {
        let run = runs[r];
        if run.first <= runs[w].first + runs[w].pieces {
            runs[w].pieces = runs[w].pieces.max(run.first + run.pieces - runs[w].first);
            runs[w].to = runs[w].to.max(run.to);
        } else {
            w += 1;
            runs[w] = run;
        }
    }
    runs.truncate(w + 1);
}

fn collect_dirty_rehash_runs(
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    ranges: &[(usize, usize)],
    whole: &[std::sync::Arc<crate::shadow::Shadow>],
    joins: bool,
    out: &mut Vec<crate::shadow::CardSpan>,
) {
    if whole.iter().any(|s| std::sync::Arc::ptr_eq(s, shadow)) {
        out.clear();
        out.push(shadow.card_run(0, usize::MAX));
    } else if joins {
        let (start, len) = shadow.span();
        card_runs_gallop_into(start as usize, len as usize, ranges, out);
    } else {
        out.clear();
        for &(a, b) in ranges {
            out.push(shadow.card_run(a, b));
        }
    }
}

fn collect_unsorted_rehash_runs(
    shadow: &crate::shadow::Shadow,
    ranges: &[(usize, usize)],
    out: &mut Vec<crate::shadow::CardSpan>,
) {
    out.clear();
    for &(a, b) in ranges {
        out.push(shadow.card_run(a, b));
    }
    join_piece_runs_in_place(out);
}

/// Zero-alloc equivalent of `compare_plan::joined_spans` into `out`.
fn joined_spans_into(ranges: &[DeclRange], out: &mut Vec<DeclRange>) {
    out.clear();
    out.extend_from_slice(ranges);
    if out.len() <= 1 {
        return;
    }
    out.sort_unstable();
    let mut w = 0usize;
    for r in 1..out.len() {
        let cur = out[r];
        if cur.from <= out[w].to {
            out[w].to = out[w].to.max(cur.to);
            out[w].marked &= cur.marked;
        } else {
            w += 1;
            out[w] = cur;
        }
    }
    out.truncate(w + 1);
}

/// Zero-alloc fast [`super::compare_plan::card_plan`] under `VICTORY_SENDER_FAST=1`.
/// Produces bit-identical `(Vec<CardRange>, Vec<CompareRun>, u32)` and `Unsure`
/// updates while eliminating per-submission HashMaps, `joined_spans` Vec clones,
/// per-group `Vec<bool>` allocations, intermediate `PlanRun` Vecs, and all
/// `shadow.unsure.lock()` acquisitions whenever `UNSURE_ADDED == UNSURE_COMPARED`.
#[allow(clippy::too_many_arguments)]
fn card_plan_fast(
    declared: &[Declared],
    looked: &[crate::picked::Range],
    at: u32,
    room: u32,
    flown: bool,
    honour: bool,
    rehashed: impl Fn(&CardRange) -> bool,
    scratch: &mut SenderScratch,
) -> (Vec<CardRange>, Vec<crate::write_marks::CompareRun>, u32) {
    card_plan_fast_with_join(
        declared,
        looked,
        at,
        room,
        flown,
        honour,
        super::compare_plan::piece_join(),
        rehashed,
        scratch,
    )
}

#[allow(clippy::too_many_arguments)]
fn card_plan_fast_with_join(
    declared: &[Declared],
    looked: &[crate::picked::Range],
    at: u32,
    room: u32,
    flown: bool,
    honour: bool,
    use_piece_join: bool,
    rehashed: impl Fn(&CardRange) -> bool,
    scratch: &mut SenderScratch,
) -> (Vec<CardRange>, Vec<crate::write_marks::CompareRun>, u32) {
    use std::sync::Arc;
    use crate::write_marks::{CompareRun, KIND_FULL, KIND_HONOURED, UNSURE_ADDED, UNSURE_COMPARED};

    scratch.copies.clear();
    scratch.copy_ptrs.clear();
    scratch.places.clear();
    scratch.asked.clear();

    let mut fetch: Vec<CardRange> = Vec::with_capacity(declared.len() + looked.len());
    let mut use_map = false;

    // Assign `copy` lazily on first push to `asked` so `copy` index equals exact
    // first-appearance rank in `asked`, eliminating `plan()`'s `rank` HashMap.
    let copy_of = |shadow: &Arc<crate::shadow::Shadow>,
                   copies: &mut Vec<Arc<crate::shadow::Shadow>>,
                   copy_ptrs: &mut Vec<usize>,
                   places: &mut ByCopy<usize>,
                   use_map: &mut bool|
     -> usize {
        let ptr = Arc::as_ptr(shadow) as usize;
        if !*use_map {
            if let Some(pos) = copy_ptrs.iter().position(|&p| p == ptr) {
                return pos;
            }
            let id = copies.len();
            copies.push(shadow.clone());
            copy_ptrs.push(ptr);
            if copies.len() > 16 {
                *use_map = true;
                places.reserve(copies.len());
                for (i, &p) in copy_ptrs.iter().enumerate() {
                    places.insert(p, i);
                }
            }
            id
        } else {
            *places.entry(ptr).or_insert_with(|| {
                let id = copies.len();
                copies.push(shadow.clone());
                id
            })
        }
    };

    for (shadow, ranges) in declared {
        joined_spans_into(ranges, &mut scratch.decl_buf);
        let twin = shadow.card_has_before();
        let mut cached_copy: Option<usize> = None;
        for &r in &scratch.decl_buf {
            let Some(span) = shadow.card_span(r.from, r.to) else {
                continue;
            };
            let copy = *cached_copy.get_or_insert_with(|| {
                copy_of(shadow, &mut scratch.copies, &mut scratch.copy_ptrs, &mut scratch.places, &mut use_map)
            });
            scratch.asked.push(super::compare_plan::PlanRange {
                copy,
                first: span.first,
                pieces: span.pieces,
                picked: false,
                marked: r.marked,
                twin,
            });
            fetch.push(CardRange {
                shadow: shadow.clone(),
                declared: (r.from, r.to),
                span,
                at,
                compared: false,
                picked: false,
            });
        }
    }

    for (shadow, from, len) in looked {
        if let Some(span) = shadow.card_span(*from, from + len)
            && shadow.card_has_before()
        {
            let copy = copy_of(shadow, &mut scratch.copies, &mut scratch.copy_ptrs, &mut scratch.places, &mut use_map);
            scratch.asked.push(super::compare_plan::PlanRange {
                copy,
                first: span.first,
                pieces: span.pieces,
                picked: true,
                marked: false,
                twin: true,
            });
            fetch.push(CardRange {
                shadow: shadow.clone(),
                declared: (*from, from + len),
                span,
                at,
                compared: false,
                picked: true,
            });
        }
    }

    let any_unsure_global = UNSURE_ADDED.load(Ordering::Relaxed) != UNSURE_COMPARED.load(Ordering::Relaxed);
    let mut any_copy_unsure = false;
    scratch.unsure_offsets.clear();
    scratch.unsure_flat.clear();
    if any_unsure_global && use_piece_join {
        scratch.unsure_offsets.reserve(scratch.copies.len());
        for c in &scratch.copies {
            let lo = scratch.unsure_flat.len();
            let guard = c.unsure.lock().unwrap_or_else(|e| e.into_inner());
            if !guard.runs.is_empty() {
                any_copy_unsure = true;
                scratch.unsure_flat.extend_from_slice(&guard.runs);
            }
            drop(guard);
            scratch.unsure_offsets.push((lo, scratch.unsure_flat.len()));
        }
    }

    let mut cur_end = at;
    let mut runs: Vec<CompareRun> = Vec::with_capacity(scratch.asked.len());

    if !use_piece_join {
        for (i, r) in scratch.asked.iter().enumerate() {
            fetch[i].at = cur_end;
            fetch[i].compared = false;
            if !r.twin || r.pieces == 0 || u64::from(cur_end) + u64::from(r.pieces) > u64::from(room) {
                continue;
            }
            fetch[i].compared = true;
            runs.push(CompareRun {
                shadow: scratch.copies[r.copy].clone(),
                first: r.first,
                pieces: r.pieces,
                at: cur_end,
                mode: if flown && !r.picked { 2 } else { 1 },
                kind: KIND_FULL,
            });
            cur_end += r.pieces;
        }
    } else {
        const FLAG_DECLARED: u8 = 1;
        const FLAG_WHOLE: u8 = 2;

        scratch.sorted.clear();
        scratch.sorted.extend((0..scratch.asked.len()).filter(|&i| scratch.asked[i].twin && scratch.asked[i].pieces > 0));
        let asked = &scratch.asked;
        scratch.sorted.sort_unstable_by_key(|&i| (asked[i].copy, asked[i].first, asked[i].pieces));

        for mine in scratch.sorted.chunk_by(|&a, &b| asked[a].copy == asked[b].copy) {
            let copy = asked[mine[0]].copy;
            let may_honour = honour && scratch.copies[copy].mark_base().is_some();
            let unsure_slice: &[(u32, u32)] = if any_copy_unsure {
                let (lo, hi) = scratch.unsure_offsets[copy];
                &scratch.unsure_flat[lo..hi]
            } else {
                &[]
            };
            let mut i = 0usize;
            while i < mine.len() {
                let first = asked[mine[i]].first;
                let mut end = first + asked[mine[i]].pieces;
                let mut j = i + 1;
                while j < mine.len() && asked[mine[j]].first <= end {
                    end = end.max(asked[mine[j]].first + asked[mine[j]].pieces);
                    j += 1;
                }
                let group = &mine[i..j];
                i = j;
                let pieces = end - first;
                if u64::from(cur_end) + u64::from(pieces) > u64::from(room) {
                    continue;
                }
                let base = cur_end;
                cur_end += pieces;

                scratch.piece_flags.clear();
                scratch.piece_flags.resize(pieces as usize, if may_honour { 0 } else { FLAG_WHOLE });
                for &g in group {
                    let r = &asked[g];
                    fetch[g].at = base + (r.first - first);
                    fetch[g].compared = true;
                    let bits = if r.picked {
                        FLAG_WHOLE
                    } else if !r.marked {
                        FLAG_DECLARED | FLAG_WHOLE
                    } else {
                        FLAG_DECLARED
                    };
                    let start_p = (r.first - first) as usize;
                    let end_p = start_p + r.pieces as usize;
                    for slot in &mut scratch.piece_flags[start_p..end_p] {
                        *slot |= bits;
                    }
                }

                let shadow = &scratch.copies[copy];
                let flags = &scratch.piece_flags;
                if unsure_slice.is_empty() {
                    let piece_of = |p: usize| -> (u32, u32) {
                        let f = flags[p];
                        let mode = if flown && (f & FLAG_DECLARED) != 0 { 2 } else { 1 };
                        let kind = if (f & FLAG_WHOLE) != 0 { KIND_FULL } else { KIND_HONOURED };
                        (mode, kind)
                    };
                    let mut p = 0usize;
                    let n_pieces = pieces as usize;
                    while p < n_pieces {
                        let mk = piece_of(p);
                        let mut q = p + 1;
                        while q < n_pieces && piece_of(q) == mk {
                            q += 1;
                        }
                        runs.push(CompareRun {
                            shadow: shadow.clone(),
                            first: first + p as u32,
                            pieces: (q - p) as u32,
                            at: base + p as u32,
                            mode: mk.0,
                            kind: mk.1,
                        });
                        p = q;
                    }
                } else {
                    let piece_of = |p: usize| -> (u32, u32) {
                        let f = flags[p];
                        let mode = if flown && (f & FLAG_DECLARED) != 0 { 2 } else { 1 };
                        let kind = if (f & FLAG_WHOLE) != 0 || super::compare_plan::has(unsure_slice, first + p as u32) {
                            KIND_FULL
                        } else {
                            KIND_HONOURED
                        };
                        (mode, kind)
                    };
                    let mut p = 0usize;
                    let n_pieces = pieces as usize;
                    while p < n_pieces {
                        let mk = piece_of(p);
                        let mut q = p + 1;
                        while q < n_pieces && piece_of(q) == mk {
                            q += 1;
                        }
                        runs.push(CompareRun {
                            shadow: shadow.clone(),
                            first: first + p as u32,
                            pieces: (q - p) as u32,
                            at: base + p as u32,
                            mode: mk.0,
                            kind: mk.1,
                        });
                        p = q;
                    }
                }
            }
        }
    }

    fetch.retain(|r| !r.picked || r.compared);

    if any_unsure_global && (!use_piece_join || any_copy_unsure) {
        for run in runs.iter().filter(|r| r.mode == 2) {
            super::compare_plan::sure_again(&run.shadow, std::iter::once((run.first, run.pieces)));
        }
        for r in fetch.iter().filter(|r| rehashed(r)) {
            super::compare_plan::sure_again(&r.shadow, std::iter::once((r.span.first, r.span.pieces)));
        }
    }
    for r in fetch.iter().filter(|r| !r.picked && !r.compared && !rehashed(r) && r.shadow.card_has_before()) {
        let added = r.shadow.unsure.lock().unwrap_or_else(|e| e.into_inner()).add(r.span.first, r.span.pieces);
        UNSURE_ADDED.fetch_add(added, Ordering::Relaxed);
    }

    scratch.copies.clear();
    (fetch, runs, cur_end)
}

/// Pure, testable model of the end-of-`sync` resource state transition plan
/// (`(resource_id, before_state, after_state)`) used to verify every barrier
/// rule across dirty copies, scatter passes, whole-buffer hashes, and
/// `rehash_only` entries without duplicate or missing transitions.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SyncShadowInput {
    buf_id: usize,
    before_id: Option<usize>,
    has_runs: bool,
    has_pairs: bool,
    in_whole: bool,
}

#[cfg(test)]
fn plan_sync_end_transitions(
    dirty: &[SyncShadowInput],
    rehash_only: &[(usize, Option<usize>)],
) -> Vec<(usize, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)> {
    let common = D3D12_RESOURCE_STATE_COMMON;
    let copy_dest = D3D12_RESOURCE_STATE_COPY_DEST;
    let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

    let mut own_end = Vec::with_capacity(dirty.len());
    let mut dirty_hashed = Vec::with_capacity(dirty.len());
    for d in dirty {
        let mut state = d.has_runs.then_some(copy_dest);
        if d.has_pairs {
            state = Some(uav);
        }
        if let Some(_was) = state
            && d.before_id.is_some()
            && (d.has_runs || d.has_pairs)
        {
            state = Some(read);
        }
        own_end.push(state);
        dirty_hashed.push(d.before_id.is_some() && (d.in_whole || d.has_runs || d.has_pairs));
    }

    let mut seen_bufs: Vec<usize> = Vec::new();
    let mut seen_befores: Vec<usize> = Vec::new();
    let mut out = Vec::new();

    for (idx, d) in dirty.iter().enumerate() {
        let final_state = if dirty_hashed[idx] { Some(read) } else { own_end[idx] };
        if let Some(st) = final_state
            && !seen_bufs.contains(&d.buf_id)
        {
            seen_bufs.push(d.buf_id);
            out.push((d.buf_id, st, common));
        }
        if dirty_hashed[idx]
            && let Some(bid) = d.before_id
            && !seen_befores.contains(&bid)
        {
            seen_befores.push(bid);
            out.push((bid, uav, common));
        }
    }
    for &(buf_id, before_id) in rehash_only {
        if before_id.is_none() {
            continue;
        }
        if !seen_bufs.contains(&buf_id) {
            seen_bufs.push(buf_id);
            out.push((buf_id, read, common));
        }
        if let Some(bid) = before_id
            && !seen_befores.contains(&bid)
        {
            seen_befores.push(bid);
            out.push((bid, uav, common));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::shadow::Shadow;

    /// With none of the switches that keep everything.
    fn of(taken: Option<(u64, bool)>) -> Publishing {
        Publishing {
            card_times: false,
            upcheck: false,
            levels: false,
            taken,
        }
    }

    #[test]
    fn only_what_is_a_submissions_own_is_published() {
        // Nothing taken yet, nothing to send up, or bytes of its own.
        assert_eq!(kept(&of(None)), None);
        assert_eq!(kept(&of(Some((0, false)))), None);
        assert_eq!(kept(&of(Some((0, true)))), None);
        assert_eq!(kept(&of(Some((1, true)))), None);
        assert_eq!(kept(&of(Some((64 << 20, true)))), None);
        // Bytes to send up and none of its own: never, however few.
        assert_eq!(kept(&of(Some((1, false)))), Some(Kept::NotOwned));
        assert_eq!(kept(&of(Some((64 << 20, false)))), Some(Kept::NotOwned));
        // A submission with nothing to take has nothing of another's.
        assert_eq!(kept_with(None), None);
    }

    #[test]
    fn nothing_is_published_with_a_switch_that_takes_one_thread_for_both() {
        for taken in [None, Some((0, false)), Some((4096, true)), Some((4096, false))] {
            assert_eq!(kept(&Publishing { card_times: true, ..of(taken) }), Some(Kept::CardTimes));
            assert_eq!(kept(&Publishing { upcheck: true, ..of(taken) }), Some(Kept::Upcheck));
            assert_eq!(kept(&Publishing { levels: true, ..of(taken) }), Some(Kept::Levels));
        }
        // Each is said by its switch.
        for kept in [Kept::CardTimes, Kept::Upcheck, Kept::Levels] {
            assert!(kept.why().contains("(VICTORY_"), "{kept:?}");
        }
    }

    /// The tests below run on a card and hold the submission lock from their
    /// first look at a copy to their last: whatever else the process sends
    /// waits for them, and nothing takes what they made of a copy's changes.
    const LEN: usize = 16 << 20;

    /// The host, for a test on a card. A test that cannot run returns early
    /// and passes: each way out says "not run" (`--nocapture` shows it), and
    /// a test that ran to its end says so ([`ran`]). Passed is not ran.
    fn card() -> Option<&'static Host> {
        let host = host();
        if host.is_none() {
            eprintln!("no host GPU: not run");
        }
        host
    }

    /// Said by a test on a card as its last statement.
    fn ran(test: &str) {
        eprintln!("{test}: ran on a card, to its end");
    }

    /// Title memory of the test's own with its copy, if that copy is in the
    /// card's memory (a card nearly full gives none, nor a setting that
    /// keeps copies of this size in the PC's memory).
    fn carded(resource: usize) -> Option<(usize, Arc<Shadow>)> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const WRITE_WATCH: u32 = 0x20_0000;
        // SAFETY: memory of our own, never freed.
        let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | WRITE_WATCH, PAGE_READWRITE) }.cast::<u8>();
        assert!(!base.is_null());
        // (Pieces are cut at multiples of 64 KiB of title memory.)
        assert_eq!(base as usize % (1 << 16), 0);
        crate::shadow::register(resource, base as u64, LEN as u64);
        let Some(shadow) = crate::shadow::find(base as u64, 64) else {
            eprintln!("the test's title buffer got no copy at all: not run");
            return None;
        };
        if !shadow.carded() {
            eprintln!("the test's title buffer has no copy in the card's memory: not run");
            return None;
        }
        Some((base as usize, shadow))
    }

    /// The CPU side of a copy in the card's memory, to write as a refresh does.
    fn cpu_side(shadow: &Shadow) -> &'static mut [u8] {
        // SAFETY: the mapping of the copy's CPU side, `LEN` bytes, alive as
        // long as the process; only the test writes this copy, under the
        // submission lock.
        unsafe { std::slice::from_raw_parts_mut(shadow.card_data().cast_mut(), LEN) }
    }

    /// Under the submission lock: waits until the card has run everything
    /// given to the queue so far.
    fn card_ran(host: &Host, submitted: &mut u64) {
        // (As whoever signals the host's fence: behind what was published.)
        wait_sent();
        *submitted += 1;
        // SAFETY: the host's fence and event, under its lock.
        unsafe {
            host.queue.Signal(&host.fence, *submitted).unwrap();
            wait_host_fence(&host.fence, *submitted, host.event, "a test of the sender").unwrap();
        }
    }

    /// Under the submission lock: `n` bytes of the copy's card side from
    /// offset `at`, as the card holds them behind what it was given.
    fn card_holds(host: &Host, submitted: &mut u64, shadow: &Shadow, at: usize, n: usize) -> Vec<u8> {
        let (out, data) = host.shared_buffer(n as u64).expect("a buffer to read into");
        let (allocator, list) = host.make_prelude().expect("a list");
        // SAFETY: a closed list of our own opened anew; live buffers, the
        // range inside both.
        unsafe {
            list.Reset(&allocator, None).unwrap();
            list.CopyBufferRegion(&out, 0, &shadow.buffer, at as u64, n as u64);
            list.Close().unwrap();
            host.queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        }
        card_ran(host, submitted);
        // SAFETY: the mapping of `n` bytes; the copy into it has run.
        unsafe { std::slice::from_raw_parts(data, n) }.to_vec()
    }

    /// The stale-bytes case itself. A submission's changed bytes of a copy
    /// are taken; the copy's CPU side is written again, as the next
    /// submission's refresh writes it; then what was taken is recorded and
    /// sent, as [`sender`] does it later. The card holds the bytes that were
    /// taken. Sent without memory of its own, the same submission gives the
    /// card the later bytes: that one is kept from the sender ([`kept`]).
    #[test]
    fn the_card_gets_the_bytes_that_were_taken() {
        let Some(host) = card() else {
            return;
        };
        let Some((_, shadow)) = carded(0x5e4d_0001) else {
            return;
        };
        let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // A run that goes up as a copy, and whole words that go up as pairs.
        const RUN: (usize, usize) = (3 << 16, (3 << 16) + 8192);
        const WORDS: (usize, usize) = ((5 << 16) + 64, (5 << 16) + 128);
        for (own, round) in [(true, 1u8), (false, 2)] {
            let (first, later) = (16 * round + 1, 16 * round + 2);
            for (from, to) in [RUN, WORDS] {
                cpu_side(&shadow)[from..to].fill(first);
                shadow.resend(from, to);
            }
            let mut take = host.card_take(&[], &crate::picked::Ranges::default(), None).expect("the copy's changed bytes");
            let mine = take.dirty.iter().find(|(copy, _)| Arc::ptr_eq(copy, &shadow)).expect("taken");
            assert_eq!(mine.1, [RUN, WORDS]);
            assert!(take.own.is_some(), "the bytes are taken into memory of the submission's own");
            if !own {
                // As if there had been no memory for them.
                send::give_back(take.own.take().expect("memory").memory());
            }
            assert_eq!(kept(&of(Some(taken(&take)))), (!own).then_some(Kept::NotOwned));
            // The next submission's refresh writes the same bytes.
            for (from, to) in [RUN, WORDS] {
                cpu_side(&shadow)[from..to].fill(later);
            }
            let plan = host.card_record(take, None, false).expect("a plan");
            let wanted = if own { first } else { later };
            for (from, to) in [RUN, WORDS] {
                let held = card_holds(host, &mut submitted, &shadow, from, to - from);
                assert!(held.iter().all(|&byte| byte == wanted), "offsets {from:#x}..{to:#x}, own {own}: {:?}", &held[..8]);
            }
            host.card_done(plan);
        }
        ran("the_card_gets_the_bytes_that_were_taken");
    }

    /// `VICTORY_SEND_CHUNKS`: a run longer than a chunk is cut at its end,
    /// and pairs and runs in other chunks get there all the same.
    #[test]
    fn the_card_gets_the_bytes_sent_in_chunks() {
        let Some(host) = card() else {
            return;
        };
        let Some((_, shadow)) = carded(0x5e4d_0005) else {
            return;
        };
        let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // Chunks of 4 KiB on this thread: the run takes three, the pairs
        // another.
        const RUN: (usize, usize) = ((3 << 16) + 16, (3 << 16) + 8192 + 400);
        const WORDS: (usize, usize) = ((5 << 16) + 64, (5 << 16) + 128);
        send::TEST_CHUNK.set(4096);
        for (from, to) in [RUN, WORDS] {
            cpu_side(&shadow)[from..to].fill(0x3c);
            shadow.resend(from, to);
        }
        let take = host.card_take(&[], &crate::picked::Ranges::default(), None).expect("the copy's changed bytes");
        send::TEST_CHUNK.set(0);
        let chunks = take.own.as_ref().expect("memory of the submission's own").chunks();
        assert!(chunks >= 3, "{chunks} chunks");
        let plan = host.card_record(take, None, false).expect("a plan");
        for (from, to) in [RUN, WORDS] {
            let held = card_holds(host, &mut submitted, &shadow, from, to - from);
            assert!(held.iter().all(|&byte| byte == 0x3c), "offsets {from:#x}..{to:#x}: {:?}", &held[..8]);
        }
        host.card_done(plan);
        ran("the_card_gets_the_bytes_sent_in_chunks");
    }

    /// The buffer of a copy's hashes becomes the copy's apart from any
    /// record ([`hashes_apart`]): the take of the first submission that
    /// declares a copy stands while the card's work is held, as a record
    /// holds it from its first ask about the copy to its last.
    #[test]
    fn a_copys_hashes_become_its_own_apart_from_a_record() {
        use std::sync::atomic::AtomicBool;
        let Some(host) = card() else {
            return;
        };
        let Some((start, shadow)) = carded(0x5e4d_0004) else {
            return;
        };
        let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!shadow.card_has_before(), "a copy no submission declared has no hashes yet");
        cpu_side(&shadow)[..8192].fill(7);
        shadow.resend(0, 8192);
        let declared: Vec<Declared> = vec![(shadow.clone(), vec![DeclRange::unmarked(start, start + 4096)])];
        let (held, let_go) = (AtomicBool::new(false), AtomicBool::new(false));
        let take = std::thread::scope(|scope| {
            // As a record under way on another thread: the card's work held.
            scope.spawn(|| {
                let record = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
                held.store(true, Ordering::Release);
                std::thread::sleep(Duration::from_millis(100));
                // (Before the lock is let go: seen by whoever gets it next.)
                let_go.store(true, Ordering::Release);
                drop(record);
            });
            while !held.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            let take = host.card_take(&declared, &crate::picked::Ranges::default(), None).expect("taken");
            assert!(let_go.load(Ordering::Acquire), "the buffer of a copy's hashes became the copy's while a record held the card's work");
            take
        });
        assert!(shadow.card_has_before());
        assert!(take.whole.iter().any(|copy| Arc::ptr_eq(copy, &shadow)), "hashed whole the first time");
        let plan = host.card_record(take, None, false).expect("a plan");
        card_ran(host, &mut submitted);
        host.card_done(plan);
        // A copy that has the buffer: nothing is made for it, and no lock
        // asked for.
        let asked = std::cell::Cell::new(false);
        assert!(!shadow.card_make_before(|| asked.set(true), |_| None));
        assert!(!asked.get());
        ran("a_copys_hashes_become_its_own_apart_from_a_record");
    }

    /// What a plan says: its ranges with their places in the compare's
    /// results, whether it compares, the lists it recorded, and which of
    /// `ours` it keeps alive as brought up to date or hashed again.
    #[allow(clippy::type_complexity)]
    fn shape(plan: &CardPlan, ours: &[&Arc<Shadow>]) -> (Vec<(usize, (usize, usize), crate::shadow::CardSpan, u32, bool, bool)>, bool, Vec<bool>, Vec<usize>) {
        fn address(copy: &Arc<Shadow>) -> usize {
            Arc::as_ptr(copy) as usize
        }
        (
            plan.ranges.iter().map(|r| (address(&r.shadow), r.declared, r.span, r.at, r.compared, r.picked)).collect(),
            plan.check.is_some(),
            plan.lists.iter().map(|list| list.0).collect(),
            plan._synced.iter().map(address).filter(|copy| ours.iter().any(|&one| address(one) == *copy)).collect(),
        )
    }

    /// Taking, then recording later, plans what the one call plans, for a
    /// submission with declared ranges, changed bytes, a range that is only
    /// looked at and pieces to hash again; and what the next submission
    /// brings between the two stays the next one's.
    #[test]
    fn taking_then_recording_plans_as_the_one_call_does() {
        let Some(host) = card() else {
            return;
        };
        let (Some((start, written)), Some((other, looked))) = (carded(0x5e4d_0002), carded(0x5e4d_0003)) else {
            return;
        };
        let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let ours = [&written, &looked];
        // Declared: two ranges that overlap, and one apart.
        let declared: Vec<Declared> = vec![(
            written.clone(),
            vec![
                DeclRange::unmarked(start + (1 << 16) + 100, start + (3 << 16)),
                DeclRange::unmarked(start + (2 << 16), start + (4 << 16) + 7),
                DeclRange::unmarked(start + (9 << 16), start + (9 << 16) + 512),
            ],
        )];
        let picked = crate::picked::Ranges {
            written: Vec::new(),
            looked: vec![(looked.clone(), other + (6 << 16), 3 << 16)],
        };
        const CHANGED: [(usize, usize); 2] = [((1 << 16) + 100, (1 << 16) + 5000), (20 << 16, (20 << 16) + 96)];
        const ELSEWHERE: (usize, usize) = (7 << 16, (7 << 16) + 4096);
        const SAME: (usize, usize) = (12 << 16, 14 << 16);
        let again = [(12 << 16, 13 << 16), (13 << 16, 14 << 16)];
        // What a submission's preparing leaves: changed bytes of both
        // copies, and pieces that were fetched the same as the CPU's side.
        let bring = |value: u8| {
            for (from, to) in CHANGED {
                cpu_side(&written)[from..to].fill(value);
                written.resend(from, to);
            }
            cpu_side(&looked)[ELSEWHERE.0..ELSEWHERE.1].fill(value);
            looked.resend(ELSEWHERE.0, ELSEWHERE.1);
            let same = cpu_side(&written)[SAME.0..SAME.1].to_vec();
            assert_eq!(written.card_merge(SAME.0, &same, &mut Vec::new()), 0);
        };
        fn of_ours<R: std::ops::Deref<Target = [(usize, usize)]>>(
            all: &[(Arc<Shadow>, R)],
            copy: &Arc<Shadow>,
        ) -> Option<Vec<(usize, usize)>> {
            all.iter().find(|(c, _)| Arc::ptr_eq(c, copy)).map(|(_, ranges)| ranges.to_vec())
        }
        // Once before, so that the copies have the buffers of their hashes
        // (the first submission that declares a copy hashes it whole).
        bring(1);
        let first = host.card_take(&declared, &picked, None).expect("taken");
        assert_eq!(first.whole.len(), 2, "both copies are hashed whole the first time");
        // (With `VICTORY_COMPARE_SAME_REHASH=0` nothing is hashed again.)
        let again = of_ours(&first.rehash_only, &written).map(|_| again.to_vec());
        let first = host.card_record(first, None, false).expect("a plan");
        card_ran(host, &mut submitted);
        host.card_done(first);
        // The one call.
        bring(2);
        let one = host.card_before(&declared, &picked, false).expect("a plan");
        let as_one = shape(&one, &ours);
        card_ran(host, &mut submitted);
        host.card_done(one);
        assert_eq!(as_one.0.len(), 3, "two declared spans and the one looked at: {:?}", as_one.0);
        assert!(as_one.1, "it compares");
        // Taken, then the next submission is prepared, then recorded.
        bring(3);
        let take = host.card_take(&declared, &picked, None).expect("taken");
        assert_eq!(of_ours(&take.dirty, &written).as_deref(), Some(&CHANGED[..]));
        assert_eq!(of_ours(&take.dirty, &looked).as_deref(), Some(&[ELSEWHERE][..]));
        assert_eq!(of_ours(&take.rehash_only, &written), again);
        assert!(take.whole.is_empty());
        bring(4);
        let then = host.card_record(take, None, false).expect("a plan");
        assert_eq!(shape(&then, &ours), as_one);
        // What came between is the next submission's to take.
        let next = host.card_take(&[], &crate::picked::Ranges::default(), None).expect("the next one's");
        assert_eq!(of_ours(&next.dirty, &written).as_deref(), Some(&CHANGED[..]));
        assert_eq!(of_ours(&next.dirty, &looked).as_deref(), Some(&[ELSEWHERE][..]));
        assert_eq!(of_ours(&next.rehash_only, &written), again);
        let last = host.card_record(next, None, false).expect("a plan");
        card_ran(host, &mut submitted);
        host.card_done(then);
        host.card_done(last);
        ran("taking_then_recording_plans_as_the_one_call_does");
    }

    #[test]
    fn sender_fast_unset_is_off() {
        if std::env::var_os("VICTORY_SENDER_FAST").is_none() {
            assert!(!sender_fast(), "VICTORY_SENDER_FAST must default strictly OFF when unset");
        }
    }

    #[test]
    fn sender_fast_copy_coalescer_merges_and_respects_boundaries() {
        // Contiguous same-buffer runs merge; different src buffers, dst gaps,
        // src gaps (alignment padding), overlaps, and out-of-order runs stay split.
        let input = [
            (0usize, 0u64, 100u64, 64u64),
            (0, 64, 164, 128),        // contiguous with prev -> merges to (0, 0, 100, 192)
            (0, 192, 292, 0),         // zero-length -> ignored
            (0, 192, 292, 32),        // contiguous -> merges to (0, 0, 100, 224)
            (1, 224, 324, 64),        // different src buffer (chunk boundary!) -> split
            (1, 288, 400, 64),        // src gap (388 != 400) -> split
            (1, 360, 464, 64),        // dst gap (352 != 360) -> split
            (1, 360, 464, 64),        // overlapping same dst -> split, order preserved
            (1, 100, 528, 32),        // out-of-order dst -> split, order preserved
        ];
        let mut out = Vec::new();
        let n = send::Own::coalesce_copy_runs(input.into_iter(), |b, d, s, l| out.push((b, d, s, l)));
        assert_eq!(n, 6);
        assert_eq!(
            out,
            vec![
                (0, 0, 100, 224),
                (1, 224, 324, 64),
                (1, 288, 400, 64),
                (1, 360, 464, 64),
                (1, 360, 464, 64),
                (1, 100, 528, 32),
            ]
        );

        // Randomized byte-exact equivalence fuzz (including overlaps & out-of-order).
        let src0: Vec<u8> = (0..4096).map(|i| (i * 31 + 7) as u8).collect();
        let src1: Vec<u8> = (0..4096).map(|i| (i * 17 + 131) as u8).collect();
        let srcs = [&src0, &src1];
        let mut seed = 0x5E4D_FA57u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        for _ in 0..50 {
            let mut ops = Vec::new();
            let mut dst_off = 0usize;
            let mut src_off = 0usize;
            let mut buf = 0usize;
            for _ in 0..80 {
                let kind = next() % 5;
                let len = (next() % 96) + 1;
                match kind {
                    0 | 1 => {} // contiguous
                    2 => buf ^= 1,
                    3 => src_off = (src_off + 16) % 3800,
                    _ => {
                        dst_off = next() % 3800;
                        src_off = next() % 3800;
                    }
                }
                if dst_off + len > 4096 || src_off + len > 4096 {
                    dst_off = 0;
                    src_off = 0;
                }
                ops.push((buf, dst_off as u64, src_off as u64, len as u64));
                dst_off += len;
                src_off += len;
            }
            let mut dst_ref = vec![0xAAu8; 4096];
            for &(b, d, s, l) in &ops {
                dst_ref[d as usize..(d + l) as usize].copy_from_slice(&srcs[b][s as usize..(s + l) as usize]);
            }
            let mut dst_fast = vec![0xAAu8; 4096];
            send::Own::coalesce_copy_runs(ops.iter().copied(), |b, d, s, l| {
                dst_fast[d as usize..(d + l) as usize].copy_from_slice(&srcs[b][s as usize..(s + l) as usize]);
            });
            assert_eq!(dst_fast, dst_ref);
        }
    }

    #[test]
    fn sender_fast_sync_end_barriers_all_states_and_dedup() {
        let common = D3D12_RESOURCE_STATE_COMMON;
        let copy_dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

        let dirty = vec![
            // Untouched shadow: zero barriers.
            SyncShadowInput { buf_id: 1, before_id: None, has_runs: false, has_pairs: false, in_whole: false },
            // Runs only, no before: COPY_DEST -> COMMON.
            SyncShadowInput { buf_id: 2, before_id: None, has_runs: true, has_pairs: false, in_whole: false },
            // Pairs only, no before: UAV -> COMMON.
            SyncShadowInput { buf_id: 3, before_id: None, has_runs: false, has_pairs: true, in_whole: false },
            // Runs + pairs, no before: UAV -> COMMON (first barrier moved COPY_DEST -> UAV).
            SyncShadowInput { buf_id: 4, before_id: None, has_runs: true, has_pairs: true, in_whole: false },
            // Runs + before: SRV -> COMMON + before UAV -> COMMON.
            SyncShadowInput { buf_id: 5, before_id: Some(105), has_runs: true, has_pairs: false, in_whole: false },
            // Pairs + before: SRV -> COMMON + before UAV -> COMMON.
            SyncShadowInput { buf_id: 6, before_id: Some(106), has_runs: false, has_pairs: true, in_whole: false },
            // Whole-only (no runs, no pairs) + before: SRV -> COMMON + before UAV -> COMMON.
            SyncShadowInput { buf_id: 7, before_id: Some(107), has_runs: false, has_pairs: false, in_whole: true },
            // Empty dirty entry with before, not in whole, will be touched by rehash_only below.
            SyncShadowInput { buf_id: 8, before_id: Some(108), has_runs: false, has_pairs: false, in_whole: false },
        ];
        // Overlap: buf 5 is in both dirty and rehash_only (must NOT duplicate);
        // buf 8 was untouched in dirty and hashed in rehash_only;
        // buf 9 is in rehash_only alone; buf 10 has no before (ignored).
        let rehash_only = vec![(5, Some(105)), (8, Some(108)), (9, Some(109)), (10, None)];

        let got = plan_sync_end_transitions(&dirty, &rehash_only);
        assert_eq!(
            got,
            vec![
                (2, copy_dest, common),
                (3, uav, common),
                (4, uav, common),
                (5, read, common),
                (105, uav, common),
                (6, read, common),
                (106, uav, common),
                (7, read, common),
                (107, uav, common),
                (8, read, common),
                (108, uav, common),
                (9, read, common),
                (109, uav, common),
            ]
        );
        // Ensure zero duplicate resource IDs in a single batched barrier slice.
        let mut ids: Vec<usize> = got.iter().map(|t| t.0).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), got.len(), "duplicate resource transition in end_barriers");
    }

    #[test]
    fn sender_fast_exec_batch_partitioning() {
        let simulate = |total: usize, firsts: &[usize], parts: &[usize], has_sync: bool| -> Vec<Vec<i32>> {
            let mut batches = Vec::new();
            if has_sync {
                let first_to = first_exec_cut(total, firsts, parts);
                let mut b0 = vec![-1i32]; // -1 = sync list
                b0.extend((0..first_to).map(|i| i as i32));
                batches.push(b0);
                let mut from = first_to;
                for to in remaining_exec_cuts(total, firsts, parts, first_to) {
                    if to > from {
                        batches.push((from..to).map(|i| i as i32).collect());
                        from = to;
                    }
                }
            } else {
                let mut from = 0usize;
                for to in parts.iter().filter_map(|&n| firsts.get(n).copied()).chain(std::iter::once(total)) {
                    let to = to.min(total);
                    if to > from {
                        batches.push((from..to).map(|i| i as i32).collect());
                        from = to;
                    }
                }
            }
            batches
        };

        // Empty lists with sync -> single [sync] call.
        assert_eq!(simulate(0, &[], &[], true), vec![vec![-1]]);
        assert_eq!(simulate(0, &[], &[], false), Vec::<Vec<i32>>::new());
        // Single part with sync -> merged into 1 call [sync, 0, 1, 2].
        assert_eq!(simulate(3, &[0, 1, 2], &[], true), vec![vec![-1, 0, 1, 2]]);
        // Two parts -> Part 0 merges sync, Part 1 stays separate (D3D12 decay boundary preserved!).
        assert_eq!(
            simulate(5, &[0, 1, 2, 3], &[2], true),
            vec![vec![-1, 0, 1], vec![2, 3, 4]]
        );
        // Three parts -> 3 calls instead of 4.
        assert_eq!(
            simulate(6, &[0, 1, 2, 4, 5], &[1, 3], true),
            vec![vec![-1, 0], vec![1, 2, 3], vec![4, 5]]
        );
        // Out-of-bounds part index ignored safely.
        assert_eq!(simulate(3, &[0, 1], &[9], true), vec![vec![-1, 0, 1, 2]]);
        // Degenerate cut at 0: sync alone, then 0..3.
        assert_eq!(simulate(3, &[0, 2], &[0], true), vec![vec![-1], vec![0, 1, 2]]);
        // Without sync: exact part cuts preserved.
        assert_eq!(
            simulate(5, &[0, 1, 2, 3], &[2], false),
            vec![vec![0, 1], vec![2, 3, 4]]
        );
    }

    #[test]
    fn sender_fast_gallop_piece_runs_fuzz() {
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        let mut out = Vec::new();
        for case in 0..200 {
            let start = match case % 4 {
                0 => 0x1_0000_0000usize,
                1 => 0x1_0000_0000usize + 0x3740, // non-zero skew
                2 => 0x1_0000_0000usize + 0xFFF0, // near 64 KiB boundary
                _ => 0x2_0000_0000usize + (next() % 65536),
            };
            let len = match case % 5 {
                0 => 0,
                1 => 4096,
                2 => 1 << 20,
                _ => (1 << 20) + (next() % (8 << 20)),
            };
            let mut ranges = Vec::new();
            let mut at = 0usize;
            let count = if case == 0 { 0 } else { (next() % 600) + 1 };
            for _ in 0..count {
                let gap = match next() % 6 {
                    0..=3 => ((next() % 16) + 1) * 4,       // dense inside one 64 KiB piece
                    4 => (next() % 4096) + 4,               // medium gap
                    _ => (next() % 262_144) + 65536,        // multi-piece gap
                };
                at += gap;
                let span = match next() % 10 {
                    0..=7 => ((next() % 16) + 1) * 4,       // short scatter-sized range
                    8 => (next() % 8192) + 256,             // medium range
                    _ => (next() % 200_000) + 65536,        // multi-piece range
                };
                if len > 0 && at >= len + 1024 {
                    break;
                }
                ranges.push((at, at + span));
                at += span;
            }
            let expected = crate::shadow::card_runs_sorted_raw(start, len, &ranges);
            card_runs_gallop_into(start, len, &ranges, &mut out);
            assert_eq!(out, expected, "gallop mismatch on case {case} (start={start:#x}, len={len:#x}, n={})", ranges.len());

            // Also test unsorted `join_piece_runs_in_place` against `shadow::joined_piece_runs`.
            let mut unsorted: Vec<crate::shadow::CardSpan> = expected.iter().rev().copied().collect();
            let ref_joined = crate::shadow::joined_piece_runs(unsorted.clone());
            join_piece_runs_in_place(&mut unsorted);
            assert_eq!(unsorted, ref_joined, "join_piece_runs_in_place mismatch on case {case}");
        }
    }

    #[test]
    fn sender_fast_card_plan_differential_fuzz() {
        let Some(host) = card() else {
            return;
        };
        let (Some((b0, s0)), Some((b1, s1)), Some((b2, s2))) =
            (carded(0x5e4d_0101), carded(0x5e4d_0102), carded(0x5e4d_0103))
        else {
            return;
        };
        let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // Give s0 and s1 their `before` hash buffers; leave s2 without `before` (tests twin=false!).
        let init_decl: Vec<Declared> = vec![
            (s0.clone(), vec![DeclRange::unmarked(b0, b0 + 4096)]),
            (s1.clone(), vec![DeclRange::unmarked(b1, b1 + 4096)]),
        ];
        if let Some(take) = host.card_take(&init_decl, &crate::picked::Ranges::default(), None)
            && let Some(plan) = host.card_record(take, None, false)
        {
            card_ran(host, &mut submitted);
            host.card_done(plan);
        }
        assert!(s0.card_has_before() && s1.card_has_before() && !s2.card_has_before());

        let shadows = [(b0, s0.clone()), (b1, s1.clone()), (b2, s2.clone())];
        let mut seed = 0xCAFE_F00D_1234u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        let mut scratch = SenderScratch::default();

        for iter in 0..80 {
            let mut declared: Vec<Declared> = Vec::new();
            let mut looked: Vec<crate::picked::Range> = Vec::new();
            for &(base, ref sh) in &shadows {
                if next() % 4 == 0 {
                    continue;
                }
                let n_ranges = (next() % 10) + 1;
                let mut rs = Vec::with_capacity(n_ranges);
                for _ in 0..n_ranges {
                    let off = (next() % 120) * 4096 + (next() % 2048);
                    let sz = ((next() % 24) + 1) * 4096;
                    let from = base + off;
                    let to = (from + sz).min(base + LEN);
                    if from < to {
                        rs.push(DeclRange {
                            from,
                            to,
                            marked: next() % 2 == 0,
                        });
                    }
                }
                if !rs.is_empty() {
                    declared.push((sh.clone(), rs));
                }
            }
            if next() % 2 == 0 {
                let (base, ref sh) = shadows[next() % 2];
                let off = (next() % 100) * 65536;
                let sz = ((next() % 4) + 1) * 65536;
                looked.push((sh.clone(), base + off, sz.min(LEN - off)));
            }

            let at = (next() % 32) as u32;
            let room = if iter % 7 == 0 { at + 8 } else { at + 4096 }; // test room overflow too!
            let flown = iter % 2 == 0;
            let honour = (iter / 2) % 2 == 0;
            let rehashed = |r: &CardRange| flown && !r.compared && !r.picked && (iter % 3 == 0) && r.shadow.card_has_before();

            // Save & restore `unsure` around reference vs fast run so both see identical input state.
            let saved_unsure: Vec<Vec<(u32, u32)>> = shadows
                .iter()
                .map(|(_, s)| s.unsure.lock().unwrap_or_else(|e| e.into_inner()).runs.clone())
                .collect();
            let saved_added = crate::write_marks::UNSURE_ADDED.load(Ordering::Relaxed);
            let saved_compared = crate::write_marks::UNSURE_COMPARED.load(Ordering::Relaxed);

            // 1. Compare against `super::compare_plan::card_plan` (using runtime `piece_join()`).
            let (ref_ranges, ref_runs, ref_end) =
                super::compare_plan::card_plan(&declared, &looked, at, room, flown, honour, rehashed);
            let ref_unsure_after: Vec<Vec<(u32, u32)>> = shadows
                .iter()
                .map(|(_, s)| s.unsure.lock().unwrap_or_else(|e| e.into_inner()).runs.clone())
                .collect();

            // Restore input state before running `card_plan_fast`.
            for ((_, s), prev) in shadows.iter().zip(&saved_unsure) {
                s.unsure.lock().unwrap_or_else(|e| e.into_inner()).runs = prev.clone();
            }
            crate::write_marks::UNSURE_ADDED.store(saved_added, Ordering::Relaxed);
            crate::write_marks::UNSURE_COMPARED.store(saved_compared, Ordering::Relaxed);

            let (fast_ranges, fast_runs, fast_end) =
                card_plan_fast(&declared, &looked, at, room, flown, honour, rehashed, &mut scratch);
            let fast_unsure_after: Vec<Vec<(u32, u32)>> = shadows
                .iter()
                .map(|(_, s)| s.unsure.lock().unwrap_or_else(|e| e.into_inner()).runs.clone())
                .collect();

            assert_eq!(fast_end, ref_end, "end mismatch iter {iter}");
            assert_eq!(fast_ranges.len(), ref_ranges.len(), "ranges len mismatch iter {iter}");
            for (f, r) in fast_ranges.iter().zip(&ref_ranges) {
                assert!(Arc::ptr_eq(&f.shadow, &r.shadow));
                assert_eq!((f.declared, f.span, f.at, f.compared, f.picked), (r.declared, r.span, r.at, r.compared, r.picked));
            }
            assert_eq!(fast_runs.len(), ref_runs.len(), "runs len mismatch iter {iter}");
            for (f, r) in fast_runs.iter().zip(&ref_runs) {
                assert!(Arc::ptr_eq(&f.shadow, &r.shadow));
                assert_eq!((f.first, f.pieces, f.at, f.mode, f.kind), (r.first, r.pieces, r.at, r.mode, r.kind));
            }
            assert_eq!(fast_unsure_after, ref_unsure_after, "unsure state mismatch iter {iter}");

            // 2. Also verify `use_piece_join = true` explicitly against `compare_plan::plan()`
            //    (the mode active in-game whenever `VICTORY_WRITE_MARKS=1`).
            for ((_, s), prev) in shadows.iter().zip(&saved_unsure) {
                s.unsure.lock().unwrap_or_else(|e| e.into_inner()).runs = prev.clone();
            }
            crate::write_marks::UNSURE_ADDED.store(saved_added, Ordering::Relaxed);
            crate::write_marks::UNSURE_COMPARED.store(saved_compared, Ordering::Relaxed);

            let (pj_ranges, pj_runs, pj_end) =
                card_plan_fast_with_join(&declared, &looked, at, room, flown, honour, true, rehashed, &mut scratch);
            // Build reference via `compare_plan::plan()`.
            let mut copies: Vec<Arc<Shadow>> = Vec::new();
            let mut places: ByCopy<usize> = Default::default();
            let mut asked_ref = Vec::new();
            let mut fetch_ref = Vec::new();
            for (sh, rs) in &declared {
                let spans = super::compare_plan::joined_spans(rs);
                let twin = sh.card_has_before();
                let c = *places.entry(Arc::as_ptr(sh) as usize).or_insert_with(|| {
                    copies.push(sh.clone());
                    copies.len() - 1
                });
                for r in spans {
                    if let Some(span) = sh.card_span(r.from, r.to) {
                        asked_ref.push(super::compare_plan::PlanRange {
                            copy: c,
                            first: span.first,
                            pieces: span.pieces,
                            picked: false,
                            marked: r.marked,
                            twin,
                        });
                        fetch_ref.push((sh.clone(), (r.from, r.to), span, false));
                    }
                }
            }
            for (sh, from, len) in &looked {
                if let Some(span) = sh.card_span(*from, from + len)
                    && sh.card_has_before()
                {
                    let c = *places.entry(Arc::as_ptr(sh) as usize).or_insert_with(|| {
                        copies.push(sh.clone());
                        copies.len() - 1
                    });
                    asked_ref.push(super::compare_plan::PlanRange {
                        copy: c,
                        first: span.first,
                        pieces: span.pieces,
                        picked: true,
                        marked: false,
                        twin: true,
                    });
                    fetch_ref.push((sh.clone(), (*from, from + len), span, true));
                }
            }
            let planned_ref = super::compare_plan::plan(
                &asked_ref,
                at,
                room,
                flown,
                |c| honour && copies[c].mark_base().is_some(),
                |c, p| {
                    let prev = shadows.iter().position(|(_, s)| Arc::ptr_eq(s, &copies[c])).map(|i| &saved_unsure[i]);
                    prev.is_some_and(|runs| super::compare_plan::has(runs, p))
                },
            );
            assert_eq!(pj_end, planned_ref.end, "piece_join end mismatch iter {iter}");
            assert_eq!(pj_runs.len(), planned_ref.runs.len(), "piece_join runs len mismatch iter {iter}");
            for (got, want) in pj_runs.iter().zip(&planned_ref.runs) {
                assert!(Arc::ptr_eq(&got.shadow, &copies[want.copy]));
                assert_eq!((got.first, got.pieces, got.at, got.mode, got.kind), (want.first, want.pieces, want.at, want.mode, want.kind));
            }
            let kept_ref: Vec<_> = fetch_ref
                .iter()
                .zip(&planned_ref.ranges)
                .filter(|((_, _, _, picked), (_, cmp))| !*picked || *cmp)
                .collect();
            assert_eq!(pj_ranges.len(), kept_ref.len(), "piece_join ranges len mismatch iter {iter}");
            for (got, ((sh, decl, span, picked), (rat, rcmp))) in pj_ranges.iter().zip(kept_ref) {
                assert!(Arc::ptr_eq(&got.shadow, sh));
                assert_eq!((got.declared, got.span, got.at, got.compared, got.picked), (*decl, *span, *rat, *rcmp, *picked));
            }
        }
        // Leave shadows clean of test unsure state.
        for (_, s) in &shadows {
            s.unsure.lock().unwrap_or_else(|e| e.into_inner()).runs.clear();
        }
        ran("sender_fast_card_plan_differential_fuzz");
    }

    #[test]
    fn sender_fast_card_record_gpu_equivalence_and_merged_sync() {
        let Some(host) = card() else {
            return;
        };
        let (Some((start, written)), Some((other, looked))) = (carded(0x5e4d_0201), carded(0x5e4d_0202)) else {
            return;
        };
        let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let ours = [&written, &looked];
        let declared: Vec<Declared> = vec![(
            written.clone(),
            vec![
                DeclRange::unmarked(start + (1 << 16) + 100, start + (3 << 16)),
                DeclRange::unmarked(start + (2 << 16), start + (4 << 16) + 7),
                DeclRange::unmarked(start + (9 << 16), start + (9 << 16) + 512),
            ],
        )];
        let picked = crate::picked::Ranges {
            written: Vec::new(),
            looked: vec![(looked.clone(), other + (6 << 16), 3 << 16)],
        };
        const RUN: (usize, usize) = ((1 << 16) + 100, (1 << 16) + 5000);
        const WORDS: (usize, usize) = ((20 << 16) + 64, (20 << 16) + 160);
        const ELSEWHERE: (usize, usize) = (7 << 16, (7 << 16) + 4096);
        let bring = |value: u8| {
            for (from, to) in [RUN, WORDS] {
                cpu_side(&written)[from..to].fill(value);
                written.resend(from, to);
            }
            cpu_side(&looked)[ELSEWHERE.0..ELSEWHERE.1].fill(value);
            looked.resend(ELSEWHERE.0, ELSEWHERE.1);
        };
        let mut scratch = SenderScratch::default();

        // Round 1 (first-time `whole` hash) via `card_record_fast` + merged `[sync, check]`.
        bring(0x21);
        let first_take = host.card_take(&declared, &picked, None).expect("taken");
        assert_eq!(first_take.whole.len(), 2);
        let (first_plan, first_sync) = host.card_record_fast(first_take, false, *submitted + 1, true, &mut scratch, &|_, _| {});
        let first_plan = first_plan.expect("plan");
        let first_sync = first_sync.expect("merged sync list");
        let first_check = first_plan.check.clone().expect("check list");
        // Execute `[sync, check]` in ONE single ExecuteCommandLists call!
        unsafe {
            host.queue.ExecuteCommandLists(&[Some(first_sync), Some(first_check)]);
        }
        card_ran(host, &mut submitted);
        for (from, to) in [RUN, WORDS] {
            let held = card_holds(host, &mut submitted, &written, from, to - from);
            assert!(held.iter().all(|&b| b == 0x21), "round 1 written mismatch at {from:#x}..{to:#x}");
        }
        let held_looked = card_holds(host, &mut submitted, &looked, ELSEWHERE.0, ELSEWHERE.1 - ELSEWHERE.0);
        assert!(held_looked.iter().all(|&b| b == 0x21), "round 1 looked mismatch");
        host.card_done(first_plan);
        scratch.clear_deferred_and_trim();

        // Round 2: Reference legacy `card_record` shape.
        bring(0x42);
        let ref_take = host.card_take(&declared, &picked, None).expect("taken");
        let ref_plan = host.card_record(ref_take, None, false).expect("ref plan");
        let ref_shape = shape(&ref_plan, &ours);
        if let Some(chk) = ref_plan.check.clone() {
            unsafe { host.queue.ExecuteCommandLists(&[Some(chk)]) };
        }
        card_ran(host, &mut submitted);
        host.card_done(ref_plan);

        // Round 3: `card_record_fast` with merged `[sync, title_copy_write, check]` in ONE
        // `ExecuteCommandLists` call, verifying:
        //   (a) shape matches legacy bit-for-bit;
        //   (b) uploaded bytes arrive intact before title work;
        //   (c) title GPU write to piece 9 (`9 << 16`) is flagged (`flag == 1`) in `differs`,
        //       while unmodified declared pieces (`1..=4`) report `flag == 0`!
        bring(0x63);
        let fast_take = host.card_take(&declared, &picked, None).expect("taken");
        let (fast_plan, fast_sync) = host.card_record_fast(fast_take, true, *submitted + 1, true, &mut scratch, &|_, _| {});
        let fast_plan = fast_plan.expect("fast plan");
        let fast_sync = fast_sync.expect("merged sync");
        let fast_check = fast_plan.check.clone().expect("check");
        assert_eq!(shape(&fast_plan, &ours), ref_shape, "CardPlan shape diverged from legacy");

        // Record a simulated title command list writing 64 bytes to `written` at `9 << 16`.
        let (patch_src, patch_ptr) = host.upload_buffer(64).expect("patch upload");
        unsafe { std::slice::from_raw_parts_mut(patch_ptr, 64).fill(0x99) };
        let (t_alloc, t_list) = host.make_prelude().expect("title list");
        let title_cmd: ID3D12CommandList = unsafe {
            t_list.Reset(&t_alloc, None).unwrap();
            t_list.CopyBufferRegion(&written.buffer, (9 << 16) as u64, &patch_src, 0, 64);
            t_list.ResourceBarrier(&[transition(
                &written.buffer,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
            t_list.Close().unwrap();
            t_list.cast().unwrap()
        };
        // Execute `[sync, title, check]` in ONE single ExecuteCommandLists!
        unsafe {
            host.queue.ExecuteCommandLists(&[Some(fast_sync), Some(title_cmd), Some(fast_check)]);
        }
        card_ran(host, &mut submitted);

        // Verify `differs` results from `CARD_WORK`: pieces 1..=4 unchanged (0), piece 9 changed (1)!
        {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            let w = work.as_ref().expect("CARD_WORK");
            let differs = unsafe { std::slice::from_raw_parts(w.differs.1 as *const u32, (w.differs.2 / 4) as usize) };
            let r_unmodified = fast_plan
                .ranges
                .iter()
                .find(|r| Arc::ptr_eq(&r.shadow, &written) && r.span.first == 1)
                .expect("piece 1..4 range");
            for p in 0..r_unmodified.span.pieces {
                assert_eq!(differs[(r_unmodified.at + p) as usize] & 1, 0, "false diff on unmodified piece {}", 1 + p);
            }
            let r_modified = fast_plan
                .ranges
                .iter()
                .find(|r| Arc::ptr_eq(&r.shadow, &written) && r.span.first == 9)
                .expect("piece 9 range");
            assert_eq!(differs[r_modified.at as usize] & 1, 1, "missed GPU write on piece 9 in merged [sync, title, check]");
        }
        // Verify uploaded bytes AND GPU write bytes on card.
        for (from, to) in [RUN, WORDS] {
            let held = card_holds(host, &mut submitted, &written, from, to - from);
            assert!(held.iter().all(|&b| b == 0x63), "round 3 written mismatch at {from:#x}..{to:#x}");
        }
        let held_patch = card_holds(host, &mut submitted, &written, 9 << 16, 64);
        assert!(held_patch.iter().all(|&b| b == 0x99), "round 3 title GPU write missing");
        host.card_done(fast_plan);
        scratch.clear_deferred_and_trim();
        ran("sender_fast_card_record_gpu_equivalence_and_merged_sync");
    }

    #[test]
    fn zz_sender_fast_microbench() {
        // 1. Piece-run extraction (120,000 ranges across ~355 pieces, matching HEAVY frame).
        let start = 0x1_7000_0000usize;
        let len = 174usize << 20;
        let mut ranges = Vec::with_capacity(120_000);
        for p in 0..355usize {
            let piece_base = p * 2 * 65536;
            for k in 0..338usize {
                let a = piece_base + k * 160;
                ranges.push((a, a + 32));
            }
        }
        let mut gallop_buf = Vec::new();
        let mut best_legacy_runs = f64::MAX;
        let mut best_sorted_runs = f64::MAX;
        let mut best_gallop_runs = f64::MAX;
        for _ in 0..12 {
            let t0 = std::time::Instant::now();
            let mut leg: Vec<crate::shadow::CardSpan> = Vec::new();
            let first_base = start / 65536;
            let skew = (start % 65536) as u32;
            for &(a, b) in &ranges {
                let to = b.min(len);
                let from = a.min(to.saturating_sub(1));
                let pf = ((start + from) / 65536 - first_base) as u32;
                let pe = ((start + to.saturating_sub(1)) / 65536 - first_base + 1) as u32;
                let run = crate::shadow::CardSpan { from: from as u32, to: to as u32, first: pf, pieces: pe - pf, skew };
                match leg.last_mut() {
                    Some(last) if (last.first, last.pieces) == (run.first, run.pieces) => last.to = last.to.max(run.to),
                    _ => leg.push(run),
                }
            }
            let leg = crate::shadow::joined_piece_runs(leg);
            best_legacy_runs = best_legacy_runs.min(t0.elapsed().as_secs_f64() * 1e3);

            let t0 = std::time::Instant::now();
            let srt = crate::shadow::card_runs_sorted_raw(start, len, &ranges);
            best_sorted_runs = best_sorted_runs.min(t0.elapsed().as_secs_f64() * 1e3);

            let t0 = std::time::Instant::now();
            card_runs_gallop_into(start, len, &ranges, &mut gallop_buf);
            best_gallop_runs = best_gallop_runs.min(t0.elapsed().as_secs_f64() * 1e3);

            assert_eq!(gallop_buf, leg);
            assert_eq!(gallop_buf, srt);
        }
        eprintln!(
            "[BENCH 1/4 piece-runs 120k/f] legacy={best_legacy_runs:.3} ms | sorted={best_sorted_runs:.3} ms | gallop={best_gallop_runs:.4} ms ({:.1}x vs legacy, {:.1}x vs sorted)",
            best_legacy_runs / best_gallop_runs,
            best_sorted_runs / best_gallop_runs
        );

        // 2. Ring handoff (15 publishes + 15 sends + 1 present wait_sent per frame, 200 frames).
        const FRAMES: usize = 200;
        const SUBS: usize = 15;
        let run_ring_bench = |fast_mode: bool| -> f64 {
            let sends: sends::Sends<Option<u64>> = sends::Sends::new();
            let patience = sends::Patience { slice: Duration::from_secs(1), limit: 0 };
            let t0 = std::time::Instant::now();
            std::thread::scope(|scope| {
                let consumer = scope.spawn(|| {
                    let taker = sends.taker();
                    if fast_mode {
                        while taker.take_fast().0.is_some() {
                            taker.sent_fast();
                        }
                        taker.sent_fast();
                    } else {
                        while taker.take().is_some() {
                            taker.sent();
                        }
                        taker.sent();
                    }
                });
                for f in 0..FRAMES {
                    for s in 0..SUBS {
                        let id = (f * SUBS + s + 1) as u64;
                        if fast_mode {
                            if sends.unsent_fast() >= 4 {
                                sends.wait_room_fast(4, patience, || 0, |_, _| {}).unwrap();
                            }
                            sends.publish_fast(Some(id)).unwrap();
                        } else {
                            if sends.unsent() >= 4 {
                                sends.wait_room(4, patience, || 0, |_, _| {}).unwrap();
                            }
                            sends.publish(Some(id)).unwrap();
                        }
                    }
                    if fast_mode {
                        sends.wait_sent_fast(patience, || 0, |_, _| {}).unwrap();
                    } else {
                        sends.wait_sent(patience, || 0, |_, _| {}).unwrap();
                    }
                }
                if fast_mode {
                    sends.publish_fast(None).unwrap();
                } else {
                    sends.publish(None).unwrap();
                }
                consumer.join().unwrap();
            });
            t0.elapsed().as_secs_f64() * 1e3 / FRAMES as f64
        };
        let mut best_ring_leg = f64::MAX;
        let mut best_ring_fast = f64::MAX;
        for _ in 0..5 {
            best_ring_leg = best_ring_leg.min(run_ring_bench(false));
            best_ring_fast = best_ring_fast.min(run_ring_bench(true));
        }
        eprintln!(
            "[BENCH 2/4 ring 15 sub+1 wait/f] legacy={best_ring_leg:.4} ms/f | fast={best_ring_fast:.4} ms/f ({:.2}x)",
            best_ring_leg / best_ring_fast
        );

        // 3 & 4. GPU-backed compare_plan (15x/f) & end-to-end card_record + ExecuteCommandLists (15x/f).
        let Some(host) = card() else {
            return;
        };
        let (Some((b0, s0)), Some((b1, s1))) = (carded(0x5e4d_0301), carded(0x5e4d_0302)) else {
            return;
        };
        let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let declared: Vec<Declared> = vec![
            (
                s0.clone(),
                (0..12)
                    .map(|k| DeclRange {
                        from: b0 + k * 2 * 65536 + 128,
                        to: b0 + k * 2 * 65536 + 65536 + 4096,
                        marked: true,
                    })
                    .collect(),
            ),
            (
                s1.clone(),
                (0..12)
                    .map(|k| DeclRange {
                        from: b1 + k * 2 * 65536 + 64,
                        to: b1 + k * 2 * 65536 + 32768,
                        marked: true,
                    })
                    .collect(),
            ),
        ];
        // Initialize `before` buffers once.
        if let Some(take) = host.card_take(&declared, &crate::picked::Ranges::default(), None)
            && let Some(plan) = host.card_record(take, None, false)
        {
            if let Some(chk) = plan.check.clone() {
                unsafe { host.queue.ExecuteCommandLists(&[Some(chk)]) };
            }
            card_ran(host, &mut submitted);
            host.card_done(plan);
        }

        // Bench 3: compare_plan 15x/f (piece_join=true).
        let mut scratch = SenderScratch::default();
        let mut best_plan_leg = f64::MAX;
        let mut best_plan_fast = f64::MAX;
        for _ in 0..10 {
            let t0 = std::time::Instant::now();
            for sub in 0..15u32 {
                let mut copies = Vec::new();
                let mut places: ByCopy<usize> = Default::default();
                let mut asked = Vec::new();
                for (sh, rs) in &declared {
                    let spans = super::compare_plan::joined_spans(rs);
                    let twin = sh.card_has_before();
                    let c = *places.entry(Arc::as_ptr(sh) as usize).or_insert_with(|| {
                        copies.push(sh.clone());
                        copies.len() - 1
                    });
                    for r in spans {
                        if let Some(span) = sh.card_span(r.from, r.to) {
                            asked.push(super::compare_plan::PlanRange {
                                copy: c,
                                first: span.first,
                                pieces: span.pieces,
                                picked: false,
                                marked: r.marked,
                                twin,
                            });
                        }
                    }
                }
                let unsure: Vec<Vec<(u32, u32)>> =
                    copies.iter().map(|c| c.unsure.lock().unwrap_or_else(|e| e.into_inner()).runs.clone()).collect();
                let p = super::compare_plan::plan(
                    &asked,
                    sub * 40,
                    262_144,
                    true,
                    |c| copies[c].mark_base().is_some(),
                    |c, piece| super::compare_plan::has(&unsure[c], piece),
                );
                for run in &p.runs {
                    if run.mode == 2 {
                        super::compare_plan::sure_again(&copies[run.copy], std::iter::once((run.first, run.pieces)));
                    }
                }
                std::hint::black_box(&p.end);
            }
            best_plan_leg = best_plan_leg.min(t0.elapsed().as_secs_f64() * 1e3);

            let t0 = std::time::Instant::now();
            for sub in 0..15u32 {
                let (r, runs, end) = card_plan_fast_with_join(
                    &declared,
                    &[],
                    sub * 40,
                    262_144,
                    true,
                    true,
                    true,
                    |_| false,
                    &mut scratch,
                );
                std::hint::black_box((r.len(), runs.len(), end));
            }
            best_plan_fast = best_plan_fast.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        eprintln!(
            "[BENCH 3/4 card_plan 15x24/f] legacy={best_plan_leg:.3} ms/f | fast={best_plan_fast:.3} ms/f ({:.2}x)",
            best_plan_leg / best_plan_fast
        );

        // Bench 4: Real RTX 4070 D3D12 15-submission frame: `card_record` + `ExecuteCommandLists` + `Signal`.
        // Each submission has ~8,000 dirty ranges (~120,000/f total) + 60 long runs + 24 declared ranges.
        let dummy_lists: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, ID3D12CommandList)> = (0..15)
            .map(|_| {
                let (a, l) = host.make_prelude().expect("dummy prelude");
                let cmd: ID3D12CommandList = l.cast().unwrap();
                (a, l, cmd)
            })
            .collect();
        let make_frame_takes = |declared: &[Declared]| -> Vec<CardTake> {
            let mut takes = Vec::with_capacity(15);
            for sub in 0..15usize {
                // 60 long runs (16 KiB each) + 7,940 short word runs -> ~8,000 ranges/sub = ~120k/f!
                let mut r0 = Vec::with_capacity(8000);
                let mut at = 0usize;
                for k in 0..8000usize {
                    let sz = if k % 133 == 0 { 16384 } else { 16 };
                    if at + sz > LEN {
                        break;
                    }
                    r0.push((at, at + sz));
                    at += sz + 16;
                }
                let dirty = vec![(s0.clone(), crate::shadow::DirtyRanges::Owned(r0))];
                let own = send::take(host, &dirty);
                takes.push(CardTake {
                    declared: declared.to_vec(),
                    looked: Vec::new(),
                    sent_as: (sub + 1) as u64,
                    dirty,
                    rehash_only: Vec::new(),
                    whole: Vec::new(),
                    own,
                });
            }
            takes
        };

        let mut best_gpu_leg = f64::MAX;
        let mut best_gpu_fast = f64::MAX;
        for round in 0..6 {
            let takes_leg = make_frame_takes(&declared);
            let mut plans_leg = Vec::with_capacity(15);
            let t0 = std::time::Instant::now();
            for (i, take) in takes_leg.into_iter().enumerate() {
                let plan = host.card_record(take, None, true).expect("legacy plan");
                let chk = plan.check.clone();
                let mut lists = vec![Some(dummy_lists[i].2.clone())];
                if let Some(c) = chk {
                    lists.push(Some(c));
                }
                *submitted += 1;
                unsafe {
                    host.queue.ExecuteCommandLists(&lists);
                    host.queue.Signal(&host.fence, *submitted).unwrap();
                }
                plans_leg.push(plan);
            }
            let leg_ms = t0.elapsed().as_secs_f64() * 1e3;
            card_ran(host, &mut submitted);
            for p in plans_leg {
                host.card_done(p);
            }
            if round >= 1 {
                best_gpu_leg = best_gpu_leg.min(leg_ms);
            }

            let takes_fast = make_frame_takes(&declared);
            let mut plans_fast = Vec::with_capacity(15);
            let t0 = std::time::Instant::now();
            for (i, take) in takes_fast.into_iter().enumerate() {
                let (plan, sync_cmd) = host.card_record_fast(take, true, *submitted + 1, true, &mut scratch, &|_, _| {});
                let plan = plan.expect("fast plan");
                let chk = plan.check.clone();
                scratch.exec_lists.clear();
                if let Some(s) = sync_cmd {
                    scratch.exec_lists.push(Some(s));
                }
                scratch.exec_lists.push(Some(dummy_lists[i].2.clone()));
                if let Some(c) = chk {
                    scratch.exec_lists.push(Some(c));
                }
                *submitted += 1;
                unsafe {
                    host.queue.ExecuteCommandLists(&scratch.exec_lists);
                    host.queue.Signal(&host.fence, *submitted).unwrap();
                }
                scratch.clear_deferred_and_trim();
                plans_fast.push(plan);
            }
            let fast_ms = t0.elapsed().as_secs_f64() * 1e3;
            card_ran(host, &mut submitted);
            for p in plans_fast {
                host.card_done(p);
            }
            if round >= 1 {
                best_gpu_fast = best_gpu_fast.min(fast_ms);
            }
        }
        drop((declared, dummy_lists));
        eprintln!(
            "[BENCH 4/4 RTX4070 15-sub HEAVY frame] legacy={best_gpu_leg:.3} ms/f | fast={best_gpu_fast:.3} ms/f ({:.2}x, -{:.3} ms/f)",
            best_gpu_leg / best_gpu_fast,
            best_gpu_leg - best_gpu_fast
        );
        ran("zz_sender_fast_microbench");
    }

    #[test]
    fn present_overlap_guards_defaults_and_overrides() {
        // Strictly OFF by default when VICTORY_PRESENT_OVERLAP is unset.
        if std::env::var_os("VICTORY_PRESENT_OVERLAP").is_none() {
            assert!(!present_overlap_asked());
            assert!(!present_overlap());
            assert!(!EVER_PRESENT_OVERLAP.load(Ordering::Relaxed));
        }
        // Opt-in guard rejects VICTORY_PRESENT_THREAD=1 and unpublishable configs.
        assert!(!present_overlap_allowed(false, false, true));
        assert!(!present_overlap_allowed(true, true, true));
        assert!(!present_overlap_allowed(true, false, false));
        assert!(present_overlap_allowed(true, false, true));

        // Default send-queue depth: 12 unset, 32 with present overlap, explicit always wins.
        assert_eq!(sends_most_for(None, false), 12);
        assert_eq!(sends_most_for(None, true), 32);
        assert_eq!(sends_most_for(Some(16), true), 16);
        assert_eq!(sends_most_for(Some(0), true), 1);

        // Late-list cap: 256 default, 512 with flight_pace / present_overlap, explicit wins.
        assert_eq!(resolve_late_most(None, false), 256);
        assert_eq!(resolve_late_most(None, true), 512);
        assert_eq!(resolve_late_most(Some(128), true), 128);

        // Publishing rule for send_late: split_send always publishes; present_overlap
        // publishes when any item is pending in SENDS (keeps FIFO behind Show).
        assert!(!should_publish_submission(false, false, false));
        assert!(!should_publish_submission(false, false, true));
        assert!(!should_publish_submission(false, true, false));
        assert!(should_publish_submission(false, true, true));
        assert!(should_publish_submission(true, false, false));
        assert!(should_publish_submission(true, true, false));
    }
}
