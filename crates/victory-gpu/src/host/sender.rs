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
    if !crate::asked_for!("VICTORY_SUBMIT_SPLIT") {
        return false;
    }
    // What it needs of the run does not change while the title runs. The
    // copy queue is asked for last: only a run with the switch on makes it
    // here, before the first submission is published, and the answer stays
    // (the thread that lands flights takes the same one).
    *READY.get_or_init(|| {
        let relayed = relay_exact() && relay_copy() && send::own() && host_made().is_some_and(|host| host.relay_copying().is_some());
        let refused = kept(&Publishing::now(None));
        if !relayed {
            tracing::warn!(
                "VICTORY_SUBMIT_SPLIT=1 does nothing without the relay's second stage (VICTORY_RELAY=2), its fetches on a copy \
                 queue (VICTORY_RELAY_COPY=1) and sends taken when a submission is prepared (VICTORY_SEND_OWN): one thread \
                 prepares and sends"
            );
        } else if let Some(refused) = refused {
            tracing::warn!("VICTORY_SUBMIT_SPLIT=1 does nothing with {}: one thread prepares and sends", refused.why());
        }
        relayed && refused.is_none()
    })
}

/// What the run gives [`split_send`], asked once, when the switch is first
/// found on.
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

/// With [`split_send`]: the submissions published and not sent, in order
/// ([`sends::Sends`]). A run that never publishes takes no lock of it.
static SENDS: sends::Sends<Box<Handoff>> = sends::Sends::new();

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
fn sends_most() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_SUBMIT_SPLIT_DEPTH").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4).max(1))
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

/// A submission is published ([`split_send`]): the sender sends it.
pub(super) fn publish(handoff: Box<Handoff>) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-send".into()).spawn(sender) {
            fail(format_args!("no thread to send prepared submissions (VICTORY_SUBMIT_SPLIT): {e}"));
        }
        tracing::info!(
            most = sends_most(),
            "submissions are sent by a thread of their own, the next one prepared meanwhile (VICTORY_SUBMIT_SPLIT); so many may \
             be published and not sent (VICTORY_SUBMIT_SPLIT_DEPTH)"
        );
    });
    SEND_STATS[PUBLISHED].fetch_add(1, Ordering::Relaxed);
    let fence = handoff.fence;
    match SENDS.publish(handoff) {
        Ok(unsent) => {
            if crate::frame_trace::detailed() {
                crate::frame_trace::mark("send.enqueue", fence, unsent);
            }
            SEND_STATS[DEEPEST].fetch_max(unsent, Ordering::Relaxed)
        }
        Err(stuck) => sender_stuck(stuck),
    };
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
    if SENDS.unsent() == 0 {
        return;
    }
    let _wall = crate::cpu_counts::wall::span("sender sent");
    let _waiting = crate::timeline::span("waiting for published submissions to be sent");
    match SENDS.wait_sent(sends_patience(), card_moving, sender_slow) {
        Ok(waited) => SEND_STATS[WAITED_SENT].fetch_add(waited.as_micros() as u64, Ordering::Relaxed),
        Err(stuck) => sender_stuck(stuck),
    };
}

/// Before a submission's bytes for the card are taken to be published: waits
/// until fewer than [`sends_most`] are published and not sent. How long it
/// waited. The caller holds the submission lock.
pub(super) fn wait_room() -> Duration {
    if SENDS.unsent() < sends_most() {
        return Duration::ZERO;
    }
    let _wall = crate::cpu_counts::wall::span("sender room");
    if crate::frame_trace::detailed() {
        crate::frame_trace::mark("room.full", 0, 0);
    }
    let _waiting = crate::timeline::span("waiting for room among published submissions");
    match SENDS.wait_room(sends_most(), sends_patience(), card_moving, sender_slow) {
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
    // is told, and ends the run.)
    let sends = SENDS.taker();
    // SAFETY: this thread's own priority.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
    crate::cores::keep_on_fast_cores("victory-send");
    // It does work the line of the title's submissions waits for.
    crate::queue::no_drain_here();
    let Some(host) = host() else {
        return;
    };
    let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        loop {
            let handoff = sends.take();
            let fence = handoff.fence;
            host.send_published(*handoff);
            sends.sent();
            if crate::frame_trace::detailed() {
                crate::frame_trace::mark("send.end", fence, 0);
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
}
