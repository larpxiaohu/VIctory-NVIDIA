//! `VICTORY_SL_FOCUS_NUDGE=1|2` (off by default; read once; no launcher sets
//! it): an activation for the swap chain's window when DLSS Frame Generation
//! is on and shows none of its own frames while that window is in front.
//!
//! Streamline's frame generation keeps its own idea of whether the window is
//! focused and generates nothing while it thinks it is not ("DLSS-G disabled:
//! window not focused" in its verbose log). In about half of the starts that
//! idea is stale: the game window gained the foreground and kept it (our own
//! focus line says so), and frame generation stays at one frame per present
//! until an activation event reaches the window. A test harness's
//! BringWindowToTop and SetForegroundWindow on the window already in front
//! ended it within half a second, in 5 of 5 slow starts.
//!
//! When: frame generation on from our side with its status 0 (another status is
//! a reason of its own, said in the log, as the focus notice has it:
//! [`live`]), the swap chain's window the foreground window (and not
//! minimised), and a whole second with frame generation on in which it showed
//! no frame of its own (frames shown = presents) ([`stale`]). Then a try, at
//! most [`TRIES`], one a second; then none until frame generation is switched
//! off and on again from our side (a load, a menu, a scene change) or a whole
//! second shows it working ([`worked`]; one frame of its own now and then does
//! not) ([`Watch`]). Never while another window is in front: a real focus loss
//! still leaves frame generation paused, with its own notice
//! (`super::focus_notice`).
//!
//! The two forms, so that a test can tell which one works:
//! - `1`: WM_ACTIVATEAPP (TRUE), WM_ACTIVATE (WA_ACTIVE) and WM_SETFOCUS posted
//!   to the window (PostMessageW: nobody waits for them);
//! - `2`: BringWindowToTop and SetForegroundWindow on it, one try at a time,
//!   from a short-lived thread of ours ("victory-focus-nudge"), never from the
//!   presenting thread: BringWindowToTop (a SetWindowPos on another thread's
//!   window) waits for the window's thread, a title thread that also waits at
//!   presents. The foreground is asked again right before SetForegroundWindow,
//!   since that wait can be long.
//!
//! What they change: nothing the player sees, since the window is really in
//! front, active and not minimised, and they repeat that state.
//! - Our hook of the title's window procedure (`victory_hle`'s lifecycle
//!   module) on WM_ACTIVATE (active) and WM_SETFOCUS:
//!   - it clips the cursor to the client area again (with
//!     `VICTORY_MOUSE_CAPTURE`): the same clip it holds;
//!   - it puts the backdrop right behind the window, where it is;
//!   - on WM_SETFOCUS it selects the English keyboard layout (with
//!     `VICTORY_IME_ENGLISH`), as at every real focus. A layout changed by hand
//!     inside the game window would go back to English.
//!   - Its focus log writes nothing: the state is already "in front".
//!   - No suspend or constrained-change routine runs on a focus message
//!     (those run only when the title ends).
//! - The title's input (`victory_hle`'s gameinput and mnk modules): keys and
//!   mouse are polled (GetAsyncKeyState, the cursor) while a window of ours is
//!   the foreground window, the pad (XInput) whatever the foreground. No window
//!   message reaches them, and the foreground does not change.
//! - The title's own window procedure gets the same messages after ours. Its
//!   code is the title's and not known here; it is told the window is active,
//!   which it is.
//! - Form 2, on the window already in front and on top, moves no window and
//!   changes no foreground.
//!
//! Logged: one line per nudge (form, window, try, ms since the switch-on), and
//! one per result: the first generated frame after a switch-on or a try (the
//! tries before it, 0 for none, and the ms since the switch-on; also after the
//! tries were used up, when something else, a click say, wakes it), or the
//! tries used up. Then, while frame generation still shows none of its own
//! frames with the window in front, the player is told ([`waiting_rule`]:
//! "frame generation is waiting: click the game window", in the caption and on
//! the picture, where the focus notice is said).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::Foundation::HWND;

/// How a nudge is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Form {
    /// `1`: the activation messages, posted.
    Post,
    /// `2`: BringWindowToTop and SetForegroundWindow.
    Front,
}

impl Form {
    fn number(self) -> u32 {
        match self {
            Form::Post => 1,
            Form::Front => 2,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Form::Post => "WM_ACTIVATEAPP, WM_ACTIVATE and WM_SETFOCUS posted",
            Form::Front => "BringWindowToTop and SetForegroundWindow",
        }
    }
}

/// `VICTORY_SL_FOCUS_NUDGE`'s value: `1` or `2`, else off.
fn parse(value: Option<&str>) -> Option<Form> {
    match value.map(str::trim) {
        Some("1") => Some(Form::Post),
        Some("2") => Some(Form::Front),
        _ => None,
    }
}

/// The switch, read once (said when it is set).
pub(super) fn form() -> Option<Form> {
    static FORM: OnceLock<Option<Form>> = OnceLock::new();
    *FORM.get_or_init(|| {
        let asked = std::env::var("VICTORY_SL_FOCUS_NUDGE").ok();
        let form = parse(asked.as_deref());
        if asked.is_some() {
            tracing::info!(
                asked = asked.as_deref().unwrap_or(""),
                form = form.map_or("off (not 1 or 2)", Form::name),
                tries = TRIES,
                "focus nudge (VICTORY_SL_FOCUS_NUDGE): with DLSS Frame Generation on from our side (status 0), the \
                 swap chain's window in front and a whole second without a generated frame, the window gets this \
                 activation, at most `tries` times a second apart, again after a switch-on or a whole second with \
                 frames of its own; never while another window is in front"
            );
        }
        form
    })
}

/// Tries after each arming (a switch-on from our side, or a whole second that
/// worked).
pub(super) const TRIES: u32 = 3;

/// Whether frame generation counts as on for the nudge and its notice: on from
/// our side now (`fg_on`) with its status 0. Another status (output too small,
/// Reflex not seen, ...) is a reason of its own, said in the log: no try, no
/// notice, as the focus notice says nothing then either.
pub(super) fn live(fg_on: bool, status: u32) -> bool {
    fg_on && status == 0
}

/// Whether a second wants a nudge: frame generation on (`fg_on`: [`live`]),
/// the swap chain's window in front (the foreground window, not minimised),
/// and frame generation on for the whole second (no present with it off) with
/// no frame of its own shown (`shown` <= `on` presents; 0 shown: its state was
/// not read, nothing is claimed).
pub(super) fn stale(fg_on: bool, in_front: bool, on: u64, off: u64, shown: u64) -> bool {
    fg_on && in_front && off == 0 && on > 0 && shown > 0 && shown <= on
}

/// Whether a second shows frame generation working: on for the whole second,
/// its state read, and at least 1.5 frames shown a present (the focus notice's
/// line, `super::too_few_shown`). Such a second arms the tries again; one
/// generated frame now and then does not.
pub(super) fn worked(on: u64, off: u64, shown: u64) -> bool {
    off == 0 && on > 0 && shown.saturating_mul(2) >= on.saturating_mul(3)
}

/// Whether the player is told that frame generation is waiting for the game
/// window: the tries were used up (`used_up`), frame generation is on from our
/// side, the swap chain's window is in front, and the last second showed none
/// of its own frames. (Not in front, `super::focus_notice` says that frame
/// generation is paused instead.)
pub(super) fn waiting_rule(used_up: bool, fg_on: bool, in_front: bool, on: u64, shown: u64) -> bool {
    used_up && fg_on && in_front && on > 0 && shown > 0 && shown <= on
}

/// What the end of a second decides ([`Watch::second`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    Nothing,
    /// Nudge now: try `n` (1 to [`TRIES`]), `ms` after the switch-on.
    Try { n: u32, ms: u64 },
    /// The tries are used up and the second after the last one still showed
    /// none: said once (until the next arming).
    UsedUp { ms: u64 },
}

/// The first generated frame after a switch-on or a try.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Worked {
    /// The tries made before it (0: none was needed).
    pub(super) tries: u32,
    /// Since the switch-on.
    pub(super) ms: u64,
}

/// The nudge's state between its calls (milliseconds on one clock, given by
/// the caller).
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Watch {
    /// When frame generation switched on from our side, while it is on.
    on_since: Option<u64>,
    /// Tries since the last arming (a switch-on, or a whole second that
    /// worked).
    tries: u32,
    /// A result is due at the next generated frame (after a switch-on or a
    /// try, the tries used up or not).
    awaiting: bool,
    /// The tries were used up (until the next arming).
    used_up: bool,
}

impl Watch {
    pub(super) const fn new() -> Self {
        Watch { on_since: None, tries: 0, awaiting: false, used_up: false }
    }

    /// Frame generation switched on (`on`) or off from our side at `now`: a
    /// switch-on arms the tries again and waits for its first generated frame.
    pub(super) fn switched(&mut self, on: bool, now: u64) {
        *self = Watch { on_since: on.then_some(now), tries: 0, awaiting: on, used_up: false };
    }

    /// A present with frame generation on showed `frames` at `now`: the first
    /// generated frame (2 or more) after a switch-on or a try gives the result,
    /// also after the tries were used up (`tries` is then [`TRIES`]: the
    /// player's click, say). The tries are armed again by a whole second that
    /// worked ([`Watch::second`]), not by one frame.
    pub(super) fn presented(&mut self, frames: u32, now: u64) -> Option<Worked> {
        if frames < 2 || !self.awaiting {
            return None;
        }
        self.awaiting = false;
        Some(Worked { tries: self.tries, ms: self.since_on(now) })
    }

    /// The end of a second at `now`: `stale` as [`stale`] says, `worked` as
    /// [`worked`] says.
    pub(super) fn second(&mut self, stale: bool, worked: bool, now: u64) -> Step {
        if worked {
            (self.tries, self.used_up) = (0, false);
            return Step::Nothing;
        }
        if !stale {
            return Step::Nothing;
        }
        let ms = self.since_on(now);
        if self.tries < TRIES {
            self.tries += 1;
            self.awaiting = true;
            Step::Try { n: self.tries, ms }
        } else if !self.used_up {
            // (`awaiting` stays: a frame of its own after this still gives the
            // result.)
            self.used_up = true;
            Step::UsedUp { ms }
        } else {
            Step::Nothing
        }
    }

    /// Whether a present with a generated frame has anything to do: a result
    /// is due.
    fn armed_otherwise(&self) -> bool {
        self.awaiting
    }

    fn since_on(&self, now: u64) -> u64 {
        self.on_since.map_or(0, |at| now.saturating_sub(at))
    }
}

static WATCH: Mutex<Watch> = Mutex::new(Watch::new());
/// [`Watch::used_up`], for the threads that draw the notice every frame.
static USED_UP: AtomicBool = AtomicBool::new(false);
/// [`Watch::armed_otherwise`], so that presents with generated frames take no
/// lock in steady play.
static ARMED_OTHERWISE: AtomicBool = AtomicBool::new(false);
/// The window the swap chain presents to (0: none yet).
static WINDOW: AtomicUsize = AtomicUsize::new(0);
/// Form 2's thread is still at work (it can wait for the window's thread for
/// as long as that one does not pump): no other try is made meanwhile.
static FRONT_BUSY: AtomicBool = AtomicBool::new(false);

/// Frees [`FRONT_BUSY`] when dropped, however form 2's thread ends.
struct FrontFree;

impl Drop for FrontFree {
    fn drop(&mut self) {
        FRONT_BUSY.store(false, Relaxed);
    }
}

/// The watch, and after the change `f` makes, its flags for the readers.
fn with_watch<R>(f: impl FnOnce(&mut Watch) -> R) -> R {
    let mut watch = WATCH.lock().unwrap_or_else(|e| e.into_inner());
    let r = f(&mut watch);
    USED_UP.store(watch.used_up, Relaxed);
    ARMED_OTHERWISE.store(watch.armed_otherwise(), Relaxed);
    r
}

fn now_ms() -> u64 {
    crate::host::now_ms()
}

/// Window `hwnd` is the foreground window, of this process (a handle reused
/// after its window ended would not be ours), and not minimised.
fn in_front(hwnd: usize) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId, IsIconic};
    if hwnd == 0 {
        return false;
    }
    // SAFETY: plain queries; room for the answer.
    unsafe {
        let front = GetForegroundWindow();
        let mut process = 0;
        GetWindowThreadProcessId(front, &mut process);
        front as usize == hwnd && process == std::process::id() && IsIconic(front) == 0
    }
}

/// The swap chain was made for window `hwnd` (`host::presenter`).
pub(super) fn window(hwnd: usize) {
    let before = WINDOW.swap(hwnd, Relaxed);
    if before != hwnd && form().is_some() {
        tracing::info!(
            hwnd = format_args!("{hwnd:#x}"),
            "focus nudge: the swap chain presents to this window (the title's own top-level window, the one our hook \
             of its window procedure marks; one of ours only if the title made none); a nudge goes to it"
        );
    }
}

/// Frame generation switched on (`on`) or off from our side (the calls lock
/// held).
pub(super) fn switched(on: bool) {
    if form().is_none() {
        return;
    }
    let now = now_ms();
    with_watch(|w| w.switched(on, now));
}

/// A present with frame generation on showed `frames` (the calls lock held).
pub(super) fn presented(frames: u32) {
    if frames < 2 || !ARMED_OTHERWISE.load(Relaxed) || form().is_none() {
        return;
    }
    let now = now_ms();
    if let Some(Worked { tries, ms }) = with_watch(|w| w.presented(frames, now)) {
        tracing::info!(
            tries,
            ms,
            "focus nudge result: frame generation showed a frame of its own, ms after its switch-on from our side, after \
             `tries` nudges (0: none was needed)"
        );
    }
}

/// Once a second (the frame-rate line): frame generation on from our side now
/// (`fg_on`) and its last status, and the last second's presents with it on
/// and off and the frames it showed.
pub(super) fn second(fg_on: bool, status: u32, on: u64, off: u64, shown: u64) {
    let Some(form) = form() else { return };
    let fg_on = live(fg_on, status);
    let hwnd = WINDOW.load(Relaxed);
    // (The foreground is asked only for a second that wants a nudge otherwise.)
    let front = stale(fg_on, true, on, off, shown) && in_front(hwnd);
    let working = fg_on && worked(on, off, shown);
    let now = now_ms();
    match with_watch(|w| w.second(stale(fg_on, front, on, off, shown), working, now)) {
        Step::Nothing => {}
        Step::Try { n, ms } => nudge(form, hwnd, n, ms),
        Step::UsedUp { ms } => tracing::info!(
            tries = TRIES,
            ms,
            on,
            shown,
            "focus nudge result: tries used up; frame generation still shows none of its own frames with the game \
             window in front, ms after its switch-on from our side (the player is told: frame generation is waiting, \
             click the game window)"
        ),
    }
}

/// Whether to tell the player that frame generation is waiting for the game
/// window ([`waiting_rule`]): frame generation on from our side (`fg_on`) and
/// its last status ([`live`]), and the last second's presents with it on and
/// frames it showed.
pub(super) fn waiting(fg_on: bool, status: u32, on: u64, shown: u64) -> bool {
    USED_UP.load(Relaxed) && waiting_rule(true, live(fg_on, status), in_front(WINDOW.load(Relaxed)), on, shown)
}

/// Try `n` on window `hwnd`, `ms` after the switch-on: one line.
fn nudge(form: Form, hwnd: usize, n: u32, ms: u64) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        BringWindowToTop, PostMessageW, SetForegroundWindow, WA_ACTIVE, WM_ACTIVATE, WM_ACTIVATEAPP, WM_SETFOCUS,
    };
    // (Its captures are copies, so the thread of form 2 can take it too.)
    let line = move |done: bool, how: &str| {
        tracing::info!(
            form = form.number(),
            hwnd = format_args!("{hwnd:#x}"),
            try_n = n,
            tries = TRIES,
            ms,
            done,
            how,
            "focus nudge: {} to the swap chain's window (try_n of tries, ms after frame generation's switch-on from \
             our side; done: the calls succeeded)",
            form.name()
        );
    };
    match form {
        Form::Post => {
            let window = hwnd as HWND;
            // SAFETY: messages posted to a window of this process; nothing
            // waits for them.
            let posted = unsafe {
                [
                    PostMessageW(window, WM_ACTIVATEAPP, 1, 0),
                    PostMessageW(window, WM_ACTIVATE, WA_ACTIVE as usize, 0),
                    PostMessageW(window, WM_SETFOCUS, 0, 0),
                ]
            };
            line(posted.iter().all(|&p| p != 0), "posted");
        }
        Form::Front => {
            // One at a time, never on the presenting thread: BringWindowToTop
            // waits for the window's thread, which may not pump for seconds; a
            // try while the last one still waits is not made (it counts).
            if FRONT_BUSY.swap(true, Relaxed) {
                line(false, "not done: the last one still waits for the window's thread");
                return;
            }
            let spawned = std::thread::Builder::new().name("victory-focus-nudge".into()).spawn(move || {
                let _free = FrontFree;
                let window = hwnd as HWND;
                // Asked before each call: another window may have come in
                // front since, and the foreground is never taken from it.
                if !in_front(hwnd) {
                    line(false, "not done: the window is no longer in front");
                    return;
                }
                // SAFETY: a window of this process, in front. It waits for the
                // window's thread.
                let top = unsafe { BringWindowToTop(window) } != 0;
                // Asked again: that wait lasts as long as the window's thread
                // does not pump.
                if !in_front(hwnd) {
                    line(false, "not done: the window left the front while BringWindowToTop waited");
                    return;
                }
                // SAFETY: as above, asked just now.
                let fore = unsafe { SetForegroundWindow(window) } != 0;
                line(top && fore, if top && fore { "made" } else { "refused" });
            });
            if spawned.is_err() {
                FRONT_BUSY.store(false, Relaxed);
                line(false, "not done: no thread for it");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_1_or_2_else_off() {
        assert_eq!(parse(Some("1")), Some(Form::Post));
        assert_eq!(parse(Some(" 2 ")), Some(Form::Front));
        for off in [None, Some(""), Some("0"), Some("3"), Some("yes")] {
            assert_eq!(parse(off), None, "{off:?}");
        }
    }

    /// A second wants a nudge only with every condition: frame generation on
    /// from our side, the window in front, on all second, presents counted and
    /// its state read, and no frame of its own.
    #[test]
    fn a_stale_second_needs_every_condition() {
        assert!(stale(true, true, 40, 0, 40));
        // Frame generation off from our side, or another window in front.
        assert!(!stale(false, true, 40, 0, 40));
        assert!(!stale(true, false, 40, 0, 40));
        // Switched on during the second (presents with it off): not a whole second yet.
        assert!(!stale(true, true, 20, 20, 20));
        // No present with it on, or its state not read.
        assert!(!stale(true, true, 0, 0, 0));
        assert!(!stale(true, true, 40, 0, 0));
        // A generated frame in the second.
        assert!(!stale(true, true, 40, 0, 41));
        assert!(!stale(true, true, 40, 0, 80));
    }

    /// A status other than 0 (output too small, Reflex not seen, an HDR format,
    /// constants invalid, a back buffer index) is a reason of its own: no try
    /// and no waiting notice, whatever else holds, as the focus notice says
    /// nothing then.
    #[test]
    fn a_status_other_than_0_makes_no_try_and_no_notice() {
        assert!(live(true, 0));
        assert!(!live(false, 0));
        for status in [1, 2, 4, 8, 16] {
            assert!(!live(true, status));
            assert!(!stale(live(true, status), true, 40, 0, 40), "status {status}");
            assert!(!waiting_rule(true, live(true, status), true, 40, 40), "status {status}");
        }
        assert!(stale(live(true, 0), true, 40, 0, 40));
        assert!(waiting_rule(true, live(true, 0), true, 40, 40));
    }

    /// A second that worked: on all second, its state read, 1.5 frames a present or more.
    #[test]
    fn a_second_that_worked() {
        assert!(worked(40, 0, 80));
        assert!(worked(40, 0, 60));
        assert!(!worked(40, 0, 59));
        assert!(!worked(40, 0, 41));
        assert!(!worked(40, 1, 80));
        assert!(!worked(0, 0, 0));
    }

    /// Three tries a second apart, then the tries used up (said once), then
    /// nothing while it stays so.
    #[test]
    fn three_tries_then_used_up_once() {
        let mut w = Watch::new();
        w.switched(true, 1_000);
        assert_eq!(w.second(true, false, 2_400), Step::Try { n: 1, ms: 1_400 });
        assert_eq!(w.second(true, false, 3_400), Step::Try { n: 2, ms: 2_400 });
        assert_eq!(w.second(true, false, 4_400), Step::Try { n: 3, ms: 3_400 });
        assert_eq!(w.second(true, false, 5_400), Step::UsedUp { ms: 4_400 });
        assert!(w.used_up);
        assert_eq!(w.second(true, false, 6_400), Step::Nothing);
        assert_eq!(w.second(true, false, 7_400), Step::Nothing);
    }

    /// A second that is not stale makes no try and spends none.
    #[test]
    fn a_second_that_is_not_stale_spends_no_try() {
        let mut w = Watch::new();
        w.switched(true, 0);
        assert_eq!(w.second(false, false, 1_500), Step::Nothing);
        assert_eq!(w.second(true, false, 2_500), Step::Try { n: 1, ms: 2_500 });
        assert_eq!(w.second(false, false, 3_500), Step::Nothing);
        assert_eq!(w.second(true, false, 4_500), Step::Try { n: 2, ms: 4_500 });
    }

    /// The first generated frame gives the result (which try, ms from the
    /// switch-on), once; a whole second that worked arms the tries again.
    #[test]
    fn a_generated_frame_gives_the_result_and_a_second_that_worked_arms_again() {
        let mut w = Watch::new();
        w.switched(true, 10_000);
        assert_eq!(w.second(true, false, 11_200), Step::Try { n: 1, ms: 1_200 });
        assert_eq!(w.second(true, false, 12_200), Step::Try { n: 2, ms: 2_200 });
        assert_eq!(w.presented(1, 12_300), None);
        assert_eq!(w.presented(2, 12_650), Some(Worked { tries: 2, ms: 2_650 }));
        // Given once.
        assert_eq!(w.presented(2, 12_700), None);
        assert!(!w.armed_otherwise());
        // A whole second that worked; later stale again: three tries anew.
        assert_eq!(w.second(false, true, 13_200), Step::Nothing);
        assert_eq!(w.second(true, false, 40_000), Step::Try { n: 1, ms: 30_000 });
    }

    /// A fast start: the first generated frame comes without a nudge, and its
    /// result says so (0 tries).
    #[test]
    fn a_fast_start_needs_no_nudge() {
        let mut w = Watch::new();
        w.switched(true, 500);
        assert_eq!(w.presented(2, 1_450), Some(Worked { tries: 0, ms: 950 }));
        assert_eq!(w.second(false, true, 1_600), Step::Nothing);
    }

    /// After the tries were used up: a switch off and on arms them again; a
    /// frame of its own gives the result with the tries made (the player's
    /// click, say); a whole second that worked arms them again.
    #[test]
    fn used_up_tries_come_back_after_a_switch_or_a_second_that_worked() {
        let mut w = Watch::new();
        w.switched(true, 0);
        for t in [1_000, 2_000, 3_000, 4_000] {
            w.second(true, false, t);
        }
        assert!(w.used_up);
        // Switched off (a load) and on again.
        w.switched(false, 9_000);
        assert_eq!(w, Watch::new());
        w.switched(true, 20_000);
        assert_eq!(w.second(true, false, 21_500), Step::Try { n: 1, ms: 1_500 });
        for t in [22_500, 23_500, 24_500] {
            w.second(true, false, t);
        }
        assert!(w.used_up);
        // A generated frame (the player clicked the window, say): its result.
        assert_eq!(w.presented(2, 30_000), Some(Worked { tries: 3, ms: 10_000 }));
        // Then a whole second that worked.
        assert_eq!(w.second(false, true, 31_000), Step::Nothing);
        assert!(!w.used_up);
        assert_eq!(w.second(true, false, 32_000), Step::Try { n: 1, ms: 12_000 });
    }

    /// Frames of its own now and then, between whole seconds without one: no
    /// more than TRIES tries (one generated frame does not arm them again).
    #[test]
    fn sporadic_frames_of_its_own_do_not_arm_the_tries_again() {
        let mut w = Watch::new();
        w.switched(true, 0);
        let mut tries = 0;
        for s in 1..=20_u64 {
            let now = s * 1_000;
            if s % 2 == 0 {
                w.presented(2, now);
                // (A second with one generated frame: neither stale nor worked.)
                assert_eq!(w.second(false, false, now + 500), Step::Nothing);
            } else if let Step::Try { .. } = w.second(true, false, now + 500) {
                tries += 1;
            }
        }
        assert_eq!(tries, TRIES);
        assert!(w.used_up);
    }

    /// The waiting notice: only with the tries used up, frame generation on
    /// from our side, the window in front and a second with none of its own
    /// frames. With the window not in front it never holds; that case is the
    /// focus notice's, which host.rs asks first.
    #[test]
    fn the_waiting_notice_has_its_own_rule() {
        assert!(waiting_rule(true, true, true, 40, 40));
        assert!(!waiting_rule(false, true, true, 40, 40));
        assert!(!waiting_rule(true, false, true, 40, 40));
        assert!(!waiting_rule(true, true, true, 40, 80));
        assert!(!waiting_rule(true, true, true, 40, 0));
        assert!(!waiting_rule(true, true, true, 0, 0));
        // Another window in front: not this rule (the focus notice's rule holds there).
        assert!(!waiting_rule(true, true, false, 40, 40));
        assert!(super::super::paused_out_of_focus(false, 40, 40));
    }
}
