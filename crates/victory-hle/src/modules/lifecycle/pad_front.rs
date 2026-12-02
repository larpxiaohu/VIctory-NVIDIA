//! `VICTORY_PAD_TAKES_FRONT=1`: a button pressed on a pad brings the game window back in front
//! of another program. DLSS Frame Generation shows no frame of its own while the game window is
//! not the system's foreground window, and the pads are read whatever window is in front: a
//! player who clicked another window and played on with the pad saw half the frames without
//! knowing why. This takes the front from a program the player chose, at a press on the game's
//! pad: off by default, the player's call.
//!
//! - The input thread (`gameinput`'s poll) tells [`pressed`] of a digital button newly pressed on
//!   a host pad; never of a stick or a trigger, so a drifting stick does nothing.
//! - If the rule ([`decide`]) says so, a message of ours ([`our_message`], registered with the
//!   system, so never one of the title's own) is posted to the game window, with the window that
//!   was in front at the press kept. Our window procedure hands it to [`posted`], which looks
//!   again on the window's own thread and makes the try there ([`bring`], the hand-over's
//!   `bring_in_front`: this thread's input attached to the foreground window's thread, since a
//!   pad's input does not count for Windows' foreground lock), only from that same window.
//! - At most one try each time the game window loses the front (another only once it was really
//!   in front again: [`Course`]), and at most one each 3 s. Never while the game window is
//!   minimised or hidden, never while the title is being ended, never when another window of this
//!   process is in front (the text entry dialog; its console window apart), nothing at all with
//!   the switch off.
//! - One line per try: its outcome, and the program that was in front at the press, named by its
//!   executable's file name and its window's class, never by a window's title. Also one when a
//!   try was decided but not made: the window in front changed since the press, it does not
//!   answer, or the window's thread came to the press more than 1 s late.

use std::ffi::OsStr;
use std::sync::atomic::Ordering;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::System::Console::GetConsoleWindow;
use windows_sys::Win32::System::Threading::GetCurrentProcessId;
use windows_sys::Win32::UI::WindowsAndMessaging as wm;
use windows_sys::core::w;

use victory_gpu::front;

use super::hand_over::Made;

/// At most one try in this long.
const SPACING: Duration = Duration::from_secs(3);
/// A press the window's thread comes to later than this is left: the player has moved on.
const LATE: Duration = Duration::from_secs(1);

/// `VICTORY_PAD_TAKES_FRONT=1`; unset or anything else: nothing is done. Read once.
pub(super) fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch_on(std::env::var_os("VICTORY_PAD_TAKES_FRONT").as_deref()))
}

/// Whether the switch's value turns it on: exactly `1`.
fn switch_on(value: Option<&OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// Our message to the game window, registered with the system under a name of ours (0: it could
/// not be, and no press brings anything in front).
fn our_message() -> u32 {
    static MESSAGE: OnceLock<u32> = OnceLock::new();
    *MESSAGE.get_or_init(|| {
        // SAFETY: a constant name.
        let id = unsafe { wm::RegisterWindowMessageW(w!("victory.pad-takes-front")) };
        if id == 0 {
            tracing::warn!("VICTORY_PAD_TAKES_FRONT=1: no window message could be registered; a pad button brings nothing in front");
        }
        id
    })
}

/// What a look sees, on the input thread or on the game window's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Seen {
    /// The switch is on ([`asked`]).
    on: bool,
    /// The title is being ended (`end_title`).
    ending: bool,
    /// The game window (0: none yet, or gone).
    ours: usize,
    /// It is minimised; it is shown.
    minimised: bool,
    visible: bool,
    /// The window in front (0: none) and its root owner.
    front: usize,
    front_root: usize,
    /// The window in front is one of this process. Its console window is not counted (a console
    /// of the classic host answers with the process it serves): one the player clicked, as another
    /// program's.
    front_ours: bool,
}

/// What a look does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// Bring the game window in front.
    Bring,
    /// The game window, or a window it owns, is in front: a try is allowed at its next loss of
    /// the front.
    InFront,
    /// A try was made since the game window was last in front: none more until it is again.
    Spent,
    /// The last try was less than 3 s ago.
    TooSoon,
    /// No try now.
    Not(Not),
}

/// Why no try now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Not {
    /// The switch is off.
    Off,
    /// The title is being ended.
    Ending,
    /// No game window: none made yet, or it is gone.
    NoWindow,
    /// The game window is minimised.
    Minimised,
    /// The game window is not shown.
    Hidden,
    /// Another window of this process is in front (the text entry dialog): the game's own.
    Ours,
}

/// The rule. `armed`: no try since the game window was last in front; `since`: how long ago the
/// last try was (`None`: none yet). A try only with the switch on, the title not being ended, its
/// window shown and not minimised, and another program's window (or none) in front; once per loss
/// of the front, at most once each 3 s.
fn decide(s: &Seen, armed: bool, since: Option<Duration>) -> Step {
    if !s.on {
        return Step::Not(Not::Off);
    }
    if s.ending {
        return Step::Not(Not::Ending);
    }
    if s.ours == 0 {
        return Step::Not(Not::NoWindow);
    }
    if s.minimised {
        return Step::Not(Not::Minimised);
    }
    if front::counts_as_ours(s.front, s.front_root, s.ours) {
        return Step::InFront;
    }
    if !s.visible {
        return Step::Not(Not::Hidden);
    }
    if s.front_ours {
        return Step::Not(Not::Ours);
    }
    if !armed {
        return Step::Spent;
    }
    if since.is_some_and(|since| since < SPACING) {
        return Step::TooSoon;
    }
    Step::Bring
}

/// The tries' course in this process.
#[derive(Debug)]
struct Course {
    /// A try is allowed: none since the game window was last really in front (and at the start).
    armed: bool,
    /// When the last try was made.
    last: Option<Instant>,
    /// Tries made.
    tries: u32,
    /// A message on its way to the game window: when the press that sent it was seen, and the
    /// window in front then (0: none), the one the try may take the front from.
    posted: Option<(Instant, usize)>,
}

impl Course {
    const fn new() -> Course {
        Course { armed: true, last: None, tries: 0, posted: None }
    }

    /// What a look that saw `seen` at `now` does. The game window really in front (the system's
    /// foreground: it, or a window it owns, not minimised) allows a try again.
    fn step(&mut self, seen: &Seen, now: Instant) -> Step {
        let since = self.last.map(|last| now.saturating_duration_since(last));
        let step = decide(seen, self.armed, since);
        if step == Step::InFront {
            self.armed = true;
        }
        step
    }

    /// A try made at `now`: none more until the game window was really in front again, and none
    /// within 3 s.
    fn tried(&mut self, now: Instant) {
        self.armed = false;
        self.last = Some(now);
        self.tries += 1;
    }

    /// A try decided at `now` but not made (the window in front was no longer the one seen at the
    /// press, or it did not answer): still allowed in this loss of the front, but not within 3 s.
    fn not_made(&mut self, now: Instant) {
        self.last = Some(now);
    }
}

static COURSE: Mutex<Course> = Mutex::new(Course::new());

fn course() -> MutexGuard<'static, Course> {
    COURSE.lock().unwrap_or_else(|e| e.into_inner())
}

/// What is seen now, for game window `hwnd` (0: none).
fn see(hwnd: usize) -> Seen {
    let front = front::foreground();
    let mut process = 0;
    // SAFETY: plain queries. No window, or one that is gone: process 0, not minimised, not shown.
    let (minimised, visible, me, console) = unsafe {
        if front != 0 {
            wm::GetWindowThreadProcessId(front as HWND, &mut process);
        }
        (
            hwnd != 0 && wm::IsIconic(hwnd as HWND) != 0,
            hwnd != 0 && wm::IsWindowVisible(hwnd as HWND) != 0,
            GetCurrentProcessId(),
            GetConsoleWindow() as usize,
        )
    };
    Seen {
        on: asked(),
        ending: super::ENDING.load(Ordering::SeqCst),
        ours: hwnd,
        minimised,
        visible,
        front,
        front_root: front::root_owner(front),
        front_ours: front != 0 && process == me && front != console,
    }
}

/// At the game window's start (`hook`, on its own thread): with the switch on, the window kept as
/// the one to bring in front (the title's first top-level window while it lives), our message
/// registered, and one line saying so.
pub(super) fn window_start(hwnd: HWND) {
    if !asked() {
        return;
    }
    let hwnd = hwnd as usize;
    let _ = super::GAME_WINDOW.compare_exchange(0, hwnd, Ordering::Relaxed, Ordering::Relaxed);
    if super::GAME_WINDOW.load(Ordering::Relaxed) != hwnd {
        return;
    }
    let id = our_message();
    tracing::info!(
        hwnd = format_args!("{hwnd:#x}"),
        id = format_args!("{id:#x}"),
        "VICTORY_PAD_TAKES_FRONT=1: a pad button pressed while another program is in front brings the game window in front (one try each time it loses the front, at most one each 3 s)"
    );
}

/// On the input thread: a digital button was newly pressed on a host pad. If the rule says so, a
/// message goes to the game window, whose own thread makes the try ([`posted`]). One on its way
/// at a time.
pub(super) fn pressed() {
    if !asked() {
        return;
    }
    let hwnd = super::GAME_WINDOW.load(Ordering::Relaxed);
    if hwnd == 0 {
        return;
    }
    let message = our_message();
    if message == 0 {
        return;
    }
    let seen = see(hwnd);
    let now = Instant::now();
    {
        let mut course = course();
        if course.step(&seen, now) != Step::Bring {
            return;
        }
        // One on its way at a time; one the window's thread did not come to in time is let go.
        if course.posted.is_some_and(|(at, _)| now.saturating_duration_since(at) <= LATE) {
            return;
        }
        course.posted = Some((now, seen.front));
    }
    // SAFETY: a message of ours, no pointers in it.
    if unsafe { wm::PostMessageW(hwnd as HWND, message, 0, 0) } == 0 {
        // The window is gone, or its queue is full: nothing on its way.
        course().posted = None;
    }
}

/// Message `message` on window `hwnd`, on the window's own thread: ours is a press [`pressed`]
/// sent, and the try is made here. Whether it was ours (then the title does not see it). With the
/// switch off the message is not even looked at.
pub(super) fn posted(hwnd: HWND, message: u32) -> bool {
    if !asked() {
        return false;
    }
    let ours = our_message();
    if ours == 0 || message != ours {
        return false;
    }
    let hwnd = hwnd as usize;
    let seen = see(hwnd);
    let now = Instant::now();
    // (Not held over the calls below: the window's own focus messages come inside them.)
    let (judged, ms) = {
        let mut course = course();
        // The press that sent it, and the window in front then (none: an earlier message
        // answered it).
        let Some((at, judged)) = course.posted.take() else { return true };
        if hwnd != super::GAME_WINDOW.load(Ordering::Relaxed) {
            return true;
        }
        let late = now.saturating_duration_since(at);
        let ms = late.as_millis() as u64;
        if late > LATE {
            drop(course);
            tracing::info!(
                ms,
                hwnd = format_args!("{hwnd:#x}"),
                "a pad button pressed while the game window was not in front: left, the window's thread came to it more than 1 s after the press"
            );
            return true;
        }
        if course.step(&seen, now) != Step::Bring {
            return true;
        }
        (judged, ms)
    };
    // The program in front at the press: the one the try takes the front from.
    let named = front::named(judged);
    let made = bring(hwnd, judged);
    let tries = {
        let mut course = course();
        match made {
            Some(Made::Calls(_)) => course.tried(now),
            Some(Made::NotAnswering) | None => course.not_made(now),
        }
        course.tries
    };
    // In front now: a try is allowed at the next loss (3 s on at the soonest).
    let after = see(hwnd);
    course().step(&after, Instant::now());
    let frame = victory_gpu::frames_presented();
    match made {
        Some(Made::Calls(true)) => tracing::info!(
            tries,
            ms,
            frame,
            hwnd = format_args!("{hwnd:#x}"),
            front = ?named.program,
            front_class = ?named.class,
            "a pad button pressed while the game window was not in front: brought in front"
        ),
        Some(Made::Calls(false)) => tracing::warn!(
            tries,
            ms,
            frame,
            hwnd = format_args!("{hwnd:#x}"),
            front = ?named.program,
            front_class = ?named.class,
            "a pad button pressed while the game window was not in front: not brought in front, {} is in front; no other try until the game window was in front again",
            front::named(after.front)
        ),
        Some(Made::NotAnswering) => tracing::warn!(
            tries,
            ms,
            frame,
            hwnd = format_args!("{hwnd:#x}"),
            front = ?named.program,
            front_class = ?named.class,
            "a pad button pressed while the game window was not in front: no try, {named} in front does not answer (hung), so no call was made"
        ),
        None => tracing::info!(
            tries,
            ms,
            frame,
            hwnd = format_args!("{hwnd:#x}"),
            front = ?named.program,
            front_class = ?named.class,
            "a pad button pressed while the game window was not in front: no try, the window in front changed since the press ({} is in front)",
            front::named(after.front)
        ),
    }
    true
}

/// The try for game window `hwnd`, from window `judged`: the one in front when the press was seen
/// (0: none), on which the rule decided. The hand-over's `bring_in_front`, which makes it only
/// while `judged` is still in front (`None`: the player may have chosen another window since the
/// press) and answers (`Made::NotAnswering`: no call to a hung window); `Made::Calls(took)`: made,
/// and whether the game window, or a window it owns, is in front afterwards.
fn bring(hwnd: usize, judged: usize) -> Option<Made> {
    super::hand_over::bring_in_front(hwnd as HWND, judged)
}

/// A focus message (WM_ACTIVATE, WM_ACTIVATEAPP, WM_SIZE) on window `hwnd`, on its own thread:
/// the game window really in front again allows a try at its next loss of the front.
pub(super) fn focus_message(hwnd: HWND) {
    if !asked() || hwnd as usize != super::GAME_WINDOW.load(Ordering::Relaxed) {
        return;
    }
    let seen = see(hwnd as usize);
    course().step(&seen, Instant::now());
}

#[cfg(test)]
mod tests {
    use super::*;

    const OURS: usize = 0x100;
    const OTHER: usize = 0x300;
    /// A window of this process the game window does not own (the text entry dialog).
    const DIALOG: usize = 0x400;
    /// A window the game window owns (a dialog of the title's).
    const OWNED: usize = 0x500;
    /// A third program's window.
    const THIRD: usize = 0x600;

    fn secs(n: u64) -> Duration {
        Duration::from_secs(n)
    }

    /// Playing, after a click on another program: the game window shown and not minimised, the
    /// other program's window in front.
    fn behind() -> Seen {
        Seen {
            on: true,
            ending: false,
            ours: OURS,
            minimised: false,
            visible: true,
            front: OTHER,
            front_root: OTHER,
            front_ours: false,
        }
    }

    /// The game window in front.
    fn in_front() -> Seen {
        Seen { front: OURS, front_root: OURS, front_ours: true, ..behind() }
    }

    /// Every look the other tests use, for the "never" rules.
    fn every_look() -> [Seen; 6] {
        [
            behind(),
            in_front(),
            Seen { front: 0, front_root: 0, ..behind() },
            Seen { front: OWNED, front_root: OURS, front_ours: true, ..behind() },
            Seen { front: DIALOG, front_root: DIALOG, front_ours: true, ..behind() },
            Seen { visible: false, ..behind() },
        ]
    }

    #[test]
    fn a_press_with_another_program_in_front_brings_the_game_window() {
        assert_eq!(decide(&behind(), true, None), Step::Bring);
        // No window in front at all.
        assert_eq!(decide(&Seen { front: 0, front_root: 0, ..behind() }, true, None), Step::Bring);
        // Already in front, or a window it owns is (a dialog of the title's).
        assert_eq!(decide(&in_front(), true, None), Step::InFront);
        assert_eq!(decide(&Seen { front: OWNED, front_root: OURS, front_ours: true, ..behind() }, true, None), Step::InFront);
        // Another window of this process (the text entry dialog, owned by none): left in front.
        assert_eq!(decide(&Seen { front: DIALOG, front_root: DIALOG, front_ours: true, ..behind() }, true, None), Step::Not(Not::Ours));
        // The game window not shown (yet, or any more).
        assert_eq!(decide(&Seen { visible: false, ..behind() }, true, None), Step::Not(Not::Hidden));
    }

    #[test]
    fn never_with_the_switch_off() {
        assert!(!switch_on(None));
        for value in ["0", "", "true", "yes", " 1", "1 ", "01", "2"] {
            assert!(!switch_on(Some(OsStr::new(value))), "{value:?}");
        }
        assert!(switch_on(Some(OsStr::new("1"))));
        for look in every_look() {
            let off = Seen { on: false, ..look };
            for (armed, since) in [(true, None), (false, None), (true, Some(secs(60)))] {
                assert_eq!(decide(&off, armed, since), Step::Not(Not::Off), "{look:?}");
            }
            // Nor re-armed by a look with the switch off.
            let mut course = Course::new();
            course.tried(Instant::now());
            assert_eq!(course.step(&off, Instant::now() + secs(10)), Step::Not(Not::Off));
            assert!(!course.armed);
        }
    }

    #[test]
    fn never_while_minimised() {
        for look in every_look() {
            let minimised = Seen { minimised: true, ..look };
            for (armed, since) in [(true, None), (true, Some(secs(60))), (false, None)] {
                assert_eq!(decide(&minimised, armed, since), Step::Not(Not::Minimised), "{look:?}");
            }
        }
        // Minimised while it is the foreground window: not really in front, no try allowed again.
        let t = Instant::now();
        let mut course = Course::new();
        assert_eq!(course.step(&behind(), t), Step::Bring);
        course.tried(t);
        assert_eq!(course.step(&Seen { minimised: true, ..in_front() }, t + secs(5)), Step::Not(Not::Minimised));
        assert!(!course.armed);
        assert_eq!(course.step(&behind(), t + secs(6)), Step::Spent);
    }

    #[test]
    fn never_while_the_game_ends_or_without_its_window() {
        for look in every_look() {
            let ending = Seen { ending: true, ..look };
            assert_eq!(decide(&ending, true, None), Step::Not(Not::Ending), "{look:?}");
            assert_eq!(decide(&Seen { minimised: true, ..ending }, true, Some(secs(60))), Step::Not(Not::Ending));
            // The window gone (WM_NCDESTROY), or not made yet.
            assert_eq!(decide(&Seen { ours: 0, ..look }, true, None), Step::Not(Not::NoWindow), "{look:?}");
        }
        // Being ended: no try, however long after the last.
        let mut course = Course::new();
        assert_eq!(course.step(&Seen { ending: true, ..behind() }, Instant::now()), Step::Not(Not::Ending));
        assert!(course.armed && course.tries == 0);
    }

    #[test]
    fn at_most_one_try_each_three_seconds() {
        assert_eq!(decide(&behind(), true, Some(Duration::ZERO)), Step::TooSoon);
        assert_eq!(decide(&behind(), true, Some(Duration::from_millis(2_999))), Step::TooSoon);
        assert_eq!(decide(&behind(), true, Some(SPACING)), Step::Bring);
        let t = Instant::now();
        let mut course = Course::new();
        assert_eq!(course.step(&behind(), t), Step::Bring);
        course.tried(t);
        // It took: in front again, and lost again at once (another click).
        assert_eq!(course.step(&in_front(), t + Duration::from_millis(50)), Step::InFront);
        assert_eq!(course.step(&behind(), t + Duration::from_millis(500)), Step::TooSoon);
        assert_eq!(course.step(&behind(), t + Duration::from_millis(2_999)), Step::TooSoon);
        // The first press 3 s after the try brings it in front again.
        assert_eq!(course.step(&behind(), t + SPACING), Step::Bring);
        course.tried(t + SPACING);
        assert_eq!(course.tries, 2);
        // A clock read before the last try's (on another thread): too soon, not a wrap.
        assert_eq!(course.step(&in_front(), t + secs(4)), Step::InFront);
        assert_eq!(course.step(&behind(), t), Step::TooSoon);
    }

    #[test]
    fn one_try_each_loss_of_the_front_and_another_only_after_a_real_return() {
        let t = Instant::now();
        let mut course = Course::new();
        assert_eq!(course.step(&behind(), t), Step::Bring);
        course.tried(t);
        // The try did not take: later presses in the same loss do nothing, however late.
        for later in [1, 3, 5, 60, 3_600] {
            assert_eq!(course.step(&behind(), t + secs(later)), Step::Spent, "{later}");
        }
        // Another program, or none, in front now: the same loss.
        assert_eq!(course.step(&Seen { front: THIRD, front_root: THIRD, ..behind() }, t + secs(61)), Step::Spent);
        assert_eq!(course.step(&Seen { front: 0, front_root: 0, ..behind() }, t + secs(62)), Step::Spent);
        // No return: the text entry dialog in front, or the game window hidden or minimised.
        let dialog = Seen { front: DIALOG, front_root: DIALOG, front_ours: true, ..behind() };
        assert_eq!(course.step(&dialog, t + secs(63)), Step::Not(Not::Ours));
        assert_eq!(course.step(&Seen { visible: false, ..behind() }, t + secs(64)), Step::Not(Not::Hidden));
        assert_eq!(course.step(&Seen { minimised: true, ..in_front() }, t + secs(65)), Step::Not(Not::Minimised));
        assert_eq!(course.step(&behind(), t + secs(66)), Step::Spent);
        assert!(!course.armed);
        // Really in front again (a click, or a window it owns): a try at the next loss.
        assert_eq!(course.step(&Seen { front: OWNED, front_root: OURS, front_ours: true, ..behind() }, t + secs(70)), Step::InFront);
        assert!(course.armed);
        assert_eq!(course.step(&behind(), t + secs(71)), Step::Bring);
        course.tried(t + secs(71));
        assert_eq!(course.step(&behind(), t + secs(80)), Step::Spent);
        assert_eq!(course.step(&in_front(), t + secs(81)), Step::InFront);
        assert_eq!(course.step(&behind(), t + secs(82)), Step::Bring);
        assert_eq!(course.tries, 2);
    }

    /// The window in front changed between the press and the try (the player chose another one
    /// after pressing): no try made, so the loss of the front is still open, but none within 3 s.
    #[test]
    fn a_try_not_made_keeps_the_loss_open_and_still_waits_three_seconds() {
        let t = Instant::now();
        let mut course = Course::new();
        assert_eq!(course.step(&behind(), t), Step::Bring);
        course.not_made(t);
        assert!(course.armed);
        assert_eq!(course.tries, 0);
        assert_eq!(course.step(&behind(), t + Duration::from_millis(500)), Step::TooSoon);
        assert_eq!(course.step(&behind(), t + SPACING), Step::Bring);
        course.tried(t + SPACING);
        assert_eq!((course.armed, course.tries), (false, 1));
        assert_eq!(course.step(&behind(), t + secs(10)), Step::Spent);
    }

    /// A look made here, with no game window: every value read from the system, nothing tried.
    #[test]
    fn a_look_without_a_game_window_tries_nothing() {
        let seen = see(0);
        assert_eq!((seen.ours, seen.minimised, seen.visible), (0, false, false));
        assert!(matches!(decide(&seen, true, None), Step::Not(Not::Off | Not::Ending | Not::NoWindow)));
    }
}
