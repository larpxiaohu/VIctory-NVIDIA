//! `VICTORY_FRONT_AT_START=1`: the game window brought in front once at its start, when what is
//! in front is not a program the player chose. Started from a terminal window, a new process's
//! window can be refused the system's foreground (Windows' foreground lock): the game window
//! then starts behind that window, where DLSS Frame Generation shows no frame of its own, until
//! something brings it in front. Never when another program is in front, but by the restart arm
//! below.
//!
//! - At the game process's start ([`remember`], for `victory run` and `victory play` alike): the
//!   window in front is remembered, with the root owner of this process's console window and the
//!   system's tick count.
//! - At the game window's start ([`window_start`], from `hook`, on the window's own thread): it
//!   is brought in front ([`bring_in_front`]) if it is not in front, and what is in front
//!   ([`kind`]) is a console or terminal window, the desktop, a taskbar or no window at all, and:
//!   - it is the window remembered at the start (not for no window), or
//!   - no keyboard or mouse input came since the start (a pad's does not count): after a restart
//!     from the F1 menu the old game window was in front at the start, and as it closed Windows
//!     gave the front to the window behind it, or the desktop, or nothing.
//!
//!   The restart arm: with `VICTORY_MENU_RESTART` in this process's environment at its start
//!   (the F1 menu's SAVE AND RESTART and PRELOAD SHADERS set it for the new start, to the old
//!   process's tick count at the menu press) and no keyboard or mouse input since that press,
//!   from whatever window is in front (a folder window came in front as the old game window
//!   closed). One touch of either turns it off, in the seconds before our start too.
//!
//!   The rule is [`decide`]. If that did not take, one more try at most, half a second later
//!   ([`timer`]) and within the window's first 3 s. Never again in this process.
//! - [`bring_in_front`] makes no call when another window than the one judged is in front by
//!   then (a click in between), or when the window in front does not answer (a hung thread would
//!   stall the game's start).
//! - One line for the decision and its outcome (INFO, or WARN when it failed).

use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::System::Console::GetConsoleWindow;
use windows_sys::Win32::System::SystemInformation::GetTickCount;
use windows_sys::Win32::System::Threading::{AttachThreadInput, GetCurrentThreadId};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetLastInputInfo, LASTINPUTINFO};
use windows_sys::Win32::UI::WindowsAndMessaging as wm;

use victory_gpu::front::{self, Named};

/// Tries at most: the first at the window's start, and one more.
const TRIES: u32 = 2;
/// A second try only within this much of the game window's life.
const WITHIN: Duration = Duration::from_secs(3);
/// The second look comes this long after the first try, in ms.
const AGAIN_AFTER_MS: u32 = 500;
/// Our timer's id on the game window (not one a title would pick).
const TIMER: usize = 0x5643_4654;

/// The classes of console and terminal windows: the system's console host's, and Windows
/// Terminal's.
const CONSOLE_CLASSES: [&str; 2] = ["ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS"];
/// The classes of the desktop shell's windows.
const DESKTOP_CLASSES: [&str; 2] = ["Progman", "WorkerW"];
/// The classes of the taskbars (the main screen's, and the others').
const TASKBAR_CLASSES: [&str; 2] = ["Shell_TrayWnd", "Shell_SecondaryTrayWnd"];

/// What [`remember`] saw at the game process's start.
#[derive(Clone, Copy, Debug)]
struct Remembered {
    /// The window in front (0: none).
    window: usize,
    /// The root owner of this process's console window (0: no console window).
    console_root: usize,
    /// The system's tick count (ms): keyboard or mouse input after it is input since the start.
    tick: u32,
    /// A start the F1 menu made ([`MENU_RESTART`]): the tick from which the restart arm asks for
    /// no keyboard or mouse input ([`restart_tick`]). `None`: not such a start.
    restart: Option<u32>,
}

/// Set for a start the F1 menu makes (SAVE AND RESTART, PRELOAD SHADERS), to the old process's
/// tick count (`GetTickCount`, decimal ms) at the menu press. Read once, at [`remember`].
const MENU_RESTART: &str = "VICTORY_MENU_RESTART";

/// The tick from which the restart arm asks for no keyboard or mouse input, from
/// [`MENU_RESTART`]'s `value`: the menu press's tick it carries; `start` (this process's start)
/// for a value that is not a tick, such as an older build's `1`. `None`: not a restart (unset,
/// empty, or `0`, the switches' "off"; a tick of 0 would also let any input through once the
/// count is past half its range).
fn restart_tick(value: Option<&str>, start: u32) -> Option<u32> {
    let value = value?.trim();
    match value.parse::<u32>() {
        _ if value.is_empty() => None,
        Ok(0) => None,
        Ok(1) | Err(_) => Some(start),
        Ok(tick) => Some(tick),
    }
}

/// Set by [`remember`] when the switch is on; the hand-over does nothing without it.
static REMEMBERED: OnceLock<Remembered> = OnceLock::new();

/// `VICTORY_FRONT_AT_START=1`; unset or anything else: nothing is done. Read once.
fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FRONT_AT_START").is_some_and(|v| v == "1"))
}

/// At the game process's start, before the title is loaded: remembers the window in front, what
/// kind of window it is, and the time, with one line (`VICTORY_FRONT_AT_START=1`; otherwise
/// nothing).
pub(super) fn remember() {
    if !asked() || REMEMBERED.get().is_some() {
        return;
    }
    // SAFETY: plain queries (no console window: none).
    let (tick, console_window) = unsafe { (GetTickCount(), GetConsoleWindow() as usize) };
    let window = front::foreground();
    let console_root = front::root_owner(console_window);
    let restart = restart_tick(std::env::var(MENU_RESTART).ok().as_deref(), tick);
    let _ = REMEMBERED.set(Remembered { window, console_root, tick, restart });
    let named = front::named(window);
    tracing::info!(
        hwnd = format_args!("{window:#x}"),
        kind = kind(window, &named.class, console_root).words(),
        restarted = restart.is_some(),
        start_tick = tick,
        restart_tick = restart.unwrap_or(0),
        "hand-over at the start: {named} is in front as the game process starts (remembered)"
    );
}

/// The hand-over's course in this process.
struct Course {
    /// The game window (0: not made yet): the title's first top-level window, the only one.
    window: usize,
    /// When it was made.
    born: Option<Instant>,
    /// Tries made.
    tries: u32,
    /// What it was brought from, named at the first try, what kind of window that was, and why
    /// it could be.
    from: Option<(Named, Kind, By)>,
    /// Decided: nothing more in this process.
    done: bool,
}

static COURSE: Mutex<Course> = Mutex::new(Course { window: 0, born: None, tries: 0, from: None, done: false });

fn course() -> MutexGuard<'static, Course> {
    COURSE.lock().unwrap_or_else(|e| e.into_inner())
}

/// At the game window's start (`hook`, on the window's thread): the first look.
pub(super) fn window_start(hwnd: HWND) {
    if REMEMBERED.get().is_none() {
        return;
    }
    {
        let mut course = course();
        if course.window != 0 {
            return;
        }
        course.window = hwnd as usize;
        course.born = Some(Instant::now());
    }
    look(hwnd);
}

/// WM_TIMER with `id` on window `hwnd`: ours is the second look. Whether it was ours (then the
/// title's procedure does not see it).
pub(super) fn timer(hwnd: HWND, id: usize) -> bool {
    if id != TIMER || REMEMBERED.get().is_none() {
        return false;
    }
    // SAFETY: our timer on this window, from this thread.
    unsafe { wm::KillTimer(hwnd, TIMER) };
    look(hwnd);
    true
}

/// The tick count of the last keyboard or mouse input to this session (`None`: not known).
fn last_input() -> Option<u32> {
    let mut info = LASTINPUTINFO { cbSize: size_of::<LASTINPUTINFO>() as u32, dwTime: 0 };
    // SAFETY: a sized structure for the answer.
    (unsafe { GetLastInputInfo(&mut info) } != 0).then_some(info.dwTime)
}

/// Whether no keyboard or mouse input came after tick `start`, the last having come at tick
/// `last` (`None`: not known, so not quiet). Ticks wrap after 49.7 days: compared by their
/// difference.
fn quiet_since(start: u32, last: Option<u32>) -> bool {
    last.is_some_and(|last| last.wrapping_sub(start) as i32 <= 0)
}

/// A look: decides from what is seen now, acts, and writes the one line once decided.
fn look(hwnd: HWND) {
    let Some(remembered) = REMEMBERED.get().copied() else { return };
    let (tries, age) = {
        let course = course();
        if course.done || course.window != hwnd as usize {
            return;
        }
        (course.tries, course.born.map_or(Duration::ZERO, |born| born.elapsed()))
    };
    let window = front::foreground();
    let named = front::named(window);
    let last = last_input();
    let seen = Seen {
        remembered: remembered.window,
        front: window,
        front_root: front::root_owner(window),
        class: &named.class,
        console_root: remembered.console_root,
        quiet: quiet_since(remembered.tick, last),
        restart_quiet: remembered.restart.is_some_and(|tick| quiet_since(tick, last)),
        ours: hwnd as usize,
        age,
        tries,
    };
    let (kind, by) = match decide(&seen) {
        Step::Bring(kind, by) => (kind, by),
        step => {
            let from = {
                let mut course = course();
                course.done = true;
                course.from.take()
            };
            said(step, window, &named, from.as_ref(), tries, age, hwnd);
            return;
        }
    };
    let took = match bring_in_front(hwnd, window) {
        Some(Made::Calls(took)) => took,
        made => {
            // No call made: another window came in front after the decision, or the one judged
            // does not answer. Done, as decided.
            course().done = true;
            let (ms, hwnd, arm) = (age.as_millis() as u64, format!("{:#x}", hwnd as usize), by.arm());
            if made.is_none() {
                let now = front::named(front::foreground());
                tracing::info!(tries, ms, hwnd = %hwnd, by = by.words(),
                    "hand-over at the start{arm}: left behind: the window in front changed as the hand-over began ({now} in front)");
            } else {
                tracing::warn!(tries, ms, hwnd = %hwnd, by = by.words(),
                    "hand-over at the start{arm}: left behind: {named} in front does not answer (hung), so no call was made");
            }
            return;
        }
    };
    let (tries, (from, kind, by)) = {
        let mut course = course();
        course.tries += 1;
        let from = course.from.get_or_insert_with(|| (named.clone(), kind, by)).clone();
        (course.tries, from)
    };
    // SAFETY: a timer on our window, whose WM_TIMER `window_proc` hands to [`timer`].
    let again = !took && tries < TRIES && unsafe { wm::SetTimer(hwnd, TIMER, AGAIN_AFTER_MS, None) } != 0;
    if again {
        return;
    }
    course().done = true;
    let now = front::named(front::foreground());
    let (ms, hwnd) = (age.as_millis() as u64, format!("{:#x}", hwnd as usize));
    let arm = by.arm();
    if took {
        tracing::info!(tries, ms, hwnd = %hwnd, front = ?from.program, by = by.words(),
            "hand-over at the start{arm}: brought in front from {}", kind.brought_from(by, &from.class));
    } else if tries < TRIES {
        tracing::warn!(tries, ms, hwnd = %hwnd, by = by.words(),
            "hand-over at the start{arm}: failed after 1 try: {now} still in front, and no timer for a second try");
    } else {
        tracing::warn!(tries, ms, hwnd = %hwnd, by = by.words(), "hand-over at the start{arm}: failed after {tries} tries: {now} still in front");
    }
}

/// The line of a look that decided without a try (`step`, not [`Step::Bring`]): window `front`
/// (0: none), `named`, is in front; `from` is what the first try was made from (none without one).
fn said(step: Step, front: usize, named: &Named, from: Option<&(Named, Kind, By)>, tries: u32, age: Duration, hwnd: HWND) {
    let (ms, hwnd) = (age.as_millis() as u64, format!("{:#x}", hwnd as usize));
    // (The arm the first try was made by, said when it is the restart arm.)
    let arm = from.map_or("", |(_, _, by)| by.arm());
    match (step, from) {
        (Step::InFront, Some((from, kind, by))) => tracing::info!(tries, ms, hwnd = %hwnd, front = ?from.program, by = by.words(),
            "hand-over at the start{arm}: in front at the second look, after 1 try from {}", kind.brought_from(*by, &from.class)),
        (Step::InFront, None) => {
            tracing::info!(tries, ms, hwnd = %hwnd, "hand-over at the start: not needed, the game window is in front")
        }
        (Step::Leave(Left::Program), _) => tracing::info!(tries, ms, hwnd = %hwnd,
            "hand-over at the start: left behind: {named} in front, a program, not the launch's console, the desktop or the taskbar"),
        (Step::Leave(Left::Input), _) if front == 0 => tracing::info!(tries, ms, hwnd = %hwnd,
            "hand-over at the start: left behind: no window in front, and keyboard or mouse input came since the game process started"),
        (Step::Leave(Left::Input), _) => tracing::info!(tries, ms, hwnd = %hwnd,
            "hand-over at the start: left behind: {named} in front, not the window in front as the game process started, and keyboard or mouse input came since"),
        (Step::Failed, _) => tracing::warn!(tries, ms, hwnd = %hwnd,
            "hand-over at the start{arm}: failed after {tries} try: {named} in front, and the second look came after the window's first 3 s"),
        (Step::Bring(..), _) => {}
    }
}

/// What [`bring_in_front`] did, the window judged being still in front.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Made {
    /// The calls were made: whether the game window, or a window it owns, is in front afterwards.
    Calls(bool),
    /// No call: the window in front does not answer ([`answers`]).
    NotAnswering,
}

/// How long the window in front may take to answer before the hand-over leaves it, in ms.
const ANSWER_MS: u32 = 100;

/// Brings window `hwnd` (ours, a top-level one) in front as the test harness does: this
/// thread's input attached to the foreground window's thread for the calls (Windows lets a
/// thread that shares the foreground's input set the foreground window), restored if
/// minimised, put on top and made the foreground window; the input detached again on every
/// path. No key press is simulated. Called on the thread that owns `hwnd`. The one place that
/// does this.
///
/// `judged` is the window in front the decision was made on (0: none). If another one is in
/// front by now (a click in between), nothing is done: `None`; asked before the probe and again
/// after it, which can take [`ANSWER_MS`]. If it does not answer ([`answers`]: the calls would
/// wait for its thread), no call is made either.
pub(super) fn bring_in_front(hwnd: HWND, judged: usize) -> Option<Made> {
    /// This thread's input attached to another's, detached when dropped.
    struct Attached(u32, u32);
    impl Drop for Attached {
        fn drop(&mut self) {
            // SAFETY: undoes the attachment made below.
            unsafe { AttachThreadInput(self.0, self.1, 0) };
        }
    }
    // SAFETY: plain calls on a window of this thread; the attachment is undone by `Attached`.
    unsafe {
        let me = GetCurrentThreadId();
        let front = wm::GetForegroundWindow();
        if front as usize != judged {
            return None;
        }
        if !front.is_null() {
            if !answers(front) {
                return Some(Made::NotAnswering);
            }
            // (The probe can take up to ANSWER_MS: a window clicked meanwhile is the player's.)
            if wm::GetForegroundWindow() != front {
                return None;
            }
        }
        let theirs = if front.is_null() { 0 } else { wm::GetWindowThreadProcessId(front, std::ptr::null_mut()) };
        let attached = (theirs != 0 && theirs != me && AttachThreadInput(me, theirs, 1) != 0).then(|| Attached(me, theirs));
        if wm::IsIconic(hwnd) != 0 {
            wm::ShowWindow(hwnd, wm::SW_RESTORE);
        }
        wm::BringWindowToTop(hwnd);
        wm::SetForegroundWindow(hwnd);
        drop(attached);
    }
    let now = front::foreground();
    Some(Made::Calls(front::counts_as_ours(now, front::root_owner(now), hwnd as usize)))
}

/// Whether window `hwnd` answers: Windows does not take it for hung, and it answers a WM_NULL
/// within [`ANSWER_MS`]. Waits that long at most, this thread doing nothing else meanwhile: a
/// hung console, terminal or shell must not stall the game's start.
fn answers(hwnd: HWND) -> bool {
    // SAFETY: plain calls; the answer itself is not read.
    unsafe {
        wm::IsHungAppWindow(hwnd) == 0
            && wm::SendMessageTimeoutW(hwnd, wm::WM_NULL, 0, 0, wm::SMTO_ABORTIFHUNG | wm::SMTO_BLOCK, ANSWER_MS, std::ptr::null_mut())
                != 0
    }
}

/// What a look sees, all of it read on the game window's thread.
#[derive(Clone, Copy, Debug)]
struct Seen<'a> {
    /// The window in front as the game process started (0: none).
    remembered: usize,
    /// The window in front now (0: none), its root owner, and its class.
    front: usize,
    front_root: usize,
    class: &'a str,
    /// The root owner of this process's console window (0: none).
    console_root: usize,
    /// No keyboard or mouse input since the game process's start.
    quiet: bool,
    /// A start the F1 menu made ([`MENU_RESTART`]), and no keyboard or mouse input since its
    /// menu press (or, without its tick, since this process's start).
    restart_quiet: bool,
    /// The game window.
    ours: usize,
    /// The game window's age, and the tries made so far.
    age: Duration,
    tries: u32,
}

/// What kind of window is in front, for the hand-over ([`kind`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// A console or terminal window ([`console`]).
    Console,
    /// The desktop shell's window.
    Desktop,
    /// A taskbar.
    Taskbar,
    /// No window in front.
    Nothing,
    /// Any other window: a program's, one the player chose. Left for the game window only by the
    /// restart arm.
    Program,
}

impl Kind {
    fn words(self) -> &'static str {
        match self {
            Kind::Console => "a console or terminal window",
            Kind::Desktop => "the desktop",
            Kind::Taskbar => "the taskbar",
            Kind::Nothing => "no window",
            Kind::Program => "a program's window",
        }
    }

    /// What the game window was brought in front from, for the line (`by`: why it could be;
    /// `class`: the window's class, none for no window).
    fn brought_from(self, by: By, class: &str) -> String {
        let what = match (self, by) {
            (Kind::Console, By::Remembered) => "the launch's console",
            (kind, _) => kind.words(),
        };
        if class.is_empty() { what.to_owned() } else { format!("{what} ({class})") }
    }
}

/// What kind of window `front` (class `class`) is, this process's console window having root
/// owner `console_root`.
fn kind(front: usize, class: &str, console_root: usize) -> Kind {
    if front == 0 {
        Kind::Nothing
    } else if console(class, front, console_root) {
        Kind::Console
    } else if DESKTOP_CLASSES.contains(&class) {
        Kind::Desktop
    } else if TASKBAR_CLASSES.contains(&class) {
        Kind::Taskbar
    } else {
        Kind::Program
    }
}

/// What a look does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// Bring the game window in front (try `tries + 1`) from what is in front, for this reason.
    Bring(Kind, By),
    /// The game window, or a window it owns, is in front: done.
    InFront,
    /// Left behind: done.
    Leave(Left),
    /// The tries are used up, or the window's first seconds are over: done.
    Failed,
}

/// Why what is in front may be left for the game window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum By {
    /// It was in front as the game process started.
    Remembered,
    /// No keyboard or mouse input came since the game process's start.
    Quiet,
    /// The restart arm: a start the F1 menu made, and no keyboard or mouse input since its menu
    /// press; from whatever window is in front.
    Restart,
}

impl By {
    fn words(self) -> &'static str {
        match self {
            By::Remembered => "it was in front as the game process started",
            By::Quiet => "no keyboard or mouse input since the game process started",
            By::Restart => "the restart arm: VICTORY_MENU_RESTART set, and no keyboard or mouse input since the menu press",
        }
    }

    /// Said after "hand-over at the start" in the lines of a try the restart arm decided.
    fn arm(self) -> &'static str {
        match self {
            By::Restart => " (the restart arm)",
            _ => "",
        }
    }
}

/// Why the game window is left behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Left {
    /// A program's window is in front: one the player chose, input or not (the restart arm
    /// aside).
    Program,
    /// A console or terminal window, the desktop, a taskbar or no window, but not the window of
    /// the start (or no window at all), and keyboard or mouse input came since the start.
    Input,
}

/// The hand-over's rule. Bring the game window in front only if it is not in front; a console or
/// terminal window, the desktop, a taskbar or no window is in front ([`kind`]); that is the
/// window of the game process's start (a window, not none) or no keyboard or mouse input came
/// since then; and it is the first try, or the second within the window's first 3 s. The restart
/// arm, where those do not hold: a start the F1 menu made, with no keyboard or mouse input since
/// its menu press, takes the front from whatever window is in front.
fn decide(s: &Seen) -> Step {
    if front::counts_as_ours(s.front, s.front_root, s.ours) {
        return Step::InFront;
    }
    let kind = kind(s.front, s.class, s.console_root);
    let by = if kind != Kind::Program && kind != Kind::Nothing && s.front == s.remembered {
        By::Remembered
    } else if kind != Kind::Program && s.quiet {
        By::Quiet
    } else if s.restart_quiet {
        By::Restart
    } else if kind == Kind::Program {
        return Step::Leave(Left::Program);
    } else {
        return Step::Leave(Left::Input);
    };
    if s.tries >= TRIES || s.age > WITHIN {
        return Step::Failed;
    }
    Step::Bring(kind, by)
}

/// Whether window `hwnd` of class `class` is a console or terminal window: a console host's or
/// Windows Terminal's, or the root owner of this process's console window (`console_root`;
/// another terminal hosts that one).
fn console(class: &str, hwnd: usize, console_root: usize) -> bool {
    CONSOLE_CLASSES.contains(&class) || (console_root != 0 && hwnd == console_root)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OURS: usize = 0x100;
    const CONSOLE: usize = 0x200;
    const OTHER: usize = 0x300;
    const OLD_GAME: usize = 0x500;
    const SHELL: usize = 0x600;

    /// At the game window's start, behind the launch's console: the console window in front,
    /// the one remembered at the process's start, and keyboard input since (the mode typed).
    fn behind_the_console() -> Seen<'static> {
        Seen {
            remembered: CONSOLE,
            front: CONSOLE,
            front_root: CONSOLE,
            class: "ConsoleWindowClass",
            console_root: 0,
            quiet: false,
            restart_quiet: false,
            ours: OURS,
            age: Duration::ZERO,
            tries: 0,
        }
    }

    /// After a restart from the F1 menu: the old game window was in front at the process's
    /// start, `class` is in front now, and no keyboard or mouse input came since (without
    /// `VICTORY_MENU_RESTART`).
    fn after_a_restart(front: usize, class: &'static str) -> Seen<'static> {
        Seen { remembered: OLD_GAME, front, front_root: front, class, quiet: true, ..behind_the_console() }
    }

    /// The restart arm: a start the F1 menu made (`VICTORY_MENU_RESTART`) with no keyboard or
    /// mouse input since its menu press takes the front from whatever window is in front, a
    /// program's too (a folder window came in front as the old game window closed). One mouse
    /// move or key since the press turns it off; without the variable nothing changes.
    #[test]
    fn a_menu_restart_takes_the_front_from_any_window_until_an_input() {
        let restart = Seen { restart_quiet: true, ..after_a_restart(OTHER, "OtherBrowserClass") };
        // A browser-like window in front, no input since the press: handed over.
        assert_eq!(decide(&restart), Step::Bring(Kind::Program, By::Restart));
        assert_eq!(decide(&Seen { class: "OtherFolderClass", ..restart }), Step::Bring(Kind::Program, By::Restart));
        // The old game window still in front.
        assert_eq!(decide(&Seen { front: OLD_GAME, front_root: OLD_GAME, class: "TitleClass", ..restart }), Step::Bring(Kind::Program, By::Restart));
        // One mouse move since the press (`restart_quiet` then false): no.
        assert_eq!(decide(&Seen { quiet: false, restart_quiet: false, ..restart }), Step::Leave(Left::Program));
        // No restart variable, a browser in front, no input: no (as before).
        assert_eq!(decide(&Seen { restart_quiet: false, ..restart }), Step::Leave(Left::Program));
        // Where the other arms hold they decide, as before.
        assert_eq!(decide(&Seen { restart_quiet: true, ..after_a_restart(CONSOLE, "ConsoleWindowClass") }), Step::Bring(Kind::Console, By::Quiet));
        assert_eq!(decide(&Seen { restart_quiet: true, ..after_a_restart(0, "") }), Step::Bring(Kind::Nothing, By::Quiet));
        // Already in front: nothing to do.
        assert_eq!(decide(&Seen { front: OURS, front_root: OURS, class: "TitleClass", ..restart }), Step::InFront);
        // The same limits: two tries within the window's first 3 s.
        let second = Seen { tries: 1, age: Duration::from_millis(500), ..restart };
        assert_eq!(decide(&second), Step::Bring(Kind::Program, By::Restart));
        assert_eq!(decide(&Seen { age: Duration::from_millis(3_001), ..second }), Step::Failed);
        assert_eq!(decide(&Seen { tries: 2, ..second }), Step::Failed);
        // Its lines say so.
        assert_eq!(By::Restart.arm(), " (the restart arm)");
        assert_eq!((By::Remembered.arm(), By::Quiet.arm()), ("", ""));
        assert_eq!(Kind::Program.brought_from(By::Restart, "OtherFolderClass"), "a program's window (OtherFolderClass)");
    }

    /// The restart arm counts input from the menu press, whose tick `VICTORY_MENU_RESTART`
    /// carries: the restart waits a few seconds and runs the launcher before this process starts,
    /// and a window clicked in that gap is one the player chose.
    #[test]
    fn the_restart_arm_counts_input_from_the_menu_press() {
        // The old process's tick at the press, and this process's at its start.
        let (press, start) = (10_000, 13_000);
        let tick = restart_tick(Some("10000"), start).unwrap();
        assert_eq!(tick, press);
        // Input in the gap between the press and our start: no.
        assert!(!quiet_since(tick, Some(12_000)));
        // Input only before the press: yes (at it too).
        assert!(quiet_since(tick, Some(9_000)));
        assert!(quiet_since(tick, Some(press)));
        // Across the tick count's wrap: a press just before it, input just after it is in the gap;
        // input before the press is not.
        let late = restart_tick(Some(&(u32::MAX - 1_000).to_string()), 2_000).unwrap();
        assert!(!quiet_since(late, Some(500)));
        assert!(quiet_since(late, Some(u32::MAX - 2_000)));
        // Not a tick (an older build's "1", or not a number): this process's start's tick, so
        // input in the gap is not seen, input after our start is.
        for value in ["1", "yes", "-5", " "] {
            let fallback = restart_tick(Some(value), start);
            assert_eq!(fallback, if value.trim().is_empty() { None } else { Some(start) }, "{value:?}");
        }
        assert!(quiet_since(start, Some(12_000)));
        assert!(!quiet_since(start, Some(13_001)));
        // Spaces around a tick are let go.
        assert_eq!(restart_tick(Some(" 10000 "), start), Some(press));
        // Unset, empty, or 0 (the switches' "off"): not a restart.
        assert_eq!(restart_tick(None, start), None);
        assert_eq!(restart_tick(Some(""), start), None);
        assert_eq!(restart_tick(Some("0"), start), None);
        assert_eq!(restart_tick(Some("00"), start), None);
    }

    /// The window in front is read again right before the calls: another window than the one
    /// judged (here none can be: no window has that handle), and nothing is done.
    #[test]
    fn nothing_is_done_when_the_window_in_front_changed() {
        assert_eq!(bring_in_front(std::ptr::null_mut(), usize::MAX), None);
    }

    #[test]
    fn the_front_is_taken_from_the_console_of_the_start() {
        let start = behind_the_console();
        assert_eq!(decide(&start), Step::Bring(Kind::Console, By::Remembered));
        assert_eq!(decide(&Seen { quiet: true, ..start }), Step::Bring(Kind::Console, By::Remembered));
        // Windows Terminal's window.
        assert_eq!(decide(&Seen { class: "CASCADIA_HOSTING_WINDOW_CLASS", ..start }), Step::Bring(Kind::Console, By::Remembered));
        // Another terminal: the root owner of our own console window.
        assert_eq!(decide(&Seen { class: "OtherTerminalClass", console_root: CONSOLE, ..start }), Step::Bring(Kind::Console, By::Remembered));
        // A window of that class whose root owner is not our console's.
        assert_eq!(decide(&Seen { class: "OtherTerminalClass", console_root: OTHER, ..start }), Step::Leave(Left::Program));
        // Already in front, or a window it owns is.
        assert_eq!(decide(&Seen { front: OURS, front_root: OURS, class: "TitleClass", ..start }), Step::InFront);
        assert_eq!(decide(&Seen { front: 0x400, front_root: OURS, class: "#32770", ..start }), Step::InFront);
        // Another console clicked while the game loaded (input since the start).
        assert_eq!(decide(&Seen { front: OTHER, front_root: OTHER, ..start }), Step::Leave(Left::Input));
    }

    /// (a) A restart from the F1 menu: the old game window was in front as the new process
    /// started, and the console behind it came in front when it closed. Without keyboard or mouse
    /// input since the start a console in front is left for the game window; with input, only
    /// the window of the start.
    #[test]
    fn without_input_since_the_start_a_console_in_front_is_left() {
        let restart = after_a_restart(CONSOLE, "ConsoleWindowClass");
        assert_eq!(decide(&restart), Step::Bring(Kind::Console, By::Quiet));
        assert_eq!(decide(&Seen { class: "CASCADIA_HOSTING_WINDOW_CLASS", ..restart }), Step::Bring(Kind::Console, By::Quiet));
        // No window in front at the start either.
        assert_eq!(decide(&Seen { remembered: 0, ..restart }), Step::Bring(Kind::Console, By::Quiet));
        // With keyboard or mouse input since: left there.
        assert_eq!(decide(&Seen { quiet: false, ..restart }), Step::Leave(Left::Input));
        assert_eq!(decide(&Seen { remembered: 0, quiet: false, ..restart }), Step::Leave(Left::Input));
    }

    /// (b) The desktop and (c) a taskbar in front: left for the game window when they were in
    /// front at the start, or with no keyboard or mouse input since.
    #[test]
    fn the_desktop_and_the_taskbar_are_left_as_a_console_is() {
        for class in ["Progman", "WorkerW"] {
            let restart = after_a_restart(SHELL, class);
            assert_eq!(decide(&restart), Step::Bring(Kind::Desktop, By::Quiet), "{class}");
            assert_eq!(decide(&Seen { quiet: false, ..restart }), Step::Leave(Left::Input), "{class}");
            assert_eq!(decide(&Seen { remembered: SHELL, quiet: false, ..restart }), Step::Bring(Kind::Desktop, By::Remembered), "{class}");
        }
        for class in ["Shell_TrayWnd", "Shell_SecondaryTrayWnd"] {
            let restart = after_a_restart(SHELL, class);
            assert_eq!(decide(&restart), Step::Bring(Kind::Taskbar, By::Quiet), "{class}");
            assert_eq!(decide(&Seen { quiet: false, ..restart }), Step::Leave(Left::Input), "{class}");
            assert_eq!(decide(&Seen { remembered: SHELL, quiet: false, ..restart }), Step::Bring(Kind::Taskbar, By::Remembered), "{class}");
        }
        // The class must match whole.
        assert_eq!(decide(&after_a_restart(SHELL, "Progman2")), Step::Leave(Left::Program));
    }

    /// (d) No window in front: left for the game window only with no keyboard or mouse input
    /// since the start, even when none was in front at the start either.
    #[test]
    fn no_window_in_front_is_left_only_without_input() {
        let nothing = after_a_restart(0, "");
        assert_eq!(decide(&nothing), Step::Bring(Kind::Nothing, By::Quiet));
        assert_eq!(decide(&Seen { remembered: 0, ..nothing }), Step::Bring(Kind::Nothing, By::Quiet));
        assert_eq!(decide(&Seen { quiet: false, ..nothing }), Step::Leave(Left::Input));
        assert_eq!(decide(&Seen { remembered: 0, quiet: false, ..nothing }), Step::Leave(Left::Input));
    }

    /// A program that is not a console, the desktop or a taskbar is never left for the game
    /// window: the player chose it, before the start or since, input or not.
    #[test]
    fn a_program_in_front_is_never_taken_from_input_or_not() {
        for quiet in [false, true] {
            let browser = Seen { quiet, ..after_a_restart(OTHER, "OtherBrowserClass") };
            // Clicked while the game loaded, or after a restart.
            assert_eq!(decide(&browser), Step::Leave(Left::Program));
            // In front since before the start.
            assert_eq!(decide(&Seen { remembered: OTHER, ..browser }), Step::Leave(Left::Program));
            assert_eq!(decide(&Seen { remembered: 0, ..browser }), Step::Leave(Left::Program));
            assert_eq!(decide(&Seen { class: "", ..browser }), Step::Leave(Left::Program));
        }
    }

    #[test]
    fn the_hand_over_tries_twice_within_three_seconds_then_never_again() {
        let start = behind_the_console();
        // The second look: one more try within the window's first 3 s.
        let second = Seen { tries: 1, age: Duration::from_millis(500), ..start };
        assert_eq!(decide(&second), Step::Bring(Kind::Console, By::Remembered));
        assert_eq!(decide(&Seen { age: WITHIN, ..second }), Step::Bring(Kind::Console, By::Remembered));
        assert_eq!(decide(&Seen { age: Duration::from_millis(3_001), ..second }), Step::Failed);
        let quiet = Seen { tries: 1, age: Duration::from_millis(500), ..after_a_restart(SHELL, "Progman") };
        assert_eq!(decide(&quiet), Step::Bring(Kind::Desktop, By::Quiet));
        assert_eq!(decide(&Seen { age: Duration::from_millis(3_001), ..quiet }), Step::Failed);
        // In front by the second look (the first try took late, or the title's own activation).
        assert_eq!(decide(&Seen { front: OURS, front_root: OURS, ..second }), Step::InFront);
        // The player chose another program meanwhile: left there.
        assert_eq!(decide(&Seen { front: OTHER, front_root: OTHER, class: "OtherAppClass", ..second }), Step::Leave(Left::Program));
        // Both tries made: none more.
        assert_eq!(decide(&Seen { tries: 2, ..second }), Step::Failed);
        assert_eq!(decide(&Seen { tries: 3, age: Duration::ZERO, ..start }), Step::Failed);
    }

    #[test]
    fn windows_in_front_are_known_by_class_or_by_our_consoles_owner() {
        assert_eq!(kind(OTHER, "ConsoleWindowClass", 0), Kind::Console);
        assert_eq!(kind(OTHER, "CASCADIA_HOSTING_WINDOW_CLASS", 0), Kind::Console);
        assert_eq!(kind(CONSOLE, "OtherTerminalClass", CONSOLE), Kind::Console);
        assert_eq!(kind(CONSOLE, "OtherTerminalClass", 0), Kind::Program);
        assert_eq!(kind(OTHER, "OtherAppClass", CONSOLE), Kind::Program);
        assert_eq!(kind(SHELL, "WorkerW", 0), Kind::Desktop);
        assert_eq!(kind(SHELL, "Shell_SecondaryTrayWnd", 0), Kind::Taskbar);
        assert_eq!(kind(0, "", 0), Kind::Nothing);
        // The class must match whole.
        assert_eq!(kind(OTHER, "ConsoleWindowClassX", 0), Kind::Program);
        assert_eq!(Kind::Console.brought_from(By::Remembered, "ConsoleWindowClass"), "the launch's console (ConsoleWindowClass)");
        assert_eq!(Kind::Console.brought_from(By::Quiet, "ConsoleWindowClass"), "a console or terminal window (ConsoleWindowClass)");
        assert_eq!(Kind::Desktop.brought_from(By::Quiet, "Progman"), "the desktop (Progman)");
        assert_eq!(Kind::Nothing.brought_from(By::Quiet, ""), "no window");
    }

    /// Input since the start: the last input's tick after the start's, across the tick count's
    /// wrap too; not known counts as input.
    #[test]
    fn input_since_the_start_is_told_by_the_tick_count() {
        assert!(quiet_since(1_000, Some(999)));
        assert!(quiet_since(1_000, Some(1_000)));
        assert!(!quiet_since(1_000, Some(1_001)));
        assert!(!quiet_since(1_000, None));
        // The tick count wrapped between the start and the input, or before the start.
        assert!(!quiet_since(u32::MAX - 5, Some(10)));
        assert!(quiet_since(10, Some(u32::MAX - 5)));
        // This session's own last input came before a tick a minute from now.
        // SAFETY: a plain query.
        let now = unsafe { GetTickCount() };
        if let Some(last) = last_input() {
            assert!(quiet_since(now.wrapping_add(60_000), Some(last)));
        }
    }
}
