//! The window in front (the system's foreground window) and the program it belongs to, for
//! `VICTORY_FOCUS_REAL=1`: the game window's focus lines (`victory_hle`'s lifecycle module), the
//! frame generation notice and the caption. DLSS Frame Generation shows frames of its own only
//! while the game window is the system's foreground window, and a window can be activated inside
//! its own thread while another program keeps the system's foreground (Windows' foreground lock),
//! so window messages alone do not tell it.
//!
//! A program is named by its executable's file name (no folder) and its window's class, never by
//! the window's title, which can carry the names of documents and pages. A name is made only when
//! a line, the notice or the caption is made, never per frame.

use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, HWND};
use windows_sys::Win32::System::Threading::{
    OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    GA_ROOTOWNER, GetAncestor, GetClassNameW, GetForegroundWindow, GetWindowThreadProcessId,
};

/// `VICTORY_FOCUS_REAL=1`: the game window's focus state is the system's foreground window, read
/// at each focus message and checked once a second, and the focus lines, the notice and the
/// caption name the program in front. Unset or anything else: as before. Read once.
pub fn real() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FOCUS_REAL").is_some_and(|v| v == "1"))
}

/// The system's foreground window (0: none).
pub fn foreground() -> usize {
    // SAFETY: a plain query.
    unsafe { GetForegroundWindow() as usize }
}

/// Window `hwnd`'s root owner, by its chain of parents and owners (itself when it has none; 0 for
/// no window or one that is gone).
pub fn root_owner(hwnd: usize) -> usize {
    if hwnd == 0 {
        return 0;
    }
    // SAFETY: a plain query.
    unsafe { GetAncestor(hwnd as HWND, GA_ROOTOWNER) as usize }
}

/// Whether window `front`, whose root owner is `root`, counts as window `ours` in front: it is
/// `ours`, or `ours` is its root owner (a dialog or another window `ours` owns).
pub fn counts_as_ours(front: usize, root: usize, ours: usize) -> bool {
    ours != 0 && (front == ours || root == ours)
}

/// A window named for a line: the program it belongs to and its class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Named {
    /// The program's executable file name (no folder), or in general words why it is not known.
    pub program: String,
    /// The window's class ("" without a window).
    pub class: String,
}

impl std::fmt::Display for Named {
    /// `other.exe (OtherClass)`; the program alone without a class.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.class.is_empty() {
            f.write_str(&self.program)
        } else {
            write!(f, "{} ({})", self.program, self.class)
        }
    }
}

/// What [`named`] says without a window in front.
const NO_WINDOW: &str = "(no window in front)";

/// Names window `hwnd` (0: no window). The last answer is kept with its window and that window's
/// process, so the caption, made once a second while the notice holds, asks the system again only
/// when another window is in front.
pub fn named(hwnd: usize) -> Named {
    static LAST: Mutex<Option<(usize, u32, Named)>> = Mutex::new(None);
    if hwnd == 0 {
        return Named { program: NO_WINDOW.to_owned(), class: String::new() };
    }
    let mut process = 0;
    // SAFETY: a plain query; room for the answer (0 for a window that is gone).
    unsafe { GetWindowThreadProcessId(hwnd as HWND, &mut process) };
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((window, owner, named)) = last.as_ref()
        && *window == hwnd
        && *owner == process
    {
        return named.clone();
    }
    let named = Named { program: program(process), class: class(hwnd) };
    *last = Some((hwnd, process, named.clone()));
    named
}

/// Process `process`'s executable file name, or in general words why it is not known.
fn program(process: u32) -> String {
    if process == 0 {
        return "(no program: the window is gone)".to_owned();
    }
    // SAFETY: a handle with the least rights that name a process, closed below; a buffer and
    // its length.
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, process);
        if handle.is_null() {
            return format!("(a program this one may not look at, error {})", GetLastError());
        }
        let mut path = [0u16; 1024];
        let mut length = path.len() as u32;
        let read = QueryFullProcessImageNameW(handle, PROCESS_NAME_WIN32, path.as_mut_ptr(), &mut length) != 0;
        let error = GetLastError();
        CloseHandle(handle);
        if !read {
            return format!("(a program whose name could not be read, error {error})");
        }
        file_name(&String::from_utf16_lossy(&path[..(length as usize).min(path.len())])).to_owned()
    }
}

/// A path's last part: its file name, without the folders.
fn file_name(path: &str) -> &str {
    path.rsplit(['\\', '/']).next().unwrap_or(path)
}

/// Window `hwnd`'s class ("" if it cannot be read).
fn class(hwnd: usize) -> String {
    let mut name = [0u16; 256];
    // SAFETY: a buffer of that length.
    let n = unsafe { GetClassNameW(hwnd as HWND, name.as_mut_ptr(), name.len() as i32) };
    String::from_utf16_lossy(&name[..n.clamp(0, name.len() as i32) as usize])
}

/// What runs once a second on the presenting thread, at the frame-rate line, set from the input
/// side (`victory_hle`'s lifecycle module with `VICTORY_FOCUS_REAL=1`: the game window's focus
/// state checked against the foreground, for a change no window message told of). Never per
/// frame: a frame pays nothing for it.
static EACH_SECOND: OnceLock<fn()> = OnceLock::new();

/// Sets what runs once a second ([`EACH_SECOND`]); later calls change nothing.
pub fn each_second(run: fn()) {
    let _ = EACH_SECOND.set(run);
}

/// The frame-rate line's second (`host::Meter::frame`).
pub(crate) fn second() {
    if let Some(run) = EACH_SECOND.get() {
        run();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_is_named_by_its_file_name_alone() {
        assert_eq!(file_name(r"C:\Some Folder\Sub\other.exe"), "other.exe");
        assert_eq!(file_name("D:/x/y/other tool.exe"), "other tool.exe");
        assert_eq!(file_name("other.exe"), "other.exe");
        assert_eq!(file_name(r"C:\trailing\"), "");
        // This test's own program: a file name, no folder.
        let me = program(std::process::id());
        assert!(me.to_ascii_lowercase().ends_with(".exe"), "{me}");
        assert!(!me.contains('\\') && !me.contains('/'), "{me}");
        assert_eq!(program(0), "(no program: the window is gone)");
    }

    #[test]
    fn a_window_is_named_by_program_and_class() {
        let other = Named { program: "other.exe".into(), class: "OtherClass".into() };
        assert_eq!(other.to_string(), "other.exe (OtherClass)");
        assert_eq!(named(0), Named { program: NO_WINDOW.into(), class: String::new() });
        assert_eq!(named(0).to_string(), "(no window in front)");
        // The desktop's own window: its class is the system's; its program may be one this
        // process may not look at, which is then said in general words.
        // SAFETY: a plain query.
        let desktop = unsafe { windows_sys::Win32::UI::WindowsAndMessaging::GetDesktopWindow() } as usize;
        let seen = named(desktop);
        assert_eq!(seen.class, "#32769");
        assert!(seen.program.ends_with(".exe") || seen.program.starts_with('('), "{seen}");
        // Asked again: the kept answer.
        assert_eq!(named(desktop), seen);
    }

    #[test]
    fn our_window_or_one_it_owns_counts_as_ours() {
        let (ours, other) = (0x10, 0x20);
        assert!(counts_as_ours(ours, ours, ours));
        // A dialog our window owns.
        assert!(counts_as_ours(0x30, ours, ours));
        assert!(!counts_as_ours(other, other, ours));
        // No window in front, or no window of ours.
        assert!(!counts_as_ours(0, 0, ours));
        assert!(!counts_as_ours(0, 0, 0));
        assert!(!counts_as_ours(other, other, 0));
        assert_eq!(root_owner(0), 0);
    }
}
