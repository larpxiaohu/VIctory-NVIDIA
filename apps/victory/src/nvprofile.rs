//! `victory nv-profile`: NVIDIA's shader heap for the game, through the driver's own profiles.
//!
//! Port of Darner `86c393e` (Darner contributors, GPL-3.0-or-later).
//!
//! The driver keeps the compiled code of every pipeline in a heap of 512 MiB by default. With
//! ray tracing, in hardware (`VICTORY_HW_RT=1`) or in shaders, the game uses about 2,100-2,700
//! pipelines before the heap is full, and the device is then lost with `0x887A0005`, no page
//! fault, empty breadcrumbs. A profile with the driver setting `0x001ABC0F` at 1 or 2 GiB for
//! the exe stopped the losses on five PCs (RTX 4090 x3, RTX 3090, Windows 10 and 11), runs past
//! 3,400 pipelines and 38 minutes. Testers set it with NVIDIA Profile Inspector; this writes
//! the same setting through NVAPI's driver settings (DRS), into a profile of its own
//! ([`PROFILE`]) holding the exe names given, and removes that profile again. Writing needs an
//! administrator prompt; reading does not. Nothing here runs unless asked.

use std::ffi::c_void;

use anyhow::{Result, bail};

/// The driver setting: the size of the shader heap, in bytes (a DWORD).
pub const SHADER_HEAP_SETTING: u32 = 0x001A_BC0F;
/// Our profile's name.
pub const PROFILE: &str = "Victory (shader heap)";
/// The sizes offered, MiB.
pub const SIZES_MB: [u32; 2] = [1024, 2048];

const UNICODE_LEN: usize = 2048;
type Unicode = [u16; UNICODE_LEN];

const OK: i32 = 0;
const SETTING_NOT_FOUND: i32 = -160;
const PROFILE_NOT_FOUND: i32 = -163;
const EXECUTABLE_NOT_FOUND: i32 = -166;
const INVALID_USER_PRIVILEGE: i32 = -137;
const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(lp_lib_file_name: *const u16, h_file: *mut c_void, dw_flags: u32) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *const c_void;
}

const fn version<T>(v: u32) -> u32 {
    size_of::<T>() as u32 | (v << 16)
}

#[repr(C)]
struct Profile {
    version: u32,
    name: Unicode,
    gpu_support: u32,
    is_predefined: u32,
    num_apps: u32,
    num_settings: u32,
}

#[repr(C)]
struct Application {
    version: u32,
    is_predefined: u32,
    app_name: Unicode,
    friendly_name: Unicode,
    launcher: Unicode,
}

#[repr(C)]
struct Setting {
    version: u32,
    name: Unicode,
    id: u32,
    kind: u32,
    location: u32,
    is_current_predefined: u32,
    is_predefined_valid: u32,
    predefined: [u8; 4100],
    current: [u8; 4100],
}

const _: () = assert!(size_of::<Profile>() == 4116);
const _: () = assert!(size_of::<Application>() == 12296);
const _: () = assert!(size_of::<Setting>() == 12320);

fn unicode(s: &str) -> Box<Unicode> {
    let mut out = Box::new([0u16; UNICODE_LEN]);
    for (slot, unit) in out.iter_mut().take(UNICODE_LEN - 1).zip(s.encode_utf16()) {
        *slot = unit;
    }
    out
}

fn from_unicode(s: &Unicode) -> String {
    let end = s.iter().position(|&c| c == 0).unwrap_or(s.len());
    String::from_utf16_lossy(&s[..end])
}

/// A zeroed NVAPI structure on the heap (they are 4-12 KB).
fn zeroed<T>() -> Box<T> {
    // SAFETY: every structure here is plain integers and arrays of them; all zero is valid.
    unsafe { Box::new(std::mem::zeroed()) }
}

/// The value written for `mb` MiB.
pub fn bytes_of(mb: u32) -> u32 {
    mb << 20
}

/// The exe names a profile is made for: `victory.exe`, this program's own name, and those given,
/// each once (case-insensitive), file names only.
pub fn exe_names(own: Option<&str>, extra: &[String]) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    let candidates = std::iter::once("victory.exe").chain(own).chain(extra.iter().map(String::as_str));
    for name in candidates {
        let name = name.rsplit(['\\', '/']).next().unwrap_or(name).trim();
        if name.is_empty() {
            continue;
        }
        let name = if name.to_ascii_lowercase().ends_with(".exe") {
            name.to_owned()
        } else {
            format!("{name}.exe")
        };
        if !names.iter().any(|n| n.eq_ignore_ascii_case(&name)) {
            names.push(name);
        }
    }
    names
}

type Session = *mut c_void;
type Handle = *mut c_void;

struct Api {
    create_session: unsafe extern "C" fn(*mut Session) -> i32,
    destroy_session: unsafe extern "C" fn(Session) -> i32,
    load_settings: unsafe extern "C" fn(Session) -> i32,
    save_settings: unsafe extern "C" fn(Session) -> i32,
    find_profile: unsafe extern "C" fn(Session, *const u16, *mut Handle) -> i32,
    create_profile: unsafe extern "C" fn(Session, *mut Profile, *mut Handle) -> i32,
    delete_profile: unsafe extern "C" fn(Session, Handle) -> i32,
    create_application: unsafe extern "C" fn(Session, Handle, *mut Application) -> i32,
    find_application: unsafe extern "C" fn(Session, *const u16, *mut Handle, *mut Application) -> i32,
    set_setting: unsafe extern "C" fn(Session, Handle, *mut Setting) -> i32,
    get_setting: unsafe extern "C" fn(Session, Handle, u32, *mut Setting) -> i32,
    get_profile_info: unsafe extern "C" fn(Session, Handle, *mut Profile) -> i32,
}

impl Api {
    fn load() -> Result<Self> {
        let name: Vec<u16> = "nvapi64.dll\0".encode_utf16().collect();
        // SAFETY: a system DLL by name, searched in System32 only.
        let module = unsafe { LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
        if module.is_null() {
            bail!("nvapi64.dll is not on this PC: no NVIDIA driver, nothing to do");
        }
        // SAFETY: the exported name, NUL-terminated.
        let query = unsafe { GetProcAddress(module, c"nvapi_QueryInterface".as_ptr().cast()) };
        if query.is_null() {
            bail!("nvapi64.dll has no nvapi_QueryInterface");
        }
        // SAFETY: nvapi_QueryInterface's signature.
        let query: unsafe extern "C" fn(u32) -> *mut c_void = unsafe { std::mem::transmute(query) };
        let get = |id: u32, what: &str| -> Result<*mut c_void> {
            // SAFETY: an id from nvapi_interface.h.
            let f = unsafe { query(id) };
            if f.is_null() { bail!("this NVIDIA driver does not give {what}") } else { Ok(f) }
        };
        let initialize = get(0x0150_E828, "NvAPI_Initialize")?;
        // SAFETY: NvAPI_Initialize(void).
        let status = unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> i32>(initialize)() };
        if status != OK {
            bail!("NvAPI_Initialize failed ({status}): no NVIDIA card in use?");
        }
        // SAFETY (each): the signatures from nvapi.h for these ids.
        unsafe {
            Ok(Self {
                create_session: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut Session) -> i32>(
                    get(0x0694_D52E, "NvAPI_DRS_CreateSession")?,
                ),
                destroy_session: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session) -> i32>(
                    get(0xDAD9_CFF8, "NvAPI_DRS_DestroySession")?,
                ),
                load_settings: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session) -> i32>(
                    get(0x375D_BD6B, "NvAPI_DRS_LoadSettings")?,
                ),
                save_settings: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session) -> i32>(
                    get(0xFCBC_7E14, "NvAPI_DRS_SaveSettings")?,
                ),
                find_profile: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, *const u16, *mut Handle) -> i32>(
                    get(0x7E4A_9A0B, "NvAPI_DRS_FindProfileByName")?,
                ),
                create_profile: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, *mut Profile, *mut Handle) -> i32>(
                    get(0xCC17_6068, "NvAPI_DRS_CreateProfile")?,
                ),
                delete_profile: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, Handle) -> i32>(
                    get(0x1709_3206, "NvAPI_DRS_DeleteProfile")?,
                ),
                create_application: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, Handle, *mut Application) -> i32>(
                    get(0x4347_A9DE, "NvAPI_DRS_CreateApplication")?,
                ),
                find_application: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, *const u16, *mut Handle, *mut Application) -> i32>(
                    get(0xEEE5_66B2, "NvAPI_DRS_FindApplicationByName")?,
                ),
                set_setting: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, Handle, *mut Setting) -> i32>(
                    get(0x577D_D202, "NvAPI_DRS_SetSetting")?,
                ),
                get_setting: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, Handle, u32, *mut Setting) -> i32>(
                    get(0x73BF_8338, "NvAPI_DRS_GetSetting")?,
                ),
                get_profile_info: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, Handle, *mut Profile) -> i32>(
                    get(0x61CD_6FD6, "NvAPI_DRS_GetProfileInfo")?,
                ),
            })
        }
    }
}

/// A DRS session with the driver's settings loaded; destroyed when dropped.
struct Drs {
    api: Api,
    session: Session,
}

impl Drs {
    fn open() -> Result<Self> {
        let api = Api::load()?;
        let mut session: Session = std::ptr::null_mut();
        // SAFETY: out-parameter.
        let status = unsafe { (api.create_session)(&mut session) };
        if status != OK {
            bail!("NvAPI_DRS_CreateSession failed ({status})");
        }
        let drs = Self { api, session };
        // SAFETY: the session just made.
        let status = unsafe { (drs.api.load_settings)(drs.session) };
        if status != OK {
            bail!("NvAPI_DRS_LoadSettings failed ({status})");
        }
        Ok(drs)
    }

    fn find_profile(&self, name: &str) -> Result<Option<Handle>> {
        let name = unicode(name);
        let mut handle: Handle = std::ptr::null_mut();
        // SAFETY: a NUL-terminated name and an out-parameter.
        match unsafe { (self.api.find_profile)(self.session, name.as_ptr(), &mut handle) } {
            OK => Ok(Some(handle)),
            PROFILE_NOT_FOUND => Ok(None),
            status => bail!("NvAPI_DRS_FindProfileByName failed ({status})"),
        }
    }

    /// The profile the driver applies to `exe`, and its name.
    fn profile_of(&self, exe: &str) -> Result<Option<(Handle, String)>> {
        let name = unicode(exe);
        let mut handle: Handle = std::ptr::null_mut();
        let mut app = zeroed::<Application>();
        app.version = version::<Application>(1);
        // SAFETY: a NUL-terminated name and out-parameters.
        match unsafe { (self.api.find_application)(self.session, name.as_ptr(), &mut handle, &mut *app) } {
            OK => Ok(Some((handle, self.profile_name(handle)?))),
            EXECUTABLE_NOT_FOUND => Ok(None),
            status => bail!("NvAPI_DRS_FindApplicationByName({exe}) failed ({status})"),
        }
    }

    fn profile_name(&self, handle: Handle) -> Result<String> {
        let mut info = zeroed::<Profile>();
        info.version = version::<Profile>(1);
        // SAFETY: a handle from this session and an out-parameter.
        let status = unsafe { (self.api.get_profile_info)(self.session, handle, &mut *info) };
        if status != OK {
            bail!("NvAPI_DRS_GetProfileInfo failed ({status})");
        }
        Ok(from_unicode(&info.name))
    }

    /// The heap setting in `profile`: `None` when the profile does not set it.
    fn heap(&self, profile: Handle) -> Result<Option<u32>> {
        let mut setting = zeroed::<Setting>();
        setting.version = version::<Setting>(1);
        // SAFETY: a handle from this session and an out-parameter.
        match unsafe { (self.api.get_setting)(self.session, profile, SHADER_HEAP_SETTING, &mut *setting) } {
            OK => Ok(Some(u32::from_le_bytes(setting.current[..4].try_into().expect("4 bytes")))),
            SETTING_NOT_FOUND => Ok(None),
            status => bail!("NvAPI_DRS_GetSetting failed ({status})"),
        }
    }

    fn set_heap(&self, profile: Handle, bytes: u32) -> Result<()> {
        let mut setting = zeroed::<Setting>();
        setting.version = version::<Setting>(1);
        setting.id = SHADER_HEAP_SETTING;
        setting.kind = 0; // NVDRS_DWORD_TYPE
        setting.current[..4].copy_from_slice(&bytes.to_le_bytes());
        // SAFETY: a handle from this session and the setting.
        let status = unsafe { (self.api.set_setting)(self.session, profile, &mut *setting) };
        if status != OK {
            bail!("NvAPI_DRS_SetSetting failed ({status})");
        }
        Ok(())
    }

    fn create_profile(&self, name: &str) -> Result<Handle> {
        let mut profile = zeroed::<Profile>();
        profile.version = version::<Profile>(1);
        profile.name = *unicode(name);
        let mut handle: Handle = std::ptr::null_mut();
        // SAFETY: the profile description and an out-parameter.
        let status = unsafe { (self.api.create_profile)(self.session, &mut *profile, &mut handle) };
        if status != OK {
            bail!("NvAPI_DRS_CreateProfile failed ({status})");
        }
        Ok(handle)
    }

    fn add_app(&self, profile: Handle, exe: &str) -> Result<()> {
        let mut app = zeroed::<Application>();
        app.version = version::<Application>(1);
        app.app_name = *unicode(exe);
        app.friendly_name = *unicode(exe);
        // SAFETY: a handle from this session and the application.
        let status = unsafe { (self.api.create_application)(self.session, profile, &mut *app) };
        if status != OK {
            bail!("NvAPI_DRS_CreateApplication({exe}) failed ({status})");
        }
        Ok(())
    }

    fn delete_profile(&self, profile: Handle) -> Result<()> {
        // SAFETY: a handle from this session.
        let status = unsafe { (self.api.delete_profile)(self.session, profile) };
        if status != OK {
            bail!("NvAPI_DRS_DeleteProfile failed ({status})");
        }
        Ok(())
    }

    fn save(&self) -> Result<()> {
        // SAFETY: the session.
        match unsafe { (self.api.save_settings)(self.session) } {
            OK => Ok(()),
            INVALID_USER_PRIVILEGE => {
                bail!(
                    "the driver refused to save: run this from an administrator prompt (right-click Terminal or PowerShell, Run as administrator)"
                )
            }
            status => bail!("NvAPI_DRS_SaveSettings failed ({status})"),
        }
    }
}

impl Drop for Drs {
    fn drop(&mut self) {
        // SAFETY: the session made in `open`.
        unsafe { (self.api.destroy_session)(self.session) };
    }
}

fn describe(value: Option<u32>) -> String {
    match value {
        Some(bytes) => format!("{} MiB (0x{bytes:08X})", bytes >> 20),
        None => "not set (the driver's 512 MiB)".to_owned(),
    }
}

/// What the driver applies to each exe now.
pub fn status(exes: &[String]) -> Result<()> {
    let drs = Drs::open()?;
    for exe in exes {
        match drs.profile_of(exe)? {
            Some((handle, name)) => println!("{exe}: profile \"{name}\", shader heap {}", describe(drs.heap(handle)?)),
            None => println!("{exe}: in no profile, shader heap not set (the driver's 512 MiB)"),
        }
    }
    Ok(())
}

/// Sets the heap to `mb` MiB for `exes`: in [`PROFILE`] (made if missing), or, for an exe
/// already in another profile (one made with Profile Inspector, say), in that profile.
pub fn install(mb: u32, exes: &[String]) -> Result<()> {
    if !SIZES_MB.contains(&mb) {
        bail!("--mb {mb}: use 1024 or 2048");
    }
    let bytes = bytes_of(mb);
    let drs = Drs::open()?;
    let ours = match drs.find_profile(PROFILE)? {
        Some(handle) => handle,
        None => drs.create_profile(PROFILE)?,
    };
    drs.set_heap(ours, bytes)?;
    for exe in exes {
        match drs.profile_of(exe)? {
            Some((_, name)) if name == PROFILE => println!("{exe}: already in \"{PROFILE}\""),
            Some((handle, name)) => {
                drs.set_heap(handle, bytes)?;
                println!("{exe}: is in the profile \"{name}\"; the shader heap is set there (remove will not undo that one)");
            }
            None => {
                drs.add_app(ours, exe)?;
                println!("{exe}: added to \"{PROFILE}\"");
            }
        }
    }
    drs.save()?;
    println!("shader heap set to {mb} MiB. Start the game again for it to apply; `victory nv-profile --remove` takes it away.");
    Ok(())
}

/// Deletes [`PROFILE`].
pub fn remove() -> Result<()> {
    let drs = Drs::open()?;
    match drs.find_profile(PROFILE)? {
        Some(handle) => {
            drs.delete_profile(handle)?;
            drs.save()?;
            println!("removed the profile \"{PROFILE}\"; the driver's own settings apply again");
        }
        None => println!("there is no profile \"{PROFILE}\": nothing to remove"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_heap_value_is_the_size_in_bytes() {
        assert_eq!(bytes_of(1024), 0x4000_0000);
        assert_eq!(bytes_of(2048), 0x8000_0000);
    }

    #[test]
    fn versions_carry_the_structure_size() {
        assert_eq!(version::<Profile>(1), 0x0001_1014);
        assert_eq!(version::<Application>(1), 0x0001_3008);
        assert_eq!(version::<Setting>(1), 0x0001_3020);
    }

    #[test]
    fn exe_names_are_file_names_once_each() {
        let extra = vec![
            r"C:\Games\x\Victory-Test.EXE".to_owned(),
            "scarlett".to_owned(),
            "VICTORY.exe".to_owned(),
            " ".to_owned(),
        ];
        assert_eq!(
            exe_names(Some("victory-rc1.exe"), &extra),
            ["victory.exe", "victory-rc1.exe", "Victory-Test.EXE", "scarlett.exe"]
        );
        assert_eq!(exe_names(Some("victory.exe"), &[]), ["victory.exe"]);
    }

    #[test]
    fn names_round_trip_and_long_ones_stay_terminated() {
        assert_eq!(from_unicode(&unicode(PROFILE)), PROFILE);
        let long = "x".repeat(5000);
        let u = unicode(&long);
        assert_eq!(u[UNICODE_LEN - 1], 0);
        assert_eq!(from_unicode(&u).len(), UNICODE_LEN - 1);
    }
}
