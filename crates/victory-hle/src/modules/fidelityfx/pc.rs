//! Host FidelityFX PC upscaling (FSR 4 / FSR 3.1 on AMD Radeon RDNA 2 / 3 / 3.5 / 4).
//!
//! Ported from Darner (`crates/darner-hle/src/modules/fidelityfx/pc.rs`,
//! GPL-3.0-or-later):
//! - PR #53 (`295621e` / `5345be7`, `ggwp`): provider version selection
//!   (`pick_provider`: newest 4.x, then newest 3.1.x) and `CreateChain`
//!   lifetime retention through `ffxDestroyContext`.
//! - `c3d0f05` (Darner contributors): clear missing-DLL diagnostic pointing to
//!   `victory get-fsr` / `Get-AMD-FSR.cmd` instead of failing WinVerifyTrust.
//! - Originally adapted from Marvisak/VIctory PR #2751 (GPL-3.0-or-later).
//!
//! Enabled explicitly via `VICTORY_PC_FSR=1` and independent of NVIDIA DLSS
//! (never activated on NVIDIA GPUs when DLSS is active or `VICTORY_PC_FSR` is unset).

use super::*;
use std::ffi::{CStr, c_char};
use std::path::Path;
use std::ptr::{null, null_mut};
use std::sync::{Arc, OnceLock};
use windows_sys::Win32::Foundation::FreeLibrary;
use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};

const UPSCALER_DLL: &str = "amd_fidelityfx_upscaler_dx12.dll";
const GET_VERSIONS: u64 = 4;
const OVERRIDE_VERSION: u64 = 5;
const GET_PROVIDER_VERSION: u64 = 6;
const QUERY_MEMORY_USAGE: u64 = 0x1_0009;
const NO_PROVIDER: u32 = 4;
const MAX_PROVIDERS: u64 = 64;

fn valid_provider_count(count: u64) -> bool {
    (1..=MAX_PROVIDERS).contains(&count)
}

#[repr(C)]
struct Versions {
    header: Header,
    effect: u64,
    device: *mut c_void,
    count: *mut u64,
    ids: *mut u64,
    names: *mut *const c_char,
}

#[repr(C)]
struct Backend {
    header: Header,
    device: *mut c_void,
}

#[repr(C)]
struct OverrideVersion {
    header: Header,
    id: u64,
}

struct Module(usize);
impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: one owned reference from LoadLibraryExW.
        unsafe { FreeLibrary(self.0 as _) };
    }
}

struct Api {
    _library: Module,
    create: Create,
    destroy: Destroy,
    configure: Call,
    query: Call,
    dispatch: Call,
    device: streamline::HostUpscaleDevice,
    provider_id: Option<u64>,
}

// SAFETY: D3D12 devices are free-threaded; the loaded DLL exports and selected
// provider ID are immutable for the lifetime of `API`.
unsafe impl Send for Api {}
// SAFETY: as above.
unsafe impl Sync for Api {}

static API: OnceLock<Api> = OnceLock::new();

struct CreateChain {
    _backend: Box<Backend>,
    _override: Option<Box<OverrideVersion>>,
}

// SAFETY: retained immutably until `ffxDestroyContext`; `device` belongs to `API`.
unsafe impl Send for CreateChain {}
// SAFETY: as above.
unsafe impl Sync for CreateChain {}

struct Context {
    handle: Mutex<usize>,
    created: Created,
    _chain: CreateChain,
}

impl Drop for Context {
    fn drop(&mut self) {
        if let Some(api) = API.get() {
            let handle = *self.handle.get_mut().unwrap_or_else(|e| e.into_inner());
            let mut handle = handle as *mut c_void;
            // SAFETY: the title and any queued recording have released their reference.
            unsafe { (api.destroy)(&mut handle, null()) };
        }
    }
}

static CONTEXTS: Mutex<Option<HashMap<usize, Arc<Context>>>> = Mutex::new(None);

pub(super) fn init(dir: &Path) -> Result<(), String> {
    if API.get().is_some() {
        return Ok(());
    }
    use std::os::windows::ffi::OsStrExt;
    let path = std::path::absolute(dir.join(UPSCALER_DLL)).map_err(|e| e.to_string())?;
    // Missing, the signature check reads it as "not validly signed" (0x80092003), which sent
    // players after a damaged download; builds before AMD upscaler support never fetched this file
    // (Darner `c3d0f05`, Darner contributors).
    if !path.is_file() {
        return Err(format!(
            "{} is missing: run `victory get-fsr` or Get-AMD-FSR.cmd to fetch AMD's files",
            path.display()
        ));
    }
    streamline::verify_signature(&path)?;
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: a signed DLL, named by absolute path and resolved from its directory and System32.
    let module = unsafe {
        LoadLibraryExW(
            wide.as_ptr(),
            null_mut(),
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    };
    if module.is_null() {
        return Err(std::io::Error::last_os_error().to_string());
    }
    let library = Module(module as usize);
    let export = |name: &CStr| {
        // SAFETY: valid module and a nul-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const ())
            .ok_or_else(|| format!("missing {}", name.to_string_lossy()))
    };
    let device = streamline::host_upscale_device().ok_or("no host D3D12 device")?;
    let device_ptr = device.as_raw();
    // SAFETY: these are the signed SDK's published entry points.
    let mut api = unsafe {
        Api {
            _library: library,
            create: std::mem::transmute::<*const (), Create>(export(c"ffxCreateContext")?),
            destroy: std::mem::transmute::<*const (), Destroy>(export(c"ffxDestroyContext")?),
            configure: std::mem::transmute::<*const (), Call>(export(c"ffxConfigure")?),
            query: std::mem::transmute::<*const (), Call>(export(c"ffxQuery")?),
            dispatch: std::mem::transmute::<*const (), Call>(export(c"ffxDispatch")?),
            device,
            provider_id: None,
        }
    };
    let mut count = 0;
    let mut versions = Versions {
        header: Header {
            kind: GET_VERSIONS,
            next: null_mut(),
        },
        effect: CREATE_UPSCALE,
        device: device_ptr,
        count: &mut count,
        ids: null_mut(),
        names: null_mut(),
    };
    // SAFETY: a null context enumerates providers for the live device.
    if unsafe { (api.query)(null_mut(), &mut versions.header) } != OK || !valid_provider_count(count) {
        return Err("the selected device exposes no PC FidelityFX upscaler".to_owned());
    }
    let mut ids = vec![0u64; count as usize];
    let mut names = vec![null::<c_char>(); count as usize];
    versions.ids = ids.as_mut_ptr();
    versions.names = names.as_mut_ptr();
    let mut offered = Vec::new();
    // SAFETY: buffers match `count` returned by the first query.
    if unsafe { (api.query)(null_mut(), &mut versions.header) } == OK {
        let n = (count as usize).min(ids.len());
        offered = (0..n)
            .map(|i| {
                let name = if names[i].is_null() {
                    String::new()
                } else {
                    // SAFETY: the SDK returns static NUL-terminated version strings.
                    unsafe { CStr::from_ptr(names[i]) }.to_string_lossy().into_owned()
                };
                (ids[i], name)
            })
            .collect();
    }
    let picked = pick_provider(&offered);
    api.provider_id = picked.map(|(id, _)| id);
    let _ = API.set(api);
    let list: Vec<&str> = offered.iter().map(|(_, name)| name.as_str()).collect();
    tracing::info!(
        count,
        offered = ?list,
        selected = picked.map(|(_, name)| name).unwrap_or("default"),
        dll = %path.display(),
        "PC FidelityFX upscaling available"
    );
    Ok(())
}

pub(super) fn active() -> bool {
    API.get().is_some()
}

pub(super) fn create(
    context: *mut *mut c_void,
    mut asked: CreateUpscale,
    memory: *const c_void,
) -> u32 {
    let Some(api) = API.get() else {
        return NO_PROVIDER;
    };
    if context.is_null() {
        return PARAMETER;
    }
    let mut tail = asked.header.next;
    // SAFETY: the immediate extension, when present, is the title's borrowed descriptor.
    if let Some(extension) = unsafe { tail.as_ref() }
        && extension.kind == 0x100_0002
    {
        tail = extension.next;
    }
    let mut override_ver = api.provider_id.map(|id| {
        Box::new(OverrideVersion {
            header: Header {
                kind: OVERRIDE_VERSION,
                next: tail,
            },
            id,
        })
    });
    let mut backend = Box::new(Backend {
        header: Header {
            kind: 2,
            next: override_ver.as_deref_mut().map_or(tail, |v| &raw mut v.header),
        },
        device: api.device.as_raw(),
    });
    asked.header.next = &raw mut backend.header;
    // SAFETY: the SDK sees a DX12 backend (and optional version override) and the context output.
    let code = unsafe { (api.create)(context, &mut asked.header, memory) };
    if code != OK || context.is_null() {
        tracing::warn!(code, render = ?asked.max_render, output = ?asked.max_output, "PC FidelityFX context creation failed");
        return code;
    }
    // SAFETY: successful creation initialized the output slot.
    let handle = unsafe { *context } as usize;
    if handle == 0 {
        return NO_PROVIDER;
    }
    let created = Created {
        flags: asked.flags,
        max_render: asked.max_render,
        max_output: asked.max_output,
        clamped: false,
    };
    CONTEXTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(
            handle,
            Arc::new(Context {
                handle: Mutex::new(handle),
                created,
                _chain: CreateChain {
                    _backend: backend,
                    _override: override_ver,
                },
            }),
        );
    // Which upscaler AMD's DLL chose for this card (FSR 4 on RDNA 4 / INT8 on
    // RDNA 2/3/3.5, FSR 3.1 elsewhere): logged and reported to streamline.
    let provider = provider_version(api, context);
    tracing::info!(
        render = ?asked.max_render,
        output = ?asked.max_output,
        provider = provider.as_deref().unwrap_or("?"),
        "PC FidelityFX upscaler created"
    );
    streamline::host_upscaler_made(provider);
    OK
}

/// `ffxQueryGetProviderVersion` on a live context: AMD's name for the
/// provider behind it, such as "4.1.2" or "3.1.6"; `None` where not answered.
fn provider_version(api: &Api, context: *mut *mut c_void) -> Option<String> {
    #[repr(C)]
    struct ProviderVersion {
        header: Header,
        id: u64,
        name: *const std::ffi::c_char,
    }
    const _: () = assert!(size_of::<ProviderVersion>() == 32);
    let mut asked = ProviderVersion {
        header: Header { kind: GET_PROVIDER_VERSION, next: null_mut() },
        id: 0,
        name: null(),
    };
    // SAFETY: a live context just made and a descriptor to fill, as ffx_api.h gives them.
    if unsafe { (api.query)(context, &mut asked.header) } != OK || asked.name.is_null() {
        return None;
    }
    // SAFETY: the SDK returns a static, NUL-terminated name.
    Some(unsafe { CStr::from_ptr(asked.name) }.to_string_lossy().into_owned())
}

fn get(slot: *mut *mut c_void) -> Option<(usize, Arc<Context>)> {
    // SAFETY: the title supplies the shared context slot. A null slot means no context.
    let key = unsafe { *slot.as_ref()? } as usize;
    let contexts = CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
    Some((key, contexts.as_ref()?.get(&key)?.clone()))
}

pub(super) fn destroy(slot: *mut *mut c_void) -> Option<u32> {
    let (key, context) = get(slot)?;
    streamline::finish_host_upscale();
    CONTEXTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()?
        .remove(&key);
    drop(context);
    // SAFETY: the title owns a writable context slot, as required by the destroy ABI.
    unsafe { *slot = null_mut() };
    Some(OK)
}

pub(super) fn call(slot: *mut *mut c_void, desc: *mut Header, query: bool) -> Option<u32> {
    let api = API.get()?;
    // Device queries use Xbox device pointers and are handled by the original loader.
    if query
        && unsafe { desc.as_ref() }
            .is_some_and(|header| matches!(header.kind, GET_VERSIONS | QUERY_MEMORY_USAGE))
    {
        return None;
    }
    let (_, context) = get(slot)?;
    let handle = context.handle.lock().unwrap_or_else(|e| e.into_inner());
    let mut handle = *handle as *mut c_void;
    let call = if query { api.query } else { api.configure };
    // SAFETY: the description is borrowed for this call and the PC context is live.
    Some(unsafe { call(&mut handle, desc) })
}

struct Dispatch(DispatchUpscale);

// The title command list and textures travel separately as Upscale IDs.
// Before queuing, the header chain was checked empty and these fields
// are cleared. Recording installs the corresponding host references.
unsafe impl Send for Dispatch {}

impl Dispatch {
    fn record(
        mut self,
        api: &Api,
        context: &Context,
        list: *mut c_void,
        textures: [*mut c_void; 7],
    ) -> bool {
        self.0.list = list;
        for (desc, &texture) in self.0.resources.iter_mut().zip(&textures) {
            desc.resource = texture;
        }
        let handle = context.handle.lock().unwrap_or_else(|e| e.into_inner());
        let mut handle = *handle as *mut c_void;
        // SAFETY: the descriptors contain live host resources, and the PC context is retained.
        let code = unsafe { (api.dispatch)(&mut handle, &mut self.0.header) };
        if code == OK {
            once!(
                info,
                render = ?self.0.render_size,
                output = ?self.0.upscale_size,
                "PC FidelityFX recorded its first host upscale"
            );
        } else {
            once!(warn, code, "PC FidelityFX refused a host upscale dispatch");
        }
        code == OK
    }
}

pub(super) fn dispatch(slot: *mut *mut c_void, desc: *mut Header) -> Option<u32> {
    let api = API.get()?;
    let (key, context) = get(slot)?;
    // SAFETY: an existing title context and a description supplied by its caller.
    let Some(header) = (unsafe { desc.as_ref() }) else {
        return Some(PARAMETER);
    };
    if header.kind != DISPATCH_UPSCALE || !header.next.is_null() {
        return Some(PARAMETER);
    }
    // SAFETY: the checked descriptor type begins with DispatchUpscale.
    let mut desc = unsafe { desc.cast::<DispatchUpscale>().read() };
    let up = upscale(&desc, &context.created, key);
    desc.list = null_mut();
    for resource in &mut desc.resources {
        resource.resource = null_mut();
    }
    let dispatch = Dispatch(desc);
    let queued = streamline::record_host_upscale(up, move |list, textures| {
        dispatch.record(api, &context, list, textures)
    });
    Some(if queued { OK } else { PARAMETER })
}

/// Picks the newest FSR 4.x provider (such as 4.1.2 INT8 on RDNA 3.5 / Radeon
/// 8060S, RDNA 3, and RDNA 2, or FP8 on RDNA 4), falling back to the newest
/// 3.1.x provider when FSR 4 is not offered (Darner PR #53, `5345be7`, `ggwp`).
fn pick_provider(offered: &[(u64, String)]) -> Option<(u64, &str)> {
    let parse = |s: &str| -> Option<(u32, u32, u32)> {
        let mut p = s.trim().split('.').map(|n| n.parse::<u32>().ok());
        Some((p.next()??, p.next()??, p.next().flatten().unwrap_or(0)))
    };
    let best = |want: fn((u32, u32, u32)) -> bool| {
        offered
            .iter()
            .filter_map(|(id, name)| parse(name).filter(|&v| want(v)).map(|v| (v, *id, name.as_str())))
            .max_by_key(|(v, _, _)| *v)
            .map(|(_, id, name)| (id, name))
    };
    best(|(maj, _, _)| maj >= 4)
        .or_else(|| best(|(maj, min, _)| maj == 3 && min >= 1))
        .or_else(|| offered.first().map(|(id, name)| (*id, name.as_str())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amd_fsr_pc_picks_newest_fsr4_provider_then_fsr31() {
        let offered = vec![
            (1, "4.0.2".to_owned()),
            (2, "4.1.2".to_owned()),
            (3, "3.1.6".to_owned()),
            (4, "2.3.4".to_owned()),
        ];
        assert_eq!(pick_provider(&offered), Some((2, "4.1.2")));
        assert_eq!(pick_provider(&offered[2..]), Some((3, "3.1.6")));
        assert_eq!(pick_provider(&offered[3..]), Some((4, "2.3.4")));
        assert_eq!(pick_provider(&[]), None);
    }

    #[test]
    fn amd_fsr_pc_missing_upscaler_dll_message_mentions_victory_get_fsr() {
        let dir = tempfile::tempdir().unwrap();
        let err = init(dir.path()).expect_err("missing upscaler DLL must return Err");
        assert!(err.contains("amd_fidelityfx_upscaler_dx12.dll"), "{err}");
        assert!(err.contains("is missing"), "{err}");
        assert!(err.contains("victory get-fsr"), "{err}");
        assert!(!err.contains("darner"), "must not leak Darner naming: {err}");
        // PC upscaler must remain inactive after failed init (zero NVIDIA impact).
        assert!(!active());
    }

    #[test]
    fn amd_fsr_pc_provider_count_is_bounded() {
        assert!(!valid_provider_count(0));
        assert!(valid_provider_count(1));
        assert!(valid_provider_count(MAX_PROVIDERS));
        assert!(!valid_provider_count(MAX_PROVIDERS + 1));
        assert!(!valid_provider_count(u64::MAX));
    }
}
