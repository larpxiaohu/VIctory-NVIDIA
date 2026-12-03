//! Read-only occupancy observation for the supported retail image. Each load
//! can fail independently during a scene transition. Never call guest functions.
use std::time::{Duration, Instant};
use victory_gpu::foxhound::Profile;
use windows_sys::Win32::System::{
    Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess,
};

fn bytes<const N: usize>(base: usize, offset: usize) -> Option<[u8; N]> {
    if base < 0x10000 {
        return None;
    }
    let address = base.checked_add(offset)?;
    let mut result = [0; N];
    let mut count = 0;
    // SAFETY: the OS validates the source. The destination is N writable bytes.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const _,
            result.as_mut_ptr().cast(),
            N,
            &mut count,
        )
    };
    (ok != 0 && count == N).then_some(result)
}

fn word(base: usize, offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes(base, offset)?))
}
fn ptr(base: usize, offset: usize) -> Option<usize> {
    Some(usize::from_le_bytes(bytes(base, offset)?))
}

// Both component lookups use the same per-entity component-index table.
fn component(base: usize, entity: u32, kind: usize) -> Option<Option<usize>> {
    let stride = word(base, 0xabbeecc)? as usize;
    if !(kind + 1..=4096).contains(&stride) {
        return None;
    }
    let table = ptr(base, 0xabbeed8)?;
    let entry = ((entity as usize & 0x1ffff) * stride + kind) * 2;
    let slot = u16::from_le_bytes(bytes(table, entry)?);
    if slot == u16::MAX {
        return Some(None);
    }
    let pools = ptr(base, 0xabbeee8)?;
    let storage = ptr(pools, kind * 16)?;
    let size = ptr(pools, kind * 16 + 8)?;
    if storage == 0 || size == 0 {
        return None;
    }
    Some(Some(
        storage.checked_add((slot as usize).checked_mul(size)?)?,
    ))
}

fn vehicle(base: usize, id: Option<u32>, address: Option<usize>) -> Option<bool> {
    let pool = ptr(base, 0xabbe8c8)?;
    let storage = ptr(pool, 0)?;
    let stride = word(pool, 8)? as usize;
    let capacity = word(pool, 12)? as usize;
    if storage == 0 || stride == 0 || capacity == 0 {
        return None;
    }
    let index = if let Some(id) = id {
        (id & 0x1ffff) as usize
    } else {
        let offset = address?.checked_sub(storage)?;
        if offset % stride != 0 {
            return Some(false);
        }
        offset / stride
    };
    if index >= capacity {
        return Some(false);
    }
    let flags = word(ptr(pool, 0x28)?, 4 * index)?;
    Some(word(pool, 0x30)? & !flags == 0 && id.is_none_or(|v| v & 0xfffe0000 == flags & 0x07fe0000))
}

fn observe(base: usize) -> Option<Profile> {
    let ped = ptr(base, 0xab56e38)?;
    let entity = word(ped, 0x9c)?;
    if entity & 0x3e0000 != 0x60000 {
        return None;
    }
    // A valid "no component" sentinel is different from a failed memory
    // read. One installed component with clear flags can establish on-foot
    // when the other component is absent.
    let info_component = component(base, entity, 51)?;
    let seat_component = component(base, entity, 71)?;
    let info = match info_component {
        Some(c) => ptr(c, 0x1080)?,
        None => 0,
    };
    if info == 0 && seat_component.is_none() {
        return None;
    }
    let primary = info != 0 && bytes::<1>(info, 180)?[0] & 2 != 0;
    let secondary = match seat_component {
        Some(c) => word(c, 16)? & 0x20 != 0,
        None => false,
    };
    let mut valid = false;
    if primary {
        valid = vehicle(base, Some(word(info, 248)?), None) == Some(true);
    }
    if !valid && secondary {
        valid = vehicle(base, None, Some(ptr(seat_component?, 2200)? & !15)) == Some(true);
    }
    if ptr(base, 0xab56e38)? != ped || word(ped, 0x9c)? != entity {
        return None;
    }
    if valid {
        Some(Profile::Driving)
    } else if !primary && !secondary {
        Some(Profile::OnFoot)
    } else {
        None
    }
}

fn supported(base: usize) -> bool {
    bytes(base, 0x4b0330)
        == Some([
            0x84, 0xc9, 0x75, 0x08, 0x48, 0x8b, 0x05, 0xfd, 0x6a, 0x6a, 0x0a, 0xc3,
        ])
        && bytes(base, 0x4da6562) == Some([0x83, 0xc1, 0x33, 0x0f, 0xb7, 0x04, 0x48])
        && bytes(base, 0x4dd7562) == Some([0x83, 0xc1, 0x47, 0x0f, 0xb7, 0x04, 0x48])
        && bytes(base, 0xbc017b) == Some([0x48, 0x8b, 0x15, 0x46, 0xe7, 0xff, 0x09])
}

#[derive(Default)]
pub(super) struct Observer {
    checked: Option<Instant>,
    last: Option<Option<Profile>>,
    candidate: Option<Profile>,
}

impl Observer {
    pub(super) fn poll(&mut self) {
        if self
            .checked
            .is_some_and(|t| t.elapsed() < Duration::from_millis(250))
        {
            return;
        }
        self.checked = Some(Instant::now());
        let result = crate::runtime::main_image()
            .filter(|&b| supported(b))
            .and_then(observe);
        // Two consecutive positive observations span separate polls. Unknown
        // (load, unsupported build or incomplete snapshot) takes effect now.
        let settled = if result == self.candidate {
            result
        } else {
            None
        };
        self.candidate = result;
        let result = settled;
        if self.last != Some(result) {
            let state = match result {
                Some(Profile::OnFoot) => "on_foot",
                Some(Profile::Driving) => "in_vehicle",
                None => "unknown",
            };
            tracing::info!(state, "KBM occupancy");
            self.last = Some(result);
        }
        if let Some(profile) = result
            && !victory_gpu::SETTINGS_MENU_OPEN.load(std::sync::atomic::Ordering::Relaxed)
        {
            profile.suggest();
        }
    }
}
