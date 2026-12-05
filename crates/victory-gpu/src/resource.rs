//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use victory_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[cfg(windows)]
impl ResourceDesc {
    /// The texture of this one's levels from `base` on.
    fn levels_from(&self, base: u32) -> ResourceDesc {
        let mut d = *self;
        if base > 0 {
            d.width = (d.width >> base).max(1);
            d.height = (d.height >> base).max(1);
            d.mip_levels -= base as u16;
        }
        d
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

#[cfg(test)]
pub(crate) fn readback_test_descriptions() -> (HeapProperties, ResourceDesc) {
    (
        HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 0, visible_nodes: 0 },
        ResourceDesc {
            dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array_size: 1,
            mip_levels: 1, format: 41, sample_count: 1, sample_quality: 0, layout: 0, flags: 4,
        },
    )
}

#[cfg(all(windows, test))]
pub(crate) fn test_committed_texture(format: u32, flags: u32) -> This {
    let heap = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 0, visible_nodes: 0 };
    let desc = ResourceDesc {
        dimension: 3, alignment: 0, width: 64, height: 64, depth_or_array_size: 1,
        mip_levels: 1, format, sample_count: 1, sample_quality: 0, layout: 0, flags,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK, "test_committed_texture(format={format}, flags={flags}) failed");
    out
}

#[cfg(all(windows, test))]
pub(crate) fn test_release_resource(this: This) {
    resource_release(this);
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
// normal_placed (descriptor.rs) clears the padding words on either side of these spans.
const _: () = assert!(std::mem::offset_of!(ResourceDesc, alignment) == 8);
const _: () = assert!(std::mem::offset_of!(ResourceDesc, flags) == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

pub(crate) static COPY_LAYOUT_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn copy_offsets() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEX_COPY_OFFSETS").is_some_and(|v| v == "1"))
}

/// Bytes, width and height of one complete storage block. Packed RGB
/// shares two color components across two adjacent texels on the same row.
fn texel_block(format: u32) -> Option<(u64, u64, u64)> {
    if matches!(format, 68 | 69) && copy_offsets() {
        COPY_LAYOUT_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return Some((4, 2, 1));
    }
    let (bytes, block) = element(format)?;
    Some((bytes, block, block))
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`victory-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block_width, block_height) = texel_block(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block_width);
            let h = (height >> mip).max(1).div_ceil(block_height);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The title also renders to R9G9B9E5 (67), which no PC GPU does: 16-bit
/// float RGBA stands in, with at least R9G9B9E5's precision and range.
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::*;
        static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
        let refused = REFUSED.get_or_init(|| {
            STAND_INS.map(|(f, to)| {
                let Some(host) = crate::host::host() else {
                    return false;
                };
                let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                    ..Default::default()
                };
                // SAFETY: a plain query into our own structure.
                let asked = unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_FORMAT_SUPPORT,
                        (&raw mut support).cast(),
                        size_of_val(&support) as u32,
                    )
                };
                let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                    | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
                let refused = asked.is_err() || support.Support1.0 & both != both;
                if refused {
                    tracing::info!(format = f, stand_in = to, "the host does not render to this format: a stand-in is used");
                }
                refused
            })
        });
        if refused[i] {
            return STAND_INS[i].1;
        }
    }
    format
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
#[cfg(windows)]
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
#[cfg(windows)]
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// when a side is used after the other was written
/// (`HostList::twin_use`).
/// shortcut: whole textures are copied, not the mips and slices written.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::pass_plane`). Unordered access views of a multisampled
/// texture stay null.
#[cfg(windows)]
pub(crate) struct Twin {
    /// The colour texture and the state it is in, as a host copy's.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// Which side lacks what the other was written last, after the lists
    /// submitted so far: bit 0 the depth texture, bit 1 the twin.
    pub(crate) behind: std::sync::atomic::AtomicU32,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
}

#[cfg(windows)]
impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
#[cfg(windows)]
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it), and how often a
/// depth plane was used in the list that had written its twin, before the
/// pass (which runs when the list closes).
#[cfg(windows)]
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The colour twin of title texture `this`, if it has one.
#[cfg(windows)]
pub(crate) fn twin(this: This) -> Option<std::sync::Arc<Twin>> {
    if this.is_null() {
        return None;
    }
    if crate::pm4_fast::on() && !depth_and_unordered(this) {
        return None;
    }
    hosted(this, true).and_then(|made| made.1)
}

/// The twin's texture, for the unordered access views of `this`.
#[cfg(windows)]
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    if crate::pm4_fast::on() && !depth_and_unordered(this) {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    twin.map(|t| unsafe { &*std::ptr::from_ref(&t.colour.texture) })
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
#[cfg(windows)]
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    if crate::pm4_fast::on() && !depth_and_unordered(this) {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    let twin = twin?;
    // SAFETY: as in `twin_resource`.
    twin.plane
        .as_ref()
        .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. `VICTORY_DEPTH_TWINS=0` makes none (such views stay null),
/// `VICTORY_DEPTH_TWINS=stencil` only those of formats with a stencil
/// plane, `VICTORY_DEPTH_TWINS=nodepth` none for the depth planes of such
/// formats.
#[cfg(windows)]
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_none_or(|v| v != "0")) {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    static STENCIL_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let stencil_only = *STENCIL_ONLY
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "stencil"));
    if !stencil && stencil_only {
        return None;
    }
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            crate::host::not_resident(),
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    let _ = crate::host::resident(&host.device, &texture);
    crate::host::hot(&host.device, &texture);
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    static NO_PLANE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let no_plane = *NO_PLANE
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "nodepth"));
    let plane = if stencil && !no_plane {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            let _ = crate::host::resident(&host.device, &texture);
            crate::host::hot(&host.device, &texture);
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS))
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS)),
        behind: std::sync::atomic::AtomicU32::new(0),
        through,
        plane,
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 64),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// Views made in another format than their typed host texture's, since the
/// start ([`note_cast`]).
pub(crate) static CAST_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes a `kind` of view ("render target", "shader resource", ...) whose
/// title format `view` is not its typed host texture's `own`: D3D12 has
/// such a view read or write in the texture's format (shader views are
/// given it, `descriptor::host::fits`) or leaves it to the driver (render
/// targets), so an sRGB view of UNORM memory loses its conversion - linear
/// light stored in 8 bits without it keeps few steps in the dark. Each pair
/// is said once, with what the host allows of format casts.
/// shortcut: instrumentation for the posterised colours on NVIDIA
/// (2026-11-26); typeless host textures and the same format pass silently.
#[cfg(windows)]
pub(crate) fn note_cast(kind: &'static str, own: u32, view: u32) {
    if view == 0 || view == own || target_format(view) == own {
        return;
    }
    let typeless = family(own) == own && family(own + 1) == own;
    if typeless {
        return;
    }
    CAST_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<std::collections::BTreeSet<(&'static str, u32, u32)>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 128 && seen.insert((kind, own, view)) {
        let (fully_typed, relaxed) = casting_support();
        tracing::info!(
            kind,
            texture_format = own,
            view_format = view,
            same_family = family(own) == family(view),
            srgb_pair = SRGB.iter().any(|&(s, l)| (s == view && l == own) || (s == own && l == view)),
            host_casts_fully_typed = fully_typed,
            host_relaxed_casts = relaxed,
            "a view in another format than its typed host texture"
        );
    }
}

/// Whether the host may view a typed texture in another format of its
/// family (`CastingFullyTypedFormatSupported`), and in castable formats
/// named at creation (`RelaxedFormatCastingSupported`).
#[cfg(windows)]
pub(crate) fn casting_support() -> (bool, bool) {
    use windows::Win32::Graphics::Direct3D12::*;
    static SUPPORT: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *SUPPORT.get_or_init(|| {
        let Some(host) = crate::host::host() else {
            return (false, false);
        };
        let mut o3 = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
        let mut o12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: feature structures of their sizes.
        let (a, b) = unsafe {
            (
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS3,
                    (&raw mut o3).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS3>() as u32,
                ),
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS12,
                    (&raw mut o12).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
                ),
            )
        };
        let support = (
            a.is_ok() && o3.CastingFullyTypedFormatSupported.as_bool(),
            b.is_ok() && o12.RelaxedFormatCastingSupported.as_bool(),
        );
        tracing::info!(fully_typed = support.0, relaxed = support.1, "host format casting");
        support
    })
}

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

impl PlacedFootprint {
    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block_width, block_height) = texel_block(self.format)?;
        let lines = u64::from(self.height).div_ceil(block_height) * u64::from(self.depth);
        let last = u64::from(self.width).div_ceil(block_width) * element;
        Some(u64::from(self.row_pitch) * lines.saturating_sub(1) + last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block_width, block_height) = texel_block(self.format)?;
        let lines = (u64::from(self.height).div_ceil(block_height) * u64::from(self.depth)).max(1);
        let row = u64::from(self.width).div_ceil(block_width) * element;
        let pitch = row.max(1).next_multiple_of(256);
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch * lines, row, lines, u64::from(self.row_pitch)]))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's upload footprint (offset 0), row count and unpadded row size.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mip = index % mips;
    let plane = index / mips / slices;
    let depth_stencil = matches!(desc.format, 19..=22 | 44..=47);
    // Each plane contains all the mip levels and array slices. Depth and
    // stencil copies use separate formats and 512-byte row alignment.
    let (format, pitch_alignment) = match (depth_stencil, plane) {
        (true, 0) => (39, 512), // DXGI_FORMAT_R32_TYPELESS
        (true, 1) => (60, 512), // DXGI_FORMAT_R8_TYPELESS
        (false, 0) => (desc.format, PITCH),
        _ => return None,
    };
    let (element, block_width, block_height) = texel_block(format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block_width);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block_height);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block_width * element;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(pitch_alignment)).ok()?,
    };
    Some((footprint, u32::try_from(height / block_height).ok()?, row_size))
}

/// Places subresources at 512-byte boundaries relative to the caller's base.
/// Row pitch is aligned to 512 bytes for depth/stencil planes and 256 bytes
/// otherwise. Unknown sizes give the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let origin = if copy_offsets() { base } else { 0 };
    let start = base - origin;
    let mut end = start;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                let offset = end.next_multiple_of(PLACEMENT);
                footprint.offset = origin.wrapping_add(offset);
                if i == 0 && !origin.is_multiple_of(PLACEMENT) {
                    COPY_LAYOUT_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - start } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    desc: ResourceDesc,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

/// As a [`PageMapper`], many at once: `(to, from, len)` each, in order.
pub type ManyPageMapper = fn(&[(u64, u64, u64)]) -> bool;

static MANY_PAGE_MAPPER: std::sync::OnceLock<ManyPageMapper> = std::sync::OnceLock::new();

/// The runtime's mapper of many pages at once.
pub fn use_many_page_mapper(mapper: ManyPageMapper) {
    let _ = MANY_PAGE_MAPPER.set(mapper);
}

pub(crate) fn many_page_mapper() -> Option<ManyPageMapper> {
    MANY_PAGE_MAPPER.get().copied()
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::info!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    #[cfg(windows)]
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
#[cfg(windows)]
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) state: std::sync::atomic::AtomicU32,
    /// The bytes the host gives it.
    bytes: u64,
    /// Whether its contents come from title memory ([`fills`]): counted in
    /// [`KINDS`] while it lives.
    filled: bool,
    /// Made without memory of its own (`crate::tiles`): the tiles its
    /// levels have been given. Its `bytes` are 0: what it holds of the card
    /// is counted there.
    pub(crate) tiled: Option<crate::tiles::Tiled>,
    /// The title's level its level 0 is ([`held_only`]): larger levels have
    /// no place in it.
    pub(crate) base: u32,
    pub(crate) pressure_copy: std::sync::atomic::AtomicBool,
    /// Tells host copies apart that one texture had one after the other.
    pub(crate) serial: u64,
    /// Made in place of one with fewer levels: the slots that show that one
    /// are made again once this one was filled whole.
    pub(crate) grown: std::sync::atomic::AtomicBool,
    /// What the last submitted upload put in it.
    pub(crate) holds: std::sync::Arc<Holds>,
    /// Who makes its first upload (`crate::texture::ahead`).
    pub(crate) ahead: std::sync::atomic::AtomicU8,
    /// The texture's flags (asked once: the runtime takes 100 ns to say, and
    /// every texture of every draw is asked about).
    flags: u32,
    /// Created via `ID3D12Device10::CreateCommittedResource3` with
    /// `pCastableFormats = [R32_UINT, R9G9B9E5_SHAREDEXP]` (`VICTORY_ALIAS_CAST=1`),
    /// allowing zero-copy `R9G9B9E5_SHAREDEXP` SRVs directly on this `R32_UINT` texture.
    pub(crate) castable_r9g9b9e5: bool,
}

/// What a host copy was filled with last: the first level of it, the hash of
/// the title memory it was read from, and optional fast-path metadata.
#[cfg(windows)]
pub(crate) type Holds = std::sync::Mutex<Option<crate::texture::HeldCopy>>;

/// [`HostTexture::serial`] of the last one made.
#[cfg(windows)]
static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
#[cfg(windows)]
type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds (run 23), on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
#[cfg(windows)]
struct Hosted {
    /// The host copy (and twin) once made. Taken out again only by
    /// [`let_go_idle`] and when the title releases the resource.
    made: std::sync::Mutex<Option<Made>>,
    /// The state and clear value the title created the texture with.
    state: u32,
    clear: Option<[u32; 5]>,
    /// When the host copy was last asked for (`crate::host::moment`),
    /// written under `made`'s lock.
    used: std::sync::atomic::AtomicU64,
    /// Zero, waiting for memory, or permanently refused.
    creation: std::sync::atomic::AtomicU8,
    /// Its host copy was let go as idle once.
    gone: std::sync::atomic::AtomicBool,
    /// A texture of another shape was placed at its address since it was
    /// last asked for (`VICTORY_TEXTURE_SUPERSEDED`): the title keeps another
    /// texture there now.
    /// Port of CodeFloe PR #329 (`02e7d72` / Darner `5c0f390`, infamous20x, GPL-3.0-or-later).
    superseded: std::sync::atomic::AtomicBool,
    /// When [`let_go_superseded`] last let its host copy go
    /// (`crate::host::moment`; 0: not since it was made again).
    superseded_gone: std::sync::atomic::AtomicU64,
    /// When this texture was last marked superseded (`crate::host::moment`).
    /// Used to distinguish same-frame multi-thread races from real ping-pong.
    superseded_marked: std::sync::atomic::AtomicU64,
    /// This placed texture (or its address) flipped back after a frame or was
    /// recreated after superseded eviction: sticky/hot, never evict as superseded.
    superseded_sticky: std::sync::atomic::AtomicBool,
    /// Already present in [`SUPERSEDED_DUE`] (O(1) queue deduplication).
    superseded_queued: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// The lowest level a view asked for since it had no host copy
    /// ([`want_level`]; `u32::MAX`: none said).
    wanted: std::sync::atomic::AtomicU32,
    /// The next host copy takes the place of one with fewer levels.
    grown: std::sync::atomic::AtomicBool,
    /// When [`slot_evict`] last let its host copy go with its slots
    /// (`crate::host::moment`; 0: not since it came back), and when a copy
    /// made after that came back: not taken so again for [`PROTECT_MS`].
    slot_evicted: std::sync::atomic::AtomicU64,
    slot_returned: std::sync::atomic::AtomicU64,
    /// First retained mip while waiting for room to grow.
    small: std::sync::atomic::AtomicU32,
    /// A texture placed in title memory that is not all mapped yet: the most
    /// detailed level whose memory is all there ([`show_whole_from`]; 0: all of
    /// it is, or nothing was said). Its views begin there when
    /// `VICTORY_PARTLY_CLAMP=1`.
    partly: std::sync::atomic::AtomicU32,
    /// `VICTORY_ALIAS_CAST=1`: title source texture address (`This as usize`)
    /// that this placed alias texture's SRV was created directly against via
    /// relaxed format casting (0 if uncast).
    cast_bound: std::sync::atomic::AtomicUsize,
    /// `VICTORY_ALIAS_CAST=1`: whether this title texture currently holds a live
    /// `HostTexture` created via `CreateCommittedResource3` with relaxed format
    /// casting `[R32_UINT, R9G9B9E5_SHAREDEXP]`. Lock-free fast filter for
    /// same-draw conflict detection and `alias_cast_active`.
    castable_source: std::sync::atomic::AtomicBool,
    /// `now_ms()` timestamp until which `let_go_idle` skips re-locking this
    /// texture after observing it slot/list-pinned (`strong_count > 1 ||
    /// references > 1`), avoiding O(N) re-sorts and COM refcount churn every
    /// sweep tick when `VICTORY_SLOT_EVICT=0`.
    pin_recheck_ms: std::sync::atomic::AtomicU64,
}

/// Whether a texture the title places in memory is read, kept and uploaded
/// from the first level its views show on (`VICTORY_HELD_LEVELS=0`: whole,
/// as before). Such a title describes every level of a texture and views it
/// from the first one it holds; the memory of the larger ones is the next
/// texture's, or nothing. Of two recorded world frames the levels some slot
/// shows are 1.2 and 1.6 GB of the 6.3 and 6.7 GB of such host copies, and
/// most of what was found "changed" and uploaded again was other textures'
/// bytes.
#[cfg(windows)]
pub(crate) fn held_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_HELD_LEVELS").is_none_or(|v| v != "0") && !crate::tiles::wanted()
    })
}

/// The first level a placed texture's view shows: of views of one 2D
/// texture (the others show whole textures). After victory-amd 4436f8f1.
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D_VIEW: u32 = 4;
    match *view {
        [_, TEXTURE_2D_VIEW, _, _, first, ..] => first.min(15),
        _ => 0,
    }
}

/// The level from which on a texture of layout `layout` is read for a view
/// that starts at `first`: the smallest levels share a block and are read
/// together; 0 where the larger ones lie between the smaller ones.
pub(crate) fn read_from(layout: &victory_formats::texture::Layout, first: u32) -> u32 {
    if layout.slices != 1 || layout.mips.is_empty() {
        return 0;
    }
    let first = first.min(layout.first_tail_mip).min(layout.mips.len() as u32 - 1);
    if layout.bytes_from(first) < layout.size { first } else { 0 }
}

/// The level a host copy begins at for views that start at `first`: one the
/// host can have as a texture's level 0 ([`read_from`]; block-compressed
/// formats in whole blocks).
#[cfg(windows)]
fn base_level(desc: &ResourceDesc, first: u32) -> u32 {
    const TEXTURE_2D: u32 = 3;
    if first == 0
        || !fills(desc)
        || desc.dimension != TEXTURE_2D
        || desc.depth_or_array_size != 1
        || desc.mip_levels <= 1
        || desc.sample_count > 1
    {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return 0;
    }
    let block = u64::from(layout.desc.block.max(1));
    let mut base = read_from(layout, first).min(u32::from(desc.mip_levels) - 1);
    let whole = |side: u64| side != 0 && side.is_multiple_of(block);
    while base > 0 && !(whole(desc.width >> base) && whole(u64::from(desc.height) >> base)) {
        base -= 1;
    }
    base
}

/// The bytes of title memory a placed texture with the resource description
/// `desc` is read from for a view that starts at level `first`; `None` as
/// [`placed_bytes`]. Remembered: asked for every slot that is looked at.
#[cfg(windows)]
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    if first == 0 || !held_only() {
        return placed_bytes(desc);
    }
    type Known = std::collections::HashMap<([u32; 14], u32), Option<u64>>;
    thread_local! {
        static KNOWN: std::cell::RefCell<Known> = std::cell::RefCell::default();
    }
    KNOWN.with(|known| {
        *known.borrow_mut().entry((*desc, first)).or_insert_with(|| {
            let whole = placed_bytes(desc)?;
            // SAFETY: 56 bytes in the description's layout.
            let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
            let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
                return Some(whole);
            };
            let layout = &t.planes[0].layout;
            Some(layout.bytes_from(read_from(layout, first)).min(whole))
        })
    })
}

/// Host copies replaced by ones with more levels, for as long as a thread
/// that asked for one may still be about to record its use
/// ([`host_resource`]): when, and the copy.
#[cfg(windows)]
static REPLACED: std::sync::Mutex<Vec<(u64, Made)>> = std::sync::Mutex::new(Vec::new());

/// Since the start: host copies made with a first level other than the
/// title's, and their bytes; host copies replaced by one with more levels;
/// bytes of title memory such copies' textures take whole.
#[cfg(windows)]
pub(crate) static HELD: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A view of the placed texture `this` that starts at level `first` is made
/// or brought up to date: a host copy without that level is replaced by one
/// with it (made and filled at the next use; the slots that show the old
/// one go on showing it until that is done).
#[cfg(windows)]
pub(crate) fn want_level(this: This, first: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !held_only() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !r.host.placed.load(Relaxed) {
        return;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let Some((host, _)) = made.as_ref() else {
        r.host.wanted.fetch_min(first, Relaxed);
        return;
    };
    // A copy made small (for want of room, or shrunk) keeps its small levels
    // until `grow_small` lets it have more: replaced here, it was made small
    // again at once, and again at the next view of it, each old copy held for
    // a second before it went (runs lt1 and lt2: 18 GB of the card's 11 in
    // use within a minute, then a list that would not close).
    if r.host.small.load(Relaxed) != 0 {
        r.host.wanted.fetch_min(first, Relaxed);
        return;
    }
    if host.base == 0 || host.base <= base_level(&r.desc, first) {
        return;
    }
    // One the host GPU wrote holds what title memory does not: made again
    // from title memory it lost it (a baked make-up copied into such a
    // view's resource went black when the face came closer; upstream
    // `e530c0034`). Kept; the copies into it make it whole first
    // (`crate::list`, [`placed_twins`]).
    if placed_copied() && crate::texture::host_wrote(this as usize) {
        return;
    }
    r.host.wanted.store(first, Relaxed);
    // Under the lock, as in `let_go_idle`.
    crate::texture::unstage(this);
    r.host.grown.store(true, Relaxed);
    HELD[2].fetch_add(1, Relaxed);
    if let Some(old) = made.take() {
        clear_castable_source(&r.host);
        REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
    }
}

/// Whether a new texture the title fills is made from its small levels when
/// the card has no room ([`make_small`]) instead of waiting for room
/// (`VICTORY_SMALL_WHEN_FULL=0`: it waits, as before). Waiting, a slot of it
/// showed the neutral texture (black surfaces, indoors above all) or went on
/// showing the texture it showed before (`VICTORY_KEEP_SHOWN`: wrong
/// textures, the whole world in long sessions): the card stays full in play
/// (run lc1: over the line from the second minute on, 109,242 slots shown
/// neutral and 167,450 kept on another texture by then). A texture streamer
/// shows a texture from its small levels until the large ones are in; so
/// does this.
#[cfg(windows)]
pub(crate) fn small_when_full() -> bool {
    crate::asked_for!("VICTORY_SMALL_WHEN_FULL") && held_only() && texture_budget_limit().is_none()
}

/// The most bytes of the console layout a host copy made for want of room
/// may take (`VICTORY_SMALL_COPY_KB`, 256 KiB by default: a 256x256 texture
/// of a byte a texel and its smaller levels).
#[cfg(windows)]
fn small_copy_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_SMALL_COPY_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256).max(16).saturating_mul(1024)
    })
}

/// The level a small host copy of a texture described by `desc` begins at:
/// the first level whose levels from it on take at most `most` bytes of the
/// console layout, as the host can have it as level 0 ([`base_level`]); 0:
/// the texture cannot be cut so (one level, not 2D, an XOR layout ...).
#[cfg(windows)]
fn small_base(desc: &ResourceDesc, most: u64) -> u32 {
    let levels = u32::from(desc.mip_levels);
    if levels <= 1 {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    let Some(first) = (1..levels).find(|&level| layout.bytes_from(read_from(layout, level)) <= most) else {
        return 0;
    };
    let base = base_level(desc, first);
    if layout.bytes_from(base) <= most { base } else { 0 }
}

/// Textures made small for want of room ([`make_small`]), oldest first, for
/// [`grow_small`].
#[cfg(windows)]
static SMALL: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Since the start: textures made small for want of room; those grown to
/// their levels again; those gone before they grew.
#[cfg(windows)]
pub(crate) static SMALL_COUNTS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Since the start: textures without a smaller level, small whole, made whole
/// for want of room ([`make_small`]).
#[cfg(windows)]
pub(crate) static SMALL_COUNTS_WHOLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Slots admitted using a host texture that already existed.
#[cfg(windows)]
pub(crate) static SMALL_REUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(windows)]
pub(crate) fn small_pending() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    SMALL_COUNTS[0].load(Relaxed) > SMALL_COUNTS[1].load(Relaxed).saturating_add(SMALL_COUNTS[2].load(Relaxed))
}

/// Textures made small for want of room and not grown yet.
#[cfg(windows)]
pub(crate) fn small_waiting() -> usize {
    SMALL.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// The card has no room for new textures (`room`): title texture `this`,
/// which has no host copy yet, gets one of its small levels only
/// ([`small_base`]), and is grown when there is room ([`grow_small`]).
/// False if it cannot be (not a placed 2D texture the title fills with
/// several levels, it has a host copy, the switch is off): it waits for room
/// as before.
#[cfg(windows)]
pub(crate) fn make_small(this: This) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !small_when_full() {
        return false;
    }
    let r = resource(this);
    if !fills(&r.desc) || !r.host.placed.load(Relaxed) || is_aliased(this) {
        return false;
    }
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    // It has a host copy already (a slot written with another view of it, or
    // a new record of the same view): shown from that copy, which takes no
    // more of the card. Held instead, the slot showed the neutral texture
    // while the card was full (run lt6: 31,402 such refusals, black models
    // indoors). A copy without all its levels is marked small, so that its
    // views do not replace it (`want_level`) before there is room.
    if let Some((host, _)) = made.as_ref() {
        SMALL_REUSED.fetch_add(1, Relaxed);
        if host.base > 0 && r.host.small.load(Relaxed) == 0 {
            host.pressure_copy.store(true, Relaxed);
            r.host.small.store(host.base, Relaxed);
            drop(made);
            SMALL.lock().unwrap_or_else(|e| e.into_inner()).push(this as usize);
            SMALL_COUNTS[0].fetch_add(1, Relaxed);
        }
        return true;
    }
    if r.host.creation.load(Relaxed) == CREATION_REFUSED {
        return false;
    }
    if r.host.small.load(Relaxed) != 0 {
        return true;
    }
    let base = small_base(&r.desc, small_copy_most());
    if base == 0 {
        // No smaller level to begin at (one level, a layout not cut so),
        // but small whole: all of it, as cheap as a small copy (run lt6:
        // 267,009 such refusals, each slot neutral while the card was full).
        if footprint(&r.desc).is_some_and(|f| f.size <= small_copy_most()) {
            SMALL_COUNTS_WHOLE.fetch_add(1, Relaxed);
            return true;
        }
        return false;
    }
    r.host.small.store(base, Relaxed);
    drop(made);
    SMALL.lock().unwrap_or_else(|e| e.into_inner()).push(this as usize);
    SMALL_COUNTS[0].fetch_add(1, Relaxed);
    true
}

/// With room again: textures made small ([`make_small`]) get the levels
/// their views ask for, the oldest first, up to `most` bytes of their whole
/// console layouts this call. A host copy made small is replaced (as by
/// [`want_level`]: made and uploaded at the next texture pass, its slots
/// showing the small one until that upload has run); one not made yet just
/// loses the mark. Returns how many grew.
#[cfg(windows)]
pub(crate) fn grow_small(most: u64) -> usize {
    use std::sync::atomic::Ordering::Relaxed;
    let list = std::mem::take(&mut *SMALL.lock().unwrap_or_else(|e| e.into_inner()));
    if list.is_empty() {
        return 0;
    }
    let mut keep = Vec::new();
    let mut grew = 0;
    let mut bytes = 0u64;
    {
        // (Not waited for: the sweep holds the table a while; see
        // `copy_state_now`.)
        let Some(all) = textures_now() else {
            SMALL.lock().unwrap_or_else(|e| e.into_inner()).extend(list);
            return 0;
        };
        for at in list {
            if !all.contains(&at) {
                SMALL_COUNTS[2].fetch_add(1, Relaxed);
                continue;
            }
            // SAFETY: in the table, under its lock: a texture leaves it
            // before it is freed.
            let r = unsafe { &*(at as *const Resource) };
            if r.host.small.load(Relaxed) == 0 {
                continue;
            }
            if bytes >= most {
                keep.push(at);
                continue;
            }
            let mut made = match r.host.made.try_lock() {
                Ok(made) => made,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    keep.push(at);
                    continue;
                }
            };
            r.host.small.store(0, Relaxed);
            SMALL_COUNTS[1].fetch_add(1, Relaxed);
            // (A copy that holds the levels its views asked for, as one made
            // small for having a copy already may: kept, not made again.)
            let asked = r.host.wanted.load(Relaxed);
            if made
                .as_ref()
                .is_some_and(|(host, _)| host.base > 0 && (asked == u32::MAX || host.base > base_level(&r.desc, asked)))
            {
                crate::texture::unstage(at as This);
                r.host.grown.store(true, Relaxed);
                if let Some(old) = made.take() {
                    clear_castable_source(&r.host);
                    REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
                }
                drop(made);
                // Its slots are due at the next pass, which makes the copy
                // with the levels their views show and shows it once its
                // upload has run (`HostHeap::texture_slot_flip`): until then
                // they show the small one.
                remade_due(r);
            }
            bytes += footprint(&r.desc).map_or(0, |f| f.size);
            grew += 1;
        }
    }
    SMALL.lock().unwrap_or_else(|e| e.into_inner()).extend(keep);
    grew
}

/// The slots of title texture `r`, whose host copy was taken out to be made
/// again with other levels, are due at the next texture pass (as if its
/// memory had been mapped again: `descriptor::host::remapped`).
#[cfg(windows)]
fn remade_due(r: &Resource) {
    // Its first byte alone: the slots of views that begin there. The title
    // packs other textures where its larger levels would be, and a range of
    // its whole size made theirs due as well.
    crate::descriptor::host::remapped(r.data() as usize, 1);
}


/// Whether the card may still take small copies ([`make_small`]) while it has
/// no room for whole ones: what is in use, less the free part of the texture
/// blocks (a small copy is cut from those first: `crate::pool`), under 97
/// hundredths of its budget (past the budget the system moves the card's
/// memory into the PC's). Counted without the blocks' free part, the card
/// in play stood at 99 % of its budget with 1.7 GB free in them, and not one
/// small copy was made (run lt3).
#[cfg(windows)]
pub(crate) fn small_room(memory: Option<[u64; 4]>) -> bool {
    match memory {
        Some([budget, used, ..]) => used.saturating_sub(crate::pool::texture_room()) < budget / 100 * 97,
        None => true,
    }
}

/// Counts for the memory line: host copies of textures the title fills
/// alive and their bytes; such copies let go as idle since the start and
/// their bytes; made again after that and their bytes; and host copies made
/// since the start.
#[cfg(windows)]
pub(crate) static KINDS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Title textures the host renders to or writes ([`fills`] false), since the
/// start: made, and released by the title. For the memory line: if the title
/// goes on making them and releases few, the host copies the sweep never lets
/// go are ones the title still holds (#791).
#[cfg(windows)]
pub(crate) static TARGET_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Every title texture alive (not buffers), by address: for the sweep and
/// the memory line. A texture leaves the table before it is freed.
#[cfg(windows)]
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

#[cfg(windows)]
fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// [`textures`], or None while another thread holds the table.
#[cfg(windows)]
fn textures_now() -> Option<std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>>> {
    match TEXTURES.try_lock() {
        Ok(all) => Some(all),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// A title texture held alive by an owned reference ([`alias_of`]); the
/// reference is let go when this is dropped. Fork PR #1336 (CwWwWwW,
/// f8fab6fb), as carried in CuteBooty/victory-8gb.
#[cfg(windows)]
pub(crate) struct Held(This);

// SAFETY: `Held` owns an atomic COM refcount (`object::add_ref_alive` /
// `object::release_boxed::<Resource>`) and may be sent across threads.
#[cfg(windows)]
unsafe impl Send for Held {}

#[cfg(windows)]
impl Held {
    /// Acquire a reference while the caller's registry lock excludes freeing the box.
    pub(crate) fn try_hold(this: This) -> Option<Self> {
        crate::object::add_ref_alive(this).then(|| Held(this))
    }

    /// The texture the handle keeps alive.
    pub(crate) fn get(&self) -> This {
        self.0
    }
}

#[cfg(windows)]
impl Drop for Held {
    fn drop(&mut self) {
        crate::object::release_boxed::<Resource>(self.0);
    }
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
#[cfg(windows)]
static TARGETS_AT: std::sync::RwLock<std::collections::BTreeMap<u64, usize>> =
    std::sync::RwLock::new(std::collections::BTreeMap::new());

/// Monotonic generation bumped whenever a castable `R32_UINT` target enters or
/// leaves `TARGETS_AT`, or gains/loses a castable `HostTexture`. Used by
/// `HostHeap::mirror`, `ListViews`, and `State::tables` for lock-free O(1)
/// validation of cached alias-cast descriptors.
#[cfg(windows)]
static ALIAS_CAST_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Count of live title textures whose current `HostTexture` has
/// `castable_r9g9b9e5 == true`. Allows `State::tables` to skip conflict scans
/// in 1 relaxed atomic load when no castable sources exist.
#[cfg(windows)]
static CASTABLE_SOURCES_LIVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(windows)]
fn note_castable_source(host: &Hosted) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    if !host.castable_source.swap(true, Release) {
        CASTABLE_SOURCES_LIVE.fetch_add(1, Relaxed);
    }
    ALIAS_CAST_GEN.fetch_add(1, Release);
}

#[cfg(windows)]
fn clear_castable_source(host: &Hosted) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    if host.castable_source.swap(false, Release) {
        CASTABLE_SOURCES_LIVE.fetch_sub(1, Relaxed);
        ALIAS_CAST_GEN.fetch_add(1, Release);
    }
}

/// Current alias-cast source generation (1 lock-free atomic load).
#[cfg(windows)]
#[inline]
pub(crate) fn alias_cast_gen() -> u64 {
    ALIAS_CAST_GEN.load(std::sync::atomic::Ordering::Acquire)
}

/// Bumps the alias-cast generation (tests / explicit invalidation).
#[cfg(all(windows, test))]
pub(crate) fn bump_alias_cast_gen() -> u64 {
    ALIAS_CAST_GEN.fetch_add(1, std::sync::atomic::Ordering::Release) + 1
}

/// Whether at least one castable `R32_UINT` source texture currently exists.
#[cfg(windows)]
#[inline]
pub(crate) fn has_castable_sources() -> bool {
    CASTABLE_SOURCES_LIVE.load(std::sync::atomic::Ordering::Relaxed) > 0
}

/// Lock-free check: whether `this` currently holds a live castable `R32_UINT`
/// `HostTexture` (`CreateCommittedResource3`).
#[cfg(windows)]
#[inline]
pub(crate) fn is_castable_alias_source(this: This) -> bool {
    !this.is_null() && resource(this).host.castable_source.load(std::sync::atomic::Ordering::Relaxed)
}

/// Lock-free check: whether `this` is a placed `R9G9B9E5_SHAREDEXP` texture
/// that may alias a castable `R32_UINT` source.
#[cfg(windows)]
#[inline]
pub(crate) fn is_r9g9b9e5_placed(this: This) -> bool {
    const R9G9B9E5: u32 = 67;
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    r.host.placed.load(std::sync::atomic::Ordering::Relaxed) && pc_format(r.desc.format) == R9G9B9E5
}

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other was filled from title memory, which nothing
/// writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light (run 88).
/// `VICTORY_ALIAS_COPY=0`: none is found, as before; `=1`: only textures
/// of one level and one layer, as at first.
///
/// The texture is pinned under the table's lock and handed back held: once
/// the lock is let go the title can drop its last reference, and the
/// caller's alias copy still needs it (use-after-free, or a copy from the
/// next texture at the same address). One already being released is not
/// returned. Fork PR #1336 (CwWwWwW, f8fab6fb).
#[cfg(windows)]
pub(crate) fn alias_of(this: This) -> Option<Held> {
    alias_with(this, Held::try_hold).flatten()
}

/// Whether `VICTORY_ALIAS_CAST=1` is enabled (opt-in; unset = off, exact
/// `rel/v2.2-tester` copy path). Uses D3D12 `RelaxedFormatCastingSupported`
/// (`CreateCommittedResource3` with `[R32_UINT, R9G9B9E5_SHAREDEXP]`) to
/// create `R9G9B9E5_SHAREDEXP` SRVs directly on the `R32_UINT` source texture,
/// eliminating `OwnAlias` texture-to-texture copies and copy-state transitions.
#[cfg(windows)]
pub(crate) fn alias_cast_on() -> bool {
    #[cfg(test)]
    if let Some(v) = ALIAS_CAST_TEST.with(|c| c.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_ALIAS_CAST") || crate::switch::on("VICTORY_ALIAS_CAST_V2");
        if on {
            tracing::info!(
                "VICTORY_ALIAS_CAST=1: zero-copy relaxed format casting with persistent cast SRV cache for R32_UINT -> R9G9B9E5_SHAREDEXP alias views"
            );
        }
        on
    })
}

#[cfg(all(windows, test))]
thread_local! {
    static ALIAS_CAST_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(all(windows, test))]
pub(crate) fn with_alias_cast<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            ALIAS_CAST_TEST.with(|c| c.set(self.0));
        }
    }
    let prev = ALIAS_CAST_TEST.with(|c| c.replace(Some(on)));
    let _guard = Guard(prev);
    f()
}

/// Returns `(source_held, source_host_copy)` if `placed` is an `R9G9B9E5_SHAREDEXP`
/// alias view over an `R32_UINT` texture whose host copy was created castable
/// (`CreateCommittedResource3`), with matching geometry and zero base/tiling.
#[cfg(windows)]
pub(crate) fn alias_cast_source(placed: This) -> Option<(Held, std::sync::Arc<HostTexture>)> {
    const R32_UINT: u32 = 42;
    if !alias_cast_on() || !is_r9g9b9e5_placed(placed) {
        return None;
    }
    let source = alias_of(placed)?;
    let s = resource(source.get());
    if pc_format(s.desc.format) != R32_UINT {
        return None;
    }
    let copy = host_copy(source.get())?;
    if !copy.castable_r9g9b9e5 || copy.base != 0 || copy.tiled.is_some() {
        return None;
    }
    Some((source, copy))
}

/// Records that `placed`'s SRV was created directly against `source` via
/// relaxed format casting (or `0` when uncast).
#[cfg(windows)]
pub(crate) fn note_alias_cast_bound(placed: This, source: This) {
    if !placed.is_null() {
        resource(placed)
            .host
            .cast_bound
            .store(source as usize, std::sync::atomic::Ordering::Release);
    }
}

/// Returns `source_held` if `placed` is currently bound via a relaxed-cast SRV
/// pointing directly at `source` (so `readable()` can skip `texture::alias` and
/// transition `source` directly to `SHADER_RESOURCE`). Avoids locking
/// `source.host.made` or cloning `Arc<HostTexture>` on the hot draw path.
#[cfg(windows)]
pub(crate) fn alias_cast_active(placed: This) -> Option<Held> {
    const R32_UINT: u32 = 42;
    if !alias_cast_on() || !is_r9g9b9e5_placed(placed) {
        return None;
    }
    let bound = resource(placed)
        .host
        .cast_bound
        .load(std::sync::atomic::Ordering::Acquire);
    if bound == 0 {
        return None;
    }
    alias_with(placed, |other| {
        if other as usize != bound {
            return None;
        }
        let s = resource(other);
        if pc_format(s.desc.format) != R32_UINT
            || !s.host.castable_source.load(std::sync::atomic::Ordering::Acquire)
        {
            return None;
        }
        Held::try_hold(other)
    })
    .flatten()
}

/// Whether [`alias_of`] would find a texture for `this`, for callers that
/// only ask: nothing is pinned, so none of them can end up dropping the
/// texture's last reference.
#[cfg(windows)]
pub(crate) fn is_aliased(this: This) -> bool {
    alias_with(this, |_| ()).is_some()
}

/// The lookup behind [`alias_of`]: `found` runs on the texture while the
/// table's lock is still held.
#[cfg(windows)]
fn alias_with<R>(this: This, found: impl FnOnce(This) -> R) -> Option<R> {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if this.is_null()
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "0"))
    {
        return None;
    }
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole =
        *WHOLE.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "1"));
    let r = resource(this);
    // A level count of 0 asks for a full chain: not counted here.
    let one = |d: &ResourceDesc| {
        d.dimension != BUFFER
            && d.mip_levels >= 1
            && d.depth_or_array_size >= 1
            && (whole || (d.mip_levels == 1 && d.depth_or_array_size == 1))
            && d.sample_count <= 1
    };
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one(&r.desc) {
        return None;
    }
    // Under the table's read lock: a texture leaves it under write lock before it is freed.
    let targets = TARGETS_AT.read().unwrap_or_else(|e| e.into_inner());
    let other = *targets.get(&(r.data() as u64))? as This;
    let o = resource(other);
    const DEPTH: u32 = 0x2;
    let same = one(&o.desc)
        && o.desc.dimension == r.desc.dimension
        && o.desc.width == r.desc.width
        && o.desc.height == r.desc.height
        && o.desc.mip_levels == r.desc.mip_levels
        && o.desc.depth_or_array_size == r.desc.depth_or_array_size
        && o.desc.flags & DEPTH == 0
        && target_format(o.desc.format) == o.desc.format
        && element(o.desc.format).is_some_and(|e| e.1 == 1 && Some(e) == element(r.desc.format));
    if !same && r.desc.sample_count <= 1 {
        // What shaders wrote there is on the card in the other texture; this
        // one is filled from title memory, which they never reached. Each
        // kind of pair is said once.
        static SAID: std::sync::Mutex<std::collections::BTreeSet<[u32; 6]>> =
            std::sync::Mutex::new(std::collections::BTreeSet::new());
        let pair = [
            r.desc.width as u32,
            r.desc.height,
            r.desc.format,
            o.desc.width as u32,
            o.desc.height,
            o.desc.format,
        ];
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() < 64 && said.insert(pair) {
            tracing::warn!(
                view = ?this,
                texture = ?other,
                "a placed texture lies where a texture the host writes does, and is not like it (width, height, format of each): {pair:?}, levels {} and {}, layers {} and {}",
                r.desc.mip_levels, o.desc.mip_levels, r.desc.depth_or_array_size, o.desc.depth_or_array_size
            );
        }
    }
    // (Still under `targets`: a texture leaves the table before it is freed.)
    same.then(|| found(other))
}

/// Says (once per kind of pair, at most 64 lines) that the texture the
/// title placed at `address` ([`texture_at`]), `this`, lies inside the
/// memory of a texture the host renders to or writes without starting
/// where that texture starts. [`alias_of`] finds only a view at the very
/// start; one placed further in (a level, a layer, a corner of an atlas) is
/// filled from title memory, which the host's writes never reach: what
/// lay there before (another texture's bytes) or zeros. Diagnostics for
/// textures that read as noise or black where the title rendered them.
#[cfg(windows)]
fn placed_inside_target(address: u64, this: This) {
    let hit = {
        let targets = TARGETS_AT.read().unwrap_or_else(|e| e.into_inner());
        targets.range(..address).next_back().map(|(&start, &other)| (start, other))
    };
    let Some((start, other)) = hit else {
        return;
    };
    let (r, o) = (resource(this), resource(other as This));
    let Some(size) = footprint(&o.desc).map(|f| f.size) else {
        return;
    };
    if address >= start.saturating_add(size) {
        return;
    }
    static SAID: std::sync::Mutex<std::collections::BTreeSet<[u32; 8]>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let pair = [
        r.desc.width as u32,
        r.desc.height,
        r.desc.format,
        u32::from(r.desc.mip_levels),
        o.desc.width as u32,
        o.desc.height,
        o.desc.format,
        u32::from(o.desc.mip_levels),
    ];
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() < 64 && said.insert(pair) {
        tracing::warn!(
            view = ?this,
            texture = ?other,
            offset = format_args!("{:#x}", address - start),
            target_bytes = size,
            target_flags = format_args!("{:#x}", o.desc.flags),
            "a placed texture lies inside the memory of a texture the host writes, not at its start: it is filled from title memory, which the host's writes never reach (width, height, format, levels of each): {pair:?}"
        );
    }
}

/// Whether host copies are made on first use. On by default;
/// `VICTORY_LAZY_TEXTURES=0` makes each when the title creates its texture,
/// as before.
#[cfg(windows)]
fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
#[cfg(any(windows, test))]
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
#[cfg(windows)]
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// Whether a texture described by `desc` gets its host copy when a view of
/// it is written into a view heap, instead of on its first use: one the
/// host writes through unordered access alone (no target or depth flag)
/// whose texels take `most` bytes or fewer.
///
/// A host copy is made when a list names its texture. A target or a depth
/// texture is always named, by the list that binds it. A texture written
/// through unordered access may never be: the title's programs can take
/// both the view they write and the view they read from the view heap by an
/// index they read from a buffer, and then no list names it. The terrain's
/// virtual texture does: its page table (256x256 R16_UINT, six levels) is
/// written by `terrain_indirection_texture:CS_UpdateIndirection` and read
/// by the tessellated terrain's `PS_TexturedDeferred` that way. Its slot
/// waited for a whole run and read as nothing, so every lookup gave page 0:
/// one tile of the atlas repeated over the ground next to water, and
/// changed as the title drew that page again.
///
/// The size keeps this to tables. Of the 39 such textures nothing else had
/// made after 4,200 frames at a beach, 33 were under 1 MiB (1.9 MiB
/// together, the page table among them); the other six took 91 MiB.
#[cfg(windows)]
fn made_with_view(desc: &ResourceDesc, most: u64) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    const UNORDERED: u32 = 0x4;
    if desc.dimension == BUFFER || desc.flags & TARGET_DEPTH_UNORDERED != UNORDERED {
        return false;
    }
    let Some((bytes, block_width, block_height)) = texel_block(desc.format) else {
        return false;
    };
    let first = desc.width.div_ceil(block_width)
        * u64::from(desc.height).div_ceil(block_height)
        * bytes
        * u64::from(desc.depth_or_array_size.max(1))
        * u64::from(desc.sample_count.max(1));
    // (All levels are a third more than the first.)
    let all = if desc.mip_levels == 1 { first } else { first + first / 3 };
    all <= most
}

/// Whether texture `this` gets its host copy when a view of it is written
/// into a view heap ([`made_with_view`]). `VICTORY_UNORDERED_NOW_KB` is the
/// most its texels take, 1024 by default; 0: none does, as before.
#[cfg(windows)]
pub(crate) fn made_with_its_view(this: This) -> bool {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_UNORDERED_NOW_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1024)
            << 10
    });
    !this.is_null() && most > 0 && made_with_view(&resource(this).desc, most)
}

#[cfg(windows)]
pub(crate) static UPLOAD_RETRIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(windows)]
const CREATION_PRESSURED: u8 = 1;
#[cfg(windows)]
const CREATION_REFUSED: u8 = 2;

#[cfg(windows)]
thread_local! {
    /// Set by [`try_host_texture_with`] when a committed host texture was
    /// created but `MakeResident` / `mapped()` failed transiently, and consumed
    /// by [`hosted_with`].
    static NOT_RESIDENT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether transient texture creation/residency failures (`E_OUTOFMEMORY` or
/// `MakeResident`/`mapped` errors) enter the temporary `CREATION_PRESSURED`
/// retry path instead of permanently latching `CREATION_REFUSED` (black
/// texture for the rest of the run) (`VICTORY_RES_RETRY_TRANSIENT=1`; off by
/// default). Invalid-descriptor errors and device-removed errors still latch
/// `CREATION_REFUSED` immediately (after FoxHound `c06ef76`, `readmet3xt-lab`,
/// GPL-3.0).
#[cfg(windows)]
fn res_retry_transient() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| res_retry_transient_from(std::env::var_os("VICTORY_RES_RETRY_TRANSIENT").as_deref()))
}

#[cfg(windows)]
fn res_retry_transient_from(raw: Option<&std::ffi::OsStr>) -> bool {
    raw.is_some_and(|v| v == "1")
}

#[cfg(windows)]
fn is_transient_texture_error(
    retry_oom: bool,
    retry_transient: bool,
    error_code: i32,
    not_resident: bool,
) -> bool {
    const DXGI_DEVICE_REMOVED: i32 = 0x887A_0005_u32 as i32;
    const DXGI_DEVICE_HUNG: i32 = 0x887A_0006_u32 as i32;
    const DXGI_DEVICE_RESET: i32 = 0x887A_0007_u32 as i32;
    const DXGI_DRIVER_INTERNAL: i32 = 0x887A_0020_u32 as i32;
    let oom = error_code == windows::Win32::Foundation::E_OUTOFMEMORY.0;
    let removed = matches!(
        error_code,
        DXGI_DEVICE_REMOVED | DXGI_DEVICE_HUNG | DXGI_DEVICE_RESET | DXGI_DRIVER_INTERNAL
    );
    (retry_oom && oom) || (retry_transient && !removed && (oom || not_resident))
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be): a descriptor slot written with a view of it waits
/// (`crate::descriptor::make_waiting`).
#[cfg(windows)]
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    let state = r.host.creation.load(std::sync::atomic::Ordering::Relaxed);
    r.desc.dimension != BUFFER
        && state != CREATION_REFUSED
        && (lazy() || state == CREATION_PRESSURED)
        && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none()
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
#[cfg(windows)]
fn hosted(this: This, make: bool) -> Option<Made> {
    hosted_with(this, make, |d, s, c, res| {
        let full = d.mip_levels == resource(this).desc.mip_levels && fully_written_for(this);
        try_host_texture_with(d, s, c, res, full)
    })
    .ok()
    .flatten()
}

/// The allocation is still eligible after the renderer's memory cooldown.
#[cfg(windows)]
#[derive(Debug)]
pub(crate) struct TextureDeferred;

#[cfg(any(windows, test))]
fn tex_retry_after_oom_for(val: Option<&str>) -> bool {
    !matches!(val.map(str::trim), Some("0"))
}

/// Whether a transient `E_OUTOFMEMORY` while creating a host texture defers
/// creation instead of permanently marking the texture `CREATION_REFUSED`.
/// Defaults on (`VICTORY_TEX_RETRY_AFTER_OOM=0` restores permanent refusal).
#[cfg(windows)]
fn tex_retry_after_oom() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("VICTORY_TEX_RETRY_AFTER_OOM").ok();
        tex_retry_after_oom_for(raw.as_deref())
    })
}

#[cfg(windows)]
fn hosted_with(
    this: This,
    make: bool,
    create: impl FnOnce(&ResourceDesc, u32, *const c_void, bool) -> TextureAllocation,
) -> Result<Option<Made>, TextureDeferred> {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return Ok(None);
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let mut sticky_addr: Option<u64> = None;
    if made.is_none() {
        let state = r.host.creation.load(Relaxed);
        if !make || state == CREATION_REFUSED {
            return Ok(None);
        }
        if state == CREATION_PRESSURED && crate::residency::upload_refused() {
            return Err(TextureDeferred);
        }
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        // Levels on demand (`crate::tiles`): a texture the title places in
        // memory and fills, of a megabyte or more, that does not hold all
        // its levels now, is made without memory and given it level by
        // level. It does not hold them all if its memory is not all
        // mapped, if the next texture starts inside its span, or if a
        // view of it starts below level 0. Every other texture, and this
        // one if the card will not have it so, is made as before.
        const TEXTURE_2D: u32 = 3;
        let mut tiled = None;
        let mut texture = None;
        let shape_fits = fills(&r.desc)
            && r.desc.dimension == TEXTURE_2D
            && r.desc.depth_or_array_size == 1
            && r.desc.mip_levels > 1
            && r.desc.sample_count <= 1;
        if shape_fits && r.host.placed.load(Relaxed) && crate::tiles::wanted() {
            let bytes = footprint(&r.desc).map_or(0, |f| f.size);
            let start = r.data() as u64;
            // What the upload can read: a console layout, no XOR mode
            // (`crate::texture` `staging`).
            let readable = texture_layout(&r.desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor());
            let partly = readable
                && bytes >= crate::tiles::floor()
                && (!crate::texture::committed(r.data().cast_const(), bytes as usize)
                    || crate::descriptor::host::next_start(start, start.saturating_add(bytes)).is_some()
                    || crate::descriptor::host::first_viewed(start).is_some_and(|first| first > 0));
            let reserved = if partly { host_texture_as(&r.desc, r.host.state, clear, true) } else { None };
            let cut = reserved
                .as_ref()
                .zip(crate::host::host())
                .and_then(|(t, host)| crate::tiles::Tiled::make(&host.device, t, u32::from(r.desc.mip_levels)));
            // (Both or neither: a reserved texture the card will not cut
            // into tiles is dropped here, and the old kind is made below.)
            if cut.is_some() {
                tiled = cut;
                texture = reserved;
            }
        }
        // The levels views show ([`held_only`]), those of the slots shaders
        // pick by index among them.
        let mut base = 0;
        if shape_fits && r.host.placed.load(Relaxed) && held_only() && !is_aliased(this) {
            let wanted = r.host.wanted.load(Relaxed);
            let viewed = crate::descriptor::host::first_viewed(r.data() as u64).unwrap_or(u32::MAX);
            let first = wanted.min(viewed);
            if first != u32::MAX {
                base = base_level(&r.desc, first);
            }
            base = base.max(r.host.small.load(Relaxed));
        }
        if state == CREATION_PRESSURED {
            UPLOAD_RETRIES.fetch_add(1, Relaxed);
        }
        NOT_RESIDENT.set(false);
        let created = match texture {
            Some(texture) => Ok(Some(texture)),
            None => create(&r.desc.levels_from(base), r.host.state, clear, false),
        };
        let not_resident = NOT_RESIDENT.replace(false);
        let texture = match created {
            Ok(Some(texture)) => texture,
            Err(error)
                if is_transient_texture_error(
                    tex_retry_after_oom(),
                    res_retry_transient(),
                    error.code().0,
                    not_resident,
                ) =>
            {
                crate::residency::allocation_error(&error);
                if not_resident {
                    // Apply the same brief cooldown even if MakeResident/mapped
                    // returned a non-E_OUTOFMEMORY code so retries do not spin.
                    crate::residency::allocation_error(&windows::core::Error::from_hresult(
                        windows::Win32::Foundation::E_OUTOFMEMORY,
                    ));
                }
                r.host.creation.store(CREATION_PRESSURED, Relaxed);
                return Err(TextureDeferred);
            }
            _ => {
                r.host.creation.store(CREATION_REFUSED, Relaxed);
                return Ok(None);
            }
        };
        r.host.creation.store(0, Relaxed);
        let twin = twin_texture(&r.desc, &texture);
        // One line per depth texture with unordered access: its address is
        // the one target dumps and the captured frame's list of commands
        // name.
        if r.desc.flags & 6 == 6 {
            tracing::info!(
                resource = ?this,
                desc = ?r.desc,
                twin = twin.is_some(),
                "depth texture with unordered access"
            );
        }
        let state_raw = crate::host::legal_state(&texture, crate::host::texture_state(r.host.state));
        let castable_r9g9b9e5 = {
            use windows::core::Interface;
            LAST_CREATED_CASTABLE.with(|c| c.take()) == Some(texture.as_raw() as usize)
        };
        let state = if castable_r9g9b9e5 { 0 } else { state_raw };
        let mut host = match tiled {
            Some(tiled) => HostTexture::new_tiled(texture, state, tiled),
            None => HostTexture::new(texture, state),
        };
        host.castable_r9g9b9e5 = castable_r9g9b9e5;
        host.base = base;
        *host.pressure_copy.get_mut() = r.host.small.load(Relaxed) > 0;
        host.grown.store(r.host.grown.swap(false, Relaxed), Relaxed);
        if base > 0 {
            HELD[0].fetch_add(1, Relaxed);
            HELD[1].fetch_add(host.bytes, Relaxed);
            HELD[3].fetch_add(footprint(&r.desc).map_or(0, |f| f.size), Relaxed);
        }
        host.filled = fills(&r.desc);
        if host.filled {
            KINDS[0].fetch_add(1, Relaxed);
            KINDS[1].fetch_add(host.bytes, Relaxed);
        }
        if r.host.gone.load(Relaxed) {
            KINDS[4].fetch_add(1, Relaxed);
            KINDS[5].fetch_add(host.bytes, Relaxed);
        }
        // Let go as superseded and made again: in use after all (`let_go_superseded`);
        // mark this address sticky so it is never evicted in a remake loop again.
        // Port of CodeFloe PR #329 (`02e7d72` / Darner `5c0f390`, infamous20x, GPL-3.0-or-later).
        if superseded_on() {
            r.host.superseded.store(false, Relaxed);
            let superseded_gone = r.host.superseded_gone.swap(0, Relaxed);
            if superseded_gone != 0 {
                PLACED_SUPERSEDED[4].fetch_add(1, Relaxed);
                if !crate::host::long_ago(superseded_gone, SUPERSEDED_BACK_MS, 0) {
                    PLACED_SUPERSEDED[3].fetch_add(1, Relaxed);
                }
                r.host.superseded_sticky.store(true, Relaxed);
                sticky_addr = Some(r.data() as u64);
            }
        }
        KINDS[6].fetch_add(1, Relaxed);
        *made = Some((std::sync::Arc::new(host), twin));
        if castable_r9g9b9e5 {
            note_castable_source(&r.host);
        }
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs.
        crate::descriptor::texture_made(this as usize);
        // Let go by `slot_evict` (`VICTORY_SLOT_EVICT=1`) and back: counted,
        // and not taken so again for a while (memory stack by skornuta,
        // skornuta/victory-memory-stack 57fb136, GPL-3.0).
        let evicted = r.host.slot_evicted.swap(0, Relaxed);
        if evicted != 0 {
            let now = crate::host::moment();
            SLOT_EVICT[3].fetch_add(1, Relaxed);
            SLOT_EVICT[4].fetch_add(u64::from(!crate::host::long_ago(evicted, FAST_BACK_MS, 0)), Relaxed);
            SLOT_EVICT[5].fetch_add(now.wrapping_sub(evicted) & 0xffff_ffff, Relaxed);
            r.host.slot_returned.store(now.max(1), Relaxed);
        }
    }
    if make && superseded_on() && r.host.superseded.load(Relaxed) {
        let marked_at = r.host.superseded_marked.load(Relaxed);
        if crate::host::long_ago(marked_at, SUPERSEDED_RACE_MS, 1)
            && r.host.superseded.swap(false, Relaxed)
        {
            r.host.superseded_sticky.store(true, Relaxed);
            sticky_addr = Some(r.data() as u64);
        }
    }
    let now = crate::host::moment();
    if r.host.used.load(Relaxed) != now {
        r.host.used.store(now, Relaxed);
    }
    let out = made.clone();
    drop(made);
    if let Some(addr) = sticky_addr {
        mark_superseded_sticky(addr);
    }
    Ok(out)
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Unconditional host-texture floor for a given local VRAM budget (`None` when
/// the adapter does not report one): up to 2 GiB, capped at a quarter of the
/// reported budget so 4–6 GiB cards do not bypass the budget check early.
#[cfg(any(windows, test))]
fn texture_floor_bytes(vram_budget: Option<u64>) -> u64 {
    const MAX_FLOOR: u64 = 2 << 30;
    match vram_budget {
        Some(budget) => MAX_FLOOR.min(budget / 4),
        None => MAX_FLOOR,
    }
}

/// The byte limit on host copies of title textures, if
/// `VICTORY_TEXTURE_BUDGET_MB` is set.
#[cfg(windows)]
fn texture_budget_limit() -> Option<u64> {
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let mb = std::env::var("VICTORY_TEXTURE_BUDGET_MB").ok()?;
        mb.trim().parse::<u64>().ok().map(|mb| mb << 20)
    })
}

/// Whether more host copies of textures the title fills may be made for
/// shaders that pick textures by index (`draw.rs` `heap_textures`): always
/// up to [`texture_floor_bytes`] bytes of them, beyond that while the card's
/// memory in use by this process is under nine tenths of the budget the system
/// gives it ([`room_percent`] says another share; `VICTORY_TEXTURE_BUDGET_MB`
/// sets a limit on those copies' bytes instead). Past the budget the system moves the card's memory into the PC's,
/// which ended runs 20 and 24.
#[cfg(windows)]
pub(crate) fn room(memory: Option<[u64; 4]>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const WITHOUT_BUDGET: u64 = 4 << 30;
    let limit = texture_budget_limit();
    // (With the tiles of the copies made level by level, whose own bytes
    // count as none: `crate::tiles`.)
    let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
    if let Some(limit) = limit {
        return filled < limit;
    }
    let floor = texture_floor_bytes(memory.map(|[budget, ..]| budget));
    if filled < floor {
        return true;
    }
    match memory {
        // What is kept for card copies of title buffers not made yet
        // (`crate::shadow::card_room_kept`) and for the render targets a
        // world makes in its first frame ([`targets_room_kept`]) counts as
        // used.
        Some([budget, used, ..]) => {
            // Keep a bounded part of the line for slots that have never had a
            // host texture: those draw black while the normal queue fills the
            // line. The 72% setting is unchanged; this only reserves headroom
            // inside it.
            let line = room_line(budget).saturating_sub(face_headroom_bytes());
            queue_use(used) < line
        }
        None => filled < WITHOUT_BUDGET,
    }
}

/// The card's memory in use as the texture queue counts it ([`room`]) and
/// slot eviction with `VICTORY_SLOT_EVICT_KEPT=1` ([`slot_evict`]): `used`
/// less what lies free in texture blocks, plus what is kept for card copies of
/// title buffers and for render targets. Hand-ported from `055615fb3` (Trillazill).
#[cfg(windows)]
fn queue_use(used: u64) -> u64 {
    counted_use(used, crate::pool::texture_room(), crate::shadow::card_room_kept() + targets_room_kept())
}

/// [`queue_use`] from its parts.
#[cfg_attr(not(windows), allow(dead_code))]
fn counted_use(used: u64, free_in_blocks: u64, kept: u64) -> u64 {
    used.saturating_sub(free_in_blocks) + kept
}

#[cfg(any(windows, test))]
fn parse_keep_free(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0).min(8192) << 20
}

#[cfg(windows)]
pub(crate) fn keep_free_bytes() -> u64 {
    static KEEP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| parse_keep_free(std::env::var("VICTORY_TEXTURE_KEEP_FREE_MB").ok().as_deref()))
}

#[cfg(any(windows, test))]
fn reserve_cap(keep: u64, memory: Option<[u64; 4]>, textures: u64) -> Option<u64> {
    let [budget, used, ..] = memory?;
    (keep > 0 && budget > 0).then(|| budget.saturating_sub(used.saturating_sub(textures)).saturating_sub(keep))
}

#[cfg(any(windows, test))]
fn reserve_decision(prior: FirstUpload, keep: u64, memory: Option<[u64; 4]>, total: u64, upload: u64, limit: Option<u64>) -> FirstUpload {
    if keep == 0 || prior != FirstUpload::Allow {
        return prior;
    }
    let needed = total.saturating_add(upload);
    if limit.is_some_and(|limit| needed > limit) {
        FirstUpload::ExplicitBudget
    } else if reserve_cap(keep, memory, total).is_some_and(|cap| needed > cap) {
        FirstUpload::KeepFree
    } else {
        prior
    }
}

/// Pool-aware admission decision for `VICTORY_TEXTURE_KEEP_FREE_MB`.
///
/// DXGI `used` includes already-committed `pool::TEXTURES` / `pool::SMALL` blocks
/// including free holes freed by `let_go_idle` and `VICTORY_TEXTURE_SUPERSEDED=1`.
/// When `used + upload` would cross `budget - keep`, queries `new_bytes()` for
/// the exact *additional* DXGI bytes the upload would commit:
/// - `Some(0)`: fits inside an already-committed free pool range (0 new VRAM) -> allow!
/// - `Some(added)`: allow iff `used + added + keep <= budget`.
/// - `None`: refuse (`KeepFree`).
#[cfg(any(windows, test))]
fn reserve_decision_with_pool(
    prior: FirstUpload,
    keep: u64,
    memory: Option<[u64; 4]>,
    total: u64,
    upload: u64,
    limit: Option<u64>,
    new_bytes: impl FnOnce() -> Option<u64>,
) -> FirstUpload {
    if keep == 0 || prior != FirstUpload::Allow {
        return prior;
    }
    let needed = total.saturating_add(upload);
    if limit.is_some_and(|limit| needed > limit) {
        return FirstUpload::ExplicitBudget;
    }
    let Some(cap) = reserve_cap(keep, memory, total) else {
        return prior;
    };
    if needed <= cap {
        return prior;
    }
    let Some([budget, used, ..]) = memory else {
        return prior;
    };
    match new_bytes() {
        Some(0) => prior,
        Some(added) if used.saturating_add(added).saturating_add(keep) <= budget => prior,
        _ => FirstUpload::KeepFree,
    }
}

/// Sweep policy adjustment when `VICTORY_TEXTURE_KEEP_FREE_MB` exceeds its cap:
/// when host memory pressure had restricted sweeping to `unmapped_only` (e.g.
/// `(1_000, u64::MAX, true)` or `(5_000, u64::MAX, true)`), switches to bounded
/// mapped reclamation `(SOFT_IDLE_MS, total - cap, false)` so VRAM can actually
/// be reclaimed without thrashing hot 1 s mapped textures; otherwise delegates
/// to [`soft_keep`].
#[cfg(any(windows, test))]
fn reserve_sweep_policy(
    keep_free: u64,
    memory: Option<[u64; 4]>,
    total: u64,
    prior: (u64, u64),
    unmapped_only: bool,
) -> (u64, u64, bool) {
    if keep_free == 0 {
        return (prior.0, prior.1, unmapped_only);
    }
    match reserve_cap(keep_free, memory, total) {
        Some(cap) if total > cap => {
            if unmapped_only {
                (SOFT_IDLE_MS, total - cap, false)
            } else {
                let next = soft_keep(total, cap, prior);
                (next.0, next.1, false)
            }
        }
        _ => (prior.0, prior.1, unmapped_only),
    }
}

/// Whether `Told::Held` slots should be woken on this pass when
/// `VICTORY_TEXTURE_KEEP_FREE_MB` is active:
/// - When `keep == 0` or no reserve refusal occurred since the last wake: exact `room_ok`.
/// - After a reserve refusal: wakes when either DXGI `used + keep < budget` OR
///   free bytes inside committed texture pool blocks grew (`now_pool_room > last_pool_room`),
///   meaning background eviction opened reusable holes with zero DXGI VRAM growth.
#[cfg(any(windows, test))]
fn reserve_should_wake(
    keep: u64,
    memory: Option<[u64; 4]>,
    room_ok: bool,
    had_refusal: bool,
    last_pool_room: u64,
    now_pool_room: u64,
) -> bool {
    if keep == 0 || !had_refusal {
        return room_ok;
    }
    if now_pool_room > last_pool_room {
        return true;
    }
    match memory {
        Some([budget, used, ..]) if budget > 0 => room_ok && used.saturating_add(keep) < budget,
        _ => room_ok,
    }
}

#[cfg(windows)]
static RESERVE_REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static RESERVE_RECLAIMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static RESERVE_REFUSED_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(windows)]
static RESERVE_LAST_POOL_ROOM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Fallback pool-hole check when per-view placement info is unavailable (e.g.
/// `View::Shader` texture objects): returns `Some(0)` if a contiguous rested
/// free range in an existing pool block fits `upload`.
#[cfg(windows)]
pub(crate) fn reserve_widest_added(upload: u64) -> Option<u64> {
    const MAX_POOLED: u64 = 32 << 20;
    if crate::pool::on() && upload <= MAX_POOLED && upload <= crate::pool::texture_widest_free(upload) {
        Some(0)
    } else {
        Some(upload)
    }
}

/// Check the additional limits even when the queue still has ordinary
/// room. An existing host copy or a texture fitting inside an already-committed
/// free pool hole (`ask_added() == Some(0)`) costs no new card VRAM.
#[cfg(windows)]
pub(crate) fn reserve_refuses_with(
    memory: Option<[u64; 4]>,
    upload: u64,
    already_made: impl FnOnce() -> bool,
    ask_added: impl FnOnce() -> Option<u64>,
) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let keep = keep_free_bytes();
    if keep == 0 {
        return false;
    }
    let total = HOST_TEXTURES[1].load(Relaxed);
    let limit = texture_budget_limit();
    // Fast path: below both explicit budget and keep-free cap without touching
    // slot/pool locks.
    let initial = reserve_decision(FirstUpload::Allow, keep, memory, total, upload, limit);
    if initial == FirstUpload::Allow || already_made() {
        return false;
    }
    let why = reserve_decision_with_pool(FirstUpload::Allow, keep, memory, total, upload, limit, ask_added);
    if why == FirstUpload::Allow {
        return false;
    }
    if why == FirstUpload::KeepFree {
        RESERVE_REFUSED.fetch_add(1, Relaxed);
        RESERVE_LAST_POOL_ROOM.store(crate::pool::texture_room(), Relaxed);
        RESERVE_REFUSED_ANY.store(true, Relaxed);
    } else {
        FIRST_UPLOAD_REASONS[why as usize].fetch_add(1, Relaxed);
    }
    true
}

/// Compatibility wrapper for callers without a placed pool-fit probe.
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn reserve_refuses(
    memory: Option<[u64; 4]>,
    upload: u64,
    already_made: impl FnOnce() -> bool,
) -> bool {
    reserve_refuses_with(memory, upload, already_made, || None)
}

#[cfg(any(windows, test))]
fn pool_holes_wake_due(widest: u64, prev_widest: u64, frame: u64, prev_frame: u64) -> (bool, u64) {
    if widest < (64 << 10) {
        return (false, widest);
    }
    if widest >= prev_widest.saturating_add(256 << 10) || frame >= prev_frame.saturating_add(30) {
        (true, widest)
    } else {
        (false, prev_widest.min(widest))
    }
}

#[cfg(windows)]
fn pool_holes_woke(frame: u64) -> bool {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    if !crate::pool::on() {
        return false;
    }
    static LAST_WAKE_WIDEST: AtomicU64 = AtomicU64::new(0);
    static LAST_WAKE_FRAME: AtomicU64 = AtomicU64::new(0);
    let widest = crate::pool::texture_widest_free(64 << 10);
    let prev_widest = LAST_WAKE_WIDEST.load(Relaxed);
    let prev_frame = LAST_WAKE_FRAME.load(Relaxed);
    let (wake, next_widest) = pool_holes_wake_due(widest, prev_widest, frame, prev_frame);
    LAST_WAKE_WIDEST.store(next_widest, Relaxed);
    if wake {
        LAST_WAKE_FRAME.store(frame, Relaxed);
    }
    wake
}

/// Whether `heap_textures` should wake `Told::Held` slots on `frame`:
/// - When `keep_free == 0`: whenever `room` is true, or when `!room` and ripe
///   free pool holes opened up (`pool_holes_woke`).
/// - When `keep_free > 0`: whenever DXGI drops below `budget - keep` (with `room`),
///   when `pool::texture_room()` grew after a keep-free refusal (`reserve_should_wake`),
///   or when ripe free pool holes grow/mature (`pool_holes_woke`), without spinning
///   every frame while pinned.
#[cfg(windows)]
pub(crate) fn slots_room_to_wake(room: bool, memory: Option<[u64; 4]>, frame: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let keep = keep_free_bytes();
    if keep == 0 {
        return room || pool_holes_woke(frame);
    }
    let had_refusal = RESERVE_REFUSED_ANY.load(Relaxed);
    let wake = if had_refusal {
        let now_pool_room = crate::pool::texture_room();
        let last_pool_room = RESERVE_LAST_POOL_ROOM.load(Relaxed);
        reserve_should_wake(keep, memory, room, true, last_pool_room, now_pool_room)
            || pool_holes_woke(frame)
    } else if room {
        let total = HOST_TEXTURES[1].load(Relaxed);
        reserve_cap(keep, memory, total).is_none_or(|cap| total < cap) || pool_holes_woke(frame)
    } else {
        pool_holes_woke(frame)
    };
    if wake && had_refusal {
        RESERVE_REFUSED_ANY.store(false, Relaxed);
    }
    wake
}

/// Whether `address` + `desc` already has a live host copy covering `first`
/// (so switching a slot to a view starting at `first` needs zero new card bytes).
#[cfg(windows)]
pub(crate) fn placed_host_covers(desc: &[u32; 14], address: u64, first: u32) -> bool {
    let Some(res) = texture_at_existing(address, desc) else {
        return false;
    };
    let Some(copy) = made_copy(res) else {
        return false;
    };
    if copy.base == 0 {
        return true;
    }
    if !held_only() {
        return false;
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    copy.base <= base_level(&d, first)
}

/// Returns how many new card bytes placing a texture described by `desc` at
/// `address` (from `first` mip) would commit right now (`Some(0)` if the host
/// copy already covers `first` or fits inside an already-committed ripe pool hole).
#[cfg(windows)]
pub(crate) fn placed_added_card_bytes(desc: &[u32; 14], address: u64, first: u32) -> Option<u64> {
    if placed_host_covers(desc, address, first) {
        return Some(0);
    }
    if !crate::pool::on() {
        return None;
    }
    let (len, align, pooled) = first_upload_place(desc, address, first)?;
    Some(crate::pool::first_upload_fit(len, align, pooled).0)
}

#[cfg(windows)]
pub(crate) fn log_keep_free(memory: Option<[u64; 4]>) {
    use std::sync::atomic::Ordering::Relaxed;
    let keep = keep_free_bytes();
    if keep > 0 {
        let others = memory.filter(|m| m[0] > 0).map(|m| m[1].saturating_sub(HOST_TEXTURES[1].load(Relaxed)));
        tracing::info!(reserve_bytes = keep, nontexture_bytes = ?others, admissions_refused = RESERVE_REFUSED.load(Relaxed),
            reclaimed_bytes = RESERVE_RECLAIMED.load(Relaxed), "texture keep-free since start");
    }
}

/// `VICTORY_TEXTURE_FIRST_UPLOAD_MB` (default 128, 0..=512), the bounded
/// allowance over the normal 72% line for slots that draw black until they
/// have a host texture. 0 keeps the old strict line.
#[cfg(windows)]
fn first_upload_allowance_mb() -> u64 {
    static ALLOWANCE_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *ALLOWANCE_MB.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_FIRST_UPLOAD_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(128)
            .clamp(0, 512)
    })
}

/// A small, hard-capped allowance over the normal texture room line, spent
/// only on a slot that has never had a host texture: that slot draws black
/// while it waits ([`draw.rs`](crate::draw)'s face-texture note). It never
/// crosses 80% of the card's budget. Render-target and buffer-copy reserves
/// still have to fit in the remaining budget, so a burst that would exhaust
/// the card as a whole shuts it off.
/// `VICTORY_TEXTURE_FIRST_UPLOAD_MB` (default 128, 0..=512) sets it; 0 keeps
/// the old strict line.
///
/// An eligible placed texture supplies a deferred pool query. Its first
/// answer (added bytes, free bytes) also sizes the window. The second is
/// the added bytes for the optional margin, which can bind farther from
/// the budget. Ordinary room bypasses the margin but still uses the window.
#[cfg(windows)]
pub(crate) fn room_for_first_upload(
    memory: Option<[u64; 4]>,
    reserve: u64,
    mut ask_pool: Option<impl FnOnce(bool) -> (Option<(u64, u64)>, Option<u64>)>,
) -> (bool, Option<(u64, u64)>) {
    let mb = first_upload_allowance_mb();
    let filled = KINDS[1].load(std::sync::atomic::Ordering::Relaxed) + crate::tiles::given_total();
    // Keep the ordinary path's free-byte snapshot and reserve sampling in
    // their original order. targets_room_kept also tracks the target peak.
    let ordinary_free = ask_pool.is_none().then(crate::pool::texture_room_for_first_uploads);
    if memory.is_some() {
        let _ = crate::shadow::card_room_kept() + targets_room_kept();
    }
    let room_ok = room(memory);
    let (mut fit, mut margin_added) = (None, None);
    let why = first_upload_decision_with(
        memory, reserve, room_ok, texture_budget_limit().is_some(), mb, filled,
        || {
            if let Some(ask) = ask_pool.take() {
                (fit, margin_added) = ask(true);
            }
            fit.map_or_else(
                || reserve.saturating_sub(ordinary_free.unwrap_or_else(crate::pool::texture_room_for_first_uploads)),
                |(added, _)| added,
            )
        },
    );
    if room_ok && let Some(ask) = ask_pool {
        (fit, _) = ask(false);
    }
    // `VICTORY_FIRST_UPLOAD_WIDEST=1` (upstream a38716d9, issue #1496): at or
    // over the budget an upload must also fit in a free range of the texture
    // blocks that exists now ([`crate::pool::texture_widest_free`]);
    // `free_blocks` counts resting pieces and ranges too small to use, so a
    // small texture always "fit" it and the pool made a new 64 MiB block for
    // it. Only looked at over budget: a walk of every block's ranges.
    // Both only past upstream's early answers: an upload `room` allows is
    // allowed (a38716d9 returns at once there).
    // (With `fit` its own pool has answered already, range by range.)
    let why = match (why, room_ok, first_upload_widest(), memory) {
        (FirstUpload::Allow, false, true, Some([budget, used, ..]))
            if fit.is_none() && used >= budget && widest_refuses(budget, used, reserve, crate::pool::texture_widest_free(reserve)) =>
        {
            FirstUpload::WholeCard
        }
        _ => why,
    };
    // (With `margin_added` the margin charges only the card memory the
    // upload adds, as its own pool says: [`margin_refuses`].)
    let why = match (why, room_ok, first_upload_under_budget(), memory) {
        (FirstUpload::Allow, false, Some(margin), Some([budget, used, ..]))
            if margin_refuses(budget, used, reserve, margin_added, margin) =>
        {
            FirstUpload::WholeCard
        }
        _ => why,
    };
    FIRST_UPLOAD_REASONS[why as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    (why == FirstUpload::Allow, fit)
}

/// `VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB=N` (off unless set; 0..=2048): a
/// first upload past the room line ([`room_for_first_upload`]) is refused
/// while the card's whole use, as the system counts it, with this upload
/// would come within `N` MB of the budget the system gives the process.
///
/// Without it the allowance is bounded only by the bytes of texture copies
/// (80 % of the budget) and by bytes that need a new texture block: in the
/// owner's ten-minute session (2026-11-29 20:38-20:48, RTX 4070 12 GB, mode
/// 3) every one of 30,000 to 113,000 first-upload decisions per 5 s was
/// "allowed", none refused at the whole-card budget, while the card's use
/// went from 10,219 MB to 12,222 MB against a budget of 10,290-10,928 MB:
/// the free bytes of the texture blocks (35-1,389 MB, in holes) always
/// covered the upload, and texture copies grew from 5,312 to 7,398 MB (the
/// buffer copies, 1.9 GB, and the render targets, 0.77 GB, beside them).
/// Streamline said "Exceeded VRAM budget" 7,616 times from minute 4 on.
/// The cost: a slot that never had a host texture waits (draws black)
/// while the card is that full, instead of the card going past its budget.
#[cfg(windows)]
fn first_upload_under_budget() -> Option<u64> {
    static MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        let mb = std::env::var("VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB").ok()?.trim().parse::<u64>().ok()?;
        let mb = mb.min(2048);
        tracing::info!(margin_mb = mb, "first uploads past the room line kept under the card's budget (VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB)");
        Some(mb << 20)
    })
}

/// `VICTORY_FIRST_UPLOAD_WIDEST=1` (off by default; upstream a38716d9): see
/// [`room_for_first_upload`]. The owner's session of 2026-11-29 shows the
/// fault it mends: every first-upload decision allowed, none refused at the
/// whole card, with the card's use 1.3 GB past its budget.
#[cfg(windows)]
fn first_upload_widest() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FIRST_UPLOAD_WIDEST").is_some_and(|v| v == "1"))
}

/// upstream a38716d9's added test: at or over the budget, an upload wider
/// than the widest free range of its pool is refused.
#[cfg(any(windows, test))]
fn widest_refuses(budget: u64, used: u64, reserve: u64, widest_free: u64) -> bool {
    used >= budget && reserve > widest_free
}

/// Whether `used` and `reserve` more bytes come within `margin` of `budget`.
#[cfg(any(windows, test))]
fn over_budget_after(budget: u64, used: u64, reserve: u64, margin: u64) -> bool {
    used.saturating_add(reserve).saturating_add(margin) > budget
}

/// The margin's veto (`VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB`, PORT-REVIEW
/// finding 11). `new_bytes`: the card's memory the upload needs that is not
/// committed yet, as the pool it will be cut from answers
/// ([`crate::pool::first_upload_fit`]'s first number, through `fit`: none if
/// a range of an existing block takes it, a whole block if not, its own
/// bytes if it is not pooled; the same host size, alignment and pooling
/// limit the allocator uses). An upload that needs none cannot take the
/// card nearer its budget, so the margin does not hold it: a 1 MiB face
/// that fits a committed hole no longer stays black at the budget. `None`
/// (no pool answer: the small textures not apart, a texture object's view,
/// or far from the budget): its title bytes are charged whole, as before.
#[cfg(any(windows, test))]
fn margin_refuses(budget: u64, used: u64, reserve: u64, new_bytes: Option<u64>, margin: u64) -> bool {
    match new_bytes {
        Some(added) => added > 0 && over_budget_after(budget, used, added, margin),
        None => over_budget_after(budget, used, reserve, margin),
    }
}

/// The margin in bytes when `VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB` is set
/// (`draw.rs` asks its pool's answer wherever the margin could refuse).
#[cfg(windows)]
pub(crate) fn first_upload_margin() -> Option<u64> {
    first_upload_under_budget()
}

/// Why a slot that has never had a host texture was refused or admitted just
/// over the room line. The order is the order of the checks in
/// [`room_for_first_upload`], so a log can say which bound held it back.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum FirstUpload {
    Allow,
    ExplicitBudget,
    NoMemory,
    AllowanceOff,
    /// The bytes in host copies of title textures, plus this upload, reached
    /// the 72% line with the first-upload allowance (never past 80%).
    FilledCeiling,
    /// The title's whole card use, including render targets and buffer
    /// copies, plus this upload, reached the card's budget.
    WholeCard,
    KeepFree,
}

/// Counters for the first-upload decisions since the last frame-rate line.
#[cfg(windows)]
pub(crate) static FIRST_UPLOAD_REASONS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The decision [`room_for_first_upload`] makes, with every input passed in
/// so it can be replayed against a log line in a test.
#[cfg(any(windows, test))]
#[allow(clippy::too_many_arguments)]
fn first_upload_decision(
    memory: Option<[u64; 4]>,
    reserve: u64,
    room_ok: bool,
    explicit_limit: bool,
    allowance_mb: u64,
    filled: u64,
    _counted: u64,
    free_blocks: u64,
) -> FirstUpload {
    first_upload_decision_with(memory, reserve, room_ok, explicit_limit, allowance_mb, filled, || reserve.saturating_sub(free_blocks))
}

/// [`first_upload_decision`]; `new_bytes`: the card's memory this upload
/// adds, as its own pool says (`crate::pool::first_upload_fit`, with the
/// small textures apart), in place of `reserve` less `free_blocks`.
#[cfg(any(windows, test))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn first_upload_decision_with(
    memory: Option<[u64; 4]>,
    reserve: u64,
    room_ok: bool,
    explicit_limit: bool,
    allowance_mb: u64,
    filled: u64,
    new_bytes: impl FnOnce() -> u64,
) -> FirstUpload {
    if room_ok {
        return FirstUpload::Allow;
    }
    // An explicit byte limit on texture copies stays absolute.
    if explicit_limit {
        return FirstUpload::ExplicitBudget;
    }
    let Some([budget, used, ..]) = memory else { return FirstUpload::NoMemory; };
    if allowance_mb == 0 {
        return FirstUpload::AllowanceOff;
    }
    let ceiling = room_line(budget).saturating_add(allowance_mb << 20).min(budget / 100 * 80);
    // The 80% ceiling is on bytes held by host copies of textures, not on
    // every byte the title has on the card. Using `used - free texture
    // blocks` here counted the title's render targets twice: at 22:41:23
    // they held 2,663 MB of the 6,016 MB weighed, and at 22:44:24 the target
    // reserve was gone but 6,156 MB was still weighed against a 5,204 MB
    // face ceiling. In both cases only 5,023 MB was in texture copies, so
    // no black slot could ever be admitted. Count the texture copies; keep
    // the whole-card guard below so a burst that would exhaust the budget
    // still shuts off.
    if filled.saturating_add(reserve) >= ceiling {
        return FirstUpload::FilledCeiling;
    }
    // A placed texture takes the free part of the texture heaps first (pool.rs
    // `texture`), so an upload that fits there commits no more card memory at
    // all. The fresh 2026-11-28 00:47:46 line had 893 MB free in those blocks
    // while `used - free + reserves` was 7,316 MB against a 7,070 MB budget:
    // charging the upload to that sum refused 60,000 faces in five seconds,
    // though nothing they needed would have grown the card's use. Only bytes
    // past the free blocks can ask for a new heap; those still have to fit
    // under the budget. `counted` is kept for diagnostics and the line, not
    // charged twice.
    let new_card_bytes = new_bytes();
    if new_card_bytes > 0 && used.saturating_add(new_card_bytes) >= budget {
        return FirstUpload::WholeCard;
    }
    FirstUpload::Allow
}

/// How many more bytes of first uploads the hard guards can take now: the
/// smaller of the room under the 80% texture-copy ceiling and the room under
/// the whole-card budget, after the upload being considered. `draw.rs` uses
/// this in place of a flat rate cap for its per-window admission, so a slot
/// that [`room_for_first_upload`] allows is not held back by an arbitrary
/// number. The guards themselves, the 72% line, and the explicit
/// `VICTORY_TEXTURE_FIRST_UPLOAD_WINDOW_MB` override are unchanged.
#[cfg(windows)]
pub(crate) fn first_upload_headroom(memory: Option<[u64; 4]>, reserve: u64, fit: Option<(u64, u64)>) -> u64 {
    let filled = KINDS[1].load(std::sync::atomic::Ordering::Relaxed) + crate::tiles::given_total();
    // (`fit`: as [`room_for_first_upload`]'s, its own pool's free bytes.)
    let free_blocks = match fit {
        Some((_, free)) => free,
        None => crate::pool::texture_room_for_first_uploads(),
    };
    let counted = memory.map_or(0, |[_, used, ..]| {
        used.saturating_sub(free_blocks) + crate::shadow::card_room_kept() + targets_room_kept()
    });
    first_upload_headroom_from(memory, reserve, first_upload_allowance_mb(), filled, counted, free_blocks)
}

/// The headroom calculation with every input passed in, so a test can replay
/// a room line from a log.
#[cfg(any(windows, test))]
fn first_upload_headroom_from(
    memory: Option<[u64; 4]>,
    reserve: u64,
    allowance_mb: u64,
    filled: u64,
    _counted: u64,
    free_blocks: u64,
) -> u64 {
    let Some([budget, used, ..]) = memory else { return 0 };
    let ceiling = room_line(budget)
        .saturating_add(allowance_mb << 20)
        .min(budget / 100 * 80);
    // The whole-card room for first uploads is what fits in the free texture
    // blocks (no new card memory) plus any headroom under the budget for bytes
    // that need a new block. `counted` already had the free blocks taken out,
    // so charging `reserve` against it a second time shut the window whenever
    // a new scene made the target reserve come back.
    let whole_card = budget.saturating_sub(used).saturating_add(free_blocks);
    ceiling
        .saturating_sub(filled.saturating_add(reserve))
        .min(whole_card.saturating_sub(reserve))
}

/// Takes the first-upload decision counters for the frame-rate line.
#[cfg(windows)]
pub(crate) fn first_upload_reasons() -> [u64; 6] {
    use std::sync::atomic::Ordering::Relaxed;
    FIRST_UPLOAD_REASONS
        .iter()
        .map(|c| c.swap(0, Relaxed))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

/// The bytes of the card's memory the texture queue leaves free for
/// render targets and other host copies the host itself writes that are
/// not made yet: `VICTORY_CARD_ROOM_FOR_TARGETS_MB` (3,072; 0: none, as
/// before) less what such copies hold now.
///
/// Measured (runs 193, 197, 198): 652 MB of them before the world, 2,255
/// to 2,352 MB right after its first frame, 2,800 to 3,100 MB two minutes
/// on, none of them idle (run 198's census). They are made with no room
/// test, in the same frame as the card copies of title buffers (762 MB),
/// after the texture queue has filled the card to its line with textures
/// written while the world loaded (7.3 GB of them at the first world frame
/// of run 193, of which 2.3 GB were let go again within 13 seconds). The
/// card then stood at 99 to 100.5 % of its budget, buffer copies were
/// turned down for good (31 of 95 made: the frame 355 ms where 95 give
/// 238), and the queue was refused from the first world frame on. With
/// their room kept, the queue stops that much earlier while the world
/// loads and gets it back as the targets are made.
///
/// Once the world has made a real set of targets (a quarter of the reserve
/// or more) and they have not grown by 64 MiB for
/// `VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS` (20,000; 0: kept for the run,
/// as before), nothing is kept: at 1440p the targets level off at 2.1-2.9
/// GB, and at the 1706x960 Quality render scale they level off at about
/// 1,402 MB. The rest of the 3,072 MB stayed reserved for targets that
/// never came while thousands of textures waited for room (fresh retest
/// 2026-11-28 00:06:25: 1,532 MB kept, 53,235 first uploads refused at
/// the whole-card budget in five seconds). The reserve comes back when
/// the targets grow by 64 MiB again (a new scene's), for as long again.
#[cfg(windows)]
pub(crate) fn targets_room_kept() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_ROOM_FOR_TARGETS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(3072 << 20, |mb| mb.min(8192) << 20)
    });
    static SETTLE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let settle = *SETTLE.get_or_init(|| {
        std::env::var("VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(20_000)
    });
    // Every host texture's bytes less those of the copies the title fills.
    let targets = HOST_TEXTURES[1].load(Relaxed).saturating_sub(KINDS[1].load(Relaxed));
    // The most the targets have held this run: what the room is sized by
    // (`targets_kept_from_peak`), unless the switch above set it flat.
    static PEAK: AtomicU64 = AtomicU64::new(0);
    let peak = PEAK.fetch_max(targets, Relaxed).max(targets);
    // The targets' bytes at their last change of 64 MiB or more, and when
    // they last grew by that much.
    static GREW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let now = crate::host::now_ms();
    let (last, since) = (GREW[0].load(Relaxed), GREW[1].load(Relaxed));
    let (last, since) = targets_seen(last, since, targets, now);
    GREW[0].store(last, Relaxed);
    GREW[1].store(since, Relaxed);
    static FLAT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *FLAT.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_TARGETS_MB").is_some()) {
        return targets_kept(most, targets, now.saturating_sub(since), settle);
    }
    targets_kept_from_peak(most, targets, peak)
}

/// [`targets_room_kept`]'s record of the targets' bytes (`last`) and of
/// when they last grew by 64 MiB (`since`, ms), with `targets` now: a fall
/// of 64 MiB lowers the record (so that growing back counts as growth), a
/// growth of 64 MiB raises it and restarts the clock.
#[cfg(any(windows, test))]
fn targets_seen(last: u64, since: u64, targets: u64, now: u64) -> (u64, u64) {
    const STEP: u64 = 64 << 20;
    if targets >= last.saturating_add(STEP) {
        (targets, now)
    } else if targets.saturating_add(STEP) <= last {
        (targets, since)
    } else {
        (last, since)
    }
}

/// What [`targets_room_kept`] keeps of `most`: what the targets do not
/// hold yet, or nothing once a real set of targets has stopped growing for
/// `settle` ms (`still_ms`; `settle` 0: always kept).
///
/// The earlier half-of-the-reserve floor was wrong at the 1706x960 render
/// scale of DLSS Quality. The world's targets levelled off at 1,402 MiB,
/// just under half of the 3,072 MiB reserve, so 1,670 MiB stayed kept for
/// targets that never came. `room_for_first_upload` then refused every
/// never-before-seen texture at the whole-card budget (53,235 in five
/// seconds at 00:06:25), leaving their slots black. A quarter of the
/// reserve still proves the world made its targets; once they have stopped
/// growing, the unused reserve is returned. If a new scene grows them by
/// 64 MiB, [`targets_seen`] starts the clock and the reserve comes back.
#[cfg(any(windows, test))]
fn targets_kept(most: u64, targets: u64, still_ms: u64, settle: u64) -> u64 {
    if settle > 0 && targets >= most / 4 && still_ms >= settle {
        0
    } else {
        most.saturating_sub(targets)
    }
}

/// What [`targets_room_kept`] keeps of `most` without the flat switch: half
/// as much again as the targets have held at their most (`peak`), and at
/// least 256 MiB, never more than `most`.
///
/// The flat 3,072 MB is only ever given back once the targets hold half of
/// it, which the runtime's own targets of a 720p world (the SeriesS and
/// SeriesX2 profiles) never do: measured on an 8 GB card (RTX 4060 Laptop,
/// 2026-11-27) the targets held 390 MB, so 2,675 MB stayed reserved for
/// them for the whole run, and the texture queue weighed 6,182 MB against a
/// line of 6,181 MB with the card 41 % used ("no room, new textures wait"):
/// the skin textures of passers-by and the coffee shop's waitress were never
/// uploaded (black faces, the phone's screen empty) until the reserve was
/// cut by hand. Sized by the peak, the same run keeps 195 MB, and the
/// targets of a 1440p world (peak 2.9 GB) still get what they had.
#[cfg(any(windows, test))]
fn targets_kept_from_peak(most: u64, targets: u64, peak: u64) -> u64 {
    /// Room for targets to grow into while they are still being made.
    const LEAST: u64 = 256 << 20;
    peak.saturating_add(peak / 2).max(LEAST).min(most).saturating_sub(targets)
}

/// What [`room`] weighs now, in MB, for the log: the card's budget, its
/// use, the free part of the texture blocks, what is kept for card copies
/// of title buffers and for render targets, and the line. `None` without
/// the system's numbers, or under `VICTORY_TEXTURE_BUDGET_MB` (which
/// weighs the textures' own bytes instead).
#[cfg(windows)]
pub(crate) fn room_terms(memory: Option<[u64; 4]>) -> Option<[u64; 8]> {
    if std::env::var_os("VICTORY_TEXTURE_BUDGET_MB").is_some() {
        return None;
    }
    let [budget, used, ..] = memory?;
    Some(
        [
            budget,
            used,
            crate::pool::texture_room(),
            crate::shadow::card_room_kept(),
            targets_room_kept(),
            room_line(budget),
            // What `room()` actually compares against, after the headroom
            // kept inside the 72% line, and the texture bytes that count
            // toward first uploads. Logging only the raw line made the
            // starvation look like it began 20 seconds later than it did.
            room_line(budget).saturating_sub(face_headroom_bytes()),
            KINDS[1].load(std::sync::atomic::Ordering::Relaxed) + crate::tiles::given_total(),
        ]
        .map(|bytes| bytes >> 20),
    )
}

/// [`room`] as it was at most a tenth of a second ago, for a question
/// asked of many textures a frame ([`room`] asks the system each time).
#[cfg(windows)]
pub(crate) fn room_lately() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    // The tenth of a second of the last asking, counted from 1, and its
    // answer in the lowest bit.
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST.load(Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let room = room(crate::host::host().and_then(|h| h.video_memory()));
    LAST.store((tenth << 1) | u64::from(room), Relaxed);
    room
}

/// The share of the card's budget, in percent, up to which host copies of
/// textures picked by index are made ([`room`]): 90 unless
/// `VICTORY_TEXTURE_ROOM_PERCENT` says another (50 to 97). At 90 about a
/// tenth of the budget, 1,020 MB of 10,200, stays unused while thousands of
/// textures wait (runs 170-174); the card copies of title buffers from
/// 1 MiB up take 449 MB more of the card than before (941 against 492),
/// and 94 gives the textures about that much back.
///
/// Unless that switch is set the line is [`line_for`] the budget instead.
#[cfg(windows)]
pub(crate) fn room_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_ROOM_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(90, |percent| percent.clamp(50, 97))
    })
}

/// Headroom left inside the normal texture line for first uploads of slots
/// that draw black until they have a host texture (`VICTORY_FACE_HEADROOM_MB`,
/// default 256, 0..=512). This does not change
/// `VICTORY_TEXTURE_ROOM_PERCENT`; it stops the ordinary queue from spending
/// the whole allowance before a face gets one.
#[cfg(windows)]
fn face_headroom_bytes() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_FACE_HEADROOM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(256)
            .clamp(0, 512)
            << 20
    })
}

/// The line [`room`] weighs the card's use against, in bytes of a budget
/// of `budget`: `VICTORY_TEXTURE_ROOM_PERCENT`'s share of it if set, else
/// [`line_for`] it.
/// Port of Darner `30dd75d` (Darner contributors, GPL-3.0-or-later):
/// stops double-subtracting Frame Gen headroom on 16 GB+ GPUs once FG is live.
#[cfg(windows)]
pub(crate) fn room_line(budget: u64) -> u64 {
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let percent = SET
        .get_or_init(|| std::env::var_os("VICTORY_TEXTURE_ROOM_PERCENT").is_some())
        .then(room_percent);
    static FRAMEGEN_RESERVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let framegen_reserve = *FRAMEGEN_RESERVE
        .get_or_init(|| std::env::var_os("VICTORY_FRAMEGEN_ROOM_RESERVE").is_some());
    let live = framegen_reserve && framegen_live_room() && crate::streamline::framegen_live();
    room_line_for(budget, percent, framegen_reserve, crate::streamline::framegen_available(), live)
}

/// Whether the frame generation reserve goes once frame generation runs
/// (`VICTORY_FRAMEGEN_LIVE_ROOM`, on unless 0); see [`room_line_for`].
#[cfg(windows)]
fn framegen_live_room() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_FRAMEGEN_LIVE_ROOM").map_or(true, |v| v.trim() != "0"))
}

/// Pure policy for [`room_line`]: on 16 GB+ cards (`budget >= 13 GiB`), once
/// frame generation is live its VRAM allocation is already counted in `used`,
/// so the launcher's conservative FG percent is raised to at least
/// `line_for(budget) - 512 MiB`. 8-12 GB cards and explicit user percentages
/// (without `VICTORY_FRAMEGEN_ROOM_RESERVE`) are unchanged.
/// Port of Darner `30dd75d` (Darner contributors, GPL-3.0-or-later).
#[cfg(any(windows, test))]
fn room_line_for(
    budget: u64,
    percent: Option<u64>,
    framegen_reserve: bool,
    framegen_available: bool,
    framegen_live: bool,
) -> u64 {
    if framegen_reserve && !framegen_available {
        return budget / 100 * percent.unwrap_or(80).min(80);
    }
    let line = percent.map_or_else(|| line_for(budget), |p| budget / 100 * p.clamp(50, 97));
    // The launcher's conservative % with frame generation keeps its room free before it
    // runs; once it runs, its memory is in the card's use the line is weighed
    // against, so the room was kept twice. An RTX 4080 with frame generation
    // 4x had a line of 11,764 MB of a 14,705 MB budget, 12,964 MB in use,
    // 4,591 textures refused and plants that came and went. From a 13 GB
    // budget up, once it runs, the line is the normal one less 512 MB for
    // what frame generation still makes; 12 GB cards are unchanged.
    if framegen_reserve && framegen_live && budget >= 13 << 30 {
        return line.max(line_for(budget).saturating_sub(512 << 20));
    }
    line
}

/// The budget less what is left free for the host's own needs that are
/// made with no room test (render target bursts, buffer copies, upload
/// buffers): 768 MiB or a twentieth of the budget, whichever is more; never
/// under 90 % of it. A flat 90 % left 1,060 MB of a 10,600 MB budget unused
/// while new textures waited (2026-11-26 16:52 run: "no room" at 9,526 to
/// 9,881 MB weighed against 9,519 to 9,583); this gives about 290 MB of it
/// to textures there, and keeps 90 % on cards of 7.5 GB or less.
#[cfg(any(windows, test))]
fn line_for(budget: u64) -> u64 {
    budget.saturating_sub((768u64 << 20).max(budget / 20)).max(budget / 100 * 90)
}

/// For the card accounting line ([`card_accounting`]): the title texture
/// made for a view of memory at `address` with the resource description
/// `desc`, if there is one ([`texture_at`] makes it; this does not).
#[cfg(windows)]
pub(crate) fn placed_known(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Without the filler words and with them: whichever `texture_at` keeps.
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    map.get(&(address, key)).or_else(|| map.get(&(address, *desc))).map(|&r| r as This)
}

/// For the card accounting line: whether title texture `this` has a host
/// copy now (2), had one that was let go and not made again (1), or never
/// had one (0); the bytes (its host copy's on the card, or without one
/// what its console layout takes in title memory); and where its title
/// memory is. `None` for buffers. Not a use of the texture.
#[cfg(windows)]
pub(crate) fn copy_state(this: This) -> Option<(u8, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let memory = r.data() as u64;
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    Some(match made.as_ref() {
        Some((host, _)) => (2, host.bytes, memory),
        None => (u8::from(r.host.gone.load(Relaxed)), footprint(&r.desc).map_or(0, |f| f.size), memory),
    })
}

/// One line of where the card's memory is and what the queue of textures
/// picked by index would need (`VICTORY_CARD_ACCOUNTING=1`; `draw.rs`
/// `card_accounting` says when, and hands over the queue's side: `room`
/// as the pass found it, `due` its counts, `never` and `gone` the memory
/// of the due textures without a host copy). The line holds
/// - the host copies of textures the title fills that are alive: how
///   many, their bytes, and the bytes of the levels whose title memory is
///   not mapped (a host copy is made with every level of the description;
///   a texture streaming in has its small levels only). A copy's bytes
///   are shared out to its levels by their texels, so that part is an
///   estimate;
/// - the due slots: how many, and their textures by what they have on
///   the card (a host copy alive: no card memory needed; never one; one
///   that was let go), with the bytes the last two would need and how
///   much of their memory is mapped now;
/// - the host copies let go, made again and made since the line before.
///
/// The textures are noted under the table's lock (their memory, their
/// description, their copy's bytes: about a millisecond for 18,000) and
/// the kernel is asked about their memory on a thread of its own, after
/// the lock is given back: one question for a texture that is all there
/// (up to 256 pages each; 18,000 textures of 5.5 GB are 1.4 million
/// pages, some 20,000 questions), one per level and array slice more for
/// one that is not. Not measured: a tenth to half a second is expected,
/// and the line says what it took. No line is begun while one is walking.
#[cfg(windows)]
pub(crate) fn card_accounting(room: bool, due: [u64; 5], never: Vec<(u64, u64)>, gone: Vec<(u64, u64)>) {
    use std::sync::atomic::Ordering::Relaxed;
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // Host copies let go and their bytes, made again and their bytes, and
    // made in all, at the line before.
    static BEFORE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
    if WALKING.swap(true, Relaxed) {
        return;
    }
    let began = std::time::Instant::now();
    // (The last: made level by level, its bytes are those of its tiles.)
    let mut copies: Vec<(usize, ResourceDesc, u64, bool)> = Vec::new();
    // Textures the title fills without a host copy: never one, one let go.
    let mut without = [0u64; 2];
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`.
            let r = unsafe { &*(at as *const Resource) };
            if !fills(&r.desc) {
                continue;
            }
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            match made.as_ref() {
                Some((host, _)) => copies.push(match &host.tiled {
                    Some(tiled) => (r.data() as usize, r.desc, tiled.given_bytes(), true),
                    None => (r.data() as usize, r.desc, host.bytes, false),
                }),
                None => without[usize::from(r.host.gone.load(Relaxed))] += 1,
            }
        }
    }
    let kinds = KINDS.each_ref().map(|k| k.load(Relaxed));
    let mut since = [0u64; 5];
    for ((slot, now), before) in since.iter_mut().zip([kinds[2], kinds[3], kinds[4], kinds[5], kinds[6]]).zip(&BEFORE) {
        *slot = now.saturating_sub(before.swap(now, Relaxed));
    }
    let video = crate::host::host().and_then(|h| h.video_memory());
    let noted_us = began.elapsed().as_micros() as u64;
    let walk = move || {
        fn texels(m: &texture::Mip) -> u64 {
            u64::from(m.width) * u64::from(m.height) * u64::from(m.depth)
        }
        let began = std::time::Instant::now();
        // Copies; their bytes; the bytes of levels not mapped; copies with
        // a level not mapped; with the largest level not mapped; with no
        // level mapped; copies without a console layout (not asked).
        let mut c = [0u64; 7];
        // Of the copies: made level by level, and the bytes of their tiles.
        let mut on_demand = [0u64; 2];
        for &(memory, desc, bytes, by_level) in &copies {
            c[0] += 1;
            c[1] += bytes;
            if by_level {
                on_demand[0] += 1;
                on_demand[1] += bytes;
                continue;
            }
            let Some(layout) = texture_layout(&desc).map(|t| t.planes[0].layout.clone()) else {
                c[6] += 1;
                continue;
            };
            if layout.size == 0 || crate::texture::committed(memory as *const u8, layout.size as usize) {
                continue;
            }
            c[3] += 1;
            // Every slice holds the whole chain: the levels of the tail in
            // its first block, the others after it from the smallest up
            // (`victory_formats::texture::Layout`).
            let mips = &layout.mips;
            let tail = (layout.first_tail_mip as usize).min(mips.len());
            let there = |from: u64, to: u64| {
                (0..u64::from(layout.slices)).all(|slice| {
                    let at = memory as u64 + slice * layout.slice_size + from;
                    crate::texture::committed(at as *const u8, (to - from) as usize)
                })
            };
            let all: u64 = mips.iter().map(texels).sum::<u64>().max(1);
            let (mut missing, mut any) = (0u64, false);
            for (level, m) in mips.iter().enumerate().take(tail) {
                let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
                if end <= m.offset {
                    continue;
                }
                if there(m.offset, end) {
                    any = true;
                } else {
                    missing += texels(m);
                    c[4] += u64::from(level == 0);
                }
            }
            if tail < mips.len() {
                if there(0, layout.alignment.min(layout.slice_size).max(1)) {
                    any = true;
                } else {
                    missing += mips[tail..].iter().map(texels).sum::<u64>();
                }
            }
            c[2] += (u128::from(bytes) * u128::from(missing) / u128::from(all)) as u64;
            c[5] += u64::from(!any);
        }
        // Of the due textures without a host copy: how many; the bytes of
        // their memory; with all of it mapped, and those bytes; with part
        // of it mapped, and the bytes that are; with none of it mapped.
        let mapped = |list: &[(u64, u64)]| {
            let mut n = [0u64; 7];
            for &(at, len) in list {
                n[0] += 1;
                n[1] += len;
                let there = crate::texture::mapped_bytes(at as *const u8, len as usize);
                if len > 0 && there >= len {
                    n[2] += 1;
                    n[3] += len;
                } else if there > 0 {
                    n[4] += 1;
                    n[5] += there;
                } else {
                    n[6] += 1;
                }
            }
            n
        };
        let (never, gone) = (mapped(&never), mapped(&gone));
        let [budget_mb, used_mb] = video.map_or([0, 0], |v| [v[0] >> 20, v[1] >> 20]);
        let [copies_n, copies_mb, unmapped_mb, partly, largest, nothing, unknown] =
            [c[0], c[1] >> 20, c[2] >> 20, c[3], c[4], c[5], c[6]];
        let [without_never, without_gone] = without;
        let [due_slots, due_uploaded, due_other, alive_n, alive_mb] = [due[0], due[1], due[2], due[3], due[4] >> 20];
        let [never_n, never_mb, never_whole, never_whole_mb, never_part, never_part_mb, never_none] =
            [never[0], never[1] >> 20, never[2], never[3] >> 20, never[4], never[5] >> 20, never[6]];
        let [gone_n, gone_mb, gone_whole, gone_whole_mb, gone_part, gone_part_mb, gone_none] =
            [gone[0], gone[1] >> 20, gone[2], gone[3] >> 20, gone[4], gone[5] >> 20, gone[6]];
        let [let_go, let_go_mb, again, again_mb, made] = [since[0], since[1] >> 20, since[2], since[3] >> 20, since[4]];
        let walk_ms = began.elapsed().as_millis() as u64;
        let [by_level_n, by_level_mb] = [on_demand[0], on_demand[1] >> 20];
        tracing::info!(
            "card accounting: room {room}, the card {used_mb} MB in use of a budget of {budget_mb} MB; host copies of textures the title \
             fills: {copies_n} alive {copies_mb} MB, of which {unmapped_mb} MB are levels whose title memory is not mapped ({partly} copies \
             with such a level, {largest} of them the largest level, {nothing} with no level mapped; {unknown} without a console layout, not \
             asked); title textures without a host copy: {without_never} never had one, {without_gone} had one let go; due slots: \
             {due_slots} ({due_uploaded} uploaded before, {due_other} of nothing the title fills), their textures: {alive_n} with a host \
             copy alive ({alive_mb} MB, no card memory needed); {never_n} that never had one ({never_mb} MB of title memory: {never_whole} \
             all mapped {never_whole_mb} MB, {never_part} in part {never_part_mb} MB mapped, {never_none} not mapped); {gone_n} whose host \
             copy was let go ({gone_mb} MB: {gone_whole} all mapped {gone_whole_mb} MB, {gone_part} in part {gone_part_mb} MB mapped, \
             {gone_none} not mapped); since the line before: {let_go} host copies let go {let_go_mb} MB, {again} made again {again_mb} MB, \
             {made} made in all; noting took {noted_us} us on the frame's thread, the walk {walk_ms} ms on its own; of the host \
             copies {by_level_n} are made level by level and hold {by_level_mb} MB of tiles (in the MB alive, not in the levels not mapped)"
        );
        WALKING.store(false, Relaxed);
    };
    if std::thread::Builder::new().name("card accounting".into()).spawn(walk).is_err() {
        WALKING.store(false, Relaxed);
    }
}

/// `VICTORY_TEXTURE_SOFT_MB=<n>`: past `n` MiB of host copies of textures
/// the title fills (the bytes [`room`] counts: `KINDS[1]` and the tiles
/// given), the sweep ([`let_go_idle`]) lets go of copies idle
/// [`SOFT_IDLE_MS`] and more, down to it ([`soft_keep`]), even while the
/// card's rule would keep them ten minutes. Only copies the sweep may take
/// anyway go: the same eligibility checks (title fills it, the host never
/// wrote it, idle by time and frames, one `Arc`, no list or slot holds it).
/// Unlike `VICTORY_TEXTURE_BUDGET_MB` it never refuses a new copy (upstream:
/// at 5,000 that limit turned a scene black while copies idle for seconds
/// stayed). Unset, `0` or not a number: off, the sweep as before. Read once
/// (`OnceLock`). Upstream 409d3a7c, no measurement published.
pub(crate) fn soft_budget() -> Option<u64> {
    static SOFT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *SOFT.get_or_init(|| soft_bytes(std::env::var("VICTORY_TEXTURE_SOFT_MB").ok().as_deref()))
}

/// [`soft_budget`]'s value for the switch's text.
fn soft_bytes(value: Option<&str>) -> Option<u64> {
    let mb = value?.trim().parse::<u64>().ok()?;
    (mb > 0).then(|| mb.saturating_mul(1 << 20))
}

/// Idle time of a copy that may go past the soft budget.
const SOFT_IDLE_MS: u64 = 5_000;

/// Sweeps that went past the soft budget ([`soft_budget`]), since the
/// start. Written only with the switch on.
pub(crate) static SOFT_SWEEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The sweep's idle time and bytes at most (`kept`) with `filled` bytes of
/// copies against a soft budget of `soft`: under it as they are; over it,
/// the copies idle [`SOFT_IDLE_MS`] go down to it at least, and what the
/// card's own rule lets go as well (a shorter idle time stays).
fn soft_keep(filled: u64, soft: u64, kept: (u64, u64)) -> (u64, u64) {
    let (idle_ms, most) = kept;
    if filled <= soft {
        return kept;
    }
    let over = filled - soft;
    if idle_ms > SOFT_IDLE_MS { (SOFT_IDLE_MS, over) } else { (idle_ms, most.max(over)) }
}

/// Lets go of the host copies of textures the title fills that nothing
/// names any more: placed textures were never released (one host texture
/// per address and description ever viewed: 18,639 of them, 2.5 GB, after
/// nine minutes of run 24), nor those of texture objects before the title
/// released them. A host copy goes when
/// - the title fills the texture ([`fills`]) and the host never copied
///   into it: its contents are in title memory;
/// - only the resource holds it: no list not yet reset names it (a list
///   holds the copies of the textures it uses, `HostList::transition`);
/// - only the host copy holds the host texture: no descriptor slot views
///   it (a slot keeps what it views, `HostHeap::kept`), so no shader can
///   read it through a slot made earlier, by a table or by an index;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next use makes the host copy anew and uploads the title's memory
/// again (its staging state goes with it). The title resource stays: its
/// address is what views and lists name.
/// shortcut: [`host_resource`] hands out the host texture without holding
/// it; a thread that asked for it and has not yet recorded its use (which
/// makes the list or the slot hold it) is protected by that idle time alone.
/// Every caller uses it at once, within the title's call.
/// Called before a submission starts, by the thread that submits.
/// `VICTORY_TEXTURE_SWEEP=0` lets nothing go.
#[cfg(windows)]
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    // Copies replaced by ones with more levels, as any let go.
    {
        let tex_safe = crate::flicker_diag::tex_slot_safe();
        let diag = crate::flicker_diag::on();
        let mut replaced = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
        let (gone, keep): (Vec<_>, Vec<_>) = replaced.drain(..).partition(|(at, (host, _))| {
            if !crate::host::long_ago(*at, 1000, IDLE_FRAMES) {
                return false;
            }
            if tex_safe || diag {
                let refs = crate::host::references(&host.texture);
                if refs > 1 {
                    if diag {
                        crate::flicker_diag::note_replaced_held();
                    }
                    if tex_safe {
                        return false;
                    }
                }
            }
            true
        });
        *replaced = keep;
        drop(replaced);
        for (_, made) in gone {
            crate::host::retire(made);
        }
    }
    let memory = crate::host::host().and_then(|h| h.video_memory());
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let keep = *KEEP
        .get_or_init(|| !matches!(std::env::var("VICTORY_TEXTURE_KEEP").as_deref(), Ok("0") | Ok("1")));
    // The card's rule keeps idle copies for ten minutes while the card has
    // room. When the PC's own commit is the limit, only copies for title
    // memory that is no longer mapped are taken, after 5 s (1 s under
    // 8 GiB): a mapped, hot texture keeps the full cache.
    // With `VICTORY_SWEEP_CARD_RULE=1` (upstream #1772) the card's rule
    // still holds while the PC's memory is pressed, if the card is pressed
    // too ([`idle_sweep_policy`]).
    let host_idle = crate::residency::host_texture_idle_ms();
    // (Asked only where it is needed: without the switch, under the PC's
    // pressure, nothing of the card's is looked at, as before: no pool lock,
    // no record of the targets' peak.)
    let card_rule = || match memory {
        Some([budget, used, ..]) if keep => {
            let used = used.saturating_sub(crate::pool::texture_room())
                + crate::shadow::card_room_kept()
                + targets_room_kept();
            crate::host::vram_keep_below(budget, used, room_line(budget))
        }
        _ => (crate::host::vram_idle_ms(memory), u64::MAX),
    };
    let (idle_ms, most, unmapped_only, card_idle) = if sweep_card_rule() {
        let card = card_rule();
        let (idle_ms, most, unmapped_only) = idle_sweep_policy(host_idle, card);
        (idle_ms, most, unmapped_only, card.0)
    } else {
        match host_idle {
            Some(ms) => (ms, u64::MAX, true, ms),
            None => {
                let (idle_ms, most) = card_rule();
                (idle_ms, most, false, idle_ms)
            }
        }
    };
    // Past the soft budget the copies idle for a while go down to it, as on
    // a full card; nothing is refused for it ([`room`] stands). Under host
    // pressure (`host_idle`, 5 s or 1 s) it changes nothing: the idle time
    // is short already and the byte limit none.
    let (idle_ms, most) = match soft_budget() {
        Some(soft) => {
            let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
            let kept = soft_keep(filled, soft, (idle_ms, most));
            if kept != (idle_ms, most) {
                SOFT_SWEEPS.fetch_add(1, Relaxed);
            }
            kept
        }
        None => (idle_ms, most),
    };
    let prior = (idle_ms, most);
    let keep_free = keep_free_bytes();
    let (idle_ms, most, unmapped_only) = reserve_sweep_policy(
        keep_free,
        memory,
        HOST_TEXTURES[1].load(Relaxed),
        prior,
        unmapped_only,
    );
    // For the trail (`crate::host::trail`): how many went, their bytes,
    // and the first one.
    let (mut went, mut bytes, mut first) = (0u64, 0u64, None);
    let mut superseded_retired: Vec<std::sync::Arc<HostTexture>> = Vec::new();
    // Paced superseded reclamation (`VICTORY_TEXTURE_SUPERSEDED=1`): acquires
    // `TEXTURES` only briefly to snapshot `Held` refs, then performs all
    // lock/unstage/retire work outside `TEXTURES`.
    // Port of CodeFloe PR #329 (`02e7d72` / Darner `5c0f390`, infamous20x, GPL-3.0-or-later).
    if superseded_on() {
        let (gone, gone_bytes) = let_go_superseded(&mut superseded_retired);
        went += gone;
        bytes += gone_bytes;
    }
    for (idx, host) in superseded_retired.into_iter().enumerate() {
        crate::host::retire(host);
        if (idx + 1).is_multiple_of(4) {
            crate::host::sweeper::slice("the textures");
        }
    }
    // Chunked lock-split sweep: `TEXTURES` is ONLY held in short `SNAPSHOT_CHUNK`
    // slices to inspect atomic timestamps and acquire `Held` refs; sorting,
    // `texture::host_wrote`, `VirtualQuery` (`mapped_bytes`), `r.host.made`,
    // `texture::unstage`, `live_remove_evicted`, and `host::retire` all run
    // completely OUTSIDE `TEXTURES`.
    const SNAPSHOT_CHUNK: usize = 4096;
    const RESOLVE_BATCH: usize = 64;
    const PART: usize = 8192;
    const PIN_RECHECK_COOLDOWN_MS: u64 = 2_000;
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole = *WHOLE.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_some_and(|v| v == "whole"));
    let part = if most != u64::MAX {
        0
    } else if whole || (idle_ms < 60_000 && !unmapped_only) {
        usize::MAX
    } else {
        PART
    };
    let now_ms = crate::host::now_ms();
    let max_evicts = idle_evict_cap(crate::residency::vram_tight(), crate::residency::critical_commit());
    let mut evicted_regular = 0usize;
    let began = std::time::Instant::now();

    struct IdleCandidate {
        held: Held,
        at: usize,
        used: u64,
        unmapped_span: Option<(usize, usize)>,
    }

    let process_batch = |batch: Vec<IdleCandidate>,
                         went: &mut u64,
                         bytes: &mut u64,
                         first: &mut Option<usize>,
                         evicted_regular: &mut usize| {
        let mut retired_hosts: Vec<std::sync::Arc<HostTexture>> = Vec::new();
        for cand in batch {
            if *bytes >= most || *evicted_regular >= max_evicts {
                break;
            }
            let at = cand.at;
            if crate::texture::host_wrote(at) {
                continue;
            }
            if unmapped_only {
                // `VirtualQuery` (`mapped_bytes`) runs completely OUTSIDE `TEXTURES`.
                let Some((data_ptr, size)) = cand.unmapped_span else {
                    continue;
                };
                if crate::texture::mapped_bytes(data_ptr as *const u8, size) != 0 {
                    continue;
                }
            }
            // SAFETY: `cand.held` owns an atomic COM ref keeping `Resource` alive.
            let r = unsafe { &*(at as *const Resource) };
            let gone = {
                let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
                let still_idle = made.as_ref().is_some_and(|_| {
                    crate::host::long_ago(r.host.used.load(Relaxed), idle_ms, IDLE_FRAMES)
                });
                let free = still_idle
                    && made.as_ref().is_some_and(|(host, _)| {
                        std::sync::Arc::strong_count(host) == 1
                            && crate::host::references(&host.texture) == 1
                    });
                if free {
                    // Under `r.host.made` (NOT `TEXTURES`): the next use must not
                    // find the staging state of the texture let go ("uploaded").
                    crate::texture::unstage(at as This);
                    r.host.wanted.store(u32::MAX, Relaxed);
                    r.host.used.store(0, Relaxed);
                    r.host.pin_recheck_ms.store(0, Relaxed);
                    clear_castable_source(&r.host);
                    made.take()
                } else {
                    if still_idle && made.is_some() {
                        // Slot/list-pinned: skip re-sorting & re-locking for 2 s.
                        r.host
                            .pin_recheck_ms
                            .store(now_ms.saturating_add(PIN_RECHECK_COOLDOWN_MS), Relaxed);
                    }
                    None
                }
            };
            if let Some((host, _)) = gone {
                if crate::shadow::stream_bound() && crate::shadow::vehicle_stream_safe() {
                    crate::texture::live_remove_evicted(at, unmapped_only);
                }
                r.host.gone.store(true, Relaxed);
                KINDS[2].fetch_add(1, Relaxed);
                KINDS[3].fetch_add(host.bytes, Relaxed);
                *went += 1;
                *evicted_regular += 1;
                // Count only copies outside the previous age or byte quota.
                if prior != (idle_ms, most)
                    && (*bytes >= prior.1 || !crate::host::long_ago(cand.used, prior.0, IDLE_FRAMES))
                {
                    RESERVE_RECLAIMED.fetch_add(host.bytes, Relaxed);
                }
                *bytes += host.bytes;
                if first.is_none() {
                    *first = Some(at);
                }
                if unmapped_only {
                    HOST_PRESSURE[0].fetch_add(1, Relaxed);
                    HOST_PRESSURE[1].fetch_add(host.bytes, Relaxed);
                }
                retired_hosts.push(host);
            }
        }
        // `batch` (all `Held` refs) dropped here OUTSIDE `TEXTURES`.
        for (idx, host) in retired_hosts.into_iter().enumerate() {
            crate::host::retire(host);
            if (idx + 1).is_multiple_of(4) {
                crate::host::sweeper::slice("the textures");
            }
        }
    };

    if most != u64::MAX {
        // Bounded sweep: collect lightweight `(age, at)` pairs in 4096-entry
        // chunks under brief `TEXTURES` holds, sort OUTSIDE `TEXTURES`, then
        // resolve & evict in 64-entry batches outside `TEXTURES`.
        let mut by_age: Vec<(u64, usize)> = Vec::new();
        let mut from = 0usize;
        loop {
            let next = {
                let all = textures();
                let held = std::time::Instant::now();
                let (chunk, next) = table_part(&all, from, SNAPSHOT_CHUNK);
                for &at in &chunk {
                    // SAFETY: `all` (`TEXTURES`) is held.
                    let r = unsafe { &*(at as *const Resource) };
                    let used = r.host.used.load(Relaxed);
                    if used != 0
                        && fills(&r.desc)
                        && r.host.pin_recheck_ms.load(Relaxed) <= now_ms
                        && crate::host::long_ago(used, idle_ms, IDLE_FRAMES)
                        && (!unmapped_only
                            || (r.host.placed.load(Relaxed) && footprint(&r.desc).is_some_and(|f| f.size > 0)))
                    {
                        by_age.push((used & 0xffff_ffff, at));
                    }
                }
                drop(all);
                crate::host::sweeper::held(crate::host::sweeper::Held::TexturesLook, held);
                next
            };
            crate::host::sweeper::slice("the textures");
            match next {
                Some(n) => from = n,
                None => break,
            }
        }
        by_age.sort_unstable();
        for slice in by_age.chunks(RESOLVE_BATCH) {
            if bytes >= most || evicted_regular >= max_evicts {
                break;
            }
            let mut batch: Vec<IdleCandidate> = Vec::with_capacity(slice.len());
            {
                let all = textures();
                let held_t = std::time::Instant::now();
                for &(_, at) in slice {
                    if !all.contains(&at) {
                        continue;
                    }
                    // SAFETY: `all` (`TEXTURES`) is held.
                    let r = unsafe { &*(at as *const Resource) };
                    let used = r.host.used.load(Relaxed);
                    if used == 0
                        || !fills(&r.desc)
                        || r.host.pin_recheck_ms.load(Relaxed) > now_ms
                        || !crate::host::long_ago(used, idle_ms, IDLE_FRAMES)
                    {
                        continue;
                    }
                    let unmapped_span = if unmapped_only {
                        if !r.host.placed.load(Relaxed) {
                            continue;
                        }
                        let Some(f) = footprint(&r.desc).filter(|f| f.size > 0) else {
                            continue;
                        };
                        Some((r.data() as usize, f.size as usize))
                    } else {
                        None
                    };
                    if let Some(held) = Held::try_hold(at as This) {
                        batch.push(IdleCandidate { held, at, used, unmapped_span });
                    }
                }
                drop(all);
                crate::host::sweeper::held(crate::host::sweeper::Held::TexturesLook, held_t);
            }
            process_batch(batch, &mut went, &mut bytes, &mut first, &mut evicted_regular);
            crate::host::sweeper::slice("the textures");
        }
    } else {
        // Unbounded sweep (`PART = 8192` rolling cursor or whole table):
        // scan in `SNAPSHOT_CHUNK` slices, dropping `TEXTURES` before every
        // batch's `VirtualQuery`/lock/unstage/retire work.
        let mut from = if part == PART { FROM.load(Relaxed) } else { 0 };
        let mut remaining = part;
        let mut looked = 0usize;
        while remaining > 0 && evicted_regular < max_evicts {
            let take = remaining.min(SNAPSHOT_CHUNK);
            let mut batch: Vec<IdleCandidate> = Vec::new();
            let (chunk_len, last_at, next) = {
                let all = textures();
                let held_t = std::time::Instant::now();
                let (chunk, next) = table_part(&all, from, take);
                let last_at = chunk.last().copied();
                for &at in &chunk {
                    // SAFETY: `all` (`TEXTURES`) is held.
                    let r = unsafe { &*(at as *const Resource) };
                    let used = r.host.used.load(Relaxed);
                    if used == 0
                        || !fills(&r.desc)
                        || r.host.pin_recheck_ms.load(Relaxed) > now_ms
                        || !crate::host::long_ago(used, idle_ms, IDLE_FRAMES)
                    {
                        continue;
                    }
                    let unmapped_span = if unmapped_only {
                        if !r.host.placed.load(Relaxed) {
                            continue;
                        }
                        let Some(f) = footprint(&r.desc).filter(|f| f.size > 0) else {
                            continue;
                        };
                        Some((r.data() as usize, f.size as usize))
                    } else {
                        None
                    };
                    if let Some(held) = Held::try_hold(at as This) {
                        batch.push(IdleCandidate { held, at, used, unmapped_span });
                    }
                }
                let len = chunk.len();
                drop(all);
                crate::host::sweeper::held(crate::host::sweeper::Held::TexturesLook, held_t);
                (len, last_at, next)
            };
            looked += chunk_len;
            if part == PART {
                FROM.store(
                    if looked >= PART {
                        last_at.and_then(|a| a.checked_add(1)).unwrap_or(0)
                    } else if next.is_none() {
                        0
                    } else {
                        next.unwrap_or(0)
                    },
                    Relaxed,
                );
            }
            if !batch.is_empty() {
                process_batch(batch, &mut went, &mut bytes, &mut first, &mut evicted_regular);
            }
            crate::host::sweeper::slice("the textures");
            remaining = remaining.saturating_sub(chunk_len);
            match next {
                Some(n) if chunk_len > 0 => from = n,
                _ => break,
            }
        }
    }
    SWEPT_US[0].fetch_add(1, Relaxed);
    SWEPT_US[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    SWEPT_US[2].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
    // Memory stack by skornuta (skornuta/victory-memory-stack 57fb136,
    // GPL-3.0): `VICTORY_SLOT_EVICT=1`; without it, nothing.
    // With `VICTORY_SWEEP_CARD_RULE` and the host-only sweep, the card's own
    // age (`card_idle`); otherwise the sweep's age after the soft budget
    // (`VICTORY_TEXTURE_SOFT_MB` shortens it, as ports had it before the merge).
    let slot_idle = if unmapped_only && sweep_card_rule() { card_idle } else { idle_ms };
    crate::host::sweeper::slice("the slot eviction");
    slot_evict(memory, slot_idle, IDLE_FRAMES, went);
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of textures the title fills let go ({} KiB), each held by its title texture alone (no list, no slot); the first: title texture {:#x}",
                bytes >> 10,
                first.unwrap_or(0)
            )
        });
    }
}

/// `VICTORY_SWEEP_CARD_RULE=1` (off by default; upstream #1772, merged as
/// dd8ac7f5): [`let_go_idle`] keeps the card's rule while the PC's memory is
/// pressed, if the card is pressed too. Without it, from the moment host
/// memory pressure switches on (on this 32 GB PC within a minute of the
/// world, and it never switched off in the owner's ten-minute session of
/// 2026-11-29) only copies of unmapped title memory go, and the card's use
/// went from 10.2 to 12.2 GB against a budget of about 10.9 GB. Upstream's
/// A/B on an RTX 4070 12 GB (Series X 1440 Performance, 120 s): card use
/// median 11,380 -> 9,152 MiB, Streamline budget warnings 2,399 -> 0,
/// frames over 50 ms 42.2 % -> 6.9 %.
#[cfg(windows)]
fn sweep_card_rule() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP_CARD_RULE").is_some_and(|v| v == "1"))
}

/// `(idle_ms, most, unmapped_only)` for [`let_go_idle`] under
/// [`sweep_card_rule`], from the PC's rule (`host_idle`: the PC's memory is
/// pressed) and the card's (`card_rule`: idle time and most bytes). When the
/// card is pressed (a byte limit, or an idle time under a minute) its rule
/// holds even if the PC's memory is pressed too, so mapped idle textures go
/// to keep the card under its budget; when only the PC's memory is pressed,
/// only copies of unmapped title memory go, after `host_idle`.
#[cfg(any(windows, test))]
fn idle_sweep_policy(host_idle: Option<u64>, card_rule: (u64, u64)) -> (u64, u64, bool) {
    let (card_idle, card_most) = card_rule;
    let card_pressured = card_most != u64::MAX || card_idle < 60_000;
    if card_pressured {
        (card_idle, card_most, false)
    } else if let Some(ms) = host_idle {
        (ms, u64::MAX, true)
    } else {
        (card_idle, card_most, false)
    }
}

// Slot eviction: memory stack by skornuta (skornuta/victory-memory-stack 57fb136, GPL-3.0),
// patches 06 and 07 and the slot eviction of their base.

/// Counts of [`slot_evict`]: textures let go though slots showed them,
/// their bytes, slots put back to waiting, textures made again since, of
/// them those back within [`FAST_BACK_MS`] (bad victims), the summed
/// tenths of a second they were away, and attempts given up because a draw
/// used the texture meanwhile.
#[cfg(windows)]
pub(crate) static SLOT_EVICT: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// [`slot_evict`] as of its last pass that looked at textures: whether it
/// is evicting (between its two lines, on the way down); of the
/// idle-looking textures (the last, their count), those it kept because a
/// draw's table showed one of their slots within the idle time, and those
/// it may not take because a slot shaders pick by index (or a dynamic one,
/// or one no table showed lately) shows them.
#[cfg(windows)]
pub(crate) static SLOT_STATE: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A texture back within this time was a bad victim; one that came back
/// is not a victim again for [`PROTECT_MS`].
#[cfg(windows)]
const FAST_BACK_MS: u64 = 2_000;
#[cfg(windows)]
const PROTECT_MS: u64 = 60_000;

/// `VICTORY_SLOT_EVICT=1` (off by default): under pressure, idle host
/// copies of textures the title fills are let go although title slots a
/// draw reads through a table show them. Two lines: eviction starts above
/// `VICTORY_SLOT_EVICT_PERCENT` of the card's budget (85, 50 to 97) and
/// goes on, at most `VICTORY_SLOT_EVICT_MB` (256, 16 to 2048) a sweep,
/// until the card is under `VICTORY_SLOT_EVICT_LOW_PERCENT` (the high one
/// less 10, 40 to the high one less 1). The high one, the low one and the
/// cap in bytes.
#[cfg(windows)]
fn slot_evict_settings() -> Option<(u64, u64, u64)> {
    static S: std::sync::OnceLock<Option<(u64, u64, u64)>> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok());
        (std::env::var("VICTORY_SLOT_EVICT").is_ok_and(|v| v == "1")).then(|| {
            if !slot_evict_aside() && !crate::host::sweeper::on() {
                // Known lock cycles of the legacy inline path (squad `locks`, 30 Nov 2026): slot
                // eviction holds the texture registry and asks the shader heaps' read lock and
                // each slot's stripe, while a thread making a slot holds the stripe and asks the
                // registry; and dropping held views under the shader heaps' read lock closes a
                // three-way wait. Off by default unless `VICTORY_SLOT_EVICT_ASIDE=1` or
                // `VICTORY_SWEEP_OFF_THREAD=1` selects the cycle-free split-lock path.
                tracing::warn!(
                    "VICTORY_SLOT_EVICT=1: slot eviction has known lock cycles with slot making and the heaps' sync (a freeze is possible); leave it off for play"
                );
            } else {
                tracing::info!(
                    "VICTORY_SLOT_EVICT=1 active with cycle-free off-thread/split-lock eviction (aside={}, sweep_off_thread={}, kept={})",
                    slot_evict_aside(),
                    crate::host::sweeper::on(),
                    slot_evict_kept(),
                );
            }
            let high = num("VICTORY_SLOT_EVICT_PERCENT").unwrap_or(85).clamp(50, 97);
            let low = num("VICTORY_SLOT_EVICT_LOW_PERCENT").unwrap_or(high.saturating_sub(10)).clamp(40, high - 1);
            (high, low, num("VICTORY_SLOT_EVICT_MB").unwrap_or(256).clamp(16, 2048) << 20)
        })
    })
}

/// How many bytes over `percent` of `budget` the card's `used` is.
#[cfg_attr(not(windows), allow(dead_code))]
fn excess(budget: u64, used: u64, percent: u64) -> u64 {
    used.saturating_sub(budget / 100 * percent)
}

/// What a [`slot_evict`] pass does, with the card's `used` bytes of
/// `budget`: whether eviction is on from here (`evicting`: it was on after
/// the last pass) and how many bytes to let go now. It starts once the card
/// is over `high` percent, then lets go of the excess over `low` percent,
/// at most `cap` a pass, until it is under `low`, and stops: the card does
/// not sit on one line, freeing and making copies again every second.
#[cfg_attr(not(windows), allow(dead_code))]
fn slot_plan(evicting: bool, budget: u64, used: u64, high: u64, low: u64, cap: u64) -> (bool, u64) {
    if !evicting && used <= budget / 100 * high {
        return (false, 0);
    }
    match excess(budget, used, low) {
        0 => (false, 0),
        need => (true, need.min(cap)),
    }
}

/// The latest frame of `ring` (frame, milliseconds, oldest first) at or
/// before `at_ms`; `None` if the ring does not reach back that far.
#[cfg_attr(not(windows), allow(dead_code))]
fn frame_at(ring: &std::collections::VecDeque<(u64, u64)>, at_ms: u64) -> Option<u64> {
    ring.iter().rev().find(|&&(_, ms)| ms <= at_ms).map(|&(frame, _)| frame)
}

/// The addresses of the oldest of `copies` (address, last use, bytes),
/// sorted, whose bytes first cover `need`.
#[cfg_attr(not(windows), allow(dead_code))]
fn oldest_covering(mut copies: Vec<(usize, u64, u64)>, need: u64) -> Vec<usize> {
    copies.sort_by_key(|&(_, used, _)| used);
    let mut sum = 0u64;
    let mut out: Vec<usize> = copies
        .into_iter()
        .take_while(|&(_, _, bytes)| {
            let more = sum < need;
            sum += bytes;
            more
        })
        .map(|(at, ..)| at)
        .collect();
    out.sort_unstable();
    out
}

/// With [`slot_evict_settings`], under pressure: lets go of idle host
/// copies of textures the title fills that only title slots hold, the ones
/// a draw reads through a table (`crate::descriptor::evictable_slots`).
/// The sweep ([`let_go_idle`]) takes only copies nothing but their title
/// texture holds, and a texture drawn through a table always has a slot
/// that shows it.
///
/// The slots go back to waiting first (null views: nothing reads the
/// resource through them any more; `crate::descriptor::evict_slots`), then
/// the copy is taken under its lock if still idle and held by no list,
/// and retired behind the running submissions; else the slots are made
/// again before the next submission. A list holds a copy by `Arc`
/// (`strong_count`): such a texture is never taken. A draw that reads the
/// texture through a table makes the copy again from title memory, and its
/// slot after the list ([`hosted`], `HostHeap::mirror_after`). A texture
/// any of whose slots a draw's table showed after "idle time ago" is kept:
/// a texture drawn through a table every frame never asks for its host
/// copy again, so its last use says nothing of that, and only its slots'
/// table stamps do. That frame is read from a ring of (frame, time) points
/// kept at most one a second, two minutes of them. A texture that came
/// back is not taken again for [`PROTECT_MS`].
///
/// shortcut: as the sweep's, a thread that took a view of the copy and has
/// not yet recorded its use is protected by the idle time alone.
/// Called by the sweep with the table of textures let go; holds it itself.
/// Whether [`slot_evict`] counts card use through [`queue_use`] (matching
/// [`room`], including buffer-copy and render-target reserves; `055615fb3`,
/// Trillazill). Unset = off (`stable-v2.0.2`).
#[cfg(windows)]
fn slot_evict_kept() -> bool {
    crate::asked_for!("VICTORY_SLOT_EVICT_KEPT")
}

/// Whether [`slot_evict`]'s victim search runs off the submitting thread in
/// chunked `textures()` holds (`5a1c053fb`, mikey, with `8c82f6e4c`/
/// `846517fda`/`1de7f34f6` safety checks). Unset = off (`stable-v2.0.2`).
#[cfg(windows)]
fn slot_evict_aside() -> bool {
    crate::asked_for!("VICTORY_SLOT_EVICT_ASIDE")
}

/// Since the start, of slot eviction aside: looks, their microseconds, the
/// longest look's; textures let go at the next sweep, those kept at their
/// second look, and the longest carrying out (microseconds).
#[cfg(windows)]
static SLOT_ASIDE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The table's entries looked at under one hold of its lock, aside / on the
/// sweep thread.
#[cfg(windows)]
const SLOT_LOOK_PART: usize = 4096;

/// A look aside is running (one at a time).
#[cfg(windows)]
static SLOT_LOOKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The choice of the last look aside, waiting for the next sweep.
#[cfg(windows)]
static SLOT_READY: std::sync::Mutex<Option<(SlotJob, Vec<SlotVictim>)>> = std::sync::Mutex::new(None);

#[cfg(windows)]
static SLOT_HAS_READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(windows)]
#[derive(Clone, Copy)]
struct SlotJob {
    need: u64,
    evict_idle_ms: u64,
    frames: u64,
    frame: u64,
    cutoff: u64,
    protect_ms: u64,
}

#[cfg(windows)]
#[derive(Default)]
struct SlotLook {
    copies: Vec<(usize, u64, u64)>,
    raws: std::collections::HashMap<usize, usize>,
}

#[cfg(windows)]
struct SlotVictim {
    at: usize,
    raw: usize,
    slots: Vec<crate::descriptor::EvictionSlot>,
}

/// Up to `most` entries of the table `all` from `from` on, and where the
/// next part begins (`None`: that was the last).
#[cfg_attr(not(windows), allow(dead_code))]
fn table_part(all: &std::collections::BTreeSet<usize>, from: usize, most: usize) -> (Vec<usize>, Option<usize>) {
    let part: Vec<usize> = all.range(from..).take(most).copied().collect();
    let next = match part.last() {
        Some(&last) if part.len() == most => last.checked_add(1),
        _ => None,
    };
    (part, next)
}

/// [`slot_evict`]'s look at title texture `at`; the caller holds `textures()`.
#[cfg(windows)]
fn slot_look(at: usize, job: &SlotJob, look: &mut SlotLook) {
    use std::sync::atomic::Ordering::Relaxed;
    // SAFETY: as in `let_go_idle` (the caller holds `textures()`).
    let r = unsafe { &*(at as *const Resource) };
    if !fills(&r.desc) || crate::texture::host_wrote(at) {
        return;
    }
    let back = r.host.slot_returned.load(Relaxed);
    if back != 0 && !crate::host::long_ago(back, job.protect_ms, 0) {
        return;
    }
    let stamp = r.host.used.load(Relaxed);
    if stamp == 0 || !crate::host::long_ago(stamp, job.evict_idle_ms, job.frames) {
        return;
    }
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((host, _)) = made.as_ref()
        && std::sync::Arc::strong_count(host) == 1
    {
        look.copies.push((at, stamp & 0xffff_ffff, host.bytes));
        look.raws.insert(windows::core::Interface::as_raw(&host.texture) as usize, at);
    }
}

/// Picks the oldest textures from `look` whose slots are all evictable until
/// their bytes cover `job.need`. Must be called without `textures()` held.
#[cfg(windows)]
fn slot_choose(look: SlotLook, job: &SlotJob) -> Vec<SlotVictim> {
    use std::sync::atomic::Ordering::Relaxed;
    let SlotLook { mut copies, raws } = look;
    if copies.is_empty() {
        return Vec::new();
    }
    let held = std::time::Instant::now();
    let (mut slots, kept, blocked, cold) = crate::descriptor::evictable_slots_checked(&raws, job.frame, job.cutoff);
    crate::host::sweeper::held(crate::host::sweeper::Held::Heaps, held);
    crate::host::sweeper::slice("the slot eviction's evicting");
    SLOT_STATE[3].store(raws.len() as u64, Relaxed);
    SLOT_STATE[2].store(blocked, Relaxed);
    SLOT_STATE[1].store(kept, Relaxed);
    {
        let cold: std::collections::HashSet<usize> = cold.into_iter().collect();
        let bytes: u64 = copies.iter().filter(|c| cold.contains(&c.0)).map(|c| c.2).sum();
        crate::sampled::COLD[0].store(blocked, Relaxed);
        crate::sampled::COLD[1].store(cold.len() as u64, Relaxed);
        crate::sampled::COLD[2].store(bytes, Relaxed);
    }
    copies.retain(|&(at, ..)| slots.contains_key(&at));
    let raw_of: std::collections::HashMap<usize, usize> = raws.iter().map(|(&raw, &at)| (at, raw)).collect();
    oldest_covering(copies, job.need)
        .into_iter()
        .filter_map(|at| Some(SlotVictim { at, raw: *raw_of.get(&at)?, slots: slots.remove(&at)? }))
        .collect()
}

/// Begins [`slot_evict`]'s look on `victory-slot-look`, unless one is already
/// running. Clears `SLOT_LOOKING` via a drop guard even on panic.
#[cfg(windows)]
fn slot_look_aside(job: SlotJob) {
    use std::sync::atomic::Ordering::{AcqRel, Relaxed, Release};
    if SLOT_LOOKING.swap(true, AcqRel) {
        return;
    }
    let look = move || {
        struct Done;
        impl Drop for Done {
            fn drop(&mut self) {
                SLOT_LOOKING.store(false, std::sync::atomic::Ordering::Release);
            }
        }
        let _done = Done;
        if crate::cores::slow_cores_bg() || crate::cores::ccd1_offload() {
            crate::cores::keep_off_the_frames_cores("victory-slot-look");
        }
        let began = std::time::Instant::now();
        let mut look = SlotLook::default();
        let mut from = 0usize;
        loop {
            let all = textures();
            let (part, next) = table_part(&all, from, SLOT_LOOK_PART);
            for &at in &part {
                slot_look(at, &job, &mut look);
            }
            drop(all);
            match next {
                Some(next) => from = next,
                None => break,
            }
        }
        // Descriptor heaps are scanned AFTER releasing `textures()`.
        let victims = slot_choose(look, &job);
        let us = began.elapsed().as_micros() as u64;
        SLOT_ASIDE[0].fetch_add(1, Relaxed);
        SLOT_ASIDE[1].fetch_add(us, Relaxed);
        SLOT_ASIDE[2].fetch_max(us, Relaxed);
        if !victims.is_empty() {
            *SLOT_READY.lock().unwrap_or_else(|e| e.into_inner()) = Some((job, victims));
            SLOT_HAS_READY.store(true, Release);
        }
        let n = SLOT_ASIDE[0].load(Relaxed);
        if n.is_power_of_two() || n.is_multiple_of(64) {
            let s = SLOT_ASIDE.each_ref().map(|c| c.load(Relaxed));
            tracing::info!(
                "slot eviction aside (VICTORY_SLOT_EVICT_ASIDE), since the start: {} looks off the submitting thread, {:.1} ms each, \
                 the longest {:.1}; {} textures let go at the next sweep, {} kept at their second look, the longest carrying out {:.2} ms",
                s[0],
                s[1] as f64 / 1e3 / s[0].max(1) as f64,
                s[2] as f64 / 1e3,
                s[3],
                s[4],
                s[5] as f64 / 1e3
            );
        }
    };
    if std::thread::Builder::new().name("victory-slot-look".into()).spawn(look).is_err() {
        SLOT_LOOKING.store(false, Release);
    }
}

/// Carries out the choice a look aside made, if one is ready (`slot_evict_aside`).
/// Called from `host::sweep()`. Zero-cost single atomic load when unset.
#[cfg(windows)]
pub(crate) fn slot_evict_ready() {
    use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
    if !SLOT_HAS_READY.load(Acquire) || !SLOT_HAS_READY.swap(false, AcqRel) {
        return;
    }
    let Some((job, victims)) = SLOT_READY.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    let began = std::time::Instant::now();
    let (n, bytes) = slot_apply(victims, &job, true, true);
    SLOT_ASIDE[5].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
    if n > 0 {
        crate::host::trail(|| format!("sweep: {n} host copies let go aside with their slots under pressure ({} KiB)", bytes >> 10));
    }
}

/// Re-verifies a victim chosen earlier without holding `textures()` and
/// `SHADER_HEAPS` simultaneously: still in `textures()`, still idle, same host
/// copy with `Arc::strong_count == 1`, then (after dropping `textures()`) all
/// recorded slots still live, matching identity, and evictable.
#[cfg(windows)]
fn slot_still_victim(victim: &SlotVictim, job: &SlotJob) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let same = {
        let all = textures();
        all.contains(&victim.at) && {
            // SAFETY: in the table, which is held.
            let r = unsafe { &*(victim.at as *const Resource) };
            let stamp = r.host.used.load(Relaxed);
            stamp != 0
                && crate::host::long_ago(stamp, job.evict_idle_ms, job.frames)
                && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|(host, _)| {
                    std::sync::Arc::strong_count(host) == 1
                        && windows::core::Interface::as_raw(&host.texture) as usize == victim.raw
                })
        }
    };
    // Descriptor heaps checked AFTER releasing `textures()`.
    same && crate::descriptor::slots_still_evictable(victim.raw, &victim.slots, crate::frame::current(), job.cutoff)
}

/// Cycle-free victim application: never holds `textures()` across descriptor
/// operations, uses non-blocking identity-checked slot eviction, drops
/// `ViewRefs` outside all locks, and retires evicted `HostTexture`s outside
/// `textures()` and `r.host.made`.
#[cfg(windows)]
fn slot_apply(victims: Vec<SlotVictim>, job: &SlotJob, recheck: bool, count_aside: bool) -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let &SlotJob { evict_idle_ms, frames, .. } = job;
    let (mut n, mut bytes) = (0u64, 0u64);
    for victim in victims {
        crate::host::sweeper::slice("the slot eviction's evicting");
        if recheck && !slot_still_victim(&victim, job) {
            if count_aside {
                SLOT_ASIDE[4].fetch_add(1, Relaxed);
            }
            continue;
        }
        let SlotVictim { at, raw, slots } = victim;
        // `textures()` is NOT held here; `view_refs` drops after `evict_slots_checked`
        // has released `SHADER_HEAPS` and `HostHeap::made`.
        let mut view_refs = Vec::new();
        let (reset, changed) = crate::descriptor::evict_slots_checked(at, raw, &slots, &mut view_refs);
        drop(view_refs);
        SLOT_EVICT[2].fetch_add(reset, Relaxed);
        let outcome = {
            let all = textures();
            if all.contains(&at) {
                // SAFETY: in the table, which is held.
                let r = unsafe { &*(at as *const Resource) };
                let gone = {
                    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
                    let idle = !changed
                        && made.as_ref().is_some_and(|(host, _)| {
                            crate::host::long_ago(r.host.used.load(Relaxed), evict_idle_ms, frames)
                                && std::sync::Arc::strong_count(host) == 1
                                && windows::core::Interface::as_raw(&host.texture) as usize == raw
                        });
                    if idle {
                        crate::texture::unstage(at as This);
                        r.host.wanted.store(u32::MAX, Relaxed);
                        r.host.used.store(0, Relaxed);
                        r.host.slot_evicted.store(crate::host::moment().max(1), Relaxed);
                        r.host.gone.store(true, Relaxed);
                        clear_castable_source(&r.host);
                        made.take()
                    } else {
                        None
                    }
                };
                Some(gone)
            } else {
                None
            }
        };
        match outcome {
            Some(Some((host, _))) => {
                KINDS[2].fetch_add(1, Relaxed);
                KINDS[3].fetch_add(host.bytes, Relaxed);
                SLOT_EVICT[0].fetch_add(1, Relaxed);
                SLOT_EVICT[1].fetch_add(host.bytes, Relaxed);
                n += 1;
                bytes += host.bytes;
                if count_aside {
                    SLOT_ASIDE[3].fetch_add(1, Relaxed);
                }
                crate::host::retire(host);
            }
            Some(None) => {
                // Used, busy, or changed meanwhile: restore any reset slots
                // before the next submission.
                SLOT_EVICT[6].fetch_add(1, Relaxed);
                crate::descriptor::texture_made(at);
            }
            None => {}
        }
    }
    (n, bytes)
}

/// `VICTORY_SLOT_EVICT_ON_FULL=1` (off by default): emergency long-session safety
/// valve when `VICTORY_SLOT_EVICT=0` is set. Does zero work while `room()` is true
/// or regular `let_go_idle` frees copies; only when the texture queue is actually
/// full (`!room(memory)`) and `let_go_idle` freed 0 copies (deadlocked by idle
/// textures still pinned by old bindless descriptor slots) does it trigger one
/// cycle-free off-thread/split-lock eviction pass to break starvation.
#[cfg(windows)]
fn slot_evict_on_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SLOT_EVICT_ON_FULL"))
}

/// Pure policy decision for [`slot_evict_on_full`]: returns bytes to reclaim
/// (capped at `cap`), or `0` when disabled, when `room()` still holds, or when
/// regular `let_go_idle` already freed idle textures.
#[cfg(any(windows, test))]
fn emergency_evict_need(
    on_full: bool,
    room_available: bool,
    regular_went: u64,
    budget: u64,
    used: u64,
    room_eff: u64,
    cap: u64,
) -> u64 {
    if !on_full || room_available || regular_went > 0 || budget == 0 {
        return 0;
    }
    let target = room_eff.saturating_sub(budget / 100 * 6);
    used.saturating_sub(target).min(cap)
}

#[cfg(windows)]
fn slot_evict(video: Option<[u64; 4]>, idle_ms: u64, frames: u64, regular_went: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let settings = slot_evict_settings();
    let on_full = settings.is_none() && slot_evict_on_full();
    let Some([budget, used, ..]) = video else {
        return;
    };
    if settings.is_none() && !on_full {
        return;
    }
    static RING: std::sync::Mutex<std::collections::VecDeque<(u64, u64)>> =
        std::sync::Mutex::new(std::collections::VecDeque::new());
    let now_ms = crate::host::now_ms();
    let frame = crate::frame::current();
    let kept_mode = slot_evict_kept();
    let aside_mode = slot_evict_aside();
    let on_sweeper = crate::host::sweeper::here();
    let evict_idle_ms = if kept_mode || aside_mode || on_sweeper || on_full { idle_ms.min(115_000) } else { idle_ms };
    let cutoff = {
        let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
        // (At most a point a second: the sweep runs at every submission.)
        if ring.back().is_none_or(|&(_, ms)| now_ms >= ms + 1000) {
            ring.push_back((frame, now_ms));
        }
        while ring.len() > 120 {
            ring.pop_front();
        }
        frame_at(&ring, now_ms.saturating_sub(evict_idle_ms))
    };
    static EVICTING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let need = if let Some((high, low, cap)) = settings {
        let (high, low, used) = if kept_mode {
            // Counted as `room()` counts it (`VICTORY_SLOT_EVICT_KEPT=1`, 055615fb3):
            // includes buffer-copy and render-target reserves and face headroom.
            let room_eff = room_line(budget).saturating_sub(face_headroom_bytes());
            let line_pct = (room_eff * 100 / budget.max(1)).clamp(50, 97);
            let high = high.min(line_pct);
            let low = low.min(high.saturating_sub(6).max(40));
            (high, low, queue_use(used))
        } else {
            let line_pct = (room_line(budget) * 100 / budget.max(1)).clamp(50, 97);
            let high = high.min(line_pct);
            let low = low.min(high.saturating_sub(5).max(40));
            (high, low, used.saturating_sub(crate::pool::texture_room()))
        };
        let (on, need) = slot_plan(EVICTING.load(Relaxed), budget, used, high, low, cap);
        EVICTING.store(on, Relaxed);
        SLOT_STATE[0].store(u64::from(on), Relaxed);
        need
    } else {
        // Emergency long-session safety valve (`VICTORY_SLOT_EVICT_ON_FULL=1`):
        // strictly cycle-free off-thread/split-lock path only, zero work while room() holds.
        if !(aside_mode || on_sweeper) {
            return;
        }
        let room_eff = room_line(budget).saturating_sub(face_headroom_bytes());
        let need = emergency_evict_need(
            true,
            room(video),
            regular_went,
            budget,
            queue_use(used),
            room_eff,
            256 << 20,
        );
        SLOT_STATE[0].store(u64::from(need > 0), Relaxed);
        need
    };
    if need == 0 {
        return;
    }
    // Not yet a frame `evict_idle_ms` back: nothing is known idle by its slots.
    let Some(cutoff) = cutoff else {
        return;
    };
    if aside_mode || on_sweeper {
        let job = SlotJob { need, evict_idle_ms, frames, frame, cutoff, protect_ms: PROTECT_MS };
        if !on_sweeper {
            slot_look_aside(job);
            return;
        }
        // On the sweep's own thread (`VICTORY_SWEEP_OFF_THREAD=1`): scan
        // `textures()` in `SLOT_LOOK_PART` chunks with yields between chunks,
        // then apply directly using the cycle-free `slot_apply`.
        let mut look = SlotLook::default();
        let mut from = 0usize;
        loop {
            let all = textures();
            let held = std::time::Instant::now();
            let (part, next) = table_part(&all, from, SLOT_LOOK_PART);
            for &at in &part {
                slot_look(at, &job, &mut look);
            }
            drop(all);
            crate::host::sweeper::held(crate::host::sweeper::Held::SlotLook, held);
            crate::host::sweeper::slice("the slot eviction's look at the textures");
            match next {
                Some(next) => from = next,
                None => break,
            }
        }
        let victims = slot_choose(look, &job);
        let (n, bytes) = slot_apply(victims, &job, true, false);
        if n > 0 {
            crate::host::trail(|| format!("sweep: {n} host copies let go with their slots under pressure ({} KiB)", bytes >> 10));
        }
        return;
    }
    // Legacy `stable-v2.0.2` inline path (when both `VICTORY_SLOT_EVICT_ASIDE`
    // and `VICTORY_SWEEP_OFF_THREAD` are unset).
    // Held to the end: a texture leaves the table before it is freed, under
    // this lock (`Drop for Resource`).
    let mut view_refs = Vec::new();
    let all = textures();
    let mut copies = Vec::new();
    let mut raws = std::collections::HashMap::new();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        if !fills(&r.desc) || crate::texture::host_wrote(at) {
            continue;
        }
        let back = r.host.slot_returned.load(Relaxed);
        if back != 0 && !crate::host::long_ago(back, PROTECT_MS, 0) {
            continue;
        }
        let stamp = r.host.used.load(Relaxed);
        if stamp == 0 || !crate::host::long_ago(stamp, idle_ms, frames) {
            continue;
        }
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((host, _)) = made.as_ref()
            && std::sync::Arc::strong_count(host) == 1
        {
            copies.push((at, stamp & 0xffff_ffff, host.bytes));
            raws.insert(windows::core::Interface::as_raw(&host.texture) as usize, at);
        }
    }
    if copies.is_empty() {
        return;
    }
    let (slots, kept, blocked, cold) = crate::descriptor::evictable_slots(&raws, frame, cutoff);
    SLOT_STATE[3].store(raws.len() as u64, Relaxed);
    SLOT_STATE[2].store(blocked, Relaxed);
    SLOT_STATE[1].store(kept, Relaxed);
    {
        let cold: std::collections::HashSet<usize> = cold.into_iter().collect();
        let bytes: u64 = copies.iter().filter(|c| cold.contains(&c.0)).map(|c| c.2).sum();
        crate::sampled::COLD[0].store(blocked, Relaxed);
        crate::sampled::COLD[1].store(cold.len() as u64, Relaxed);
        crate::sampled::COLD[2].store(bytes, Relaxed);
    }
    copies.retain(|&(at, ..)| slots.contains_key(&at));
    let (mut n, mut bytes) = (0u64, 0u64);
    for at in oldest_covering(copies, need) {
        // SAFETY: as above (the table is held).
        let r = unsafe { &*(at as *const Resource) };
        // (With `VICTORY_SLOT_EVICT_TRY=1` a slot another thread was making is
        // not waited for, as this holds the table: the texture is in use then,
        // and stays.)
        // The host copy the census found: with TRY a slot is reset only if
        // it still shows this very texture under its lock.
        // (Without TRY nothing is read here: the stable path.)
        let expected = crate::descriptor::slot_evict_try()
            .then(|| {
                r.host
                    .made
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .map(|(host, _)| windows::core::Interface::as_raw(&host.texture) as usize)
            })
            .flatten();
        let (reset, busy) = crate::descriptor::evict_slots(at, expected, &slots[&at], &mut view_refs);
        SLOT_EVICT[2].fetch_add(reset, Relaxed);
        let gone = {
            let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            let idle = !busy && made.as_ref().is_some_and(|(host, _)| {
                crate::host::long_ago(r.host.used.load(Relaxed), idle_ms, frames) && std::sync::Arc::strong_count(host) == 1
            });
            if idle {
                // As the sweep lets a copy go (`let_go_idle`).
                crate::texture::unstage(at as This);
                r.host.wanted.store(u32::MAX, Relaxed);
                r.host.used.store(0, Relaxed);
                r.host.slot_evicted.store(crate::host::moment().max(1), Relaxed);
                clear_castable_source(&r.host);
                made.take()
            } else {
                None
            }
        };
        match gone {
            Some((host, _)) => {
                r.host.gone.store(true, Relaxed);
                KINDS[2].fetch_add(1, Relaxed);
                KINDS[3].fetch_add(host.bytes, Relaxed);
                SLOT_EVICT[0].fetch_add(1, Relaxed);
                SLOT_EVICT[1].fetch_add(host.bytes, Relaxed);
                n += 1;
                bytes += host.bytes;
                crate::host::retire(host);
            }
            None => {
                // Used meanwhile: its slots are made again before the next
                // submission.
                SLOT_EVICT[6].fetch_add(1, Relaxed);
                crate::descriptor::texture_made(at);
            }
        }
    }
    drop(all);
    if n > 0 {
        crate::host::trail(|| format!("sweep: {n} host copies let go with their slots under pressure ({} KiB)", bytes >> 10));
    }
}

/// Since the start: looks of [`let_go_idle`], their microseconds, and the
/// longest one's.
#[cfg(windows)]
pub(crate) static SWEPT_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// Host copies the sweep let go because the PC's memory was tight, and their
/// bytes, since the start.
#[cfg(windows)]
static HOST_PRESSURE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[cfg(windows)]
pub(crate) fn host_pressure_reclaimed() -> [u64; 2] {
    [
        HOST_PRESSURE[0].load(std::sync::atomic::Ordering::Relaxed),
        HOST_PRESSURE[1].load(std::sync::atomic::Ordering::Relaxed),
    ]
}


/// For the memory line: the host copies the sweep never lets go
/// ([`let_go_idle`] takes only copies of textures the title fills that the
/// host never copied into), by what would say they are dead weight. A
/// count and the bytes (twins included) of: the copies the host renders to
/// or writes; of them, those whose title memory is not mapped now (its
/// first page); those nothing has used for 30 seconds and 60 frames and
/// that no list and no slot holds; those that are both; the copies of
/// textures the title fills that the host copied into; and, of the first,
/// the placed ones, those whose title memory the title made a newer target
/// at since ([`superseded`]), and those whose title memory is not mapped now,
/// placed or not. Render-target copies grew from 2,319 MB at the world's
/// first frame to 3,075 MB 150 s later in run 197 and never shrank, while
/// 26,517 copies of filled textures were let go to stay under the card's
/// line; on an 8 GB card they grew by 1.4 GB over a session (#791).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn targets_census() -> [u64; 16] {
    use std::sync::atomic::Ordering::Relaxed;
    let mut c = [0u64; 16];
    // The newest target at each address, copied before the textures' lock is
    // taken, so that the two are never held together.
    let newest = TARGETS_AT.read().unwrap_or_else(|e| e.into_inner()).clone();
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, twin)) = made.as_ref() else {
            continue;
        };
        let copied_into = host.filled && crate::texture::host_wrote(at);
        if host.filled && !copied_into {
            continue;
        }
        let bytes = host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
        let mut add = |i: usize| {
            c[i] += 1;
            c[i + 1] += bytes;
        };
        if copied_into {
            add(8);
            continue;
        }
        add(0);
        let placed = r.host.placed.load(Relaxed);
        // Its first page: what is there of a texture starts there.
        let unmapped = placed && !crate::texture::committed(r.data().cast_const(), 1);
        let idle = crate::host::long_ago(r.host.used.load(Relaxed), 30_000, 60)
            && std::sync::Arc::strong_count(host) == 1
            && crate::host::references(&host.texture) == 1;
        if unmapped {
            add(2);
        }
        if idle {
            add(4);
        }
        if unmapped && idle {
            add(6);
        }
        if placed {
            add(10);
        }
        if superseded(&newest, at, r.data() as u64) {
            add(12);
        }
        if !crate::texture::committed(r.data().cast_const(), 1) {
            add(14);
        }
    }
    c
}

/// Whether the target `at`, whose title memory is at `address`, is no longer
/// the newest target there: the title made another at the same memory after
/// it ([`TARGETS_AT`], `newest`, holds the newest at each address). Its host
/// copy then holds what the title no longer draws to there.
#[cfg(windows)]
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn superseded(newest: &std::collections::BTreeMap<u64, usize>, at: usize, address: u64) -> bool {
    newest.get(&address).is_some_and(|&n| n != at)
}

/// `VICTORY_TEXTURE_SUPERSEDED=1` (off unless set):
/// placed textures are kept by address and description
/// ([`PLACED_TEXTURES`]), and when the title reused an address for a texture
/// of another description the older one's host copy stayed. Its memory is
/// mapped (the new texture lives there), so the sweep under the PC's memory
/// pressure passed it by, and only the card's rule let it go, after up to
/// ten minutes. With the switch such a copy is superseded and goes once
/// nothing holds it ([`let_go_superseded`]), with per-address sticky
/// ping-pong protection and per-tick batch pacing so freeing never hitches.
/// Port of CodeFloe PR #329 (`02e7d72` / Darner `5c0f390`, infamous20x, GPL-3.0-or-later).
#[cfg(windows)]
pub(crate) fn superseded_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_TEXTURE_SUPERSEDED"))
}

/// A superseded copy goes once nothing asked for it this long (and for
/// [`SUPERSEDED_IDLE_FRAMES`] frames). Raised from 2 s to 6 s to stop
/// steady-state eviction/remake thrashing of periodic aliased textures.
const SUPERSEDED_IDLE_GONE_MS: u64 = 6_000;
const SUPERSEDED_IDLE_FRAMES: u64 = 16;

/// Same-frame multi-thread race guard: `host::moment()` has 100 ms + frame-counter
/// granularity, so `long_ago(marked_at, 0, 1)` returns `false` on the same frame
/// (ignoring concurrent list-worker races) and `true` as soon as the next frame starts.
const SUPERSEDED_RACE_MS: u64 = 0;

/// A superseded copy let go and made again this soon was let go too soon.
const SUPERSEDED_BACK_MS: u64 = 10_000;

/// Per-sweep pacing caps so freeing superseded copies never stalls a frame
/// or holds [`TEXTURES`] for long.
const SUPERSEDED_BATCH_MAX: usize = 32;
const SUPERSEDED_BATCH_BYTES: u64 = 32 << 20;
const SUPERSEDED_BATCH_BUDGET_US: u64 = 2_000;
const SUPERSEDED_SCAN_MAX: usize = 512;

/// Placed textures marked superseded that [`let_go_superseded`] is to inspect
/// in FIFO order; deduplicated in O(1) via `Hosted::superseded_queued`.
#[cfg(windows)]
static SUPERSEDED_DUE: std::sync::Mutex<std::collections::VecDeque<usize>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

/// Placed texture addresses where shapes flipped back after a frame or were
/// recreated after superseded eviction: sticky/hot, never evicted as superseded.
/// Pure leaf lock (never nests any other mutex).
#[cfg(windows)]
static SUPERSEDED_STICKY: std::sync::Mutex<std::collections::BTreeSet<u64>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Number of sticky addresses currently recorded in [`SUPERSEDED_STICKY`].
#[cfg(windows)]
static SUPERSEDED_STICKY_COUNT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Since the start: placed textures marked superseded, host copies let go as
/// superseded, their bytes, of those made again within [`SUPERSEDED_BACK_MS`],
/// and made again at all.
pub(crate) static PLACED_SUPERSEDED: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Superseded copies left waiting in [`SUPERSEDED_DUE`] after the last look.
static SUPERSEDED_WAITING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(windows)]
fn mark_superseded_sticky(address: u64) -> bool {
    let mut set = SUPERSEDED_STICKY.lock().unwrap_or_else(|e| e.into_inner());
    if set.insert(address) {
        SUPERSEDED_STICKY_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    } else {
        false
    }
}

#[cfg(windows)]
fn is_superseded_sticky(address: u64) -> bool {
    SUPERSEDED_STICKY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&address)
}

/// Whether two placed textures' descriptions (as words) are of another
/// shape: width (words 4 and 5), height (6) or layers (the low half of 7).
/// Two of one shape at one address are taken as views of one texture (the
/// same blocks in another format, fewer levels), not as one in the other's
/// place.
fn other_shape(a: &[u32; 14], b: &[u32; 14]) -> bool {
    (a[4], a[5], a[6], a[7] & 0xFFFF) != (b[4], b[5], b[6], b[7] & 0xFFFF)
}

/// What [`let_go_superseded`] does with a texture it was told of, before its
/// lock: look at its copy now, leave it for a later look, or let it out of
/// the list (its own again, sticky, no copy, or contents the host wrote).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SupersededLook {
    Now,
    Later,
    Out,
}

/// [`SupersededLook`] by the texture's state: whether it is still superseded,
/// whether its address is sticky/hot, when it was last asked for (`used`, 0:
/// no copy), whether the title fills it and the host never wrote it, and
/// whether `used` lies [`SUPERSEDED_IDLE_GONE_MS`] back.
fn superseded_look(
    superseded: bool,
    sticky: bool,
    used: u64,
    fills: bool,
    host_wrote: bool,
    idle: bool,
) -> SupersededLook {
    if !superseded || sticky || used == 0 || !fills || host_wrote {
        SupersededLook::Out
    } else if idle {
        SupersededLook::Now
    } else {
        SupersededLook::Later
    }
}

/// Whether a single [`let_go_superseded`] tick may still inspect and evict
/// another superseded copy within its per-tick count, byte, and time budgets.
fn superseded_batch_allows(evicted: usize, evicted_bytes: u64, elapsed_us: u64) -> bool {
    evicted < SUPERSEDED_BATCH_MAX
        && evicted_bytes < SUPERSEDED_BATCH_BYTES
        && elapsed_us < SUPERSEDED_BATCH_BUDGET_US
}

/// Collects placed textures at `address` of another shape than `desc`
/// ([`other_shape`]) under [`PLACED_TEXTURES`]' lock (`map`), without nesting
/// any other lock. If any texture at `address` is already marked sticky,
/// marks `current` sticky too and returns empty.
#[cfg(windows)]
fn collect_superseded_candidates(
    map: &std::collections::BTreeMap<(u64, [u32; 14]), usize>,
    address: u64,
    desc: &[u32; 14],
    current: usize,
) -> Vec<usize> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut candidates = Vec::new();
    for (&(_, k), &r) in map.range((address, [0; 14])..=(address, [u32::MAX; 14])) {
        let rh = &resource(r as This).host;
        if rh.superseded_sticky.load(Relaxed) {
            resource(current as This).host.superseded_sticky.store(true, Relaxed);
            return Vec::new();
        }
        if r != current && other_shape(&k, desc) && !rh.superseded.load(Relaxed) {
            candidates.push(r);
        }
    }
    candidates
}

/// Marks `candidates` superseded and pushes them onto [`SUPERSEDED_DUE`]
/// outside [`PLACED_TEXTURES`], skipping sticky addresses.
#[cfg(windows)]
fn enqueue_superseded(address: u64, current: This, candidates: &[usize]) {
    use std::sync::atomic::Ordering::{Relaxed, SeqCst};
    if SUPERSEDED_STICKY_COUNT.load(Relaxed) > 0 && is_superseded_sticky(address) {
        resource(current).host.superseded_sticky.store(true, Relaxed);
        return;
    }
    let now = crate::host::moment().max(1);
    let mut newly_marked = 0u64;
    let mut to_queue = Vec::with_capacity(candidates.len());
    for &at in candidates {
        let rh = &resource(at as This).host;
        if rh.superseded_sticky.load(Relaxed) {
            continue;
        }
        rh.superseded_marked.store(now, Relaxed);
        if !rh.superseded.swap(true, SeqCst) {
            newly_marked += 1;
        }
        if !rh.superseded_queued.swap(true, SeqCst) {
            to_queue.push(at);
        }
    }
    if newly_marked > 0 {
        PLACED_SUPERSEDED[0].fetch_add(newly_marked, Relaxed);
    }
    if !to_queue.is_empty() {
        SUPERSEDED_DUE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(to_queue);
    }
}

/// Refreshes `used` and marks sticky if a superseded texture is actively
/// reused after a frame on the `VICTORY_TEXPAR_MT` fast path.
/// Never acquires [`PLACED_TEXTURES`] and performs no atomic write on the
/// non-superseded fast path. No-op unless `VICTORY_TEXTURE_SUPERSEDED=1`.
#[cfg(windows)]
pub(crate) fn note_used_if_superseded(this: This) {
    use std::sync::atomic::Ordering::Relaxed;
    if !superseded_on() || this.is_null() {
        return;
    }
    let r = resource(this);
    let now = crate::host::moment();
    if r.host.used.load(Relaxed) != now {
        r.host.used.store(now, Relaxed);
    }
    // Read-only load on the 99.99% non-superseded path avoids cross-core
    // cache-line write traffic across parallel list workers.
    if r.host.superseded.load(Relaxed) {
        let marked_at = r.host.superseded_marked.load(Relaxed);
        if crate::host::long_ago(marked_at, SUPERSEDED_RACE_MS, 1)
            && r.host.superseded.swap(false, Relaxed)
        {
            r.host.superseded_sticky.store(true, Relaxed);
            mark_superseded_sticky(r.data() as u64);
        }
    }
}

/// Per-sweep eviction count cap for [`let_go_idle`], keeping WDDM VidMm
/// teardowns bounded even under `vram_tight_pressure` or `critical_commit()`.
#[cfg(any(windows, test))]
fn idle_evict_cap(vram_tight: bool, critical_commit: bool) -> usize {
    if vram_tight {
        32
    } else if critical_commit {
        48
    } else {
        64
    }
}

/// Paced reclamation of superseded placed textures' host copies, bounded per
/// sweep tick by [`SUPERSEDED_BATCH_MAX`], [`SUPERSEDED_BATCH_BYTES`], and
/// [`SUPERSEDED_BATCH_BUDGET_US`]. Acquires `TEXTURES` only briefly to snapshot
/// `Held` refs for the batch, then releases `TEXTURES` before checking
/// `host_wrote`, locking `r.host.made`, calling `texture::unstage`, or
/// retiring host copies.
#[cfg(windows)]
fn let_go_superseded(
    retired: &mut Vec<std::sync::Arc<HostTexture>>,
) -> (u64, u64) {
    use std::sync::atomic::Ordering::{Relaxed, SeqCst};
    let mut batch: Vec<usize> = {
        let mut q = SUPERSEDED_DUE.lock().unwrap_or_else(|e| e.into_inner());
        let take = q.len().min(SUPERSEDED_SCAN_MAX);
        if take == 0 {
            SUPERSEDED_WAITING.store(0, Relaxed);
            return (0, 0);
        }
        q.drain(..take).collect()
    };
    // Snapshot `Held` refs under a brief `TEXTURES` lock, then drop `TEXTURES`
    // BEFORE touching `HOST_WRITTEN`, `r.host.made`, `STAGING`, or `retire`.
    let mut held_batch: Vec<(usize, Held)> = Vec::with_capacity(batch.len());
    {
        let all = textures();
        let held_t = std::time::Instant::now();
        for &at in &batch {
            if all.contains(&at)
                && let Some(held) = Held::try_hold(at as This)
            {
                held_batch.push((at, held));
            }
        }
        drop(all);
        crate::host::sweeper::held(crate::host::sweeper::Held::TexturesLook, held_t);
    }
    batch.clear();
    let began = std::time::Instant::now();
    let (mut went, mut bytes) = (0u64, 0u64);
    let mut later = Vec::new();
    let mut idx = 0usize;
    while idx < held_batch.len() {
        let elapsed_us = began.elapsed().as_micros() as u64;
        if !superseded_batch_allows(went as usize, bytes, elapsed_us) {
            break;
        }
        let at = held_batch[idx].0;
        idx += 1;
        // SAFETY: `held_batch[idx - 1].1` (`Held`) owns an atomic COM ref.
        let r = unsafe { &*(at as *const Resource) };
        let mut sticky = r.host.superseded_sticky.load(Relaxed);
        if !sticky
            && SUPERSEDED_STICKY_COUNT.load(Relaxed) > 0
            && is_superseded_sticky(r.data() as u64)
        {
            r.host.superseded_sticky.store(true, Relaxed);
            r.host.superseded.store(false, Relaxed);
            sticky = true;
        }
        let used = r.host.used.load(Relaxed);
        match superseded_look(
            r.host.superseded.load(Relaxed),
            sticky,
            used,
            fills(&r.desc),
            crate::texture::host_wrote(at),
            crate::host::long_ago(used, SUPERSEDED_IDLE_GONE_MS, SUPERSEDED_IDLE_FRAMES),
        ) {
            SupersededLook::Out => {
                r.host.superseded_queued.store(false, SeqCst);
                if r.host.superseded.load(SeqCst)
                    && !r.host.superseded_sticky.load(Relaxed)
                    && !r.host.superseded_queued.swap(true, SeqCst)
                {
                    later.push(at);
                }
                continue;
            }
            SupersededLook::Later => {
                later.push(at);
                continue;
            }
            SupersededLook::Now => {}
        }
        let (gone, still_waiting) = {
            let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            let still_eligible =
                !r.host.superseded_sticky.load(Relaxed) && r.host.superseded.load(Relaxed);
            let free = still_eligible
                && made.as_ref().is_some_and(|(host, _)| {
                    crate::host::long_ago(
                        r.host.used.load(Relaxed),
                        SUPERSEDED_IDLE_GONE_MS,
                        SUPERSEDED_IDLE_FRAMES,
                    ) && std::sync::Arc::strong_count(host) == 1
                        && crate::host::references(&host.texture) == 1
                });
            if free {
                // As in `let_go_idle`: the staging state goes with it, and
                // the looks pass it by until a use makes it again.
                crate::texture::unstage(at as This);
                r.host.wanted.store(u32::MAX, Relaxed);
                r.host.used.store(0, Relaxed);
                r.host.pin_recheck_ms.store(0, Relaxed);
                r.host.superseded.store(false, Relaxed);
                clear_castable_source(&r.host);
                (made.take(), false)
            } else {
                (None, still_eligible && made.is_some())
            }
        };
        let Some((host, _)) = gone else {
            if still_waiting {
                later.push(at);
            } else {
                r.host.superseded_queued.store(false, SeqCst);
                if r.host.superseded.load(SeqCst)
                    && !r.host.superseded_sticky.load(Relaxed)
                    && !r.host.superseded_queued.swap(true, SeqCst)
                {
                    later.push(at);
                }
            }
            continue;
        };
        r.host.superseded_queued.store(false, SeqCst);
        if crate::shadow::stream_bound() && crate::shadow::vehicle_stream_safe() {
            crate::texture::live_remove_evicted(at, false);
        }
        r.host.gone.store(true, Relaxed);
        r.host.superseded_gone.store(crate::host::moment().max(1), Relaxed);
        KINDS[2].fetch_add(1, Relaxed);
        KINDS[3].fetch_add(host.bytes, Relaxed);
        PLACED_SUPERSEDED[1].fetch_add(1, Relaxed);
        PLACED_SUPERSEDED[2].fetch_add(host.bytes, Relaxed);
        went += 1;
        bytes += host.bytes;
        retired.push(host);
    }
    let leftover: Vec<usize> = held_batch[idx..].iter().map(|&(at, _)| at).collect();
    // Drop all `Held` refs OUTSIDE `TEXTURES` and `SUPERSEDED_DUE`.
    drop(held_batch);
    let mut q = SUPERSEDED_DUE.lock().unwrap_or_else(|e| e.into_inner());
    for at in leftover.into_iter().rev() {
        q.push_front(at);
    }
    q.extend(later);
    SUPERSEDED_WAITING.store(q.len() as u64, Relaxed);
    (went, bytes)
}

/// The superseded copies' line for the log: `None` with the switch off.
#[cfg(windows)]
pub(crate) fn superseded_line() -> Option<String> {
    use std::sync::atomic::Ordering::Relaxed;
    if !superseded_on() {
        return None;
    }
    let [marked, gone, bytes, back_soon, back] = PLACED_SUPERSEDED.each_ref().map(|n| n.load(Relaxed));
    Some(format!(
        "placed textures superseded at their address by a texture of another shape (VICTORY_TEXTURE_SUPERSEDED), since the \
         start: {marked} marked, {gone} host copies let go ({} MB), {back_soon} of them made again within {} s ({back} in all), \
         {} sticky addresses; {} superseded copies waiting now (a list or a slot holds them, or they were used within {} s)",
        bytes >> 20,
        SUPERSEDED_BACK_MS / 1000,
        SUPERSEDED_STICKY_COUNT.load(Relaxed),
        SUPERSEDED_WAITING.load(Relaxed),
        SUPERSEDED_IDLE_GONE_MS / 1000,
    ))
}

/// For the memory line: title textures with a host copy the host renders
/// to or writes and those copies' bytes (twins included); title textures
/// without a host copy and the bytes of title memory they are; host copies
/// of textures the title fills and their bytes; of all title textures,
/// the placed ones with a host copy; the bytes of the twins alone (the
/// layer's own: the console has no second texture for a depth texture
/// shaders write); and, of the host copies of placed textures the title
/// fills, the bytes of those whose title memory is not mapped any more and
/// of those a descriptor slot still shows (the card holds a texture the
/// title has given up for as long as a slot shows it). The last two are
/// estimates from every 16th such texture: asking Windows about the memory
/// of all 16,000 takes too long.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn census() -> [u64; 10] {
    const EVERY: u64 = 16;
    let mut count = [0u64; 10];
    let mut placed_filled = 0u64;
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        match made.as_ref() {
            Some((host, twin)) => {
                let kind = if host.filled { 4 } else { 0 };
                count[kind] += 1;
                count[kind + 1] += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                let placed = r.host.placed.load(std::sync::atomic::Ordering::Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += host.bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host.bytes * EVERY;
                        }
                    }
                }
            }
            None => {
                count[2] += 1;
                count[3] += footprint(&r.desc).map_or(0, |f| f.size);
            }
        }
    }
    count
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
#[cfg(windows)]
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for `texture`.
#[cfg(windows)]
fn host_bytes(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: plain queries on a live resource and device.
    unsafe {
        let desc = texture.GetDesc();
        host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes
    }
}

#[cfg(windows)]
impl HostTexture {
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    fn new(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, state: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = host_bytes(&texture);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes,
            filled: false,
            tiled: None,
            base: 0,
            pressure_copy: std::sync::atomic::AtomicBool::new(false),
            serial: SERIAL.fetch_add(1, Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            flags,
            castable_r9g9b9e5: false,
        }
    }

    /// A texture made without memory of its own (`crate::tiles`): counted
    /// as a host texture of no bytes.
    fn new_tiled(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        tiled: crate::tiles::Tiled,
    ) -> HostTexture {
        HOST_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes: 0,
            filled: false,
            tiled: Some(tiled),
            base: 0,
            pressure_copy: std::sync::atomic::AtomicBool::new(false),
            serial: SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            flags,
            castable_r9g9b9e5: false,
        }
    }
}

#[cfg(windows)]
impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if self.filled {
            KINDS[0].fetch_sub(1, Relaxed);
            KINDS[1].fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64
}

/// Moves the host texture to `wanted` (a host texture state); the host
/// resource and the state it leaves, if that is a change.
#[cfg(windows)]
pub(crate) fn host_transition(this: This, wanted: u32) -> Option<(*mut c_void, u32)> {
    use windows::core::Interface;
    let (host, _) = hosted(this, true)?;
    let before = host
        .state
        .swap(wanted, std::sync::atomic::Ordering::Relaxed);
    (before != wanted).then(|| (host.texture.as_raw(), before))
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
#[cfg(windows)]
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    host_resource_for_upload(this).ok().flatten()
}

/// As `host_resource`, preserving temporary memory failure for a queued upload.
#[cfg(windows)]
pub(crate) fn host_resource_for_upload<'a>(
    this: This,
) -> Result<Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource>, TextureDeferred> {
    if this.is_null() {
        return Ok(None);
    }
    let Some((host, _)) = hosted_with(this, true, |d, s, c, res| {
        let full = d.mip_levels == resource(this).desc.mip_levels && fully_written_for(this);
        try_host_texture_with(d, s, c, res, full)
    })? else {
        return Ok(None);
    };
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that), or until
    // `let_go_idle` takes it: only from a texture the title fills, that no
    // list and no slot holds and that nothing asked for in seconds (the
    // asking just made is noted under the same lock).
    Ok(Some(unsafe { &*std::ptr::from_ref(&host.texture) }))
}

/// Whether `this` is a valid title resource created by this runtime.
#[cfg(windows)]
pub(crate) fn is_resource(this: This) -> bool {
    let mut table = [0; size_of::<usize>()];
    crate::host::read_into(this.cast(), &mut table)
        && usize::from_ne_bytes(table) == RESOURCE_FUNCTIONS.0.as_ptr() as usize
}

/// A title texture's host copy, shared, for a list to hold.
#[cfg(windows)]
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.0)
}

/// A title texture's host copy if it is made; not made here.
#[cfg(windows)]
pub(crate) fn made_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}


/// The description of the host texture made for the title's `desc`
/// ([`host_texture_as`]): no layout or alignment of the console's, the PC's
/// flags and formats. `count`: counts a depth target that was also
/// unordered-access ([`DEPTH_UNORDERED`]), as the making of one does.
#[cfg(windows)]
fn host_desc(desc: &ResourceDesc, count: bool) -> ResourceDesc {
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        if count && d.flags & UNORDERED != 0 {
            DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    d
}

/// Return the budget and margin answers from the same placement and pool
/// sample. Keep the title-byte gate when it reaches farther. Host rounding
/// or a lower live mip can make the allocation larger than the title estimate.
#[cfg(windows)]
pub(crate) fn first_upload_pool_answer(
    desc: &[u32; 14], address: u64, wanted: u32, reserve: u64, budget: u64, used: u64, check_margin: bool,
) -> (Option<(u64, u64)>, Option<u64>) {
    let margin = if check_margin { first_upload_margin().unwrap_or(0) } else { 0 };
    let near = |limit, host_len| crate::pool::first_upload_near_budget(limit, used, reserve.max(host_len));
    let limit = budget.saturating_sub(margin);
    // The whole chain bounds any held subset. When even that cached size is
    // far enough below both lines, avoid looking through live views.
    if wanted > 0 && !near(limit, 0)
        && first_upload_place(desc, address, 0).is_some_and(|(whole, _, _)| !near(limit, whole))
    {
        return (None, None);
    }
    let Some((len, align, pooled)) = first_upload_place(desc, address, wanted) else { return (None, None) };
    if !near(limit, len) {
        return (None, None);
    }
    let fit = crate::pool::first_upload_fit(len, align, pooled);
    (near(budget, len).then_some(fit), Some(fit.0))
}

/// With the small textures apart (`VICTORY_POOL_SMALL_APART=1`): where a
/// first upload of the placed title texture `desc` (its resource
/// description's 14 words) is cut, as [`host_texture_as`] and
/// `crate::pool::texture` would cut it: its host bytes and alignment, and
/// whether it is cut from a block at all (`false`: an allocation of its
/// own). `None`: no host, or the host refuses the description (the caller
/// then decides as before). Remembered per thread for repeated descriptions.
///
/// The slot's wanted level and the lowest live view at its address set the first level. With held levels
/// ([`held_only`], on by default) the host copy holds the levels from
/// [`base_level`] on (`hosted`: `r.desc.levels_from(base)`), and its bytes
/// and pool are those of that smaller texture, not of the whole chain
/// (review of a8643405, finding 1). (`hosted` also asks that the shape fits
/// and the texture is not aliased; a first upload is taken to pass both.)
#[cfg(windows)]
pub(crate) fn first_upload_place(desc: &[u32; 14], address: u64, wanted: u32) -> Option<(u64, u64, bool)> {
    type Known = std::collections::HashMap<([u32; 14], u32), Option<(u64, u64, bool)>>;
    thread_local! {
        static KNOWN: std::cell::RefCell<Known> = std::cell::RefCell::default();
    }
    // Views at the same address can change between cache hits. Resolve their
    // minimum before looking up the description and effective first level.
    let first = if wanted > 0 && held_only() {
        wanted.min(crate::descriptor::host::first_viewed(address).unwrap_or(u32::MAX))
    } else {
        0
    };
    if let Some(known) = KNOWN.with(|known| known.borrow().get(&(*desc, first)).copied()) {
        return known;
    }
    let host = crate::host::host()?;
    // SAFETY: 56 bytes in the description's layout.
    let whole = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let place = if whole.dimension == BUFFER {
        None
    } else {
        let base = base_level(&whole, first);
        let title = whole.levels_from(base);
        let d = host_desc(&title, false);
        // The conditions under which `host_texture_as` cuts it from a block;
        // a first upload has no clear value.
        let pooled = fills(&title)
            && d.sample_count <= 1
            && texture_layout(&title).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor());
        // SAFETY: the description has the host layout, as `host_texture_as`'s.
        unsafe { crate::pool::placement(&host.device, (&raw const d).cast(), pooled) }
    };
    KNOWN.with(|known| {
        let mut known = known.borrow_mut();
        // (Bounded: descriptions repeat, but a long session meets many.)
        if known.len() >= 4096 {
            known.clear();
        }
        known.insert((*desc, first), place);
    });
    place
}

/// Allocate a host texture; `reserved`: without memory of its own, to be given
/// tiles level by level (`crate::tiles`).
#[cfg(windows)]
fn host_texture_as(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    reserved: bool,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    try_host_texture(desc, state, clear, reserved).ok().flatten()
}

#[cfg(windows)]
type TextureAllocation = windows::core::Result<Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>>;

/// `VICTORY_NOT_ZEROED` level for a committed host texture:
/// - `1` ONLY for title-filled (`fills(desc)`) textures guaranteed to be fully
///   written before any shader can read them (`fully_written && show_after`).
///   Partially mapped/streamed textures (`!fully_written`) and pre-upload
///   sampling (`!show_after`, i.e. `VICTORY_SHOW_AFTER=0`) stay zeroed (`0`)
///   so un-uploaded texels never expose uninitialized VRAM garbage.
/// - `2` for non-title-filled render targets / depth buffers (`UNORDERED == 0`).
/// - `0` (always zeroed) for unordered-access textures and all other cases.
#[cfg(any(windows, test))]
fn not_zeroed_level(desc: &ResourceDesc, fully_written: bool, show_after: bool) -> u8 {
    const UNORDERED: u32 = 4;
    if fills(desc) {
        if fully_written && show_after { 1 } else { 0 }
    } else if desc.flags & UNORDERED == 0 {
        2
    } else {
        0
    }
}

/// Whether title texture `this` has 100% of its console bytes currently
/// committed, no overlapping next texture, and no `first_mip > 0` view, and
/// slots wait for upload completion (`VICTORY_SHOW_AFTER=1`), so a committed
/// host texture will be fully overwritten before any GPU shader can read it.
#[cfg(windows)]
fn fully_written_for(this: This) -> bool {
    if !crate::host::not_zeroed_enabled() || !crate::descriptor::host::show_after() {
        return false;
    }
    let r = resource(this);
    if !fills(&r.desc) || r.data().is_null() {
        return false;
    }
    let Some(f) = footprint(&r.desc) else {
        return false;
    };
    if f.size == 0 {
        return false;
    }
    let start = r.data() as u64;
    crate::texture::committed(r.data().cast_const(), f.size as usize)
        && crate::descriptor::host::next_start(start, start.saturating_add(f.size)).is_none()
        && !crate::descriptor::host::first_viewed(start).is_some_and(|first| first > 0)
}

#[cfg(windows)]
fn try_host_texture(desc: &ResourceDesc, state: u32, clear: *const c_void, reserved: bool) -> TextureAllocation {
    try_host_texture_with(desc, state, clear, reserved, false)
}

#[cfg(windows)]
thread_local! {
    /// Raw pointer of the `ID3D12Resource` just created on this thread via
    /// `ID3D12Device10::CreateCommittedResource3` with relaxed format casting
    /// `[R32_UINT, R9G9B9E5_SHAREDEXP]` and `D3D12_BARRIER_LAYOUT_COMMON`.
    static LAST_CREATED_CASTABLE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(windows)]
fn try_host_texture_with(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    reserved: bool,
    fully_written: bool,
) -> TextureAllocation {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, DXGI_SAMPLE_DESC,
    };
    use windows::core::Interface;
    LAST_CREATED_CASTABLE.with(|c| c.set(None));
    if desc.dimension == BUFFER {
        return Ok(None);
    }
    let Some(host) = crate::host::host() else { return Ok(None) };
    let mut d = host_desc(desc, true);
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    const DENY_SRV: u32 = 8;
    const R32_UINT: u32 = 42;
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // A texture the title fills, whose every subresource is uploaded before
    // anything reads it: cut from a block (what the piece held before shows
    // in no texel).
    if fills(desc)
        && d.sample_count <= 1
        && clear_value.is_none()
        && texture_layout(desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor())
        // SAFETY: the description has the host layout, as below.
        && let Some(t) = unsafe {
            crate::pool::texture(
                &host.device,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32),
            )
        }
    {
        crate::host::name(&t, || {
            format!("texture {}x{} f{} flags {:#x} (in a block)", d.width, d.height, d.format, d.flags)
        });
        return Ok(Some(t));
    }
    let mut texture: Option<ID3D12Resource> = None;
    let made = if reserved {
        // The card's own layout of 64 KiB tiles, which a reserved texture
        // must have.
        d.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE.0 as u32;
        // SAFETY: as below; a texture the title fills has no clear value.
        unsafe {
            host.device.CreateReservedResource(
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                None,
                &mut texture,
            )
        }
    } else {
        // Only skip zero-init for title-filled textures guaranteed fully written
        // before sampling (`fully_written && show_after`); never for UAVs.
        let level = not_zeroed_level(desc, fully_written, crate::descriptor::host::show_after());
        let want_cast = alias_cast_on()
            && d.format == R32_UINT
            && d.flags & (TARGET | UNORDERED) != 0
            && d.flags & DENY_SRV == 0
            && d.sample_count <= 1
            && casting_support().1;
        let mut cast_made = false;
        if want_cast && let Ok(dev10) = host.device.cast::<ID3D12Device10>() {
            let desc1 = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION(d.dimension as i32),
                Alignment: d.alignment,
                Width: d.width,
                Height: d.height,
                DepthOrArraySize: d.depth_or_array_size,
                MipLevels: d.mip_levels,
                Format: DXGI_FORMAT(d.format as i32),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: d.sample_count,
                    Quality: d.sample_quality,
                },
                Layout: D3D12_TEXTURE_LAYOUT(d.layout as i32),
                Flags: D3D12_RESOURCE_FLAGS(d.flags as i32),
                SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
            };
            let castable = [DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP];
            // SAFETY: valid D3D12_RESOURCE_DESC1 matching `d`; `D3D12_BARRIER_LAYOUT_COMMON`
            // initializes the resource in legacy COMMON (0) state for legacy ResourceBarrier.
            let res = unsafe {
                dev10.CreateCommittedResource3(
                    &heap,
                    crate::host::fresh(level),
                    &desc1,
                    D3D12_BARRIER_LAYOUT_COMMON,
                    clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                    None::<&ID3D12ProtectedResourceSession>,
                    Some(&castable),
                    &mut texture,
                )
            };
            if res.is_ok() && let Some(t) = &texture {
                LAST_CREATED_CASTABLE.with(|c| c.set(Some(t.as_raw() as usize)));
                cast_made = true;
            } else {
                texture = None;
            }
        }
        if cast_made {
            Ok(())
        } else {
            // SAFETY: the description has the host layout (checked size, same
            // fields); the out pointer is ours.
            unsafe {
                host.device.CreateCommittedResource(
                    &heap,
                    crate::host::fresh(level),
                    (&raw const d).cast(),
                    D3D12_RESOURCE_STATES(
                        crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                    ),
                    // The same layout: format, then color or depth and stencil.
                    clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                    &mut texture,
                )
            }
        }
    };
    if let Err(e) = made {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, desc = ?d, reserved, "no host texture");
        return Err(e);
    }
    if !reserved
        && let Some(t) = &texture
        && let Err(e) = crate::host::resident(&host.device, t).and_then(|()| crate::host::mapped(&host.device))
    {
        crate::residency::allocation_error(&e);
        NOT_RESIDENT.set(true);
        tracing::warn!(error = %e, desc = ?d, "a host texture is not resident");
        return Err(e);
    }
    if let Some(t) = &texture {
        crate::host::name(t, || {
            format!("texture {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags)
        });
        if !reserved && d.flags & (TARGET | DEPTH | UNORDERED) != 0 {
            crate::host::hot(&host.device, t);
        }
    }
    Ok(texture)
}

/// The host copy of title texture `this` if it is made and was made
/// without memory of its own (`crate::tiles`); it is not made here.
#[cfg(windows)]
pub(crate) fn host_tiled(this: This) -> Option<OnDemand> {
    if this.is_null() || !crate::tiles::wanted() {
        return None;
    }
    hosted(this, false).map(|(host, _)| host).filter(|host| host.tiled.is_some()).map(OnDemand)
}

/// Whether a texture uploaded while only part of its memory is mapped is
/// shown from its first whole level (`VICTORY_PARTLY_CLAMP=1`; off by default:
/// from the level the title's view names, as before).
///
/// Ported from FoxHound `8c21d06` + `c39afc2` (`readmet3xt-lab`). A placed
/// texture's smaller levels lie first in its memory and are mapped first;
/// clamping its views to the most detailed wholly-mapped level until the rest
/// arrives prevents near surfaces from sampling unmapped (zero/black) finer
/// mips while streaming.
#[cfg(windows)]
pub(crate) fn partly_clamp() -> bool {
    crate::asked_for!("VICTORY_PARTLY_CLAMP")
}

/// The most detailed level, from `first` on, of a placed 2D texture of
/// description `desc` whose memory lies inside the first `mapped` bytes of
/// what a view from `first` reads; `first` itself where that cannot be told
/// (non-2D textures, multi-slice cube/array textures whose slices follow each
/// other, layouts that do not separate levels, or a single level).
#[cfg(windows)]
pub(crate) fn first_whole_level(desc: &[u32; 14], first: u32, mapped: u64) -> u32 {
    const TEXTURE_2D: u32 = 3;
    if desc[0] != TEXTURE_2D {
        return first;
    }
    let levels = (desc[7] >> 16).clamp(1, 16);
    first_whole_of(first, levels, mapped, |level| placed_bytes_from(desc, level))
}

/// [`first_whole_level`] by the bytes a view from each level reads.
fn first_whole_of(first: u32, levels: u32, mapped: u64, bytes_from: impl Fn(u32) -> Option<u64>) -> u32 {
    let Some(all) = bytes_from(first) else { return first };
    if mapped >= all || first + 1 >= levels {
        return first;
    }
    // The bytes must shrink with the level, or the layout is not one this can
    // tell levels in (`placed_bytes_from` gives the whole texture then, e.g.
    // cube and multi-slice array textures).
    if bytes_from(first + 1).is_none_or(|next| next >= all) {
        return first;
    }
    (first + 1..levels).find(|&level| bytes_from(level).is_some_and(|bytes| bytes <= mapped)).unwrap_or(levels - 1)
}

/// How the level a partly mapped texture is shown from moves
/// ([`level_move`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum LevelMove {
    Same,
    /// Toward fewer levels: safe at once.
    Fewer,
    /// Toward more levels: only once their bytes are on the card.
    More,
}

/// From `was` to `now`, each the level a texture is shown from, 0 meaning
/// from where its views say (all of them).
pub(crate) fn level_move(was: u32, now: u32) -> LevelMove {
    match (was, now) {
        _ if was == now => LevelMove::Same,
        (0, _) => LevelMove::Fewer,
        (_, 0) => LevelMove::More,
        _ if now > was => LevelMove::Fewer,
        _ => LevelMove::More,
    }
}

/// Target clamp level and move direction for a placed texture currently clamped
/// at `was`, inspected through a view starting at `first`, with `whole_level`
/// (`Some(level)` with `level > first` when partly mapped and clampable, else
/// `None`). When `whole_level` is `None` and `first > 0`, a view starting at
/// `first` only proved levels from `first` onward are mapped, so it lowers a
/// coarser clamp (`was > first`) to `first` without prematurely unclamping a
/// finer clamp (`0 < was <= first`) needed by another slot viewing from mip 0.
pub(crate) fn next_shown_level(was: u32, first: u32, whole_level: Option<u32>) -> (u32, LevelMove) {
    let to = match whole_level {
        Some(level) if level > first => level,
        _ => {
            if was > first {
                first
            } else {
                was
            }
        }
    };
    (to, level_move(was, to))
}

/// Number of placed textures that currently have a non-zero `partly` clamp
/// level (`VICTORY_PARTLY_CLAMP=1`). Lets the texture pass skip locking
/// `PLACED_TEXTURES` on wholly-mapped slots when no texture is clamped.
#[cfg(windows)]
static PARTLY_CLAMPED_ACTIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether any placed texture currently has a non-zero `partly` clamp level.
#[cfg(windows)]
#[inline]
pub(crate) fn any_partly_clamped() -> bool {
    PARTLY_CLAMPED_ACTIVE.load(std::sync::atomic::Ordering::Relaxed) > 0
}

/// Title texture `this` is shown from level `level` on, the most detailed
/// one all there (0: from where its views say). Whether that changed: its
/// slots' views are then to be made again.
#[cfg(windows)]
pub(crate) fn show_whole_from(this: This, level: u32) -> bool {
    if this.is_null() {
        return false;
    }
    let was = resource(this).host.partly.swap(level, std::sync::atomic::Ordering::Relaxed);
    if was == 0 && level > 0 {
        PARTLY_CLAMPED_ACTIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else if was > 0 && level == 0 {
        let _ = PARTLY_CLAMPED_ACTIVE.fetch_update(
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
            |n| Some(n.saturating_sub(1)),
        );
    }
    was != level
}

/// The level [`show_whole_from`] set for title texture `this` (0: none).
#[cfg(windows)]
pub(crate) fn shown_whole_from(this: This) -> u32 {
    if this.is_null() { 0 } else { resource(this).host.partly.load(std::sync::atomic::Ordering::Relaxed) }
}

/// Whether `this` is a placed texture created via [`texture_at`] (shares a
/// persistent streaming heap where the title may alias vertex buffers without
/// releasing the old texture or unmapping virtual memory).
#[cfg(windows)]
pub(crate) fn is_placed(this: This) -> bool {
    !this.is_null() && resource(this).host.placed.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(all(test, windows))]
mod partly_levels {
    use super::{LevelMove, ResourceDesc, first_whole_level, first_whole_of, level_move, next_shown_level, placed_bytes_from};

    /// A texture of five levels whose views read 85, 21, 5, 1 and 1 KiB from
    /// each level on (the two smallest share a block).
    fn bytes(level: u32) -> Option<u64> {
        [85u64 << 10, 21 << 10, 5 << 10, 1 << 10, 1 << 10].get(level as usize).copied()
    }

    fn desc_words(desc: ResourceDesc) -> [u32; 14] {
        // SAFETY: `ResourceDesc` is `#[repr(C)]` and 56 bytes (`[u32; 14]`).
        unsafe { std::mem::transmute(desc) }
    }

    fn make_desc(dimension: u32, width: u64, height: u32, slices: u16, mips: u16, format: u32) -> [u32; 14] {
        desc_words(ResourceDesc {
            dimension,
            alignment: 0,
            width,
            height,
            depth_or_array_size: slices,
            mip_levels: mips,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        })
    }

    #[test]
    fn a_partly_mapped_texture_begins_at_its_first_whole_level() {
        // All there: the view's own level.
        assert_eq!(first_whole_of(0, 5, 85 << 10, bytes), 0);
        // The largest level's memory has not arrived: from the next one.
        assert_eq!(first_whole_of(0, 5, 64 << 10, bytes), 1);
        assert_eq!(first_whole_of(0, 5, 21 << 10, bytes), 1);
        // Less still: the first level that fits.
        assert_eq!(first_whole_of(0, 5, 6 << 10, bytes), 2);
        assert_eq!(first_whole_of(0, 5, 512, bytes), 4);
        // None mapped: falls back to the coarsest mip.
        assert_eq!(first_whole_of(0, 5, 0, bytes), 4);
        // A view that starts later is asked only about its own levels.
        assert_eq!(first_whole_of(1, 5, 21 << 10, bytes), 1);
        assert_eq!(first_whole_of(1, 5, 20 << 10, bytes), 2);
    }

    /// A texture that arrives in part is clamped at once; it is given more
    /// levels only by the step that follows the upload (0: all its levels).
    #[test]
    fn a_level_moves_toward_fewer_at_once_and_toward_more_after_the_upload() {
        assert_eq!(level_move(0, 0), LevelMove::Same);
        assert_eq!(level_move(2, 2), LevelMove::Same);
        // First seen in part, or less of it mapped than before.
        assert_eq!(level_move(0, 2), LevelMove::Fewer);
        assert_eq!(level_move(1, 3), LevelMove::Fewer);
        // More of it mapped, or all of it.
        assert_eq!(level_move(3, 1), LevelMove::More);
        assert_eq!(level_move(2, 0), LevelMove::More);
    }

    #[test]
    fn a_layout_that_does_not_tell_levels_apart_is_left_alone() {
        // The whole texture's bytes for every level, or one level.
        assert_eq!(first_whole_of(0, 5, 10 << 10, |_| Some(85 << 10)), 0);
        assert_eq!(first_whole_of(0, 1, 10 << 10, bytes), 0);
        assert_eq!(first_whole_of(0, 5, 10 << 10, |_| None), 0);
    }

    #[test]
    fn real_placed_2d_cube_and_array_layouts_decide_clamp_correctly() {
        // 2D BC7_UNORM (format 98) 1024x1024, 11 mips, single slice: mips shrink monotonically.
        let tex2d = make_desc(3, 1024, 1024, 1, 11, 98);
        let all = placed_bytes_from(&tex2d, 0).expect("2D BC7 footprint");
        let from1 = placed_bytes_from(&tex2d, 1).expect("mip 1 bytes");
        let from2 = placed_bytes_from(&tex2d, 2).expect("mip 2 bytes");
        assert!(all > from1 && from1 > from2, "expected shrinking mip ranges: {all} > {from1} > {from2}");

        // All mapped -> unclamped (mip 0).
        assert_eq!(first_whole_level(&tex2d, 0, all), 0);
        assert_eq!(first_whole_level(&tex2d, 0, all + 4096), 0);
        // Partial: mip 0 incomplete, mips 1..10 wholly mapped -> clamp to mip 1.
        assert_eq!(first_whole_level(&tex2d, 0, all - 1), 1);
        assert_eq!(first_whole_level(&tex2d, 0, from1), 1);
        // Partial: mip 1 incomplete, mips 2..10 wholly mapped -> clamp to mip 2.
        assert_eq!(first_whole_level(&tex2d, 0, from1 - 1), 2);
        assert_eq!(first_whole_level(&tex2d, 0, from2), 2);
        // None mapped (or fewer bytes than tail) -> coarsest mip (10).
        assert_eq!(first_whole_level(&tex2d, 0, 0), 10);
        assert_eq!(first_whole_level(&tex2d, 0, 1), 10);
        // View starting at mip 1 with mip 1 incomplete -> mip 2.
        assert_eq!(first_whole_level(&tex2d, 1, from1 - 1), 2);
        assert_eq!(first_whole_level(&tex2d, 1, from1), 1);

        // Cube texture (6 slices): slices follow each other so prefix cannot isolate a mip -> left unclamped.
        let cube = make_desc(3, 512, 512, 6, 10, 98);
        let cube_all = placed_bytes_from(&cube, 0).expect("cube footprint");
        assert_eq!(placed_bytes_from(&cube, 1), Some(cube_all));
        assert_eq!(first_whole_level(&cube, 0, cube_all / 2), 0);
        assert_eq!(first_whole_level(&cube, 0, 0), 0);

        // 2D array texture (4 slices): slices follow each other -> left unclamped.
        let array = make_desc(3, 512, 512, 4, 10, 98);
        let array_all = placed_bytes_from(&array, 0).expect("array footprint");
        assert_eq!(placed_bytes_from(&array, 1), Some(array_all));
        assert_eq!(first_whole_level(&array, 0, array_all / 2), 0);
        assert_eq!(first_whole_level(&array, 0, 0), 0);

        // 3D texture: left unclamped.
        let tex3d = make_desc(4, 64, 64, 16, 7, 28);
        assert_eq!(first_whole_level(&tex3d, 0, 4096), 0);

        // 1D texture: left unclamped.
        let tex1d = make_desc(2, 1024, 1, 1, 10, 28);
        assert_eq!(first_whole_level(&tex1d, 0, 4096), 0);
    }

    #[test]
    fn next_shown_level_respects_view_first_mip_across_multiple_slots() {
        // Slot starting at mip 0 clamps and unclamps across streaming phases.
        assert_eq!(next_shown_level(0, 0, Some(3)), (3, LevelMove::Fewer));
        assert_eq!(next_shown_level(3, 0, Some(3)), (3, LevelMove::Same));
        assert_eq!(next_shown_level(3, 0, Some(1)), (1, LevelMove::More));
        assert_eq!(next_shown_level(1, 0, None), (0, LevelMove::More));
        assert_eq!(next_shown_level(0, 0, None), (0, LevelMove::Same));

        // Slot starting at mip 2 sees all of mips 2.. mapped:
        // - Must NOT unclamp a texture clamped at mip 2 (or mip 1) to mip 0.
        assert_eq!(next_shown_level(2, 2, None), (2, LevelMove::Same));
        assert_eq!(next_shown_level(1, 2, None), (1, LevelMove::Same));
        // - Must NOT clamp an unclamped texture to mip 2.
        assert_eq!(next_shown_level(0, 2, None), (0, LevelMove::Same));
        // - CAN safely lower a coarser clamp (mip 4) down to mip 2 after upload.
        assert_eq!(next_shown_level(4, 2, None), (2, LevelMove::More));
        // - Clamps coarser when even mips 2.. are partly mapped.
        assert_eq!(next_shown_level(0, 2, Some(4)), (4, LevelMove::Fewer));
    }
}

/// The first level a view of title texture `this` may show, if its host
/// copy is made level by level and some level is held and has memory
/// (`crate::tiles::Tiled::first_shown`).
#[cfg(windows)]
pub(crate) fn first_shown(this: This) -> Option<u32> {
    host_tiled(this)?.tiled()?.first_shown()
}

/// A host copy made without memory of its own (`crate::tiles`), as a
/// submission-time step of a list holds it.
#[cfg(windows)]
#[derive(Clone)]
pub(crate) struct OnDemand(std::sync::Arc<HostTexture>);

// SAFETY: the host texture is named only in queue calls, which any thread
// may make; what it has been given is behind a lock of its own.
#[cfg(windows)]
unsafe impl Send for OnDemand {}
// SAFETY: as above.
#[cfg(windows)]
unsafe impl Sync for OnDemand {}

#[cfg(windows)]
impl OnDemand {
    pub(crate) fn tiled(&self) -> Option<&crate::tiles::Tiled> {
        self.0.tiled.as_ref()
    }

    /// [`crate::tiles::Tiled::uploaded`]; `memory`: where the texture's
    /// title memory starts (its slots are made again if the first level
    /// they may show changed).
    /// Held levels get tiles only while the card has room ([`room`]).
    /// Returns whether a level is still without its tiles: the caller
    /// records the upload again later.
    pub(crate) fn uploaded(&self, held: u32, memory: u64) -> bool {
        let Some(tiled) = &self.0.tiled else {
            return false;
        };
        let (changed, waiting) = tiled.uploaded(&self.0.texture, held, room(crate::host::host().and_then(|h| h.video_memory())));
        if changed {
            crate::descriptor::host::levels_changed(memory);
        }
        if waiting {
            crate::tiles::STATS[9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        waiting
    }

    /// [`crate::tiles::Tiled::card_wrote`]; `memory` as above.
    pub(crate) fn card_wrote(&self, levels: u32, memory: u64) {
        if let Some(tiled) = &self.0.tiled
            && tiled.card_wrote(&self.0.texture, levels)
        {
            crate::descriptor::host::levels_changed(memory);
        }
    }
}

/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// Whether resource `this` lies in memory the title mapped itself (made at
/// an address): the only resource memory that can be unmapped while the
/// resource lives. A committed resource's memory and a heap's are ours,
/// allocated and zeroed whole when they were made.
pub(crate) fn at_title_address(this: This) -> bool {
    !this.is_null() && matches!(resource(this).backing, Backing::Address(_))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = (state, clear);
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        #[cfg(windows)]
        host: Hosted {
            made: std::sync::Mutex::new(None),
            state,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            used: std::sync::atomic::AtomicU64::new(0),
            creation: std::sync::atomic::AtomicU8::new(0),
            gone: std::sync::atomic::AtomicBool::new(false),
            superseded: std::sync::atomic::AtomicBool::new(false),
            superseded_gone: std::sync::atomic::AtomicU64::new(0),
            superseded_marked: std::sync::atomic::AtomicU64::new(0),
            superseded_sticky: std::sync::atomic::AtomicBool::new(false),
            superseded_queued: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            wanted: std::sync::atomic::AtomicU32::new(u32::MAX),
            grown: std::sync::atomic::AtomicBool::new(false),
            slot_evicted: std::sync::atomic::AtomicU64::new(0),
            slot_returned: std::sync::atomic::AtomicU64::new(0),
            small: std::sync::atomic::AtomicU32::new(0),
            partly: std::sync::atomic::AtomicU32::new(0),
            cast_bound: std::sync::atomic::AtomicUsize::new(0),
            castable_source: std::sync::atomic::AtomicBool::new(false),
            pin_recheck_ms: std::sync::atomic::AtomicU64::new(0),
        },
    });
    // The host copy waits for the texture's first use ([`Hosted`]).
    #[cfg(windows)]
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        crate::texback::replaced(resource.data() as usize);
        if !fills(&desc) {
            TARGET_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            TARGETS_AT
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(resource.data() as u64, at);
            if pc_format(desc.format) == 42 {
                ALIAS_CAST_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
        }
        if !lazy() {
            let _ = hosted(at as This, true);
        }
    }
    #[cfg(windows)]
    if desc.dimension == BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        let mut hints = 0u8;
        if desc.flags & 0x4 != 0 {
            hints |= crate::card_owner::hints::ALLOW_UAV;
        }
        if !matches!(resource.backing, Backing::Address(_))
            && (resource.heap.kind == 3 || (resource.heap.kind == 4 && resource.heap.cpu_pages == 3))
        {
            hints |= crate::card_owner::hints::HEAP_READBACK;
        }
        crate::shadow::register_with_hints(at, resource.data() as u64, desc.width, hints);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

#[cfg(windows)]
impl Drop for Resource {
    fn drop(&mut self) {
        // Out of the table of textures first: the sweep looks at the ones
        // in it, under its lock.
        if self.desc.dimension != BUFFER {
            let address = std::ptr::from_ref::<Resource>(self) as usize;
            crate::texback::released(address);
            textures().remove(&address);
            if !fills(&self.desc) {
                TARGET_TEXTURES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let mut targets = TARGETS_AT.write().unwrap_or_else(|e| e.into_inner());
                let at = self.data() as u64;
                if targets.get(&at) == Some(&(std::ptr::from_ref::<Resource>(self) as usize)) {
                    targets.remove(&at);
                }
                drop(targets);
                if pc_format(self.desc.format) == 42 {
                    ALIAS_CAST_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
                }
            }
        }
        clear_castable_source(&self.host);
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault).
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset names its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some((host, twin)) = made {
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        state,
        clear,
        iid,
        out,
    )
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> = std::sync::Mutex::new(Vec::new());

fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    )
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address);
/// its host texture is let go when nothing names it any more
/// ([`let_go_idle`]) and made again on the next use.
#[cfg(windows)]
static PLACED_TEXTURES: std::sync::Mutex<std::collections::BTreeMap<(u64, [u32; 14]), usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Read-first FxHash mirror of immortal `PLACED_TEXTURES` entries, plus a
/// zero-lock 2-way 64-entry thread-local L1 cache used under `VICTORY_PSO_LOOKUP_FAST=1`.
/// Strict lock order: `PLACED_TEXTURES` -> `PLACED_TEXTURES_FAST`.
#[cfg(windows)]
static PLACED_TEXTURES_FAST: std::sync::RwLock<
    Option<crate::pipeline::FxHashMap<(u64, [u32; 14]), usize>>,
> = std::sync::RwLock::new(None);
#[cfg(windows)]
static PLACED_TEXTURES_FAST_INIT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(windows)]
#[inline]
fn placed_key(desc: &[u32; 14]) -> [u32; 14] {
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let mut key = *desc;
    if !*KEPT.get_or_init(|| std::env::var_os("VICTORY_PLACED_FILLER").is_some_and(|v| v == "1")) {
        key[1] = 0;
        key[13] = 0;
    }
    key
}

#[cfg(windows)]
#[inline]
fn placed_hash(address: u64, key: &[u32; 14]) -> u64 {
    use std::hash::Hasher;
    let mut h = crate::pipeline::FxHasher::default();
    h.write_u64(address);
    for pair in key.chunks_exact(2) {
        h.write_u64(u64::from(pair[0]) | (u64::from(pair[1]) << 32));
    }
    h.finish()
}

#[cfg(windows)]
mod placed_tls {
    use std::cell::UnsafeCell;

    const SETS: usize = 32;
    const MASK: usize = SETS - 1;

    #[derive(Clone, Copy)]
    struct Way {
        hash: u64,
        address: u64,
        key: [u32; 14],
        resource: usize,
    }

    impl Way {
        const EMPTY: Self = Self {
            hash: 0,
            address: 0,
            key: [0; 14],
            resource: 0,
        };
    }

    struct Set {
        ways: [Way; 2],
        mru: u8,
    }

    impl Set {
        const EMPTY: Self = Self {
            ways: [Way::EMPTY; 2],
            mru: 0,
        };
    }

    struct Cache {
        sets: [Set; SETS],
    }

    impl Cache {
        const fn new() -> Self {
            Self {
                sets: [Set::EMPTY; SETS],
            }
        }

        #[inline]
        fn get(&mut self, hash: u64, address: u64, key: &[u32; 14]) -> Option<usize> {
            let set = &mut self.sets[((hash >> 32) as usize) & MASK];
            if set.ways[0].resource != 0
                && set.ways[0].hash == hash
                && set.ways[0].address == address
                && set.ways[0].key == *key
            {
                set.mru = 0;
                return Some(set.ways[0].resource);
            }
            if set.ways[1].resource != 0
                && set.ways[1].hash == hash
                && set.ways[1].address == address
                && set.ways[1].key == *key
            {
                set.mru = 1;
                return Some(set.ways[1].resource);
            }
            None
        }

        #[inline]
        fn insert(&mut self, hash: u64, address: u64, key: [u32; 14], resource: usize) {
            let set = &mut self.sets[((hash >> 32) as usize) & MASK];
            let slot = if set.ways[0].resource == 0
                || (set.ways[0].hash == hash && set.ways[0].address == address && set.ways[0].key == key)
            {
                0
            } else if set.ways[1].resource == 0
                || (set.ways[1].hash == hash && set.ways[1].address == address && set.ways[1].key == key)
            {
                1
            } else {
                usize::from(set.mru == 0)
            };
            set.ways[slot] = Way { hash, address, key, resource };
            set.mru = slot as u8;
        }
    }

    thread_local! {
        static TLS: UnsafeCell<Cache> = const { UnsafeCell::new(Cache::new()) };
    }

    #[inline]
    pub(super) fn lookup(hash: u64, address: u64, key: &[u32; 14]) -> Option<usize> {
        TLS.with(|cell| {
            // SAFETY: thread-local, non-reentrant pure lookup.
            unsafe { &mut *cell.get() }.get(hash, address, key)
        })
    }

    #[inline]
    pub(super) fn store(hash: u64, address: u64, key: [u32; 14], resource: usize) {
        TLS.with(|cell| {
            // SAFETY: thread-local, non-reentrant pure store.
            unsafe { &mut *cell.get() }.insert(hash, address, key, resource);
        });
    }
}

#[cfg(windows)]
fn placed_fast_lookup(address: u64, key: &[u32; 14]) -> Option<usize> {
    if PLACED_TEXTURES_FAST_INIT.load(std::sync::atomic::Ordering::Acquire) {
        let fast = PLACED_TEXTURES_FAST.read().unwrap_or_else(|e| e.into_inner());
        return fast.as_ref().and_then(|m| m.get(&(address, *key)).copied());
    }
    // Cold one-time mirror init under strict lock order: `PLACED_TEXTURES` -> `PLACED_TEXTURES_FAST`.
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let mut fast = PLACED_TEXTURES_FAST.write().unwrap_or_else(|e| e.into_inner());
    let mirror = fast.get_or_insert_with(|| {
        let mut m = crate::pipeline::FxHashMap::with_capacity_and_hasher(
            map.len().max(64),
            Default::default(),
        );
        for (&k, &v) in map.iter() {
            m.insert(k, v);
        }
        m
    });
    PLACED_TEXTURES_FAST_INIT.store(true, std::sync::atomic::Ordering::Release);
    mirror.get(&(address, *key)).copied()
}

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`]. Diagnostics builds
/// only: nothing outside `copystat` (itself diagnostics-only) consumes
/// [`placed_filler_twins`], so a build without that feature carries
/// neither this set nor its own mutex, nor the per-call tracking in
/// [`texture_at`] that would otherwise take it on every placed-texture
/// lookup, hit or not.
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]). Diagnostics builds
/// only; see [`PLACED_RAW`].
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`].
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Width, height and format of texture `this` (`None` for a buffer), for
/// `crate::texback`'s kinds.
#[cfg(windows)]
pub(crate) fn texture_kind(this: This) -> Option<(u64, u32, u32)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    const TEXTURE_2D: u32 = 3;
    (r.desc.dimension == TEXTURE_2D && r.desc.sample_count <= 1)
        .then_some((r.desc.width, r.desc.height, r.desc.format))
}

/// Texture `this`'s console layout (one plane), where it lies in title
/// memory and the bytes that layout takes, for `crate::texback`; `None` for
/// a buffer or a texture with planes. A texture in an XOR mode at a block
/// boundary (as the ocean's height map in `SW_64KB_R_X`) is addressed with
/// the console's pipes and packers
/// ([`victory_formats::texture::Layout::configure_xor`]).
#[cfg(windows)]
pub(crate) fn title_texture(this: This) -> Option<(victory_formats::texture::Layout, usize, usize)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&r.desc)?;
    let [mut plane]: [_; 1] = t.planes.try_into().ok()?;
    let at = r.data() as usize;
    // The XOR modes' addresses assume a block-aligned start.
    if at.is_multiple_of(plane.layout.alignment as usize) {
        plane.layout.configure_xor(crate::console::current().pipes());
    }
    Some((plane.layout, at, t.size as usize))
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
#[cfg(windows)]
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// For `VICTORY_FIRST_UPLOAD_SIZED` (upstream #1771 sized the view from
/// the resource's description; here from one copy of it): a copy of the description of resource
/// `this`, nothing else read. Called by
/// [`crate::descriptor::shader_view_snapshot`] alone, under the views' read
/// lock with the record current, where `forget` (the title's last release,
/// as writer) cannot have run yet and the box is not freed (PORT-REVIEW
/// finding 4).
#[cfg(windows)]
pub(crate) fn desc_copy(this: This) -> Option<ResourceDesc> {
    (!this.is_null()).then(|| resource(this).desc)
}

/// What the first-upload pass weighs of a shader view's resource, from one
/// copy of its description ([`desc_copy`]): the classification that
/// `buffer_bytes` and `title_fills` made from two separate reads, and the
/// bytes `texture_bytes` read from a third.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShaderViewLooks {
    /// A buffer: not weighed (`buffer_bytes` is `Some`).
    Buffer,
    /// A texture the host renders to or writes, or a view of no resource
    /// (`!title_fills`).
    HostFilled,
    /// A texture the title fills, and its title bytes (`None`: no size).
    Texture(Option<u64>),
}

/// [`ShaderViewLooks`] of `desc`: pure, so the lock is not held for the
/// layout (computed after the copy is taken).
#[cfg(any(windows, test))]
pub(crate) fn shader_view_looks(desc: &ResourceDesc) -> ShaderViewLooks {
    if desc.dimension == BUFFER {
        ShaderViewLooks::Buffer
    } else if !fills(desc) {
        ShaderViewLooks::HostFilled
    } else {
        ShaderViewLooks::Texture(footprint(desc).map(|f| f.size))
    }
}

/// The resource [`texture_at`] made for a texture placed at `address` with
/// the description `desc`, if it has made one: never made here (for the
/// frame listing, which must not count as a use; and for the texture pass,
/// which only asks about a texture already made).
#[cfg(windows)]
pub(crate) fn texture_at_made(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let found = map.get(&(address, key)).or_else(|| map.get(&(address, *desc)))?;
    Some(*found as This)
}

#[cfg(test)]
thread_local! {
    /// Per-thread override for [`placed_copied`] in unit tests.
    pub(crate) static PLACED_COPIED_FOR_TESTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn placed_copied_for_with_rt(value: Option<&std::ffi::OsStr>, hw_rt: bool) -> bool {
    value.is_some_and(|v| v == "1" || (hw_rt && v.eq_ignore_ascii_case("rt")))
}

#[cfg(test)]
fn placed_copied_for(value: Option<&std::ffi::OsStr>) -> bool {
    placed_copied_for_with_rt(value, false)
}

/// Whether views placed over a title texture the host copied into read that
/// texture, and copies into it reach views placed there before
/// (`VICTORY_PLACED_COPIED=1`, or `=rt` under `VICTORY_HW_RT=1`; off when
/// unset). Ported from upstream `e530c0034` (`aventureroestelar-source`) +
/// `523485ba2` (`mikey`) + `b2ce68fab` (`tyr0nsur`) + `2a6376178` (`Lyrnc`).
#[cfg(windows)]
pub(crate) fn placed_copied() -> bool {
    #[cfg(test)]
    if let Some(on) = PLACED_COPIED_FOR_TESTS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        placed_copied_for_with_rt(
            std::env::var_os("VICTORY_PLACED_COPIED").as_deref(),
            crate::hwrt::requested(),
        )
    })
}

/// The subresource of a host copy that holds title subresource `sub` of a
/// texture of `levels` levels a slice, when the copy begins at title level
/// `base` ([`HostTexture::base`]: held levels) and holds `host_levels` levels
/// a slice: `level - base` of the same array and plane slice. `None` where the
/// copy does not hold that level (below its base, or past its last level).
pub(crate) fn host_subresource(sub: u32, levels: u32, base: u32, host_levels: u32) -> Option<u32> {
    let (levels, host_levels) = (levels.max(1), host_levels.max(1));
    let (level, slice_and_plane) = (sub % levels, sub / levels);
    let held = level.checked_sub(base)?;
    (held < host_levels).then_some(held + slice_and_plane * host_levels)
}

/// Whether level `host_level` of a host texture of `host` (width, height) is
/// as large as level `level` of a title texture of `title`: a copy the title
/// made into that level then fits it as it fits the title's.
pub(crate) fn same_extent(title: (u64, u32), level: u32, host: (u64, u32), host_level: u32) -> bool {
    let side = |v: u64, l: u32| (v >> l.min(63)).max(1);
    side(title.0, level) == side(host.0, host_level)
        && side(u64::from(title.1), level) == side(u64::from(host.1), host_level)
}

/// The host copy of title texture `this` (made now if need be) and its
/// subresource that holds the title's subresource `sub` ([`host_subresource`]),
/// when that subresource is as large as the title's ([`same_extent`]). `None`:
/// no copy, or the copy does not hold that level (a copy made into it would be
/// one D3D12 refuses: the list does not close, 0x80070057).
#[cfg(windows)]
pub(crate) fn host_target<'a>(
    this: This,
    sub: u32,
) -> Option<(&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource, u32)> {
    use windows::core::Interface;
    let texture = host_resource(this)?;
    let copy = made_copy(this)?;
    // (Replaced between the two: asked again at the next copy.)
    if copy.texture.as_raw() != texture.as_raw() {
        return None;
    }
    let r = resource(this);
    let levels = u32::from(r.desc.mip_levels).max(1);
    // SAFETY: a live texture.
    let d = unsafe { texture.GetDesc() };
    let host_levels = u32::from(d.MipLevels).max(1);
    let slices = if d.Dimension == windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(d.DepthOrArraySize).max(1)
    };
    let planes = crate::device::planes(d.Format.0 as u32)?;
    let host_sub = host_subresource(sub, levels, copy.base, host_levels)?;
    // Each plane contains every array slice (or one slice for a 3D texture).
    (host_sub / host_levels < slices * planes
        && same_extent((r.desc.width, r.desc.height), sub % levels, (d.Width, d.Height), host_sub % host_levels))
    .then_some((texture, host_sub))
}

/// Copies into views placed over a texture the host copied into
/// ([`placed_twins`]) left out because the view's host copy does not hold the
/// level (it begins at a later one) or is laid out otherwise: since the start.
pub(crate) static TWIN_COPIES_LEFT_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes one [`TWIN_COPIES_LEFT_OUT`], said for the first few.
#[cfg(windows)]
pub(crate) fn twin_copy_left_out(twin: This, sub: u32, why: &str) {
    let n = TWIN_COPIES_LEFT_OUT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 16 || n.is_multiple_of(1024) {
        let base = made_copy(twin).map(|c| c.base);
        tracing::info!(
            twin = ?twin,
            subresource = sub,
            base = ?base,
            left_out = n,
            why,
            "a copy into a view placed over a texture the host copied into is left out: its host copy does not hold that level as the title's"
        );
    }
}

/// The resources [`texture_at`] made for views placed where title texture
/// `this` lies, before the host copied into `this`, laid out alike: the same
/// width, height and layers, the same bytes per element or block, and no more
/// levels than `this` (each with its levels).
#[cfg(windows)]
pub(crate) fn placed_twins(this: This) -> Vec<(This, u32)> {
    if this.is_null() || !placed_copied() {
        return Vec::new();
    }
    let Some((at, d)) = texture_memory(this) else {
        return Vec::new();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&d).cast::<[u32; 14]>().read_unaligned() };
    let address = at as u64;
    let block = |f: u32| element(pc_format(f));
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    map.range((address, [0; 14])..=(address, [u32::MAX; 14]))
        .filter(|&((_, k), &r)| {
            r != this as usize
                && (k[4], k[5], k[6]) == (words[4], words[5], words[6])
                && k[7] & 0xFFFF == words[7] & 0xFFFF
                && (1..=words[7] >> 16).contains(&(k[7] >> 16))
                && block(k[8]).is_some()
                && block(k[8]) == block(words[8])
        })
        .map(|((_, k), &r)| (r as This, k[7] >> 16))
        .collect()
}

#[cfg(windows)]
thread_local! {
    /// Per-thread lock-free direct-mapped cache for append-only `PLACED_TEXTURES`
    /// (`VICTORY_PM4_FAST=1`, allocated lazily on first lookup).
    static PLACED_TEX_CACHE: std::cell::RefCell<Option<Box<crate::pm4_fast::PlacedTexCache>>> =
        const { std::cell::RefCell::new(None) };
}

/// Read-only lookup of an existing placed texture resource matching
/// [`texture_at`]'s key rule, without creating or mutating anything.
#[cfg(windows)]
pub(crate) fn texture_at_existing(address: u64, desc: &[u32; 14]) -> Option<This> {
    let key = placed_key(desc);
    // Checked BEFORE fast TLS/mirror caches so RT-ON `placed_copied` never
    // returns a stale placed resource instead of the host-written texture.
    if placed_copied()
        && let Some(written) = crate::texture::host_written_like(address, &key)
    {
        return Some(written);
    }
    if crate::pipeline::pso_lookup_fast() {
        let hash = placed_hash(address, &key);
        if let Some(found) = placed_tls::lookup(hash, address, &key) {
            return Some(found as This);
        }
        let found = placed_fast_lookup(address, &key)?;
        placed_tls::store(hash, address, key, found);
        return Some(found as This);
    }
    let fast = crate::pm4_fast::on();
    if fast {
        if let Some(hit) = PLACED_TEX_CACHE.with_borrow(|c| c.as_ref().and_then(|c| c.get(address, &key))) {
            return Some(hit as This);
        }
    }
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let found = map.get(&(address, key)).copied()?;
    if fast {
        PLACED_TEX_CACHE.with_borrow_mut(|c| {
            c.get_or_insert_with(|| Box::new(crate::pm4_fast::PlacedTexCache::default()))
                .insert(address, key, found);
        });
    }
    Some(found as This)
}

/// From which level on the title texture's host copy was filled, and from
/// which bytes (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_held(resource: This) -> Option<(u32, crate::texture::Digest)> {
    made_copy(resource)?.holds.lock().unwrap_or_else(|e| e.into_inner()).map(|h| (h.from, h.hash))
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
#[cfg(windows)]
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Words 1 and 13 of the description are the filler of its layout
    // (after the dimension, and at the end): the title leaves there what
    // its stack held, and two views of one texture that differed only in
    // them each got a resource and a host copy of their own, on a card
    // that fills at world entry. They are not part of what a texture is.
    // `VICTORY_PLACED_FILLER=1`: kept in the key, as before.
    // Only the diagnostics-only filler-twins tracking below reads `raw`;
    // the functional cache key is `key` alone.
    #[cfg(feature = "diagnostics")]
    let raw = *desc;
    let key = placed_key(desc);
    let pso_fast = crate::pipeline::pso_lookup_fast();
    let hash = if pso_fast { placed_hash(address, &key) } else { 0 };
    let desc = &key;
    // A title texture at that address that the host copied into, laid out
    // alike, is what the view reads: on the console the copy wrote this very
    // memory. A resource of our own for the view was filled from title memory,
    // which the copy never reached (`VICTORY_PLACED_COPIED=1`, off when unset).
    // Checked BEFORE fast TLS/mirror caches so RT-ON `placed_copied` never
    // returns a stale placed resource instead of the host-written texture.
    if placed_copied()
        && let Some(written) = crate::texture::host_written_like(address, desc)
    {
        return Some(written);
    }
    let superseded_active = superseded_on();
    #[cfg(feature = "diagnostics")]
    let can_tls_fast = pso_fast && raw == key;
    #[cfg(not(feature = "diagnostics"))]
    let can_tls_fast = pso_fast;
    if can_tls_fast {
        if let Some(r) = placed_tls::lookup(hash, address, &key)
            && (!superseded_active
                || !resource(r as This).host.superseded.load(std::sync::atomic::Ordering::Relaxed))
        {
            return Some(r as This);
        }
        if let Some(r) = placed_fast_lookup(address, &key)
            && (!superseded_active
                || !resource(r as This).host.superseded.load(std::sync::atomic::Ordering::Relaxed))
        {
            placed_tls::store(hash, address, key, r);
            return Some(r as This);
        }
    }
    let pm4_fast = crate::pm4_fast::on() && !pso_fast;
    #[cfg(not(feature = "diagnostics"))]
    if pm4_fast {
        if let Some(hit) = PLACED_TEX_CACHE.with_borrow(|c| c.as_ref().and_then(|c| c.get(address, desc)))
            && (!superseded_active
                || !resource(hit as This).host.superseded.load(std::sync::atomic::Ordering::Relaxed))
        {
            return Some(hit as This);
        }
    }
    #[cfg(feature = "diagnostics")]
    if pm4_fast && raw == key {
        if let Some(hit) = PLACED_TEX_CACHE.with_borrow(|c| c.as_ref().and_then(|c| c.get(address, desc)))
            && (!superseded_active
                || !resource(hit as This).host.superseded.load(std::sync::atomic::Ordering::Relaxed))
        {
            return Some(hit as This);
        }
    }
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`). Diagnostics builds only: without
    // that feature this whole block -- its mutex, its set, and its O(seen
    // so far at this address) scan on every new raw description -- does
    // not exist, not just "does nothing"; see `PLACED_RAW`.
    #[cfg(feature = "diagnostics")]
    if raw != key {
        let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert((address, raw)) {
            let others = seen.range((address, [0; 14])..=(address, [u32::MAX; 14])).filter(|(_, r)| {
                let mut blank = *r;
                blank[1] = 0;
                blank[13] = 0;
                blank == key
            });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    if let Some(&r) = map.get(&(address, *desc)) {
        if superseded_active {
            use std::sync::atomic::Ordering::Relaxed;
            let res = resource(r as This);
            if res.host.superseded.load(Relaxed) {
                let marked_at = res.host.superseded_marked.load(Relaxed);
                if crate::host::long_ago(marked_at, SUPERSEDED_RACE_MS, 1)
                    && res.host.superseded.swap(false, Relaxed)
                {
                    for (_, &other) in map.range((address, [0; 14])..=(address, [u32::MAX; 14])) {
                        let oh = &resource(other as This).host;
                        oh.superseded.store(false, Relaxed);
                        oh.superseded_sticky.store(true, Relaxed);
                    }
                    drop(map);
                    mark_superseded_sticky(address);
                    if PLACED_TEXTURES_FAST_INIT.load(std::sync::atomic::Ordering::Acquire)
                        && let Some(mirror) = PLACED_TEXTURES_FAST.write().unwrap_or_else(|e| e.into_inner()).as_mut()
                    {
                        mirror.insert((address, *desc), r);
                    }
                    if pso_fast {
                        placed_tls::store(hash, address, *desc, r);
                    } else if pm4_fast {
                        PLACED_TEX_CACHE.with_borrow_mut(|c| {
                            c.get_or_insert_with(|| Box::new(crate::pm4_fast::PlacedTexCache::default()))
                                .insert(address, *desc, r);
                        });
                    }
                    return Some(r as This);
                }
            }
        }
        if PLACED_TEXTURES_FAST_INIT.load(std::sync::atomic::Ordering::Acquire)
            && let Some(mirror) = PLACED_TEXTURES_FAST.write().unwrap_or_else(|e| e.into_inner()).as_mut()
        {
            mirror.insert((address, *desc), r);
        }
        if pso_fast {
            placed_tls::store(hash, address, *desc, r);
        } else if pm4_fast {
            PLACED_TEX_CACHE.with_borrow_mut(|c| {
                c.get_or_insert_with(|| Box::new(crate::pm4_fast::PlacedTexCache::default()))
                    .insert(address, *desc, r);
            });
        }
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    map.insert((address, *desc), out as usize);
    let marked = if superseded_on() {
        collect_superseded_candidates(&map, address, desc, out as usize)
    } else {
        Vec::new()
    };
    // (The table's lock goes before anything below takes it again.)
    drop(map);
    // Over a texture the host copied into, of another block format: its
    // levels from that texture, not from title memory.
    if placed_copied()
        && let Some(source) = crate::texture::host_written_block_like(address, desc)
    {
        crate::texture::seed_later(out, source);
    }
    crate::texture::placed_in_host_written(address, desc);
    placed_inside_target(address, out);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Release);
    if !marked.is_empty() {
        enqueue_superseded(address, out, &marked);
    }
    // Publish into lock-free/read-first fast mirrors only AFTER `host.placed` and
    // alias registration complete.
    if PLACED_TEXTURES_FAST_INIT.load(std::sync::atomic::Ordering::Acquire)
        && let Some(mirror) = PLACED_TEXTURES_FAST.write().unwrap_or_else(|e| e.into_inner()).as_mut()
    {
        mirror.insert((address, *desc), out as usize);
    }
    if pso_fast {
        placed_tls::store(hash, address, *desc, out as usize);
    } else if pm4_fast {
        PLACED_TEX_CACHE.with_borrow_mut(|c| {
            c.get_or_insert_with(|| Box::new(crate::pm4_fast::PlacedTexCache::default()))
                .insert(address, *desc, out as usize);
        });
    }
    Some(out)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
#[cfg(windows)]
fn range_nonempty(range: *const c_void) -> bool {
    if range.is_null() {
        return true;
    }
    let mut raw = [0u8; size_of::<usize>() * 2];
    if !crate::host::read_into(range.cast(), &mut raw) {
        return true;
    }
    let half = size_of::<usize>();
    let begin = usize::from_ne_bytes(raw[..half].try_into().unwrap());
    let end = usize::from_ne_bytes(raw[half..].try_into().unwrap());
    end > begin
}

/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, read: *const c_void, out: *mut *mut u8) -> HRESULT {
    let r = resource(this);
    #[cfg(windows)]
    if crate::card_owner::on() && r.desc.dimension == BUFFER {
        let start = r.data() as u64;
        if range_nonempty(read) {
            crate::shadow::note_buffer_cpu_read(this as usize, start);
        } else {
            crate::shadow::note_buffer_cpu_write(this as usize, start);
        }
    }
    #[cfg(not(windows))]
    let _ = read;
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(r.data()) };
    }
    S_OK
}
extern "system" fn unmap(this: This, _sub: u32, written: *const c_void) {
    #[cfg(windows)]
    if crate::card_owner::on() && !this.is_null() {
        let r = resource(this);
        if r.desc.dimension == BUFFER && range_nonempty(written) {
            crate::shadow::note_buffer_cpu_write(this as usize, r.data() as u64);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, written);
}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
pub(crate) fn test_buffer(width: u64) -> This {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let desc = ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// Under the soft budget the sweep is the card's; over it, copies idle
    /// five seconds go down to it, and never fewer than the card's rule
    /// lets go, nor after longer than its idle time.
    #[test]
    fn past_the_soft_budget_idle_copies_go_down_to_it() {
        let gb = 1u64 << 30;
        // Under or at it: as the card's rule says.
        assert_eq!(soft_keep(6 * gb, 7 * gb, (600_000, u64::MAX)), (600_000, u64::MAX));
        assert_eq!(soft_keep(7 * gb, 7 * gb, (600_000, u64::MAX)), (600_000, u64::MAX));
        // Card with room (below 78 %): 5 s, the bytes over it.
        assert_eq!(soft_keep(9 * gb, 7 * gb, (600_000, u64::MAX)), (SOFT_IDLE_MS, 2 * gb));
        // Card at 78 to 85 % (5 s) or over (1.5 s): the larger of both limits.
        assert_eq!(soft_keep(9 * gb, 7 * gb, (5_000, gb)), (5_000, 2 * gb));
        assert_eq!(soft_keep(9 * gb, 7 * gb, (1_500, 3 * gb)), (1_500, 3 * gb));
        // Host pressure (5 s or 1 s, no byte limit): nothing changes.
        assert_eq!(soft_keep(9 * gb, 7 * gb, (1_000, u64::MAX)), (1_000, u64::MAX));
        assert_eq!(soft_keep(9 * gb, 7 * gb, (5_000, u64::MAX)), (5_000, u64::MAX));
    }

    /// `VICTORY_TEXTURE_SOFT_MB`: unset, `0` or not a number is off.
    #[test]
    fn soft_budget_is_off_unless_a_positive_number() {
        assert_eq!(soft_bytes(None), None);
        assert_eq!(soft_bytes(Some("")), None);
        assert_eq!(soft_bytes(Some("0")), None);
        assert_eq!(soft_bytes(Some("off")), None);
        assert_eq!(soft_bytes(Some(" 4096 ")), Some(4096 << 20));
        assert_eq!(soft_bytes(Some(u64::MAX.to_string().as_str())), Some(u64::MAX));
    }

    // Slot eviction's tests: memory stack by skornuta (skornuta/victory-memory-stack 57fb136,
    // GPL-3.0).

    /// Between the lines nothing starts; over the high one eviction starts
    /// and takes the excess over the low one, a capped step at a time, until
    /// the card is under the low one.
    #[test]
    fn slot_eviction_starts_high_and_stops_low() {
        let (budget, high, low, cap) = (1000, 85, 75, 50);
        // Idle between the lines: nothing.
        assert_eq!(slot_plan(false, budget, 800, high, low, cap), (false, 0));
        assert_eq!(slot_plan(false, budget, 850, high, low, cap), (false, 0));
        // Over the high line: on, down toward the low one, capped.
        assert_eq!(slot_plan(false, budget, 900, high, low, cap), (true, 50));
        assert_eq!(slot_plan(false, budget, 860, high, low, cap), (true, 50));
        // On, between the lines: it goes on (the line it stops at is the low one).
        assert_eq!(slot_plan(true, budget, 800, high, low, cap), (true, 50));
        assert_eq!(slot_plan(true, budget, 770, high, low, cap), (true, 20));
        // Under the low line: off, and it stays off until the high one again.
        assert_eq!(slot_plan(true, budget, 750, high, low, cap), (false, 0));
        assert_eq!(slot_plan(false, budget, 840, high, low, cap), (false, 0));
    }

    /// #3829's figures (RTX 4060 Ti 8 GB, budget 6,910 MB): the queue said
    /// "no room" at 5,365 MB against its line of 5,272 MB while eviction,
    /// without what is kept for card copies (115 MB) and render targets
    /// (629 MB), saw 4,621 MB against its start line of 76 % and never
    /// started. Counted through `counted_use` (`VICTORY_SLOT_EVICT_KEPT`),
    /// eviction starts immediately.
    #[test]
    fn slot_eviction_starts_where_the_queue_says_no_room() {
        let mb = |v: u64| v << 20;
        let (budget, used, free, kept) = (mb(6910), mb(5494), mb(873), mb(115 + 629));
        let line = mb(5272);
        let high = (line * 100 / budget).clamp(50, 97).min(85);
        let low = 75u64.min(high.saturating_sub(6).max(40));
        let queue = counted_use(used, free, kept);
        assert_eq!(queue, mb(5365));
        assert!(queue >= line, "the queue says no room");
        let (on, _) = slot_plan(false, budget, counted_use(used, free, 0), high, low, mb(256));
        assert!(!on, "without what is kept, eviction stays off");
        let (on, need) = slot_plan(false, budget, queue, high, low, mb(256));
        assert!(on, "counted as the queue counts it, eviction starts");
        assert_eq!(need, mb(256), "capped at a pass's bytes");
    }

    /// The look aside walks the table a part at a time: every entry once,
    /// in order, whatever the part's size, and an empty table in one part.
    #[test]
    fn the_table_is_walked_in_parts_every_entry_once() {
        let all: std::collections::BTreeSet<usize> = (0..10_000).map(|i| 0x1000 + i * 0x40).collect();
        for most in [1, 7, 4096, 10_000, 20_000] {
            let (mut seen, mut from, mut parts) = (Vec::new(), 0usize, 0);
            loop {
                let (part, next) = super::table_part(&all, from, most);
                assert!(part.len() <= most);
                seen.extend(part);
                parts += 1;
                match next {
                    Some(next) => from = next,
                    None => break,
                }
            }
            assert_eq!(seen, all.iter().copied().collect::<Vec<_>>(), "parts of {most}");
            assert!(parts <= all.len() / most + 1);
        }
        let (part, next) = super::table_part(&std::collections::BTreeSet::new(), 0, 16);
        assert!(part.is_empty() && next.is_none());
        let top: std::collections::BTreeSet<usize> = [usize::MAX].into();
        assert_eq!(super::table_part(&top, 0, 1), (vec![usize::MAX], None));
    }

    /// A choice made aside is carried out only for textures still in the
    /// table: one freed since is kept (counted), never dereferenced.
    #[cfg(windows)]
    #[test]
    fn a_texture_freed_since_the_look_aside_is_left_alone() {
        use std::sync::atomic::Ordering::Relaxed;
        let job = super::SlotJob {
            need: 1 << 20,
            evict_idle_ms: 5000,
            frames: 4,
            frame: 100,
            cutoff: 50,
            protect_ms: super::PROTECT_MS,
        };
        let kept = super::SLOT_ASIDE[4].load(Relaxed);
        let gone = super::SLOT_ASIDE[3].load(Relaxed);
        // (An address no resource has: must never be read.)
        let slot = crate::descriptor::EvictionSlot { heap: 0x30, heap_id: 1, index: 1, indexed: false, key: 1 };
        let victim = super::SlotVictim { at: 0x10, raw: 0x20, slots: vec![slot] };
        assert_eq!(super::slot_apply(vec![victim], &job, true, true), (0, 0));
        assert!(super::SLOT_ASIDE[4].load(Relaxed) > kept);
        assert_eq!(super::SLOT_ASIDE[3].load(Relaxed), gone);
    }

    /// When another thread holds a descriptor slot's `Made` stripe lock,
    /// slot eviction never blocks and retains the host texture.
    #[cfg(windows)]
    #[test]
    fn slot_eviction_keeps_a_texture_when_a_descriptor_is_busy() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::core::Interface;
        if crate::host::host().is_none() {
            return;
        }
        let null = std::ptr::null();
        let mut image = null;
        let desc = texture(4, 4, 28, 1);
        assert_eq!(create_committed(null, &PROPERTIES, 0, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut image), S_OK);
        let raw = {
            let (host, _) = super::hosted(image, true).expect("test host texture");
            host.texture.as_raw() as usize
        };
        let r = super::resource(image);
        r.host.used.store(crate::host::moment().max(1), Relaxed);
        let job = super::SlotJob { need: 1, evict_idle_ms: 0, frames: 0, frame: 0, cutoff: 0, protect_ms: 0 };
        let result = crate::descriptor::with_texture_eviction_heap(|heap, host| {
            let _busy = host.lock_made_for_test(0);
            let slot = crate::descriptor::EvictionSlot { heap, heap_id: host.id(), index: 0, indexed: false, key: 0 };
            let victim = super::SlotVictim { at: image as usize, raw, slots: vec![slot] };
            super::slot_apply(vec![victim], &job, false, false)
        });
        let still_made = r
            .host
            .made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|(host, _)| host.texture.as_raw() as usize == raw);
        assert_eq!(resource_release(image), 0);
        assert_eq!(result, (0, 0), "a busy descriptor must retain the host texture");
        assert!(still_made);
    }

    /// A descriptor rewritten to another texture or another mip, or
    /// invalidated by `make_again` while still showing the texture, survives
    /// a stale eviction plan.
    #[cfg(windows)]
    #[test]
    fn a_rewritten_texture_descriptor_survives_a_stale_eviction() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::core::Interface;
        if crate::host::host().is_none() {
            return;
        }
        let null = std::ptr::null();
        let make = || {
            let desc = texture(8, 8, 28, 2);
            let mut title = null;
            assert_eq!(create_committed(null, &PROPERTIES, 0, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut title), S_OK);
            title
        };
        let mip1 = [28u32, 4, 0x1688, 0, 1, 1, 0, 0, 0, 0];
        for same_texture in [false, true] {
            let original = make();
            let replacement = if same_texture { original } else { make() };
            let (result, preserved) = crate::descriptor::with_texture_eviction_heap(|heap, host| {
                let handle = crate::descriptor::heap(heap as This).start;
                crate::descriptor::create_srv(null, original, null.cast(), handle);
                assert!(host.mirror(0, handle, true).is_some());
                let raw = {
                    let (texture, _) = super::hosted(original, false).expect("first host texture");
                    assert_eq!(host.shows(0, &texture.texture), Some(true));
                    texture.texture.as_raw() as usize
                };
                let before = crate::descriptor::record_at(handle).unwrap();
                let found = host.slots_showing_checked(&std::collections::HashSet::from([raw]), 0, 0);
                assert_eq!(found.len(), 1);
                let (index, _, key, _, _, _) = found[0];
                let slot = crate::descriptor::EvictionSlot { heap, heap_id: host.id(), index, indexed: false, key };
                let victim = super::SlotVictim { at: original as usize, raw, slots: vec![slot] };

                let next_view: *const [u32; 10] = if same_texture { &mip1 } else { null.cast() };
                crate::descriptor::create_srv(null, replacement, next_view, handle);
                assert!(host.mirror(0, handle, true).is_some());
                assert_ne!(crate::descriptor::record_at(handle).unwrap(), before);
                super::resource(original).host.used.store(crate::host::moment().max(1), Relaxed);
                let job = super::SlotJob { need: 1, evict_idle_ms: 0, frames: 0, frame: 0, cutoff: 0, protect_ms: 0 };
                let result = super::slot_apply(vec![victim], &job, false, false);
                let (texture, _) = super::hosted(replacement, false).expect("replacement host texture");
                let preserved = host.texture_slot_made_from(0, handle)
                    && host.shows(0, &texture.texture) == Some(true);

                let [_, view, generation] = crate::descriptor::record_at(handle).unwrap();
                let current = crate::descriptor::EvictionSlot {
                    heap,
                    heap_id: host.id(),
                    index: 0,
                    indexed: false,
                    key: u64::from(generation) << 32 | u64::from(view),
                };
                let replacement_raw = texture.texture.as_raw() as usize;
                host.clear_made_key_for_test(0);
                assert!(!host.made(0));
                assert_eq!(host.shows(0, &texture.texture), Some(true));
                let mut refs = Vec::new();
                assert_eq!(
                    crate::descriptor::evict_slots_checked(replacement as usize, replacement_raw, std::slice::from_ref(&current), &mut refs),
                    (0, true)
                );
                drop(refs);
                assert!(host.mirror(0, handle, true).is_some());
                let mut refs = Vec::new();
                assert_eq!(
                    crate::descriptor::evict_slots_checked(replacement as usize, replacement_raw, &[current], &mut refs),
                    (1, false)
                );
                drop(refs);
                assert!(!host.made(0));
                (result, preserved)
            });
            if !same_texture {
                assert_eq!(resource_release(replacement), 0);
            }
            assert_eq!(resource_release(original), 0);
            assert_eq!((result, preserved), ((0, 0), true), "same texture: {same_texture}");
        }
    }

    /// Eviction never frees a texture while any command list (simulated by a
    /// live `Arc<HostTexture>` handle, `strong_count > 1`) still references it.
    #[cfg(windows)]
    #[test]
    fn slot_eviction_keeps_a_texture_held_by_an_active_list() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::core::Interface;
        if crate::host::host().is_none() {
            return;
        }
        let null = std::ptr::null();
        let mut image = null;
        let desc = texture(8, 8, 28, 1);
        assert_eq!(create_committed(null, &PROPERTIES, 0, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut image), S_OK);
        // Keep `held_by_list` alive throughout eviction (strong_count == 2).
        let (held_by_list, _) = super::hosted(image, true).expect("test host texture");
        let raw = held_by_list.texture.as_raw() as usize;
        let r = super::resource(image);
        r.host.used.store(crate::host::moment().max(1), Relaxed);
        let job = super::SlotJob { need: 1, evict_idle_ms: 0, frames: 0, frame: 0, cutoff: 0, protect_ms: 0 };
        let victim = super::SlotVictim { at: image as usize, raw, slots: Vec::new() };
        assert_eq!(super::slot_apply(vec![victim], &job, false, false), (0, 0));
        let still_made = r
            .host
            .made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|(host, _)| host.texture.as_raw() as usize == raw);
        assert!(still_made, "host copy held by a list must stay");
        drop(held_by_list);
        assert_eq!(resource_release(image), 0);
    }

    /// When slot eviction does take an idle host texture (`strong_count == 1`),
    /// it defers destruction through `host::retire` (kept alive until queued
    /// and in-flight submissions plus `bury_lag` complete) rather than dropping
    /// the COM texture immediately while the card could still read it.
    #[cfg(windows)]
    #[test]
    fn slot_eviction_retires_instead_of_dropping_while_card_may_use() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::core::Interface;
        if crate::host::host().is_none() {
            return;
        }
        let null = std::ptr::null();
        let mut image = null;
        let desc = texture(8, 8, 28, 1);
        assert_eq!(create_committed(null, &PROPERTIES, 0, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut image), S_OK);
        let (weak, raw) = {
            let (host, _) = super::hosted(image, true).expect("test host texture");
            (std::sync::Arc::downgrade(&host), host.texture.as_raw() as usize)
        };
        let r = super::resource(image);
        r.host.used.store(crate::host::moment().max(1), Relaxed);
        let job = super::SlotJob { need: 1, evict_idle_ms: 0, frames: 0, frame: 0, cutoff: 0, protect_ms: 0 };
        let victim = super::SlotVictim { at: image as usize, raw, slots: Vec::new() };
        let (evicted, bytes) = super::slot_apply(vec![victim], &job, false, false);
        assert_eq!(evicted, 1);
        assert!(bytes > 0);
        assert!(r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none(), "removed from title texture");
        assert!(
            weak.upgrade().is_some(),
            "evicted HostTexture must stay alive in host::retire until GPU submissions bury it"
        );
        assert_eq!(resource_release(image), 0);
    }

    /// Lock-order proof under real multi-threaded contention: one thread
    /// repeatedly acquires `HostHeap::made` then `textures()` (the exact lock
    /// order of `mirror_inner -> texture_at`) while another concurrently runs
    /// `slot_still_victim`, `evictable_slots_checked`, and `slot_apply` on the
    /// same heap, slot, and texture. Must complete with zero deadlock.
    #[cfg(windows)]
    #[test]
    fn slot_eviction_lock_order_never_deadlocks_under_contention() {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        use windows::core::Interface;
        if crate::host::host().is_none() {
            return;
        }
        let null = std::ptr::null();
        let mut image = null;
        let desc = texture(8, 8, 28, 1);
        assert_eq!(create_committed(null, &PROPERTIES, 0, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut image), S_OK);
        let (keep_alive, _) = super::hosted(image, true).expect("test host texture");
        let raw = keep_alive.texture.as_raw() as usize;
        super::resource(image).host.used.store(crate::host::moment().max(1), Relaxed);

        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let at_usize = image as usize;
        let worker = std::thread::spawn(move || {
            crate::descriptor::with_texture_eviction_heap(|heap, host| {
                let null = std::ptr::null();
                let handle = crate::descriptor::heap(heap as This).start;
                crate::descriptor::create_srv(null, at_usize as This, null.cast(), handle);
                assert!(host.mirror(0, handle, true).is_some());
                let found = host.slots_showing_checked(&std::collections::HashSet::from([raw]), 0, 0);
                let key = found.first().map_or(0, |f| f.2);
                let slot = crate::descriptor::EvictionSlot {
                    heap,
                    heap_id: host.id(),
                    index: 0,
                    indexed: false,
                    key,
                };
                let stop = AtomicBool::new(false);
                std::thread::scope(|s| {
                    // Thread A: view-making thread order `Made -> textures()`.
                    s.spawn(|| {
                        while !stop.load(Relaxed) {
                            let _made = host.lock_made_for_test(0);
                            let _all = super::textures();
                            std::hint::spin_loop();
                        }
                    });
                    // Thread B: off-thread / aside slot eviction path.
                    s.spawn(|| {
                        let job = super::SlotJob {
                            need: 1,
                            evict_idle_ms: 0,
                            frames: 0,
                            frame: 0,
                            cutoff: 0,
                            protect_ms: 0,
                        };
                        let raws = std::collections::HashMap::from([(raw, at_usize)]);
                        for _ in 0..250 {
                            let _ = crate::descriptor::evictable_slots_checked(&raws, 0, 0);
                            let victim = super::SlotVictim { at: at_usize, raw, slots: vec![slot] };
                            let _ = super::slot_still_victim(&victim, &job);
                            let _ = super::slot_apply(vec![victim], &job, true, false);
                        }
                        stop.store(true, Relaxed);
                    });
                });
            });
            let _ = done_tx.send(());
        });
        done_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("deadlock between Made->textures() and slot eviction");
        worker.join().unwrap();
        drop(keep_alive);
        assert_eq!(resource_release(image), 0);
    }

    #[test]
    fn the_frame_ring_says_the_frame_at_a_time_back() {
        let ring: std::collections::VecDeque<(u64, u64)> = [(100, 1_000), (114, 2_000), (130, 3_000)].into();
        assert_eq!(frame_at(&ring, 2_500), Some(114));
        assert_eq!(frame_at(&ring, 3_000), Some(130));
        assert_eq!(frame_at(&ring, 999), None, "the ring does not reach back that far");
    }

    /// The oldest copies go first, until their bytes cover the need; the
    /// answer is sorted by address.
    #[test]
    fn the_oldest_copies_covering_the_need_go() {
        let copies = vec![(0x300, 30, 10), (0x100, 10, 10), (0x200, 20, 10), (0x400, 40, 10)];
        assert_eq!(oldest_covering(copies.clone(), 15), vec![0x100, 0x200]);
        assert_eq!(oldest_covering(copies.clone(), 10), vec![0x100]);
        assert_eq!(oldest_covering(copies.clone(), 0), Vec::<usize>::new());
        assert_eq!(oldest_covering(copies, 1000), vec![0x100, 0x200, 0x300, 0x400]);
    }

    /// A slot's table stamp is the frame plus one in 31 bits: "seen since
    /// the cutoff" holds for a frame after it, also across the wrap, and
    /// never for a slot never seen.
    #[test]
    fn a_slot_seen_by_a_table_after_the_cutoff_is_seen_since() {
        use crate::descriptor::host::seen_since;
        let stamp = |frame: u64| (frame as u32).wrapping_add(1) & 0x7fff_ffff;
        assert!(seen_since(stamp(1_000), 900, 1_010));
        assert!(!seen_since(stamp(900), 900, 1_010), "at the cutoff is not after it");
        assert!(!seen_since(stamp(800), 900, 1_010));
        assert!(!seen_since(0, 900, 1_010), "never seen");
        // The read bit set: the same.
        assert!(seen_since(stamp(1_000) | 1 << 31, 900, 1_010));
        // Across the 31-bit wrap.
        let top = (1u64 << 31) - 3;
        assert!(seen_since(stamp(top + 5), top, top + 10));
        assert!(!seen_since(stamp(top - 1), top, top + 10));
    }

    #[test]
    fn a8_unorm_is_not_in_the_r8_typeless_family() {
        // DXGI_FORMAT values: 60 R8_TYPELESS, 61 R8_UNORM, 62 R8_UINT,
        // 63 R8_SNORM, 64 R8_SINT, 65 A8_UNORM. The R8 typeless family is
        // 60..=64; A8_UNORM has no typeless family and cannot be cast to R8,
        // so it must stand alone rather than fold into R8_TYPELESS.
        assert_eq!(family(60), 60);
        for f in 61..=64 {
            assert_eq!(family(f), 60);
        }
        assert_eq!(family(65), 65);
        // Boundaries: 59 belongs to the preceding family, 66 is unmapped.
        assert_eq!(family(59), 53);
        assert_eq!(family(66), 66);
    }

    type Release = extern "system" fn(This) -> u32;
    type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
    type Address = extern "system" fn(This) -> u64;

    const PROPERTIES: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    /// The terrain's page table (unordered access alone, 175 KiB with its
    /// levels) is made with its view; a target, a depth texture, a texture
    /// the title fills, a buffer and a big unordered-access texture wait
    /// for their first use, and a limit of 0 leaves all to wait.
    #[test]
    fn small_unordered_textures_are_made_with_their_views() {
        const MIB: u64 = 1 << 20;
        let with = |d: ResourceDesc, flags: u32| ResourceDesc { flags, ..d };
        let page_table = with(texture(256, 256, 57, 6), 0x4);
        assert!(made_with_view(&page_table, MIB));
        assert!(!made_with_view(&page_table, 0));
        // 256 x 256 x 2 bytes and a third: over 170 KiB, under 175.
        assert!(!made_with_view(&page_table, 170 << 10));
        assert!(made_with_view(&page_table, 175 << 10));
        // Named by the lists that bind them: target, depth, target with unordered access.
        for flags in [0x1, 0x2, 0x5] {
            assert!(!made_with_view(&with(texture(256, 256, 57, 6), flags), MIB), "flags {flags:#x}");
        }
        // Filled by the title: the texture pass makes it.
        assert!(!made_with_view(&texture(256, 256, 57, 6), MIB));
        assert!(!made_with_view(&with(buffer(4096), 0x4), MIB));
        // A full-screen half-float texture (28.8 MiB at 2560x1440) waits.
        assert!(!made_with_view(&with(texture(2560, 1440, 10, 1), 0x4), MIB));
        // Block-compressed: by blocks (1024x1024 BC1 is 512 KiB).
        assert!(made_with_view(&with(texture(1024, 1024, 71, 1), 0x4), 512 << 10));
        assert!(!made_with_view(&with(texture(1024, 1024, 71, 1), 0x4), (512 << 10) - 1));
    }

    fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            format,
            mip_levels: mips,
            layout: 0,
            ..buffer(0)
        }
    }

    #[test]
    #[cfg(windows)]
    fn xor_layouts_are_addressed_at_a_block_boundary() {
        // SW_4KB_S always; the XOR modes (SW_64KB_R_X, SW_64KB_S_X) only at
        // a 64 KiB boundary.
        for (swizzle, bias, addressable) in [(0x105, 0, true), (0x11b, 0, true),
            (0x11b, 256, false), (0x119, 0, true), (0x119, 4096, false)] {
            let desc = ResourceDesc { layout: swizzle, flags: 4, ..texture(256, 256, 41, 1) };
            let bytes = footprint(&desc).unwrap().size as usize;
            let memory = vec![0u8; bytes + 65536 + bias];
            let at = (memory.as_ptr() as usize).next_multiple_of(65536) + bias;
            let mut r = std::ptr::null();
            assert_eq!(create_at_address(std::ptr::null(), at as u64, &desc, 0,
                std::ptr::null(), &PAGEABLE_IIDS[0], &mut r), object::S_OK);
            let destination = title_texture(r).map(|(layout, base, extent)| (layout.addressable(), base, extent));
            assert_eq!(destination, Some((addressable, at, bytes)), "layout {swizzle:#x}, {bias} bytes off");
            assert_eq!(resource_release(r), 0);
        }
    }

    /// A texture made for want of room keeps the small levels only: a
    /// 2048x2048 BC7 chain (a byte a texel) within 256 KiB starts at a
    /// 256x256 level or smaller, never at level 0, and is one the host can
    /// have as level 0; a texture of one level is not cut.
    #[cfg(windows)]
    #[test]
    fn a_small_copy_keeps_only_the_small_levels() {
        const BC7: u32 = 98;
        let desc = texture(2048, 2048, BC7, 12);
        let base = small_base(&desc, 256 << 10);
        assert!((3..12).contains(&base), "base {base}");
        assert_eq!(base, base_level(&desc, base), "a level the host can begin at");
        let layout = &texture_layout(&desc).expect("a console layout").planes[0].layout;
        assert!(layout.bytes_from(read_from(layout, base)) <= 256 << 10);
        assert!(small_base(&desc, 64 << 10) >= base, "less room, smaller copy");
        assert_eq!(small_base(&desc, 1), 0, "even the packed tail exceeds the limit");
        assert_eq!(small_base(&texture(2048, 2048, BC7, 1), 256 << 10), 0);
    }

    fn heap(size: u64) -> This {
        let desc = HeapDesc {
            size,
            properties: PROPERTIES,
            alignment: 0,
            flags: 0,
        };
        let mut heap = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
            S_OK
        );
        heap
    }

    /// Only a resource made at an address the title mapped can lose its
    /// memory while it lives (`crate::texture::staged` asks only of those).
    #[test]
    fn only_resources_at_a_title_address_may_lose_their_memory() {
        let null = std::ptr::null();
        let committed = test_buffer(256);
        assert!(!at_title_address(committed));
        let heap = heap(KIB_64);
        let mut placed = null;
        assert_eq!(create_placed(null, heap, 0, &texture(64, 64, 28, 1), 0, null.cast(), &RESOURCE_IIDS[0], &mut placed), S_OK);
        assert!(!at_title_address(placed));
        let title = vec![0u8; KIB_64 as usize];
        let mut at = null;
        assert_eq!(
            create_at_address(null, title.as_ptr() as u64, &texture(64, 64, 28, 1), 0, null.cast(), &RESOURCE_IIDS[0], &mut at),
            S_OK
        );
        assert!(at_title_address(at));
        assert!(!at_title_address(null));
        for r in [committed, placed, at, heap] {
            slot::<Release>(r, 0x10)(r);
        }
    }

    #[test]
    fn heaps_are_zeroed_aligned_memory() {
        let heap = heap(1 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
        let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
        slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
        // SAFETY: written above.
        assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

        let bad = HeapDesc {
            size: 1 << 20,
            properties: PROPERTIES,
            alignment: 3,
            flags: 0,
        };
        let mut out = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
            E_INVALIDARG
        );
    }

    #[test]
    fn device_setup_heap_properties_and_resources_at_addresses() {
        let device = crate::device::device();
        // GetCustomHeapProperties (0xd0): the struct comes back through the
        // hidden first argument, which is also returned.
        type Custom =
            extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let mut p = PROPERTIES;
        let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
        assert_eq!(back, &raw mut p);
        assert_eq!(
            (
                p.kind,
                p.cpu_pages,
                p.pool,
                p.creation_nodes,
                p.visible_nodes
            ),
            (4, 3, 1, 1, 1),
            "upload: custom, write-back, L0"
        );
        slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
        assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

        // 0x428: a buffer over memory the title owns, as the title asks.
        type At = extern "system" fn(
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let create = slot::<At>(device, 0x428);
        let desc = buffer(0x1_0000);
        let null = std::ptr::null();
        assert_eq!(
            create(
                device,
                address,
                &desc,
                u32::MAX,
                null,
                &RESOURCE_IIDS[0],
                &mut r
            ),
            0
        );
        assert_eq!(slot::<Address>(r, 0x58)(r), address);
        assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        // The title's memory is still there after the release.
        assert_eq!(memory[0xffff], 0);
        assert_ne!(
            create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
            0
        );
    }

    #[test]
    fn sizes_cover_every_mip() {
        let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
        assert_eq!(size(&buffer(256)), Some(KIB_64));
        // Textures take their console layout and its alignment (4 KiB
        // standard swizzle when the description leaves it to the library):
        // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
        // the console.
        let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
        let rgba = texture(256, 256, 28, 0);
        assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
        let bc7 = footprint(&texture(512, 512, 98, 10));
        let console = AllocationInfo {
            size: 0x56000,
            alignment: 0x1000,
        };
        assert_eq!(bc7, Some(console));
        assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
        assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
        // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
        let linear = ResourceDesc {
            layout: 1,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&linear).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            0
        );
        let display = ResourceDesc {
            layout: 0x10a,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&display).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            10
        );

        let mut info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(
            info,
            AllocationInfo {
                size: KIB_64 + size(&descs[1]).unwrap(),
                alignment: KIB_64
            }
        );
        allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
        assert_eq!(info.size, u64::MAX);
    }

    #[test]
    fn upload_footprints_follow_the_pc_rules() {
        let null = std::ptr::null();
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
        let mut footprints = |desc: &ResourceDesc, first, count| {
            let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
            (layouts, rows, sizes, total)
        };
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
        assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
        // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
        // packed row, rounded up to 512.
        assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
        assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
        assert_eq!(t, l[1].offset + 256 * 29 + 200);
        // BC1: rows of 4x4 blocks, 8 bytes each.
        let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
        assert_eq!((r[0], s[0]), (16, 128));
        let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
        assert_eq!(t, u64::MAX, "no second subresource");
    }

    #[test]
    fn upload_footprints_add_the_base_after_placing_bc7_mips() {
        let desc = texture(32, 20, 98, 3);
        // Native GetCopyableFootprints places this BC7 chain at relative
        // offsets 0, 1536 and 2560 regardless of the caller's buffer offset.
        for base in [0, 256, 512, 513] {
            let mut layouts = [NO_FOOTPRINT; 3];
            let mut total = 0;
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                3,
                base,
                layouts.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut total,
            );
            let start = if copy_offsets() { base } else { base.next_multiple_of(512) };
            assert_eq!(layouts.map(|l| l.offset), [start, start + 1536, start + 2560]);
            assert_eq!(total, 2848 + start - base);
        }
    }

    #[test]
    fn footprint_size_only_is_independent_of_the_upload_buffer_base() {
        let desc = texture(32, 20, 98, 3);
        let mut total = 0;
        copyable_footprints(
            std::ptr::null(),
            &desc,
            1,
            2,
            256,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut total,
        );
        // Two mips require 576 bytes, then 448 bytes of padding, then 288 bytes.
        assert_eq!(total, if copy_offsets() { 1312 } else { 1568 });
    }

    #[test]
    fn packed_rgb_copy_footprints_keep_whole_horizontal_pairs() {
        // Native GetCopyableFootprints for a 6x3 texture at byte 256.
        for format in [68, 69] {
            let desc = texture(6, 3, format, 3);
            let mut layouts = [NO_FOOTPRINT; 3];
            let (mut rows, mut sizes, mut total) = ([0; 3], [0; 3], 0);
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                3,
                256,
                layouts.as_mut_ptr(),
                rows.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &mut total,
            );
            if !copy_offsets() {
                assert_eq!(sizes, [12, 6, 2]);
                assert_eq!(layouts.map(|l| l.offset), [512, 1536, 2048]);
                assert_eq!(total, 1794);
                continue;
            }
            assert_eq!(layouts.map(|l| (l.width, l.height)), [(6, 3), (4, 1), (2, 1)]);
            assert_eq!(layouts.map(|l| l.offset), [256, 1280, 1792]);
            assert_eq!(rows, [3, 1, 1]);
            assert_eq!(sizes, [12, 8, 4]);
            assert_eq!(total, 1540);
            let odd = PlacedFootprint { width: 3, height: 3, ..layouts[0] };
            assert_eq!(odd.bytes(), Some(520));
            assert_eq!(odd.host_rows().unwrap().1, [768, 8, 3, 256]);

            // The one-texel-wide second mip still uses four bytes per row.
            let chain = texture(2, 13_000, format, 2);
            assert_eq!(footprint(&chain).unwrap().size, 2 * KIB_64);
        }
    }

    #[cfg(windows)]
    #[test]
    fn packed_view_budget_accounts_for_the_odd_width_pair() {
        let desc = ResourceDesc { flags: 4, ..texture(3, 3, 69, 1) };
        assert_eq!(made_with_view(&desc, 18), !copy_offsets());
        assert!(made_with_view(&desc, 24));
    }

    #[test]
    fn depth_stencil_footprints_follow_the_pc_plane_order() {
        // Native D3D12 reports the same layout for both depth/stencil families
        // and their view formats. Mips vary fastest, then array slices, then planes.
        let expected = [
            (512, 39, 16, 8),
            (4_608, 39, 8, 4),
            (6_656, 39, 16, 8),
            (10_752, 39, 8, 4),
            (12_800, 60, 16, 8),
            (16_896, 60, 8, 4),
            (18_944, 60, 16, 8),
            (23_040, 60, 8, 4),
        ];
        for format in (19..=22).chain(44..=47) {
            let desc = ResourceDesc {
                depth_or_array_size: 2,
                ..texture(16, 8, format, 2)
            };
            let mut layouts = [NO_FOOTPRINT; 8];
            let (mut rows, mut sizes, mut total) = ([0; 8], [0; 8], 0);
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                8,
                512,
                layouts.as_mut_ptr(),
                rows.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &mut total,
            );

            assert_eq!(
                layouts.map(|l| (l.offset, l.format, l.width, l.height)),
                expected,
                "format {format}"
            );
            assert!(
                layouts.iter().all(|l| l.depth == 1 && l.row_pitch == 512),
                "format {format}"
            );
            assert_eq!(rows, [8, 4, 8, 4, 8, 4, 8, 4], "format {format}");
            assert_eq!(sizes, [64, 32, 64, 32, 16, 8, 16, 8], "format {format}");
            assert_eq!(total, 24_072, "format {format}");
            assert!(subresource(&desc, 8).is_none(), "format {format}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn host_texture_oom_cools_down_then_recovers() {
        use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
        use windows::core::Error;

        // Isolate the renderer-wide OOM backoff from parallel test windows.
        const CHILD: &str = "VICTORY_TEST_HOST_TEXTURE_OOM";
        if std::env::var_os(CHILD).is_none() {
            for mode in ["0", "1"] {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        "resource::tests::host_texture_oom_cools_down_then_recovers",
                        "--nocapture",
                    ])
                    .env(CHILD, "1")
                    .env("VICTORY_TEX_RETRY_AFTER_OOM", mode)
                    .env("VICTORY_LAZY_TEXTURES", "1")
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "{}{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            return;
        }
        let new_image = || {
            let null = std::ptr::null();
            let mut image = null;
            assert_eq!(
                create_committed(
                    null,
                    &PROPERTIES,
                    0,
                    &texture(4, 4, 28, 1),
                    0,
                    null.cast(),
                    &RESOURCE_IIDS[0],
                    &mut image
                ),
                S_OK
            );
            Held(image)
        };
        let image = new_image();
        let first = hosted_with(image.get(), true, |_, _, _, _| {
            Err(Error::from_hresult(E_OUTOFMEMORY))
        });
        if std::env::var("VICTORY_TEX_RETRY_AFTER_OOM").unwrap() == "0" {
            assert!(matches!(first, Ok(None)));
            assert!(!host_waits(image.get()));
            assert!(matches!(hosted_with(image.get(), true, |_, _, _, _| panic!("disabled retry")), Ok(None)));
            return;
        }
        assert!(
            host_waits(image.get()),
            "the temporarily refused texture lost its waiting slots"
        );
        assert!(first.is_err());
        assert!(
            hosted_with(image.get(), true, |_, _, _, _| panic!(
                "retried during cooldown"
            ))
            .is_err()
        );
        let stop = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while crate::residency::upload_refused() {
            assert!(std::time::Instant::now() < stop);
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        // A second allocation failure renews the cooldown and keeps the same resource pending.
        assert!(hosted_with(image.get(), true, |_, _, _, _| Err(Error::from_hresult(E_OUTOFMEMORY))).is_err());
        assert!(host_waits(image.get()));
        let stop = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while crate::residency::upload_refused() {
            assert!(std::time::Instant::now() < stop);
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        if crate::host::host().is_some() {
            let copy = host_copy(image.get()).expect("a later allocation should reach the adapter");
            assert!(std::sync::Arc::ptr_eq(
                &copy,
                &made_copy(image.get()).unwrap()
            ));
            assert!(!host_waits(image.get()));
        }
        let invalid = new_image();
        let rejected = hosted_with(invalid.get(), true, |_, _, _, _| {
            Err(Error::from_hresult(E_INVALIDARG))
        });
        assert!(matches!(rejected, Ok(None)));
        assert!(!host_waits(invalid.get()));
        assert!(matches!(
            hosted_with(invalid.get(), true, |_, _, _, _| panic!(
                "retried bad desc"
            )),
            Ok(None)
        ));
    }

    #[test]
    fn texflicker_res_retry_transient_policy_and_residency_recovery() {
        use std::ffi::OsStr;
        use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, E_OUTOFMEMORY};
        use windows::core::Error;

        // Isolate the renderer-wide OOM/residency backoff from parallel tests.
        const CHILD: &str = "VICTORY_TEST_RES_RETRY_TRANSIENT";
        if std::env::var_os(CHILD).is_none() {
            assert!(!res_retry_transient_from(None));
            assert!(!res_retry_transient_from(Some(OsStr::new(""))));
            assert!(!res_retry_transient_from(Some(OsStr::new("0"))));
            assert!(res_retry_transient_from(Some(OsStr::new("1"))));
            if std::env::var_os("VICTORY_RES_RETRY_TRANSIENT").is_none() {
                assert!(!res_retry_transient());
            }

            // Legacy (`retry_oom = false, retry_transient = false`): never retries.
            assert!(!is_transient_texture_error(false, false, E_OUTOFMEMORY.0, false));
            assert!(!is_transient_texture_error(false, false, E_FAIL.0, true));
            // `VICTORY_TEX_RETRY_AFTER_OOM` alone: OOM only, not MakeResident failure.
            assert!(is_transient_texture_error(true, false, E_OUTOFMEMORY.0, false));
            assert!(!is_transient_texture_error(true, false, E_FAIL.0, true));
            // `VICTORY_RES_RETRY_TRANSIENT=1`: OOM and MakeResident failures retry;
            // invalid-desc and device-removed errors latch permanently.
            assert!(is_transient_texture_error(false, true, E_OUTOFMEMORY.0, false));
            assert!(is_transient_texture_error(false, true, E_FAIL.0, true));
            assert!(!is_transient_texture_error(false, true, E_INVALIDARG.0, false));
            assert!(!is_transient_texture_error(false, true, 0x887A_0005_u32 as i32, true));
            assert!(!is_transient_texture_error(false, true, 0x887A_0006_u32 as i32, true));

            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "resource::tests::texflicker_res_retry_transient_policy_and_residency_recovery",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("VICTORY_RES_RETRY_TRANSIENT", "1")
                .env("VICTORY_LAZY_TEXTURES", "1")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        assert!(res_retry_transient());
        let new_image = || {
            let null = std::ptr::null();
            let mut image = null;
            assert_eq!(
                create_committed(
                    null,
                    &PROPERTIES,
                    0,
                    &texture(4, 4, 28, 1),
                    0,
                    null.cast(),
                    &RESOURCE_IIDS[0],
                    &mut image,
                ),
                S_OK
            );
            Held(image)
        };
        let image = new_image();
        let first = hosted_with(image.get(), true, |_, _, _, _| {
            NOT_RESIDENT.set(true);
            Err(Error::from_hresult(E_FAIL))
        });
        assert!(first.is_err(), "MakeResident failure must defer instead of latching permanently");
        assert!(host_waits(image.get()), "deferred texture must stay eligible for retry");
        // Meanwhile an invalid-desc error without NOT_RESIDENT still latches permanently.
        let bad = new_image();
        let rejected = hosted_with(bad.get(), true, |_, _, _, _| Err(Error::from_hresult(E_INVALIDARG)));
        assert!(matches!(rejected, Ok(None)));
        assert!(!host_waits(bad.get()), "invalid descriptor must permanently refuse");
    }

    /// A 4x4 texture filled from a title buffer through our list and queue,
    /// then read back from the host GPU.
    #[cfg(windows)]
    #[test]
    fn buffer_data_reaches_the_host_texture() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const COPY_DEST: u32 = 0x400;
        let (mut image, mut source) = (null, null);
        let rgba = texture(4, 4, 28, 1);
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &rgba,
                COPY_DEST,
                null.cast(),
                iid,
                &mut image
            ),
            S_OK
        );
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &buffer(1024),
                0,
                null.cast(),
                iid,
                &mut source
            ),
            S_OK
        );
        let (data, _) = buffer_bytes(source).unwrap();
        // SAFETY: the buffer holds 1024 bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        let queue_iid = guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let allocator_iid = guid(
            0x6102dee4,
            0xaf59,
            0x4b09,
            [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
        );
        let list_iid = guid(
            0x5b160d0f,
            0xac1b,
            0x4185,
            [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
        );
        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
            S_OK
        );
        assert_eq!(
            crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
            S_OK
        );
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list),
            S_OK
        );

        #[repr(C)]
        struct Location {
            resource: This,
            kind: u32,
            footprint: PlacedFootprint,
        }
        let rows = PlacedFootprint {
            offset: 0,
            format: 28,
            width: 4,
            height: 4,
            depth: 1,
            row_pitch: 256,
        };
        let to = Location {
            resource: image,
            kind: 0,
            footprint: PlacedFootprint { offset: 0, ..rows },
        };
        let from = Location {
            resource: source,
            kind: 1,
            footprint: rows,
        };
        type Copy =
            extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
        slot::<Copy>(list, 0x80)(list, &to, 0, 0, 0, &from, null.cast());
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);

        // Read the host texture back into a readback buffer.
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        let host_image = host_resource(image).unwrap();
        let back = host.new_list().unwrap();
        let (_, before) = host_transition(image, 0x800).unwrap();
        // The upload list holds the texture until it is reset.
        assert!(std::sync::Arc::strong_count(&host_copy(image).unwrap()) > 2);
        use windows::core::Interface;
        let out_to = Location {
            resource: readback.as_raw().cast_const().cast(),
            kind: 1,
            footprint: rows,
        };
        let out_from = Location {
            resource: host_image.as_raw().cast_const().cast(),
            kind: 0,
            footprint: to.footprint,
        };
        // SAFETY: an open list, live resources, locations in the host layout.
        unsafe {
            back.list.ResourceBarrier(&[crate::host::transition(
                host_image,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            back.list.CopyTextureRegion(
                (&raw const out_to).cast(),
                0,
                0,
                0,
                (&raw const out_from).cast(),
                None,
            );
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 16], bytes[at..at + 16], "row {row}");
        }
    }

    /// A 16-bit depth texture the title also asks unordered access for gets
    /// a colour twin, and the host copies one into the other, both ways: a
    /// pattern put into the twin is copied to the depth texture, the twin
    /// is overwritten with zeros, and the pattern comes back from the depth
    /// texture. A copy the host does not allow ends the test (with the
    /// debug layer's message under `VICTORY_D3D12_DEBUG=1` in a diagnostics
    /// build).
    #[cfg(windows)]
    #[test]
    fn a_depth_texture_and_its_twin_copy_into_each_other() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 55, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // Both R16 typeless: one a depth texture, one with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (53, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four 16-bit texels, 256 bytes apart as copies place
        // them: the pattern, then as many zeros.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..8 {
                pattern[row * 256 + b] = (1 + row * 8 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(2048).unwrap();
        // SAFETY: the buffer's mapping, 2048 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024);
            std::ptr::write_bytes(data.add(1024), 0, 1024);
        }
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();

        // A texture's one subresource; the four rows of a buffer at `offset`.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, offset: u64| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT(53),
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let (written, tested, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;
        let list = host.new_list().unwrap();
        // SAFETY: an open list and live resources; the two textures are one
        // size in one format family.
        unsafe {
            let l = &list.list;
            // The pattern into the twin, the twin into the depth texture.
            l.ResourceBarrier(&[moved(twin, written, dest), moved(host_depth, tested, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 0), None);
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyResource(host_depth, twin);
            // Zeros over the twin, then the depth texture back into it.
            l.ResourceBarrier(&[moved(twin, source, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 1024), None);
            l.ResourceBarrier(&[moved(host_depth, dest, source)]);
            l.CopyResource(twin, host_depth);
            // The twin read back; both textures to the states they had.
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyTextureRegion(&rows(&readback, 0), 0, 0, 0, &whole(twin), None);
            l.ResourceBarrier(&[
                moved(twin, source, written),
                moved(host_depth, source, tested),
            ]);
        }
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 8], pattern[at..at + 8], "row {row}");
        }
    }

    /// A depth texture with a stencil plane that the title also asks
    /// unordered access for gets a twin of the stencil plane, and what
    /// shaders write there is in the stencil plane once the list is closed:
    /// a pattern put into the twin is read back from the plane.
    #[cfg(windows)]
    #[test]
    fn a_stencil_planes_twin_reaches_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 45, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // R24G8 typeless with depth, R8 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (60, 4));

        // Four rows of four texels, 256 bytes apart as copies place them.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..4 {
                pattern[row * 256 + b] = (1 + row * 4 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            // Room for the rows as the host places them (512 bytes apart
            // for the stencil plane on NVIDIA, not 256).
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        // How the host lays the stencil plane (subresource 1) out in a buffer.
        let mut plane = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query writing one footprint.
        unsafe {
            host.device
                .GetCopyableFootprints(&d, 1, 1, 0, Some(&mut plane), None, None, None);
        }
        let pattern_rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(60),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };

        // A subresource of a texture; rows of a buffer.
        let whole = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;

        // The pattern into the twin, where a shader would write it.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(twin, written, dest)]);
            l.CopyTextureRegion(&whole(twin, 0), 0, 0, 0, &rows(&upload, pattern_rows), None);
            l.ResourceBarrier(&[moved(twin, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twin: closing it copies the
        // twin into the stencil plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The stencil plane read back from the state the list left it in.
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources; a whole subresource.
        unsafe {
            let l = &back.list;
            l.ResourceBarrier(&[moved(host_depth, state, source)]);
            let (to, from) = (rows(&readback, plane), whole(host_depth, 1));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            l.ResourceBarrier(&[moved(host_depth, source, state)]);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 4096 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 4096,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 4096)
        };
        let pitch = plane.Footprint.RowPitch as usize;
        for row in 0..4 {
            let (at, from) = (row * pitch, row * 256);
            assert_eq!(read[at..at + 4], pattern[from..from + 4], "row {row}");
        }
    }

    /// The depth plane of a depth-stencil texture is drawn from the plane's
    /// twin when the list that wrote the twin closes: class numbers are put
    /// into the twin of a texture in the console's 16-bit depth-stencil
    /// format, and draws with the depth test "equal" at the depth the
    /// title's lighting computes for a class (the number times the float
    /// nearest 1/65535) then cover the texels of that class and no other.
    #[cfg(windows)]
    #[test]
    fn a_depth_planes_twin_is_drawn_into_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        use windows::core::s;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 118, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(plane) = twin_plane_resource(depth) else {
            return; // these twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), plane.GetDesc()) };
        // R24G8 typeless with depth, R16 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four class numbers (16 bits each), 256 bytes apart
        // as copies place them. 128 and 129 are the classes whose 24-bit
        // depth lies nearest a half step.
        const CLASSES: [u16; 16] = [
            8, 65, 128, 129, 65, 8, 129, 128, 0, 255, 65, 64, 129, 130, 8, 65,
        ];
        let mut pattern = vec![0u8; 1024];
        for (i, class) in CLASSES.into_iter().enumerate() {
            let at = i / 4 * 256 + i % 4 * 2;
            pattern[at..at + 2].copy_from_slice(&class.to_le_bytes());
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        // The colour target the draws cover: 4x4, 8 bits a texel.
        let target = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(61),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a texture.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let rows_of = |format: i32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(format),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };
        // A texture's one subresource; rows of a buffer.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest, tested, drawn) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let moved = crate::host::transition;

        // The class numbers into the twin, where a shader would write them.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(plane, written, dest)]);
            l.CopyTextureRegion(&whole(plane), 0, 0, 0, &rows(&upload, rows_of(53)), None);
            l.ResourceBarrier(&[moved(plane, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twins: closing it draws the
        // depth plane's twin into the plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The draws: a triangle over the target at the depth of a class,
        // as the title's lighting places its rectangles.
        const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants = 1, b0)"
cbuffer Drawn : register(b0) { uint number; };
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float z = float(number) * asfloat(0x37800080);
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, z, 1.0);
}
float4 lit() : SV_Target { return 1.0; }
"#;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(SOURCE, s!("lit"), s!("ps_5_1")).unwrap();
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT(61);
        // SAFETY: plain creation; the description points at live data.
        let (signature, pipeline) = unsafe {
            let signature: ID3D12RootSignature =
                host.device.CreateRootSignature(0, &vs[..]).unwrap();
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&signature),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // As the title's lighting: test "equal", nothing written.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT(45),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState =
                host.device.CreateGraphicsPipelineState(&desc).unwrap();
            (signature, pipeline)
        };
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let colour = host.rtv(Some(&target), None);
        let depth_view = host.dsv(
            host_depth,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT(45),
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            }),
        );
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources and views.
        unsafe {
            let l = &back.list;
            if state != tested {
                l.ResourceBarrier(&[moved(host_depth, state, tested)]);
            }
            l.ClearRenderTargetView(colour, &[0.0; 4], None);
            l.SetGraphicsRootSignature(&signature);
            l.SetPipelineState(&pipeline);
            l.OMSetRenderTargets(1, Some(&colour), false, Some(&depth_view));
            l.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            l.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            // Classes 65 and 129 are drawn; the others are not.
            for class in [65u32, 129] {
                l.SetGraphicsRoot32BitConstant(0, class, 0);
                l.DrawInstanced(3, 1, 0, 0);
            }
            l.ResourceBarrier(&[moved(&target, drawn, source)]);
            let (to, from) = (rows(&readback, rows_of(61)), whole(&target));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for (i, class) in CLASSES.into_iter().enumerate() {
            let covered = read[i / 4 * 256 + i % 4] != 0;
            let drawn = matches!(class, 65 | 129);
            assert_eq!(covered, drawn, "texel {i}, class {class}");
        }
    }

    #[test]
    fn committed_and_placed_resources_map_at_their_gpu_address() {
        let null = std::ptr::null();
        let mut committed = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut committed,
        );
        assert_eq!(hr, S_OK);
        let mut data = std::ptr::null_mut();
        assert_eq!(
            slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
            S_OK
        );
        assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
        // SAFETY: the buffer is at least 256 zeroed bytes.
        assert_eq!(unsafe { *data.add(255) }, 0);
        assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

        let heap = heap(4 * KIB_64);
        let place = |offset, desc: &ResourceDesc, out: &mut This| {
            create_placed(
                null,
                heap,
                offset,
                desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                out,
            )
        };
        let mut placed = null;
        assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
        // SAFETY: a heap we made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
        assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
        let mut other = null;
        assert_eq!(
            place(4 * KIB_64, &buffer(1), &mut other),
            E_INVALIDARG,
            "past the end"
        );
        assert_eq!(
            place(100, &buffer(1), &mut other),
            E_INVALIDARG,
            "misaligned"
        );
        // The resource keeps the heap alive.
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
    }

    #[test]
    fn reserve_tracks_budget_and_bounds_first_uploads() {
        use FirstUpload::*;
        let memory = Some([100, 80, 0, 0]);
        assert_eq!(reserve_cap(10, memory, 30), Some(40));
        assert_eq!(reserve_cap(10, Some([55, 80, 0, 0]), 30), Some(0));
        assert_eq!(reserve_cap(10, None, 30), None);
        assert_eq!(reserve_cap(10, Some([0; 4]), 30), None);
        let face = first_upload_decision_with(Some([1000, 740, 0, 0]), 10, false, false, 128, 450, || 0);
        assert_eq!(face, Allow);
        assert_eq!(reserve_decision(face, 10, memory, 30, 10, Some(50)), Allow);
        assert_eq!(reserve_decision(face, 10, memory, 30, 11, Some(50)), KeepFree);
        assert_eq!(reserve_decision(face, 10, memory, 30, 10, Some(39)), ExplicitBudget);
        for value in [None, Some("0")] {
            let keep = parse_keep_free(value);
            assert_eq!(reserve_cap(keep, memory, 30), None);
            for prior in [Allow, ExplicitBudget, NoMemory, AllowanceOff, FilledCeiling, WholeCard] {
                assert_eq!(reserve_decision(prior, keep, memory, 30, 100, Some(20)), prior);
            }
        }
    }

    #[test]
    fn texture_floor_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        assert_eq!(texture_floor_bytes(None), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(4 * GIB)), GIB);
        assert_eq!(texture_floor_bytes(Some(6 * GIB)), 6 * GIB / 4);
        assert_eq!(texture_floor_bytes(Some(8 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(12 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(24 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(32 * GIB)), 2 * GIB);
    }

    /// The texture queue's line: the budget less 768 MiB or 5 %, never under
    /// 90 % of it.
    #[test]
    fn room_line_follows_the_budget() {
        const MIB: u64 = 1 << 20;
        // 10,600 MB: 768 MiB free (92.8 %), not 1,060 MB.
        assert_eq!(line_for(10_600 * MIB), 9_832 * MIB);
        // 24 GB: 5 % free.
        assert_eq!(line_for(24_000 * MIB), 22_800 * MIB);
        // 6 GB: 90 % (768 MiB would be more than a tenth).
        assert_eq!(line_for(6_000 * MIB), 6_000 * MIB / 100 * 90);
        assert_eq!(line_for(0), 0);
    }

    /// `VICTORY_TEXTURE_SUPERSEDED` is strictly opt-in (OFF by default).
    #[cfg(windows)]
    #[test]
    fn hitch_polish_superseded_default_off() {
        assert!(!superseded_on());
        assert!(superseded_line().is_none());
    }

    /// A placed texture is superseded by one of another width, height or
    /// layers at its address; another format or fewer mips is a view of the
    /// same texture. Sticky/hot addresses always return `Out`.
    #[test]
    fn hitch_polish_superseded_shape_and_look_policy() {
        use SupersededLook::{Later, Now, Out};
        let bc7 = [3, 0, 0x10000, 0, 256, 0, 256, 9 << 16 | 1, 98, 1, 0, 0, 0, 0];
        let mut bc3 = bc7;
        bc3[8] = 77;
        bc3[7] = 11 << 16 | 1;
        bc3[2] = 0;
        bc3[13] = 0xdead;
        assert!(!other_shape(&bc7, &bc3));
        let mut wider = bc7;
        wider[4] = 512;
        assert!(other_shape(&bc7, &wider));
        let mut huge = bc7;
        huge[5] = 1;
        assert!(other_shape(&bc7, &huge));
        let mut taller = bc7;
        taller[6] = 128;
        assert!(other_shape(&bc7, &taller));
        let mut layers = bc7;
        layers[7] = 9 << 16 | 6;
        assert!(other_shape(&bc7, &layers));

        assert_eq!(superseded_look(true, false, 7, true, false, true), Now);
        assert_eq!(superseded_look(true, false, 7, true, false, false), Later);
        // Sticky/hot ping-pong address is never evicted as superseded.
        assert_eq!(superseded_look(true, true, 7, true, false, true), Out);
        assert_eq!(superseded_look(false, false, 7, true, false, true), Out);
        assert_eq!(superseded_look(true, false, 0, true, false, true), Out);
        assert_eq!(superseded_look(true, false, 7, false, false, true), Out);
        assert_eq!(superseded_look(true, false, 7, true, true, true), Out);
        assert_eq!(SUPERSEDED_IDLE_GONE_MS, 6_000);
        assert_eq!(SUPERSEDED_IDLE_FRAMES, 16);
        assert_eq!(SUPERSEDED_BACK_MS, 10_000);
    }

    /// Per-sweep batch caps bound evictions, bytes, and elapsed time so
    /// reclaiming superseded copies never stalls a frame.
    #[test]
    fn hitch_polish_superseded_batch_pacing_caps() {
        assert!(superseded_batch_allows(0, 0, 0));
        assert!(superseded_batch_allows(SUPERSEDED_BATCH_MAX - 1, SUPERSEDED_BATCH_BYTES - 1, SUPERSEDED_BATCH_BUDGET_US - 1));
        assert!(!superseded_batch_allows(SUPERSEDED_BATCH_MAX, 0, 0));
        assert!(!superseded_batch_allows(0, SUPERSEDED_BATCH_BYTES, 0));
        assert!(!superseded_batch_allows(0, 0, SUPERSEDED_BATCH_BUDGET_US));
    }

    /// Ping-pong / resurrected addresses become sticky, stopping repeated
    /// eviction-remake thrashing, and queue deduplication stays O(1).
    #[cfg(windows)]
    #[test]
    fn hitch_polish_superseded_sticky_and_dedup() {
        use std::sync::atomic::Ordering::Relaxed;
        let addr_ok: u64 = 0x7000_BEEF_1111_0000;
        let addr_sticky: u64 = 0x7000_BEEF_2222_0000;
        let desc_a = ResourceDesc {
            dimension: 3, alignment: 0x10000, width: 256, height: 256,
            depth_or_array_size: 1, mip_levels: 1, format: 98,
            sample_count: 1, sample_quality: 0, layout: 0, flags: 0,
        };
        let mut desc_b = desc_a;
        desc_b.width = 512;
        let key_a: [u32; 14] = unsafe { std::ptr::from_ref(&desc_a).cast::<[u32; 14]>().read_unaligned() };
        let key_b: [u32; 14] = unsafe { std::ptr::from_ref(&desc_b).cast::<[u32; 14]>().read_unaligned() };

        let mut ra = std::ptr::null();
        let mut rb = std::ptr::null();
        assert_eq!(create_at_address(std::ptr::null(), addr_ok, &desc_a, 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut ra), S_OK);
        assert_eq!(create_at_address(std::ptr::null(), addr_ok, &desc_b, 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut rb), S_OK);

        let mut map = std::collections::BTreeMap::new();
        map.insert((addr_ok, key_a), ra as usize);
        map.insert((addr_ok, key_b), rb as usize);

        // Non-sticky address collects the superseded sibling and queues it once.
        let cands = collect_superseded_candidates(&map, addr_ok, &key_b, rb as usize);
        assert_eq!(cands, vec![ra as usize]);
        enqueue_superseded(addr_ok, rb, &cands);
        assert!(resource(ra).host.superseded.load(Relaxed));
        assert!(resource(ra).host.superseded_queued.load(Relaxed));
        // Calling enqueue again does not push a duplicate into SUPERSEDED_DUE.
        let before = SUPERSEDED_DUE.lock().unwrap_or_else(|e| e.into_inner()).len();
        enqueue_superseded(addr_ok, rb, &cands);
        let after = SUPERSEDED_DUE.lock().unwrap_or_else(|e| e.into_inner()).len();
        assert_eq!(before, after);

        // Once an address is marked sticky, neither collect nor enqueue supersedes it.
        let mut rc = std::ptr::null();
        let mut rd = std::ptr::null();
        assert_eq!(create_at_address(std::ptr::null(), addr_sticky, &desc_a, 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut rc), S_OK);
        assert_eq!(create_at_address(std::ptr::null(), addr_sticky, &desc_b, 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut rd), S_OK);
        mark_superseded_sticky(addr_sticky);
        assert!(is_superseded_sticky(addr_sticky));
        enqueue_superseded(addr_sticky, rd, &[rc as usize]);
        assert!(!resource(rc).host.superseded.load(Relaxed));
        assert!(resource(rd).host.superseded_sticky.load(Relaxed));
        // And collect_superseded_candidates sees the sticky bit on the sibling.
        let mut smap = std::collections::BTreeMap::new();
        smap.insert((addr_sticky, key_a), rc as usize);
        smap.insert((addr_sticky, key_b), rd as usize);
        assert!(collect_superseded_candidates(&smap, addr_sticky, &key_a, rc as usize).is_empty());
        assert!(resource(rc).host.superseded_sticky.load(Relaxed));

        // Clean up the test entry from SUPERSEDED_DUE and release test resources.
        SUPERSEDED_DUE.lock().unwrap_or_else(|e| e.into_inner()).retain(|&x| x != ra as usize);
        resource_release(ra);
        resource_release(rb);
        resource_release(rc);
        resource_release(rd);
    }

    #[test]
    fn ram_stack_superseded_sticky_pacing_and_default_off() {
        hitch_polish_superseded_default_off();
        hitch_polish_superseded_shape_and_look_policy();
        hitch_polish_superseded_batch_pacing_caps();
        hitch_polish_superseded_sticky_and_dedup();
    }

    /// Unsupported frame generation uses the conservative 80% cap, and once
    /// frame generation runs on 16 GB+ cards (>=13 GiB budget) its VRAM
    /// headroom is not subtracted a second time.
    #[test]
    fn darner_vram_framegen_16gb_room_line() {
        const MIB: u64 = 1 << 20;
        let tiny = 5_221 * MIB;
        assert_eq!(room_line_for(tiny, Some(86), true, false, false), tiny / 100 * 80);
        assert_eq!(room_line_for(tiny, Some(86), true, true, false), tiny / 100 * 86);
        assert_eq!(room_line_for(tiny, Some(86), false, false, false), tiny / 100 * 86);

        let big = 14_705 * MIB;
        // Before FG runs, and on a 12 GB card, the launcher's conservative % stays.
        assert_eq!(room_line_for(big, Some(80), true, true, false), big / 100 * 80);
        assert_eq!(room_line_for(big, Some(74), true, true, false), big / 100 * 74);
        let small = 11_000 * MIB;
        assert_eq!(room_line_for(small, Some(80), true, true, true), small / 100 * 80);
        // A percent the player set (no reserve) is kept as it is.
        assert_eq!(room_line_for(big, Some(80), false, true, true), big / 100 * 80);
        // Running on a 16 GB card: the normal line less 512 MB.
        let line80 = room_line_for(big, Some(80), true, true, true);
        assert_eq!(line80, line_for(big) - 512 * MIB);
        assert!(line80 > 12_964 * MIB);
        let line74 = room_line_for(big, Some(74), true, true, true);
        assert_eq!(line74, line_for(big) - 512 * MIB);
    }

    /// The room kept for render targets goes once the world's targets are
    /// made and have stopped growing, and comes back when they grow again.
    #[test]
    fn room_for_targets_is_given_up_once_they_settle() {
        const MIB: u64 = 1 << 20;
        let most = 3072 * MIB;
        // Before the world: kept, however long.
        assert_eq!(targets_kept(most, 652 * MIB, 300_000, 20_000), 2420 * MIB);
        // On 8 GB GPUs / Series S / DLSS, world targets settle around 1,185-1,450 MB.
        assert_eq!(targets_kept(most, 1185 * MIB, 25_000, 20_000), 0);
        // The world's first frames: still growing.
        assert_eq!(targets_kept(most, 2083 * MIB, 5_000, 20_000), 989 * MIB);
        // Settled: nothing kept.
        assert_eq!(targets_kept(most, 2432 * MIB, 20_000, 20_000), 0);
        // The 1706x960 Quality render scale settles below half the reserve.
        // It still made its targets, so the unused part goes back; otherwise
        // every texture that has never been uploaded is refused at the
        // whole-card budget and its slot draws black.
        assert_eq!(targets_kept(most, 1402 * MIB, 60_000, 20_000), 0);
        assert_eq!(targets_kept(most, 1402 * MIB, 5_000, 20_000), 1670 * MIB);
        // `VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS=0`: kept as before.
        assert_eq!(targets_kept(most, 2432 * MIB, 600_000, 0), 640 * MIB);

        // Growth of 64 MiB restarts the clock; less does not.
        assert_eq!(targets_seen(2000 * MIB, 1_000, 2050 * MIB, 9_000), (2000 * MIB, 1_000));
        assert_eq!(targets_seen(2000 * MIB, 1_000, 2064 * MIB, 9_000), (2064 * MIB, 9_000));
        // A fall lowers the record without restarting it, so growing back
        // counts as growth.
        let (last, since) = targets_seen(2400 * MIB, 1_000, 1000 * MIB, 9_000);
        assert_eq!((last, since), (1000 * MIB, 1_000));
        assert_eq!(targets_seen(last, since, 2400 * MIB, 30_000), (2400 * MIB, 30_000));
    }

    /// The room kept for render targets follows the most they have held,
    /// not a flat 3,072 MB.
    #[test]
    fn room_for_targets_follows_their_peak() {
        const MIB: u64 = 1 << 20;
        let most = 3072 * MIB;
        // The SeriesS profile on an 8 GB card: the targets stay at 390 MB,
        // and 195 MB is kept where the flat reserve kept 2,682 MB.
        assert_eq!(targets_kept_from_peak(most, 390 * MIB, 390 * MIB), 195 * MIB);
        // A world's first frames: half as much again as their peak so far.
        assert_eq!(targets_kept_from_peak(most, 650 * MIB, 650 * MIB), 325 * MIB);
        // 1440p: the peak passes what the switch allows; never more than it.
        assert_eq!(targets_kept_from_peak(most, 2900 * MIB, 2900 * MIB), 172 * MIB);
        // A scene's targets given back: the peak still holds what they may want.
        assert_eq!(targets_kept_from_peak(most, 0, 2900 * MIB), most);
        // Nothing made yet: at least 256 MiB.
        assert_eq!(targets_kept_from_peak(most, 0, 0), 256 * MIB);
    }

    /// A placed texture viewed from a later level has a host copy of that
    /// and the smaller levels; a view from an earlier one gets another.
    #[cfg(windows)]
    #[test]
    fn a_placed_texture_is_kept_from_the_level_viewed() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() || !held_only() {
            return;
        }
        // 256x256 BC7, nine levels, 4 KiB blocks.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = placed_bytes(&desc).unwrap();
        let part = placed_bytes_from(&desc, 2).unwrap();
        assert!(part * 8 < whole, "{part} of {whole}");
        assert_eq!(placed_bytes_from(&desc, 0), Some(whole));
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        let texture = texture_at(at as u64, &desc).unwrap();
        want_level(texture, 2);
        let copy = host_copy(texture).unwrap();
        // SAFETY: a live texture.
        let d = unsafe { copy.texture.GetDesc() };
        assert_eq!((copy.base, d.Width, d.Height, d.MipLevels), (2, 64, 64, 7));
        let host = crate::host::host().unwrap();
        // SAFETY: d is the live host copy's D3D12 description.
        let expected = unsafe { crate::pool::placement(&host.device, &d, true) }.unwrap();
        assert_eq!(first_upload_place(&desc, at as u64, 2), Some(expected));
        want_level(texture, 5);
        assert_eq!(host_copy(texture).unwrap().serial, copy.serial);
        want_level(texture, 0);
        let more = host_copy(texture).unwrap();
        // SAFETY: as above.
        let d = unsafe { more.texture.GetDesc() };
        assert_eq!((more.base, d.Width, d.MipLevels), (0, 256, 9));
        assert!(more.serial != copy.serial && more.grown.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[cfg(windows)]
    #[test]
    fn a_pressure_copy_regrows_after_room_returns() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

        const CHILD: &str = "VICTORY_TEST_PRESSURE_REGROWTH";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "resource::tests::a_pressure_copy_regrows_after_room_returns"])
                .env(CHILD, "1")
                .env("VICTORY_SMALL_WHEN_FULL", "1")
                .env("VICTORY_SMALL_COPY_KB", "256")
                .env("VICTORY_LEVELS_ON_DEMAND", "0")
                .env("VICTORY_HELD_LEVELS", "1")
                .env("VICTORY_LAZY_TEXTURES", "1")
                .env_remove("VICTORY_TEXTURE_BUDGET_MB")
                .env_remove("VICTORY_ALIAS_COPY")
                .output().unwrap();
            assert!(output.status.success(), "{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            return;
        }
        let desc = [3u32, 0, 0, 0, 2048, 0, 2048, 0xc_0001, 98, 1, 0, 0x105, 0, 0];
        let size = placed_bytes(&desc).unwrap() as usize;
        // SAFETY: private allocation held until this child exits.
        let at = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!at.is_null());
        let image = texture_at(at as u64, &desc).unwrap();
        assert!(make_small(image));
        assert_eq!(small_waiting(), 1);
        want_level(image, 0);
        let coarse = crate::host::host().map(|_| host_copy(image).unwrap());
        if let Some(copy) = &coarse {
            assert!(copy.base > 0 && copy.pressure_copy.load(Relaxed));
            want_level(image, 0);
            assert_eq!(host_copy(image).unwrap().serial, copy.serial);
        }
        assert_eq!(grow_small(size as u64), 1);
        assert_eq!(small_waiting(), 0);
        if let Some(coarse) = coarse {
            let full = host_copy(image).unwrap();
            assert_eq!(full.base, 0);
            assert_ne!(full.serial, coarse.serial);
            assert!(full.grown.load(Relaxed));
        }
        // A title-filled view sharing its address with a host-written target must use the alias path.
        let null = std::ptr::null();
        let mut target = null;
        let alias_desc = [3u32, 0, 0, 0, 4, 0, 4, 0x1_0001, 67, 1, 0, 0x105, 0, 0];
        let alias = texture_at(at as u64, &alias_desc).unwrap();
        let target_desc = ResourceDesc { flags: 4, format: 42, ..resource(alias).desc };
        assert_eq!(create_at_address(null, at as u64, &target_desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut target), S_OK);
        assert!(is_aliased(alias));
        assert!(!make_small(alias));
        assert_eq!(small_waiting(), 0);
        resource_release(target);
    }

    /// Once render targets settle, their reserve must stop vetoing the first
    /// upload of a slot that still draws black. The whole-card guard stays.
    #[test]
    fn first_upload_decision_lets_settled_targets_stop_vetoing_faces() {
        const MIB: u64 = 1 << 20;
        let budget = 6794 * MIB;
        let used = 5842 * MIB;
        let blocks = 539 * MIB;
        let buffers = 149 * MIB;
        let targets = 0;
        let counted = used.saturating_sub(blocks) + buffers + targets;
        let filled = 5023 * MIB;
        let reserve = 12 * MIB;
        let ceiling = super::room_line(budget).saturating_add(128 * MIB).min(budget / 100 * 80);
        assert!(filled + reserve < ceiling, "{filled} + {reserve} >= {ceiling}");
        assert!(counted + reserve < budget, "{counted} + {reserve} >= {budget}");
        assert_eq!(
            super::first_upload_decision(
                Some([budget, used, blocks, buffers]),
                reserve,
                false,
                false,
                128,
                filled,
                counted,
                blocks
            ),
            super::FirstUpload::Allow
        );
    }

    /// Replays the fresh retest's 00:06:25 room line exactly. The world's
    /// targets had settled at 1,402 MiB, below the old half-of-3,072 floor,
    /// so 1,532 MiB was still counted as kept for them. That alone pushed the
    /// old whole-card sum over the budget and refused 53,235 first uploads in
    /// five seconds. A placed texture of one MiB fits in the 468 MiB of free
    /// texture blocks, so it commits no new card memory and must not be refused
    /// for a reserve that is not spent.
    #[test]
    fn settled_targets_were_the_whole_card_veto_in_the_fresh_retest() {
        const MIB: u64 = 1 << 20;
        let budget = 6729 * MIB;
        let used = 5717 * MIB;
        let blocks = 468 * MIB;
        let buffers = 158 * MIB;
        let filled = 1707 * MIB;
        let reserve = 1 * MIB;
        let old_targets = 1532 * MIB;
        let counted_old = used - blocks + buffers + old_targets;
        let counted_new = used - blocks + buffers + super::targets_kept(
            3072 * MIB,
            1402 * MIB,
            60_000,
            20_000,
        );
        assert!(counted_old >= budget, "{counted_old} < {budget}");
        assert!(counted_new < budget, "{counted_new} >= {budget}");
        assert_eq!(
            super::first_upload_decision(
                Some([budget, used, blocks, buffers]),
                reserve,
                false,
                false,
                128,
                filled,
                counted_old,
                blocks
            ),
            super::FirstUpload::Allow
        );
        assert_eq!(
            super::first_upload_decision(
                Some([budget, used, blocks, buffers]),
                reserve,
                false,
                false,
                128,
                filled,
                counted_new,
                blocks
            ),
            super::FirstUpload::Allow
        );
        // The guard is not gone: a texture that needs a new block and would
        // take the card past its budget is still refused.
        let big = blocks + (budget - used) + 1;
        assert!(big > blocks && used + (big - blocks) >= budget);
        assert_eq!(
            super::first_upload_decision(
                Some([budget, used, blocks, buffers]),
                big,
                false,
                false,
                128,
                filled,
                counted_new,
                blocks
            ),
            super::FirstUpload::WholeCard
        );
    }

    /// The 00:47:46 line of the latest retest: the card was already over its
    /// budget, but 893 MiB of the texture heaps were free. Small first uploads
    /// were refused at the whole-card budget in that window while their faces
    /// drew black, though a placed texture would not have grown the card's use.
    #[test]
    fn a_full_card_with_free_texture_blocks_still_admits_faces() {
        const MIB: u64 = 1 << 20;
        let budget = 7070 * MIB;
        let used = 7743 * MIB;
        let free_blocks = 893 * MIB;
        let buffers = 59 * MIB;
        let targets = 407 * MIB;
        let filled = 1922 * MIB;
        let reserve = 1 * MIB;
        let counted = used - free_blocks + buffers + targets;
        assert!(used >= budget && free_blocks >= reserve);
        assert_eq!(
            super::first_upload_decision(
                Some([budget, used, 0, 0]),
                reserve,
                false,
                false,
                128,
                filled,
                counted,
                free_blocks
            ),
            super::FirstUpload::Allow
        );
        // The window's cap is the free blocks, not zero from `budget - counted`.
        let cap = super::first_upload_headroom_from(
            Some([budget, used, 0, 0]),
            reserve,
            128,
            filled,
            counted,
            free_blocks,
        );
        assert_eq!(cap, free_blocks - reserve);
    }

    /// After the stale reserve is gone, the fresh retest still held 25,717
    /// first uploads at 00:09:20 though every hard guard said `Allow`. The
    /// flat 128 MiB window cap was the only remaining gate; the real headroom
    /// under the 80% ceiling and the budget was 957 MiB. The window now uses
    /// that headroom unless the user set an explicit cap.
    #[test]
    fn first_upload_window_uses_the_hard_ceiling_headroom_from_the_retest() {
        const MIB: u64 = 1 << 20;
        let budget = 7029 * MIB;
        let used = 6072 * MIB;
        let filled = 1831 * MIB;
        let reserve = 1 * MIB;
        assert_eq!(
            super::first_upload_headroom_from(Some([budget, used, 0, 0]), reserve, 128, filled, used, 0),
            957 * MIB - reserve
        );
        // The old flat cap would have let only 128 MiB through, 87% less.
        assert!(128 * MIB * 7 < 957 * MIB);
    }

    /// Each guard that can refuse a never-uploaded slot is named, so a log
    /// can say whether the ceiling, the whole card, or a switch held it back.
    #[test]
    fn first_upload_decision_names_the_bound_that_refused_it() {
        const MIB: u64 = 1 << 20;
        let budget = 7051 * MIB;
        let memory = Some([budget, 6172 * MIB, 539 * MIB, 149 * MIB]);
        let ceiling = super::room_line(budget).saturating_add(128 * MIB).min(budget / 100 * 80);
        assert_eq!(
            super::first_upload_decision(memory, 0, false, true, 128, 0, 0, 0),
            super::FirstUpload::ExplicitBudget
        );
        assert_eq!(
            super::first_upload_decision(None, 0, false, false, 128, 0, 0, 0),
            super::FirstUpload::NoMemory
        );
        assert_eq!(
            super::first_upload_decision(memory, 0, false, false, 0, 0, 0, 0),
            super::FirstUpload::AllowanceOff
        );
        assert_eq!(
            super::first_upload_decision(memory, 0, false, false, 128, ceiling, 0, 0),
            super::FirstUpload::FilledCeiling
        );
        // 880 MiB past the 6,172 MiB in use needs a new block and reaches the
        // 7,051 MiB budget; a byte that fits in free blocks would not.
        assert_eq!(
            super::first_upload_decision(memory, 880 * MIB, false, false, 128, 0, 0, 0),
            super::FirstUpload::WholeCard
        );
        assert_eq!(
            super::first_upload_decision(memory, 0, true, false, 128, ceiling, budget, 0),
            super::FirstUpload::Allow
        );
    }

    /// Upstream a38716d9's case (issue #1496: 17,043 MiB in use against a
    /// 14,767 MiB budget, 16 MiB "free" in texture blocks): a 256 KiB first
    /// upload with no free range that wide is refused over budget, one that
    /// fits a range is not, and under the budget the range is not asked.
    /// (`room_for_first_upload` asks it only when `room` said no.)
    #[test]
    fn an_over_budget_card_refuses_faces_with_no_free_range_for_them() {
        const MIB: u64 = 1 << 20;
        let (budget, used, reserve) = (14767 * MIB, 17043 * MIB, 256 << 10);
        assert!(super::widest_refuses(budget, used, reserve, 64 << 10));
        assert!(!super::widest_refuses(budget, used, reserve, 1 << 20));
        assert!(!super::widest_refuses(budget, budget - 1, reserve, 0));
    }

    /// Upstream #1772's test of [`super::idle_sweep_policy`].
    #[test]
    fn idle_sweep_policy_keeps_vram_eviction_active_under_host_pressure() {
        use super::idle_sweep_policy;
        // Neither card nor host pressured: card's relaxed 10-minute rule.
        assert_eq!(idle_sweep_policy(None, (600_000, u64::MAX)), (600_000, u64::MAX, false));
        // Only host pressured: unmapped-only sweep at host_idle.
        assert_eq!(idle_sweep_policy(Some(1_000), (600_000, u64::MAX)), (1_000, u64::MAX, true));
        assert_eq!(idle_sweep_policy(Some(5_000), (600_000, u64::MAX)), (5_000, u64::MAX, true));
        // Both card (vram_keep_below) and host pressured: card eviction wins.
        assert_eq!(idle_sweep_policy(Some(1_000), (0, 256 << 20)), (0, 256 << 20, false));
        assert_eq!(idle_sweep_policy(Some(5_000), (5_000, 128 << 20)), (5_000, 128 << 20, false));
        // Both card (short idle_ms) and host pressured: card eviction wins.
        assert_eq!(idle_sweep_policy(Some(1_000), (5_000, u64::MAX)), (5_000, u64::MAX, false));
        assert_eq!(idle_sweep_policy(Some(5_000), (1_000, u64::MAX)), (1_000, u64::MAX, false));
    }

    /// `VICTORY_FIRST_UPLOAD_UNDER_BUDGET_MB`: the owner's 20:45:04 line
    /// (11,740 MB in use, budget 10,912 MB, 64 MB free in texture blocks)
    /// was "allowed" by `first_upload_decision` for an upload that fits in
    /// the free blocks; under the switch it is refused, and the same upload
    /// at the start of play (10,219 MB in use, budget 10,925 MB) is not.
    #[test]
    fn first_uploads_kept_under_the_budget() {
        const MIB: u64 = 1 << 20;
        let (budget, used, free) = (10912 * MIB, 11740 * MIB, 64 * MIB);
        let memory = Some([budget, used, 0, 0]);
        assert_eq!(
            super::first_upload_decision(memory, MIB, false, false, 128, 7038 * MIB, 0, free),
            super::FirstUpload::Allow
        );
        assert!(super::over_budget_after(budget, used, MIB, 256 * MIB));
        assert!(!super::over_budget_after(10925 * MIB, 10219 * MIB, MIB, 256 * MIB));
        // At the margin itself: refused only past it.
        assert!(!super::over_budget_after(budget, budget - 257 * MIB, MIB, 256 * MIB));
        assert!(super::over_budget_after(budget, budget - 256 * MIB, MIB, 256 * MIB));
    }

    /// PORT-REVIEW finding 11: the margin charges the card memory the
    /// upload needs that is not committed yet, as its own pool answers.
    /// A 1 MiB face that fits a committed hole is not held at the budget;
    /// one that needs a new 64 MiB block is, even where its own bytes would
    /// pass; without a pool answer the title bytes are charged, as before.
    #[test]
    fn first_upload_margin_charges_new_memory_alone() {
        const MIB: u64 = 1 << 20;
        let margin = 256 * MIB;
        let (budget, used) = (10912 * MIB, 11740 * MIB);
        // Over the budget, fits a hole of its own pool: allowed.
        assert!(!super::margin_refuses(budget, used, MIB, Some(0), margin));
        // Needs a new block: refused.
        assert!(super::margin_refuses(budget, used, MIB, Some(64 * MIB), margin));
        // No pool answer: its bytes charged whole (the old decision).
        assert!(super::margin_refuses(budget, used, MIB, None, margin));
        for (u, r) in [(budget - 257 * MIB, MIB), (budget - 256 * MIB, MIB), (budget, 0), (0, MIB)] {
            assert_eq!(super::margin_refuses(budget, u, r, None, margin), super::over_budget_after(budget, u, r, margin));
        }
        // 200 MiB under the budget: its 1 MiB passes the margin, the block
        // it would make does not.
        let used = budget - 200 * MIB - margin;
        assert!(!super::margin_refuses(budget, used, MIB, None, margin));
        assert!(super::margin_refuses(budget, used, MIB, Some(256 * MIB), margin));
        assert!(!super::margin_refuses(budget, used, MIB, Some(64 * MIB), margin));
        // An unpooled texture adds its host bytes, which may exceed its
        // title bytes: those are charged.
        assert!(super::margin_refuses(budget, budget - margin - MIB, MIB / 2, Some(2 * MIB), margin));
    }

    /// PORT-REVIEW finding 4: a shader view's resource is classified and
    /// sized from one copy of its description, the same answers the three
    /// separate reads gave (`buffer_bytes`, `title_fills`, `texture_bytes`).
    #[test]
    fn shader_view_looks_from_one_description() {
        use super::{ShaderViewLooks, shader_view_looks};
        let (_, texture) = super::readback_test_descriptions();
        // flags 4 (unordered access): the host writes it.
        assert_eq!(shader_view_looks(&texture), ShaderViewLooks::HostFilled);
        let filled = super::ResourceDesc { flags: 0, ..texture };
        let bytes = super::footprint(&filled).map(|f| f.size);
        assert!(bytes.is_some_and(|b| b >= 256 * 256 * 4));
        assert_eq!(shader_view_looks(&filled), ShaderViewLooks::Texture(bytes));
        // A render target or depth texture: host-filled too.
        assert_eq!(shader_view_looks(&super::ResourceDesc { flags: 1, ..texture }), ShaderViewLooks::HostFilled);
        assert_eq!(shader_view_looks(&super::ResourceDesc { flags: 2, ..texture }), ShaderViewLooks::HostFilled);
        let buffer = super::ResourceDesc { dimension: super::BUFFER, height: 1, format: 0, flags: 0, ..texture };
        assert_eq!(shader_view_looks(&buffer), ShaderViewLooks::Buffer);
    }

    #[test]
    fn first_upload_early_answers_do_not_query_a_pool() {
        use super::FirstUpload::*;
        let budget = 10_500 << 20;
        let memory = Some([budget, budget, 0, 0]);
        for (memory, room, limit, allowance, filled, expected) in [
            (memory, true, false, 128, 0, Allow),
            (memory, false, true, 128, 0, ExplicitBudget),
            (None, false, false, 128, 0, NoMemory),
            (memory, false, false, 0, 0, AllowanceOff),
            (memory, false, false, 128, budget, FilledCeiling),
        ] {
            assert_eq!(super::first_upload_decision_with(memory, 1, room, limit, allowance, filled, || {
                panic!("early answer queried the pool")
            }), expected);
        }
    }

    /// The small textures apart (`VICTORY_POOL_SMALL_APART=1`): the two
    /// failure cases of COMBO.md section 3 and the second review's
    /// counterexample, at the card's budget with the ordinary room closed.
    /// `new_bytes` is what the upload's own pool says it adds
    /// (`crate::pool::first_upload_fit`): none if a range of its pool takes
    /// it, a 64 MiB block if not.
    #[test]
    fn first_uploads_ask_their_own_pool() {
        use super::{FirstUpload, first_upload_decision, first_upload_decision_with};
        const MIB: u64 = 1 << 20;
        const BLOCK: u64 = 64 * MIB;
        let budget = 10500 * MIB;
        let at_budget = Some([budget, budget, 0, 0]);
        let filled = 5000 * MIB;
        let decide = |memory, reserve: u64, room_ok, free, new_bytes: Option<u64>| {
            first_upload_decision_with(memory, reserve, room_ok, false, 128, filled, || {
                new_bytes.unwrap_or_else(|| reserve.saturating_sub(free))
            })
        };
        // 1. A free 64 MiB block of the small ones, no regular room, a 256
        // KiB small texture: refused on the regular credit (3d21dcf8) though
        // its pool has room; allowed when its pool answers.
        let small = 256 << 10;
        assert_eq!(first_upload_decision(at_budget, small, false, false, 128, filled, 0, 0), FirstUpload::WholeCard);
        assert_eq!(decide(at_budget, small, false, BLOCK, Some(0)), FirstUpload::Allow);
        // 2. 64 MiB free in the regular blocks, no hole in the small ones,
        // the same small texture: the aggregate credit lets it in, and its
        // pool makes a new block; its own pool says a block, refused.
        assert_eq!(first_upload_decision(at_budget, small, false, false, 128, filled, 0, BLOCK), FirstUpload::Allow);
        assert_eq!(decide(at_budget, small, false, 0, Some(BLOCK)), FirstUpload::WholeCard);
        // 3. A regular 4 MiB texture with only a small block free (second
        // review of 6db3be7b): refused when its pool answers.
        let regular = 4 * MIB;
        assert_eq!(first_upload_decision(at_budget, regular, false, false, 128, filled, 0, BLOCK), FirstUpload::Allow);
        assert_eq!(decide(at_budget, regular, false, 0, Some(BLOCK)), FirstUpload::WholeCard);
        // A regular texture its own pool takes is allowed at the budget.
        assert_eq!(decide(at_budget, regular, false, BLOCK, Some(0)), FirstUpload::Allow);
        // Under the budget by more than a block, growth is allowed as before.
        let below = Some([budget, budget - 200 * MIB, 0, 0]);
        assert_eq!(decide(below, regular, false, 0, Some(BLOCK)), FirstUpload::Allow);
        // ... and not by less: the block is charged whole, not the texture.
        let near = Some([budget, budget - 32 * MIB, 0, 0]);
        assert_eq!(decide(near, small, false, 0, Some(BLOCK)), FirstUpload::WholeCard);
        // An allocation of its own adds its own bytes.
        assert_eq!(decide(near, regular, false, 0, Some(regular)), FirstUpload::Allow);
        // The room open: allowed whatever the pools say (both values of
        // `room_ok`).
        assert_eq!(decide(at_budget, regular, true, 0, Some(BLOCK)), FirstUpload::Allow);
        // `None`: exactly the decision without the switch.
        for (memory, reserve, free) in [(at_budget, small, 0), (at_budget, small, BLOCK), (near, regular, 0)] {
            assert_eq!(
                decide(memory, reserve, false, free, None),
                first_upload_decision(memory, reserve, false, false, 128, filled, 0, free)
            );
        }
    }

    /// Fork PR #1336 (CwWwWwW, f8fab6fb): the source a placed view aliases
    /// is held while the caller copies it: the title may let go of its own
    /// reference between the lookup and the copy (or a recording thread
    /// may), and the copy still needs it.
    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn an_alias_source_is_held_after_the_title_releases_it() {
        use std::sync::atomic::Ordering::Relaxed;

        let Some(_host) = crate::host::host() else {
            return;
        };
        let null = std::ptr::null();
        let mut source = null;
        let mut view = null;
        let source_desc = ResourceDesc {
            flags: 4,
            ..texture(4, 4, 42, 1)
        };
        assert_eq!(
            create_committed(null, &PROPERTIES, 0, &source_desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut source),
            S_OK
        );
        assert_eq!(
            create_at_address(null, resource(source).data() as u64, &texture(4, 4, 67, 1), 0, null.cast(), &RESOURCE_IIDS[0], &mut view),
            S_OK
        );
        resource(view).host.placed.store(true, Relaxed);
        assert!(is_aliased(view), "the lookup alone finds it too");
        let held = alias_of(view).expect("an alias source");
        assert_eq!(held.get(), source);
        // The title lets go: the pin, not the title's reference, keeps the
        // source (and the copy about to be made from it) alive.
        resource_release(source);
        assert!(host_resource(held.get()).is_some(), "a held source is still copyable");
        assert!(textures().contains(&(source as usize)), "the held source is not freed");
        drop(held);
        assert!(!textures().contains(&(source as usize)), "the last reference frees it");
        resource_release(view);
    }

    /// A target the title made another target at the same memory after is
    /// told apart from the newest one there, and both count as made and as
    /// released (the memory line's census, #791).
    #[test]
    fn a_target_with_a_newer_one_at_its_memory_is_superseded() {
        use std::sync::atomic::Ordering::Relaxed;

        let Some(_host) = crate::host::host() else {
            return;
        };
        let null = std::ptr::null();
        // Unordered access: a texture the host writes, not one the title fills.
        let target = ResourceDesc { flags: 4, ..texture(4, 4, 28, 1) };
        assert!(!fills(&target));
        let [made, released] = TARGET_TEXTURES.each_ref().map(|n| n.load(Relaxed));
        let (mut older, mut newer) = (null, null);
        assert_eq!(
            create_committed(null, &PROPERTIES, 0, &target, 0, null.cast(), &RESOURCE_IIDS[0], &mut older),
            S_OK
        );
        let at = resource(older).data() as u64;
        assert_eq!(
            create_at_address(null, at, &target, 0, null.cast(), &RESOURCE_IIDS[0], &mut newer),
            S_OK
        );
        let newest = TARGETS_AT.read().unwrap_or_else(|e| e.into_inner()).clone();
        assert!(superseded(&newest, older as usize, at), "the older one");
        assert!(!superseded(&newest, newer as usize, at), "the newest one");
        assert!(!superseded(&newest, older as usize, at + 4096), "no target there");
        // (Other tests make and release textures meanwhile: at least ours.)
        assert!(TARGET_TEXTURES[0].load(Relaxed) >= made + 2);
        resource_release(newer);
        resource_release(older);
        assert!(TARGET_TEXTURES[1].load(Relaxed) >= released + 2);
    }

    /// Regression test (fails on pre-fix `VICTORY_NOT_ZEROED` which returned
    /// level 1 for every `fills(desc)` texture): partially mapped / streamed
    /// textures (`fully_written=false`) and pre-upload sampling (`show_after=false`)
    /// MUST stay zeroed (level 0) so un-uploaded texels never expose VRAM garbage.
    #[test]
    fn not_zeroed_level_rejects_partial_and_unshown_textures() {
        let title_filled = texture(256, 256, 28, 4);
        assert!(fills(&title_filled));
        assert_eq!(not_zeroed_level(&title_filled, false, true), 0, "partially filled texture must be zeroed");
        assert_eq!(not_zeroed_level(&title_filled, true, false), 0, "show_after=false texture must be zeroed");
        assert_eq!(not_zeroed_level(&title_filled, false, false), 0);
        assert_eq!(not_zeroed_level(&title_filled, true, true), 1, "fully written + show_after=true qualifies for level 1");

        let render_target = ResourceDesc { flags: 1, ..texture(256, 256, 28, 1) };
        assert!(!fills(&render_target));
        assert_eq!(not_zeroed_level(&render_target, false, false), 2);

        let depth = ResourceDesc { flags: 2, ..texture(256, 256, 40, 1) };
        assert_eq!(not_zeroed_level(&depth, false, false), 2);

        let uav = ResourceDesc { flags: 4, ..texture(256, 256, 28, 1) };
        assert_eq!(not_zeroed_level(&uav, true, true), 0, "UAV must never be not-zeroed");
    }

    #[test]
    fn cutscene_keep_free_pool_fit_oom_default_and_wake_hysteresis() {
        const MIB: u64 = 1 << 20;
        // BUG #3: transient OOM retry defaults ON when unset, off only for "0".
        assert!(tex_retry_after_oom_for(None));
        assert!(tex_retry_after_oom_for(Some("")));
        assert!(tex_retry_after_oom_for(Some("1")));
        assert!(!tex_retry_after_oom_for(Some("0")));
        assert!(!tex_retry_after_oom_for(Some(" 0 ")));

        // BUG #4/#7: at the KEEP_FREE_MB=512 ceiling (5.8 GB used / 6.3 GB budget),
        // allocations that fit in freed ripe pool holes or an already-resident host
        // copy (`added_card_bytes == Some(0)`) are admitted instead of deadlocking,
        // while allocations that grow DXGI `used` past `budget - keep_free` are refused.
        let keep = 512 * MIB;
        let memory = Some([6300 * MIB, 5800 * MIB, 0, 0]);
        let total = 4800 * MIB;
        let upload = 16 * MIB;
        assert_eq!(
            reserve_decision_with_pool(FirstUpload::Allow, keep, memory, total, upload, None, || None),
            FirstUpload::KeepFree,
            "unknown added bytes past keep_free must still be refused"
        );
        assert_eq!(
            reserve_decision_with_pool(FirstUpload::Allow, keep, memory, total, upload, None, || Some(16 * MIB)),
            FirstUpload::KeepFree,
            "allocation committing new card VRAM past keep_free must be refused"
        );
        assert_eq!(
            reserve_decision_with_pool(FirstUpload::Allow, keep, memory, total, upload, None, || Some(0)),
            FirstUpload::Allow,
            "texture fitting inside freed pool hole or existing host copy costs 0 card bytes and must be admitted"
        );
        // Explicit budget cap still vetoes even when added_card_bytes == Some(0).
        assert_eq!(
            reserve_decision_with_pool(FirstUpload::Allow, keep, memory, total, upload, Some(total), || Some(0)),
            FirstUpload::ExplicitBudget
        );

        // Pool-hole wake hysteresis: wakes immediately on +256 KiB eviction growth,
        // lowers tracked watermark when holes shrink so the next eviction wakes again,
        // avoids per-frame thrashing when steady, and wakes every 30 frames while >= 64 KiB exists.
        assert_eq!(pool_holes_wake_due(32 << 10, 0, 10, 0), (false, 32 << 10));
        assert_eq!(pool_holes_wake_due(4 * MIB, 0, 10, 0), (true, 4 * MIB));
        // Holes filled down to 128 KiB -> no wake, watermark drops to 128 KiB.
        assert_eq!(pool_holes_wake_due(128 << 10, 4 * MIB, 11, 10), (false, 128 << 10));
        // Next eviction opens a 1 MiB hole -> >= 128 KiB + 256 KiB -> immediate wake!
        assert_eq!(pool_holes_wake_due(1 * MIB, 128 << 10, 12, 10), (true, 1 * MIB));
        // Steady 1 MiB hole -> no thrash on frame 13, periodic wake on frame 42 (+30).
        assert_eq!(pool_holes_wake_due(1 * MIB, 1 * MIB, 13, 12), (false, 1 * MIB));
        assert_eq!(pool_holes_wake_due(1 * MIB, 1 * MIB, 42, 12), (true, 1 * MIB));
    }

    #[cfg(windows)]
    #[test]
    fn placed_host_covers_tracks_character_cloth_low_to_high_mip_upgrade() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(_host) = crate::host::host() else { return };
        // 512x512 BC7 10-mip placed texture (character clothing).
        let desc = [3u32, 0, 0, 0, 512, 0, 512, 0xa_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = placed_bytes(&desc).unwrap() as usize;
        // SAFETY: test-owned committed memory kept for the process.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        let addr = at as u64;
        assert!(!placed_host_covers(&desc, addr, 0));

        let tex = texture_at(addr, &desc).unwrap();
        want_level(tex, 3);
        let low = host_copy(tex).unwrap();
        assert!(low.base > 0, "low-res cloth starts at a coarse mip base");
        assert!(placed_host_covers(&desc, addr, 3), "coarse host copy covers mip 3");
        assert!(!placed_host_covers(&desc, addr, 0), "coarse host copy does NOT cover sharp mip 0");

        // High-res mip 0 arrives -> want_level(tex, 0) upgrades host copy to base 0.
        want_level(tex, 0);
        let sharp = host_copy(tex).unwrap();
        assert_eq!(sharp.base, 0);
        assert!(placed_host_covers(&desc, addr, 0), "sharp base-0 host copy covers mip 0");
        assert_eq!(
            placed_added_card_bytes(&desc, addr, 0),
            Some(0),
            "flipping another slot to an already-resident sharp mip 0 adds 0 card bytes"
        );
    }

    /// Replays Mode 16 (`VICTORY_TEXTURE_KEEP_FREE_MB=512`) on an 8 GB VRAM card
    /// pinned at 5.8/6.4 GiB: textures fitting in already-committed pool holes
    /// (`added == 0`) must be admitted without DXGI VRAM growth, while brand-new
    /// blocks past `budget - keep` are still bounded.
    #[test]
    fn ram_boat_fix_reserve_pool_holes_admit_without_vram_growth() {
        use FirstUpload::*;
        const MIB: u64 = 1 << 20;
        let budget = 6400 * MIB;
        let used = 5900 * MIB; // ~5.8 GiB pinned DXGI local usage
        let keep = 512 * MIB;
        let total = 3200 * MIB; // live textures (800 MiB of free holes inside committed blocks)
        let upload = 2 * MIB;
        let memory = Some([budget, used, 0, 0]);

        // Raw `reserve_decision` sees `used + upload > budget - keep` and refuses.
        assert_eq!(reserve_decision(Allow, keep, memory, total, upload, None), KeepFree);

        // Pool-aware decision admits any upload that fits in an existing pool hole (0 new DXGI bytes).
        assert_eq!(
            reserve_decision_with_pool(Allow, keep, memory, total, upload, None, || Some(0)),
            Allow
        );
        // Brand-new 64 MiB texture block would cross `budget - keep` -> still refused.
        assert_eq!(
            reserve_decision_with_pool(Allow, keep, memory, total, upload, None, || Some(64 * MIB)),
            KeepFree
        );
        // Unknown pool fit -> conservative refusal.
        assert_eq!(
            reserve_decision_with_pool(Allow, keep, memory, total, upload, None, || None),
            KeepFree
        );
        // Just under `budget - keep` (5860 MiB used, 28 MiB headroom): a 16 MiB SMALL
        // block fits, a 64 MiB TEXTURES block is refused, and a pool hole fits.
        let near = Some([budget, 5860 * MIB, 0, 0]);
        assert_eq!(
            reserve_decision_with_pool(Allow, keep, near, total, 32 * MIB, None, || Some(16 * MIB)),
            Allow
        );
        assert_eq!(
            reserve_decision_with_pool(Allow, keep, near, total, 32 * MIB, None, || Some(64 * MIB)),
            KeepFree
        );
        // Fast path comfortably under `budget - keep` never invokes `new_bytes`.
        let calm = Some([budget, 4000 * MIB, 0, 0]);
        assert_eq!(
            reserve_decision_with_pool(Allow, keep, calm, total, upload, None, || {
                panic!("fast path under budget - keep must not query pool")
            }),
            Allow
        );
        // Explicit `VICTORY_TEXTURE_BUDGET_MB` remains absolute even if pool has holes.
        assert_eq!(
            reserve_decision_with_pool(Allow, keep, memory, total, upload, Some(3201 * MIB), || {
                panic!("explicit budget veto must run before pool query")
            }),
            ExplicitBudget
        );
        // `keep == 0` preserves exact prior without querying pool.
        assert_eq!(
            reserve_decision_with_pool(Allow, 0, memory, total, upload, None, || {
                panic!("keep == 0 must not query pool")
            }),
            Allow
        );
        // Existing reserve invariants stay green.
        reserve_tracks_budget_and_bounds_first_uploads();
    }

    #[test]
    fn ram_boat_fix_reserve_wake_and_sweep_policy() {
        const MIB: u64 = 1 << 20;
        let budget = 6400 * MIB;
        let keep = 512 * MIB;
        let pinned = Some([budget, 5900 * MIB, 0, 0]);
        let freed = Some([budget, 5800 * MIB, 0, 0]);

        // Unset `keep == 0` or no refusal since last wake: exact `room_ok` parity.
        assert!(reserve_should_wake(0, pinned, true, true, 100 * MIB, 100 * MIB));
        assert!(!reserve_should_wake(0, pinned, false, true, 100 * MIB, 200 * MIB));
        assert!(reserve_should_wake(keep, pinned, true, false, 100 * MIB, 100 * MIB));
        assert!(!reserve_should_wake(keep, pinned, false, false, 100 * MIB, 200 * MIB));

        // After a refusal while DXGI `used` stays pinned at 5.8 GiB:
        // - no spin when pool room is unchanged, even if `room_ok == true`;
        assert!(!reserve_should_wake(keep, pinned, true, true, 500 * MIB, 500 * MIB));
        // - wakes immediately when background eviction frees new pool holes!
        assert!(reserve_should_wake(keep, pinned, false, true, 500 * MIB, 532 * MIB));
        // - wakes immediately when DXGI `used` drops below `budget - keep` and `room_ok`.
        assert!(reserve_should_wake(keep, freed, true, true, 500 * MIB, 500 * MIB));
        assert!(!reserve_should_wake(keep, freed, false, true, 500 * MIB, 500 * MIB));

        // Sweep policy: when `keep_free` is exceeded under host pressure
        // (`unmapped_only == true`), switches to bounded mapped reclamation
        // `(SOFT_IDLE_MS, total - cap, false)` so VRAM can actually be reclaimed
        // without thrashing hot 1 s mapped textures.
        // Here budget=6400, used=5900, keep=512, total=3200 => cap=3188 => over=12 MiB.
        for prior in [(5_000, u64::MAX), (1_000, u64::MAX)] {
            let (idle, most, unmapped) = reserve_sweep_policy(keep, pinned, 3200 * MIB, prior, true);
            assert_eq!((idle, most, unmapped), (SOFT_IDLE_MS, 12 * MIB, false));
        }
        // Without `unmapped_only`, delegates to `soft_keep`.
        assert_eq!(
            reserve_sweep_policy(keep, pinned, 3200 * MIB, (600_000, u64::MAX), false),
            (SOFT_IDLE_MS, 12 * MIB, false)
        );
        // When `keep_free == 0` or plenty of VRAM headroom exists, `unmapped_only` stays intact.
        let prior = (5_000, u64::MAX);
        assert_eq!(reserve_sweep_policy(0, pinned, 3200 * MIB, prior, true), (5_000, u64::MAX, true));
        let calm = Some([budget, 4000 * MIB, 0, 0]);
        assert_eq!(reserve_sweep_policy(keep, calm, 2000 * MIB, prior, true), (5_000, u64::MAX, true));
    }

    #[test]
    fn faces_fix_placed_copied_unset_is_off_and_respects_env_values() {
        use std::ffi::OsStr;
        assert!(!placed_copied_for(None));
        assert!(!placed_copied_for(Some(OsStr::new(""))));
        assert!(!placed_copied_for(Some(OsStr::new("0"))));
        assert!(placed_copied_for(Some(OsStr::new("1"))));
    }

    /// A copy into title subresource `sub` lands in the host copy's level
    /// `level - base` of the same slice, or nowhere: a 1024x1024 BC7 texture
    /// of 11 levels whose copy begins at level 3 (128x128, 8 levels) took a
    /// copy into title level 0 at its own level 0, which D3D12 refuses
    /// (the list did not close, 0x80070057).
    #[test]
    fn faces_fix_host_target_held_copy_takes_its_own_level() {
        assert_eq!(host_subresource(0, 11, 0, 11), Some(0));
        assert_eq!(host_subresource(5, 11, 0, 11), Some(5));
        assert_eq!(host_subresource(0, 11, 3, 8), None);
        assert_eq!(host_subresource(2, 11, 3, 8), None);
        assert_eq!(host_subresource(3, 11, 3, 8), Some(0));
        assert_eq!(host_subresource(10, 11, 3, 8), Some(7));
        assert_eq!(host_subresource(26, 11, 3, 8), Some(17));
        assert_eq!(host_subresource(10, 11, 3, 5), None);
        assert!(same_extent((1024, 1024), 3, (128, 128), 0));
        assert!(!same_extent((1024, 1024), 0, (128, 128), 0), "the refused copy");
        assert!(same_extent((1024, 512), 10, (128, 64), 7), "both 1x1");
        assert!(!same_extent((1024, 1024), 3, (256, 256), 0));
    }

    #[cfg(windows)]
    #[test]
    fn faces_fix_host_target_keeps_the_stencil_plane() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_FEATURE_DATA_FORMAT_INFO, D3D12_FEATURE_FORMAT_INFO, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        };
        let Some(host) = crate::host::host() else {
            return;
        };
        struct Texture(This);
        impl Drop for Texture {
            fn drop(&mut self) {
                resource_release(self.0);
            }
        }

        let null = std::ptr::null();
        let desc = ResourceDesc { flags: 2, depth_or_array_size: 2, ..texture(16, 16, 45, 1) };
        let mut out = null;
        assert_eq!(create_committed(null, &PROPERTIES, 0, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut out), S_OK);
        let texture = Texture(out);
        let (gpu, _) = host_target(texture.0, 0).expect("first depth slice");
        // SAFETY: a live texture.
        let description = unsafe { gpu.GetDesc() };
        assert_eq!((description.MipLevels, description.DepthOrArraySize), (1, 2));
        let mut format = D3D12_FEATURE_DATA_FORMAT_INFO { Format: description.Format, PlaneCount: 0 };
        // SAFETY: the feature query takes this structure's size and address.
        unsafe {
            host.device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, (&raw mut format).cast(), size_of_val(&format) as u32)
        }
        .unwrap();
        assert_eq!(format.PlaneCount, 2);
        for index in [2, 3] {
            let (_, sub) = host_target(texture.0, index).expect("valid stencil plane of a depth-stencil array");
            assert_eq!(sub, index);
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            // SAFETY: the resource is live and the query writes one footprint.
            unsafe {
                host.device.GetCopyableFootprints(&description, sub, 1, 0, Some(&mut footprint), None, None, None);
            }
            assert_eq!((footprint.Footprint.Width, footprint.Footprint.Height), (16, 16));
        }
        assert!(host_target(texture.0, 4).is_none(), "beyond both planes");
    }

    #[test]
    fn zero_stutter_placed_copied_rt_switch_respects_hw_rt() {
        use std::ffi::OsStr;
        assert!(!placed_copied_for(None));
        assert!(!placed_copied_for(Some(OsStr::new("0"))));
        assert!(placed_copied_for(Some(OsStr::new("1"))));
        assert!(!placed_copied_for_with_rt(None, true));
        assert!(!placed_copied_for_with_rt(Some(OsStr::new("rt")), false));
        assert!(placed_copied_for_with_rt(Some(OsStr::new("rt")), true));
        assert!(placed_copied_for_with_rt(Some(OsStr::new("RT")), true));
        assert!(placed_copied_for_with_rt(Some(OsStr::new("1")), false));
    }

    #[cfg(windows)]
    pub(super) static PLACED_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(windows)]
    #[test]
    fn pso_placed_textures_tls_matches_legacy_12w() {
        use std::sync::Arc;
        let _lock = PLACED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let base_addr = 0x5100_0000_0000u64;
        let mut keys = Vec::with_capacity(64);
        for i in 0..64u32 {
            // 2D texture (dimension=3), BC7 (format=98), distinct widths per entry.
            let desc = [3u32, 0, 0, 0, 64 + i * 4, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
            let addr = base_addr + u64::from(i) * 0x10_000;
            keys.push((addr, desc));
        }

        // Before insertion: `texture_at_existing` must return None under BOTH OFF and ON (never cache None).
        for &(addr, ref desc) in &keys {
            assert!(crate::pipeline::with_pso_lookup_fast(true, || texture_at_existing(addr, desc)).is_none());
            assert!(crate::pipeline::with_pso_lookup_fast(false, || texture_at_existing(addr, desc)).is_none());
        }

        // Create half under OFF, half under ON, verify exact pointer agreement and filler normalization.
        let mut expected = Vec::with_capacity(64);
        for (i, &(addr, ref desc)) in keys.iter().enumerate() {
            let made = crate::pipeline::with_pso_lookup_fast(i % 2 == 1, || texture_at(addr, desc))
                .expect("placed texture creation should succeed");
            assert!(resource(made).host.placed.load(std::sync::atomic::Ordering::Acquire));
            expected.push(made as usize);
        }

        let keys = Arc::new(keys);
        let expected = Arc::new(expected);
        std::thread::scope(|scope| {
            for tid in 0..12usize {
                let keys = keys.clone();
                let expected = expected.clone();
                scope.spawn(move || {
                    crate::pipeline::with_pso_lookup_fast(true, || {
                        for iter in 0..500usize {
                            let i = (iter * 7 + tid * 5) & 63;
                            let (addr, mut desc) = keys[i];
                            // Randomize filler words [1] and [13] to confirm exact key normalization.
                            desc[1] = (iter as u32).wrapping_mul(0x9e37_79b9);
                            desc[13] = (tid as u32) ^ 0xBEEF_CAFE;
                            let a = texture_at(addr, &desc).expect("texture_at hit");
                            let b = texture_at_existing(addr, &desc).expect("texture_at_existing hit");
                            assert_eq!(a as usize, expected[i]);
                            assert_eq!(b as usize, expected[i]);
                        }
                    });
                });
            }
        });
    }

    #[test]
    fn r9_emergency_slot_evict_on_full_only_fires_when_starved_and_opted_in() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let budget = 22 * GIB;
        let room_eff = 20 * GIB;
        let used_full = 20 * GIB + 512 * MIB;
        let cap = 256 * MIB;

        // Strictly off when opt-in switch is unset/false.
        assert_eq!(emergency_evict_need(false, false, 0, budget, used_full, room_eff, cap), 0);
        // Zero work during normal play while room() is true.
        assert_eq!(emergency_evict_need(true, true, 0, budget, used_full, room_eff, cap), 0);
        // Zero work when regular let_go_idle already reclaimed copies.
        assert_eq!(emergency_evict_need(true, false, 3, budget, used_full, room_eff, cap), 0);
        // Fires and caps at 256 MiB when room() is false, regular sweep freed 0, and opted in.
        assert_eq!(emergency_evict_need(true, false, 0, budget, used_full, room_eff, cap), cap);
        // Safe on zero budget.
        assert_eq!(emergency_evict_need(true, false, 0, 0, used_full, room_eff, cap), 0);
    }
}

#[cfg(all(windows, test))]
pub(crate) fn bench_placed_textures_12w() {
    use std::hint::black_box;
    use std::sync::Arc;
    use std::time::Instant;

    let _lock = tests::PLACED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const WORKERS: usize = 12;
    const FRAMES: usize = 200;
    const QUERIES_PER_WORKER_FRAME: usize = 1_000;

    let base_addr = 0x5200_0000_0000u64;
    let mut keys = Vec::with_capacity(64);
    for i in 0..64u32 {
        let desc = [3u32, 0, 0, 0, 128 + i * 4, 0, 128, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let addr = base_addr + u64::from(i) * 0x10_000;
        let made = texture_at(addr, &desc).expect("bench placed texture creation");
        assert!(!made.is_null());
        keys.push((addr, desc));
    }
    let keys = Arc::new(keys);

    let run = |fast: bool| -> f64 {
        let barrier = Arc::new(std::sync::Barrier::new(WORKERS));
        let t0 = Instant::now();
        std::thread::scope(|scope| {
            for tid in 0..WORKERS {
                let keys = keys.clone();
                let barrier = barrier.clone();
                scope.spawn(move || {
                    crate::pipeline::with_pso_lookup_fast(fast, || {
                        for &(addr, ref desc) in keys.iter() {
                            let _ = black_box(texture_at_existing(addr, desc));
                        }
                        barrier.wait();
                        let mut rng = (tid as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                        let mut acc = 0usize;
                        for _ in 0..(FRAMES * QUERIES_PER_WORKER_FRAME) {
                            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            // Hot 32-texture working set per worker (matches L1 64-entry placed_tls).
                            let idx = (((rng >> 33) as usize) & 31) + ((tid & 1) * 32);
                            let (addr, ref desc) = keys[idx];
                            if let Some(r) = texture_at_existing(addr, desc) {
                                acc ^= r as usize;
                            }
                        }
                        black_box(acc);
                    });
                });
            }
        });
        t0.elapsed().as_secs_f64() * 1000.0 / (FRAMES as f64)
    };

    let off_ms = run(false);
    let on_ms = run(true);
    println!(
        "[BENCH] placed_textures_12w (12000 lookups/f): legacy={:.4} ms/f | fast={:.4} ms/f | speedup={:.2}x",
        off_ms,
        on_ms,
        off_ms / on_ms.max(1e-9)
    );
}

#[cfg(test)]
#[test]
fn idle_evict_cap_stays_bounded_under_vram_tight_and_critical_commit() {
    assert_eq!(idle_evict_cap(false, false), 64);
    assert_eq!(idle_evict_cap(false, true), 48);
    assert_eq!(idle_evict_cap(true, false), 32);
    assert_eq!(idle_evict_cap(true, true), 32);
}
