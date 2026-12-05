//! End-to-end tests of what a program tells about a view by how it uses it:
//! descriptors read for sizes (the dwords of a view no instruction uses) and
//! counters, lowered to DXIL, validated by `dxil.dll` when present, and run
//! on the host GPU and WARP.

use super::host::{Stride, View};
use super::waterfall_tests::run;
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

/// Lowers a wave32 compute program of one thread with the table of views at
/// s0 and the view heap at s1; `srv`: the dwords and the stride of the used
/// resource at the table's first entry (the third is a raw UAV).
fn build(words: &[u32], srv: (u8, u32)) -> Result<HostShader, ShaderError> {
    let param = |root, user_data| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot: 0,
    };
    let range = |kind, table_offset_dwords, dwords, stride| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride,
        dwords,
        user_data: 0,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![param(RootType::Table, 0), param(RootType::ResourceHeap, 1)],
        used: vec![
            range(ResourceType::Srv, 0, srv.0, srv.1),
            range(ResourceType::Uav, 16, 4, 0),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })?;
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: Vec::new(),
        marks: Default::default(),
        ray_queries: Default::default(),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    } else {
        eprintln!("no dxil.dll; validation skipped");
    }
    Ok(shader)
}

/// The table at s[2:3], its raw UAV's descriptor in s[20:23].
const TABLE: &[u32] = &[
    0xBE82_0300, // s_mov_b32 s2, s0
    0xBE83_0380, // s_mov_b32 s3, 0
    0xF408_0501, // s_load_dwordx4 s[20:23], s[2:3], 64
    0xFA00_0040,
];

/// Stores s4 and s5 at bytes 0 and 4 of the UAV.
const STORE: &[u32] = &[
    0x7E08_0204, // v_mov_b32 v4, s4
    0x7E0A_0205, // v_mov_b32 v5, s5
    0xE070_0000, // buffer_store_dword v4, off, s[20:23], 0
    0x8005_0400,
    0xE070_0004, // buffer_store_dword v5, off, s[20:23], 0 offset:4
    0x8005_0500,
    0xBF81_0000, // s_endpgm
];

/// `GetDimensions` of a texture as the console compiler expands it, from
/// the descriptor in s[8:15]: width in s4, height in s5, base level in s6.
const SIZES: &[u32] = &[
    0x9004_9E09, // s_lshr_b32 s4, s9, 30
    0x8F05_820A, // s_lshl_b32 s5, s10, 2
    0x8804_0504, // s_or_b32 s4, s4, s5
    0x8704_FF04, // s_and_b32 s4, s4, 0xffff
    0x0000_FFFF,
    0x9385_FF0A, // s_bfe_u32 s5, s10, 0x10000e
    0x0010_000E,
    0x9386_FF0B, // s_bfe_u32 s6, s11, 0x4000c
    0x0004_000C,
    0x8104_8104, // s_add_i32 s4, s4, 1
    0x8105_8105, // s_add_i32 s5, s5, 1
    0x9004_0604, // s_lshr_b32 s4, s4, s6
    0x9005_0605, // s_lshr_b32 s5, s5, s6
];

/// s_load_dwordx8 s[8:15], s[6:7], s12: entry 1 of the view heap.
const FROM_HEAP: &[u32] = &[
    0xBE86_0301, // s_mov_b32 s6, s1
    0xBE87_0380, // s_mov_b32 s7, 0
    0xBE8C_03A0, // s_mov_b32 s12, 32
    0xF40C_0203,
    0x1800_0000,
];

/// `s_load_dwordx4 s[8:11], s[2:3], 0`, then the record count in s4 and 0
/// in s5.
const COUNT: &[u32] = &[
    0xF408_0201,
    0xFA00_0000,
    0xBE84_030A, // s_mov_b32 s4, s10
    0xBE85_0380, // s_mov_b32 s5, 0
];

/// A puddle pass of the title picks three textures from the view heap,
/// reads the first one's size and samples the other two.
#[test]
fn the_size_of_a_heap_texture_nothing_reads() {
    let words = [TABLE, FROM_HEAP, SIZES, STORE].concat();
    let shader = build(&words, (8, 0)).expect("translates");
    let (one, texels) = ([[0.0; 4]; 1], [[0.0; 4]; 15]);
    let views = [
        View::Texture(1, 1, &one),
        View::Texture(5, 3, &texels),
        View::RawUav(2),
    ];
    for (label, got) in run(&shader, &views) {
        assert_eq!(got[..2], [5, 3], "{label}");
    }
}

/// Without the height nothing tells a 2D texture from the others: taken for
/// one, as most are. A volume's depth or an array's layers are no 2D
/// texture's.
#[test]
fn sizes_of_a_volume_or_an_array_stay_untranslated() {
    let width = [
        0x9004_9E09, // s_lshr_b32 s4, s9, 30
        0x8F05_820A, // s_lshl_b32 s5, s10, 2
        0x8804_0504, // s_or_b32 s4, s4, s5
    ];
    let words = [TABLE, FROM_HEAP, &width, STORE].concat();
    assert!(build(&words, (8, 0)).is_ok());
    let depth = [
        0x8805_0C05, // s_or_b32 s5, s5, s12
    ];
    let words = [TABLE, FROM_HEAP, SIZES, &depth, STORE].concat();
    assert!(build(&words, (8, 0)).is_err());
}

/// A water simulation step runs only while a structured buffer is bound:
/// it tests the record count of a view it never reads.
#[test]
fn the_record_count_of_a_structured_buffer_nothing_reads() {
    let words = [TABLE, COUNT, STORE].concat();
    let shader = build(&words, (4, 16)).expect("translates");
    let (data, texel) = ([0u32; 12], [[0.0; 4]; 1]);
    // The runtime makes structured views raw.
    let views = [
        View::Buffer {
            data: &data,
            stride: Stride::Raw,
        },
        View::Texture(1, 1, &texel),
        View::RawUav(2),
    ];
    for (label, got) in run(&shader, &views) {
        assert_eq!(got[..2], [3, 0], "{label}");
    }
    // A stride of 4 or less may be a typed view's component count.
    assert!(build(&words, (4, 4)).is_err());
    assert!(build(&words, (4, 0)).is_err());
}

/// As [`the_record_count_of_a_structured_buffer_nothing_reads`], of one the
/// program also reads by index.
#[test]
fn the_record_count_of_a_structured_buffer_read_by_index() {
    let load = [
        0x7E06_0280, // v_mov_b32 v3, 0
        0xE030_2000, // buffer_load_dword v5, v3, s[8:11], 0 idxen
        0x8002_0503,
        0x7E0A_0505, // v_readfirstlane_b32 s5, v5
    ];
    let words = [TABLE, COUNT, &load, STORE].concat();
    let shader = build(&words, (4, 16)).expect("translates");
    let (mut data, texel) = ([0u32; 12], [[0.0; 4]; 1]);
    data[0] = 77;
    let views = [
        View::Buffer {
            data: &data,
            stride: Stride::Raw,
        },
        View::Texture(1, 1, &texel),
        View::RawUav(2),
    ];
    for (label, got) in run(&shader, &views) {
        assert_eq!(got[..2], [3, 77], "{label}");
    }
}

/// An upscaler counts its groups in a texture with atomics and sets the
/// counter back with a store of one channel, 16 bits wide.
#[test]
fn a_counter_texture_is_set_by_a_store_of_one_channel() {
    let program = |store: [u32; 2], value: u32| {
        let words = [
            0xF40C_0201u32, // s_load_dwordx8 s[8:15], s[2:3], 0
            0xFA00_0000,
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7E04_0283, // v_mov_b32 v2, 3
            0xF044_3108, // image_atomic_add v2, v[0:1], s[8:15] dmask:0x1 2D glc
            0x0002_0200,
            value, // v_mov_b32 v3, ..
            store[0],
            store[1],
            0x7E08_0281, // v_mov_b32 v4, 1
            0xF044_3108, // image_atomic_add v4, v[0:1], s[8:15] dmask:0x1 2D glc
            0x0002_0400,
            0xBE84_0380, // s_mov_b32 s4, 0
            0xBE85_0380, // s_mov_b32 s5, 0
        ];
        build(&[TABLE, &words, STORE].concat(), (8, 0))
    };
    // image_store v3, v[0:1], s[8:15] dmask:0x1 2D, with and without d16
    for store in [[0xF020_1108, 0x0002_0300], [0xF020_1108, 0x8002_0300]] {
        let shader = program(store, 0x7E06_0289).expect("translates"); // v3 = 9
        let texel = [[0.0; 4]; 1];
        let views = [
            View::UintTextureUav(1, 1),
            View::Texture(1, 1, &texel),
            View::RawUav(2),
        ];
        for (label, got) in run(&shader, &views) {
            assert_eq!(got[0], 10, "{label}");
        }
    }
    // Sixteen bits of a number only the card knows may be signed.
    assert!(program([0xF020_1108, 0x8002_0300], 0x7E06_0302).is_err()); // v3 = v2
    // A store of two channels says nothing about the view.
    assert!(program([0xF020_1308, 0x0002_0300], 0x7E06_0289).is_err());
}

/// A load past the wave's cache (GLC) of a buffer other groups write: its
/// view is globally coherent on the host, as is every access to it.
#[test]
fn a_buffer_loaded_past_the_cache_is_coherent() {
    let program = |load: u32| {
        let words = [
            0x7E04_028Bu32, // v_mov_b32 v2, 11
            0xE070_0008,    // buffer_store_dword v2, off, s[20:23], 0 offset:8
            0x8005_0200,
            load, // buffer_load_dword v3, off, s[20:23], 0 offset:8
            0x8005_0300,
            0x7E08_0503, // v_readfirstlane_b32 s4, v3
            0xBE85_0380, // s_mov_b32 s5, 0
        ];
        build(&[TABLE, &words, STORE].concat(), (8, 0)).expect("translates")
    };
    let (plain, coherent) = (program(0xE030_0008), program(0xE030_C008));
    // the annotations of the store's and the load's handles
    assert_ne!(plain.dxil, coherent.dxil);
    let texel = [[0.0; 4]; 1];
    let views = [
        View::Texture(1, 1, &texel),
        View::Texture(1, 1, &texel),
        View::RawUav(3),
    ];
    for shader in [&plain, &coherent] {
        for (label, got) in run(shader, &views) {
            assert_eq!(got[..3], [11, 0, 11], "{label}");
        }
    }
}

/// A buffer picked from the view heap and read as raw bytes is read at the
/// host's raw twin of its slot, when the host keeps some; an index past the
/// title's slots reads the last twin, not a slot of something else.
#[test]
fn a_picked_buffer_is_read_at_its_raw_twin() {
    let program = |at: u32| {
        let words = [
            0xBE86_0301, // s_mov_b32 s6, s1
            0xBE87_0380, // s_mov_b32 s7, 0
            0xBE8C_03FF, // s_mov_b32 s12, at
            at,
            0xF408_0203, // s_load_dwordx4 s[8:11], s[6:7], s12
            0x1800_0000,
            0xE030_0004, // buffer_load_dword v5, off, s[8:11], 0 offset:4
            0x8002_0500,
            0x7E0A_0505, // v_readfirstlane_b32 s5, v5
            0xBE84_0380, // s_mov_b32 s4, 0
        ];
        [TABLE, &words, STORE].concat()
    };
    let (title, twin, last, texel) = ([1u32, 2, 3, 4], [5u32, 6, 7, 8], [9u32, 10, 11, 12], [[0.0; 4]; 1]);
    let raw = |data| View::Buffer { data, stride: Stride::Raw };
    // (The store goes through the table's third entry: its twin, too.)
    let views = |twins: bool| {
        let uav = |here: bool| if here { View::RawUav(2) } else { View::Texture(1, 1, &texel) };
        [
            View::Texture(1, 1, &texel),
            raw(&title),
            uav(!twins),
            View::Texture(1, 1, &texel),
            View::Texture(1, 1, &texel),
            raw(&twin),
            uav(twins),
            raw(&last),
        ]
    };
    for (first, at, expected) in [(0, 32, 2), (4, 32, 6), (4, 32 * 1000, 10)] {
        super::shader::RAW_VIEWS_HERE.set(Some(first));
        let shader = build(&program(at), (8, 0)).expect("translates");
        super::shader::RAW_VIEWS_HERE.set(None);
        for (label, got) in run(&shader, &views(first != 0)) {
            assert_eq!(got[..2], [0, expected], "{label}: twins from {first}, byte {at}");
        }
    }
}

/// A table's buffer read as raw bytes is read at its raw twin too.
#[test]
fn a_tables_raw_buffer_is_read_at_its_raw_twin() {
    let load = [
        0xF408_0201u32, // s_load_dwordx4 s[8:11], s[2:3], 0
        0xFA00_0000,
        0xE030_0004, // buffer_load_dword v5, off, s[8:11], 0 offset:4
        0x8002_0500,
        0x7E0A_0505, // v_readfirstlane_b32 s5, v5
        0xBE84_0380, // s_mov_b32 s4, 0
    ];
    let words = [TABLE, &load, STORE].concat();
    let (title, twin, texel) = ([1u32, 2, 3, 4], [5u32, 6, 7, 8], [[0.0; 4]; 1]);
    let raw = |data| View::Buffer { data, stride: Stride::Raw };
    super::shader::RAW_VIEWS_HERE.set(Some(4));
    let shader = build(&words, (4, 0)).expect("translates");
    super::shader::RAW_VIEWS_HERE.set(None);
    let other = || View::Texture(1, 1, &texel);
    let views = [raw(&title), other(), other(), other(), raw(&twin), other(), View::RawUav(2)];
    for (label, got) in run(&shader, &views) {
        assert_eq!(got[..2], [0, 6], "{label}");
    }
}

/// A word put together from bit fields and stored to all four channels (a
/// packed texel, as the TAA resolve packs R9G9B9E5 into R32_UINT) reaches a
/// uint texture bit for bit under `VICTORY_PACKED_TEXEL_STORE=1`, also when
/// its bits read as a float NaN: through a float store such words came out 0
/// on NVIDIA (upstream `033c372` by `Saul5662`).
#[test]
fn a_packed_word_is_stored_bit_for_bit() {
    let words = [
        0xF40C_0201u32, // s_load_dwordx8 s[8:15], s[2:3], 0
        0xFA00_0000,
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E0C_02FF, // v_mov_b32 v6, 0x7f800000
        0x7F80_0000,
        0x3806_0C81, // v_or_b32 v3, 1, v6
        0x7E08_0303, // v_mov_b32 v4, v3
        0x7E0A_0303, // v_mov_b32 v5, v3
        0x7E0C_0303, // v_mov_b32 v6, v3
        0xF020_1F08, // image_store v[3:6], v[0:1], s[8:15] dmask:0xf 2D
        0x0002_0300,
        0xBE84_0380, // s_mov_b32 s4, 0
        0xBE85_0380, // s_mov_b32 s5, 0
    ];
    let shader = super::with_packed_texel_store(true, || {
        build(&[TABLE, &words, STORE].concat(), (8, 0)).expect("translates")
    });
    let texel = [[0.0; 4]; 1];
    let views = [View::UintTextureUav(1, 1), View::Texture(1, 1, &texel), View::RawUav(2)];
    for (label, got) in run(&shader, &views) {
        assert_eq!(got[0], 0x7F80_0001, "{label}");
    }
}

/// `VICTORY_PACKED_TEXEL_STORE` is off when unset or `0`, on only when `1`.
/// When off, the packed-word shader keeps the original `textureStore.f32`
/// emission; when on, it switches to `textureStore.i32`, while plain
/// non-bit-assembled moves remain `textureStore.f32`.
#[test]
fn packed_texel_store_switch_and_matching_rules() {
    use std::ffi::OsStr;
    assert!(!super::packed_texel_store_for(None));
    assert!(!super::packed_texel_store_for(Some(OsStr::new(""))));
    assert!(!super::packed_texel_store_for(Some(OsStr::new("0"))));
    assert!(super::packed_texel_store_for(Some(OsStr::new("1"))));

    let packed = [
        0xF40C_0201u32, // s_load_dwordx8 s[8:15], s[2:3], 0
        0xFA00_0000,
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E0C_02FF, // v_mov_b32 v6, 0x7f800000
        0x7F80_0000,
        0x3806_0C81, // v_or_b32 v3, 1, v6
        0x7E08_0303, // v_mov_b32 v4, v3
        0x7E0A_0303, // v_mov_b32 v5, v3
        0x7E0C_0303, // v_mov_b32 v6, v3
        0xF020_1F08, // image_store v[3:6], v[0:1], s[8:15] dmask:0xf 2D
        0x0002_0300,
        0xBE84_0380, // s_mov_b32 s4, 0
        0xBE85_0380, // s_mov_b32 s5, 0
    ];
    let full = [TABLE, &packed, STORE].concat();
    let off = super::with_packed_texel_store(false, || build(&full, (8, 0)).expect("translates off"));
    let on = super::with_packed_texel_store(true, || build(&full, (8, 0)).expect("translates on"));
    assert_ne!(off.dxil, on.dxil, "packed bit-assembled store must change DXIL when enabled");

    // Plain constant move (not bit-assembled) stays identical even with switch on.
    let plain = [
        0xF40C_0201u32,
        0xFA00_0000,
        0x7E00_0280,
        0x7E02_0280,
        0x7E06_02FF, // v_mov_b32 v3, 0x3f800000
        0x3F80_0000,
        0x7E08_0303, // v_mov_b32 v4, v3
        0x7E0A_0303, // v_mov_b32 v5, v3
        0x7E0C_0303, // v_mov_b32 v6, v3
        0xF020_1F08,
        0x0002_0300,
        0xBE84_0380,
        0xBE85_0380,
    ];
    let plain_full = [TABLE, &plain, STORE].concat();
    let plain_off = super::with_packed_texel_store(false, || build(&plain_full, (8, 0)).expect("translates plain off"));
    let plain_on = super::with_packed_texel_store(true, || build(&plain_full, (8, 0)).expect("translates plain on"));
    assert_eq!(plain_off.dxil, plain_on.dxil, "non-assembled word must stay identical f32");
}

/// `VICTORY_NAN_SCRUB_STRICT=1` lowers `textureStore.f32` with bitwise NaN/Inf
/// scrubbing plus `[-64512.0, 64512.0]` UAV clamping (`clamp_uav_hdr`), and
/// produces distinct, `dxil.dll`-valid DXIL while keeping the unset path
/// unchanged.
#[test]
fn rt_flicker_nan_scrub_strict_texture_store_dxil() {
    let words = [
        0xF40C_0201u32, // s_load_dwordx8 s[8:15], s[2:3], 0
        0xFA00_0000,
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E06_02FF, // v_mov_b32 v3, 70000.0 (> 64512.0 R11G11B10 B max)
        0x4788_B800,
        0x7E08_02FF, // v_mov_b32 v4, qNaN
        0x7FC0_0000,
        0x7E0A_02FF, // v_mov_b32 v5, +Inf
        0x7F80_0000,
        0x7E0C_02FF, // v_mov_b32 v6, 1.0
        0x3F80_0000,
        0xF020_1F08, // image_store v[3:6], v[0:1], s[8:15] dmask:0xf 2D
        0x0002_0300,
        0xBE84_0380, // s_mov_b32 s4, 0
        0xBE85_0380, // s_mov_b32 s5, 0
    ];
    let full = [TABLE, &words, STORE].concat();
    let off = super::with_nan_scrub_strict(false, || build(&full, (8, 0)).expect("off translates"));
    let on = super::with_nan_scrub_strict(true, || build(&full, (8, 0)).expect("on translates"));
    assert_ne!(off.dxil, on.dxil, "strict mode must emit bitwise scrub + 64512 UAV clamp");
}

/// `VICTORY_NAN_SCRUB_STRICT=1` scrubs and clamps 4-channel typed float
/// `bufferStore.f32` UAV stores (guarded by `integer_view` so integer views
/// stay untouched) and produces `dxil.dll`-valid DXIL.
#[test]
fn rt_flicker_nan_scrub_strict_buffer_store_f32_dxil() {
    let words = [
        0xF408_0201u32, // s_load_dwordx4 s[8:11], s[2:3], 0 (typed UAV descriptor)
        0xFA00_0000,
        0x7E00_0280, // v_mov_b32 v0, 0 (index)
        0x7E06_02FF, // v_mov_b32 v3, 70000.0
        0x4788_B800,
        0x7E08_02FF, // v_mov_b32 v4, qNaN
        0x7FC0_0000,
        0x7E0A_0280, // v_mov_b32 v5, 0
        0x7E0C_02FF, // v_mov_b32 v6, 1.0
        0x3F80_0000,
        0xE01C_2000, // buffer_store_format_xyzw v[3:6], v0, s[8:11], 0 idxen
        0x8002_0300,
        0xBE84_0380, // s_mov_b32 s4, 0
        0xBE85_0380, // s_mov_b32 s5, 0
    ];
    let full = [TABLE, &words, STORE].concat();
    let off = super::with_nan_scrub_strict(false, || build(&full, (4, 0)).expect("off translates"));
    let on = super::with_nan_scrub_strict(true, || build(&full, (4, 0)).expect("on translates"));
    assert_ne!(off.dxil, on.dxil, "strict mode must scrub typed float bufferStore.f32");
}

/// `VICTORY_NAN_SCRUB_STRICT=1` must guard `textureStore.f32` `clamp_uav_hdr`
/// behind `integer_view` (`SLOT_TABLE_STRIDES` `VIEW_INTEGER`) so `R32_UINT`
/// UAVs holding packed `R9G9B9E5` GI/reflection data are never clamped to
/// `0x477C_0000` (dark blue) or `0xC77C_0000` (bright pure blue), while
/// scalar-packed `s_or_b32` -> `v_mov_b32 v, s` (as in `CS_TemporalResolve1_Alpha`)
/// routes through `textureStore.i32` under `VICTORY_PACKED_TEXEL_STORE=1`.
#[test]
fn rt_off_strict_texture_store_guards_uint_uav_and_scalar_packed_word() {
    // 1. Strict `textureStore.f32` on a table UAV must request `SLOT_TABLE_STRIDES`
    // so `VIEW_INTEGER` skips `clamp_uav_hdr` on R32_UINT packed R9G9B9E5 textures.
    let store_words = [
        0xF40C_0201u32, // s_load_dwordx8 s[8:15], s[2:3], 0
        0xFA00_0000,
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E06_02FF, // v_mov_b32 v3, 0x50123456 (R9G9B9E5 E=10, > 64512.0 as f32)
        0x5012_3456,
        0x7E08_02FF, // v_mov_b32 v4, 0xD0123456 (R9G9B9E5 E=26, < -64512.0 as f32)
        0xD012_3456,
        0x7E0A_0280, // v_mov_b32 v5, 0
        0x7E0C_0280, // v_mov_b32 v6, 0
        0xF020_1F08, // image_store v[3:6], v[0:1], s[8:15] dmask:0xf 2D
        0x0002_0300,
        0xBE84_0380, // s_mov_b32 s4, 0
        0xBE85_0380, // s_mov_b32 s5, 0
    ];
    let full = [TABLE, &store_words, STORE].concat();
    let off = super::with_nan_scrub_strict(false, || build(&full, (8, 0)).expect("off translates"));
    let on = super::with_nan_scrub_strict(true, || build(&full, (8, 0)).expect("on translates"));
    assert!(
        !off.root_srvs.contains(&super::SLOT_TABLE_STRIDES),
        "default path must not request SLOT_TABLE_STRIDES"
    );
    assert!(
        on.root_srvs.contains(&super::SLOT_TABLE_STRIDES),
        "strict textureStore.f32 must query SLOT_TABLE_STRIDES VIEW_INTEGER before clamping"
    );

    // 2. Scalar-packed `s_or_b32` -> `v_mov_b32 v3..v6, s6` -> `image_store`
    // (matches `CS_TemporalResolve1_Alpha`) must emit `textureStore.i32` under
    // `VICTORY_PACKED_TEXEL_STORE=1` and preserve NaN-patterned bits bit-for-bit.
    let scalar_packed = [
        0xF40C_0201u32, // s_load_dwordx8 s[8:15], s[2:3], 0
        0xFA00_0000,
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0xBE86_03FF, // s_mov_b32 s6, 0x7f800000
        0x7F80_0000,
        0x8806_8106, // s_or_b32 s6, s6, 1 -> 0x7f800001
        0x7E06_0206, // v_mov_b32 v3, s6
        0x7E08_0206, // v_mov_b32 v4, s6
        0x7E0A_0206, // v_mov_b32 v5, s6
        0x7E0C_0206, // v_mov_b32 v6, s6
        0xF020_1F08, // image_store v[3:6], v[0:1], s[8:15] dmask:0xf 2D
        0x0002_0300,
        0xBE84_0380, // s_mov_b32 s4, 0
        0xBE85_0380, // s_mov_b32 s5, 0
    ];
    let sp_full = [TABLE, &scalar_packed, STORE].concat();
    let sp_off = super::with_packed_texel_store(false, || build(&sp_full, (8, 0)).expect("scalar off"));
    let sp_on = super::with_packed_texel_store(true, || build(&sp_full, (8, 0)).expect("scalar on"));
    assert_ne!(sp_off.dxil, sp_on.dxil, "scalar-packed store must switch to textureStore.i32");
    let texel = [[0.0; 4]; 1];
    let views = [View::UintTextureUav(1, 1), View::Texture(1, 1, &texel), View::RawUav(2)];
    for (label, got) in run(&sp_on, &views) {
        assert_eq!(got[0], 0x7F80_0001, "{label}");
    }
}
