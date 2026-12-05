//! Write marks on the card: synthetic RDNA2 compute programs that store
//! through a root UAV or a view from a table, lowered with marks, run on the
//! hardware GPU and WARP with a MARKS buffer, the host words and the table of
//! entries bound; the marks must be the pieces the bytes stored lie in, and
//! nothing else. Also what [`MarkReport`] says of them.

use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;

use crate::emit::host::{Dispatch, Host, Root, View};
use crate::emit::shader::{
    MARK_BUFFER_DWORDS, MARK_SINK, MARK_SINK_ENTRY, MarkReport, SLOT_MARK_VIEWS, SLOT_WRITTEN, USER_MARK_VIEWS_LAST,
    USER_VIEW_BIAS, USER_VIEW_MARK, MEMORY_FAULTS, SLOT_MEMORY, USER_MEMORY_BASE,
};
use crate::emit::{HostShader, lower, validator, with_write_marks};
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
/// Where the copy's marks begin in MARKS.
const BASE: u32 = 40;

/// SOP1 `s_mov_b32 sdst, src0` (`src0` an operand code: 0x80 is 0, 0xC1 -1).
const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0`.
const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25]
}

/// VOP1 `v_mov_b32 vdst, literal`.
const fn v_mov_literal(vdst: u8, value: u32) -> [u32; 2] {
    [0x7E00_0000 | (vdst as u32) << 17 | 0x001 << 9 | 255, value]
}

/// MUBUF `op vdata, vaddr, s[8:11], 0` with `offen` or `idxen` (the
/// address in `vaddr`).
const fn mubuf(op: u32, vdata: u8, vaddr: u8, offen: bool, idxen: bool) -> [u32; 2] {
    [
        0x38 << 26 | (op & 0x7F) << 18 | (idxen as u32) << 13 | (offen as u32) << 12,
        0x80 << 24 | (8 >> 2) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// GLOBAL `global_store_dwordx4 v[6:7], v[0:3], off`.
const GLOBAL_STORE_DWORDX4: [u32; 2] = [0x37 << 26 | 0x1E << 18 | 2 << 14, 0x7D << 16 | 6];

const STORE_SHORT: u32 = 0x1A;
const STORE_BYTE: u32 = 0x18;
const STORE_DWORD: u32 = 0x1C;
const STORE_DWORDX4: u32 = 0x1E;
const STORE_FORMAT_XYZW: u32 = 0x07;
const ATOMIC_ADD: u32 = 0x32;
const ATOMIC_CMPSWAP: u32 = 0x31;

/// Where the program's buffer descriptor comes from.
#[derive(Clone, Copy, PartialEq)]
enum From {
    /// A root UAV (user data s0, s1: its address).
    Root,
    /// A table of views (user data s0: its address), entry 0.
    Table,
    /// Title memory by address (no root parameter).
    Memory,
}

/// A 1-thread program: the descriptor into s[8:11], `v0..v3` = 1..4, `v4` =
/// `at` (the offset or index), then `store`.
fn program(from: From, at: u32, store: [u32; 2]) -> Vec<u32> {
    let mut w = match from {
        From::Root => vec![
            s_mov_b32(8, 0),
            s_mov_b32(9, 1),
            s_mov_b32(10, 0xC1),
            s_mov_b32(11, 0xFF),
            0x1101_4FAC,
        ],
        From::Table => {
            let mut w = vec![s_mov_b32(1, 0x80)];
            w.extend(s_load_dwordx4(8, 0));
            w
        }
        // The address in v[6:7]: the thread's id (v0 on entry, 0) plus `at`
        // (an address the code computes, as title code does), high dword 0.
        From::Memory => {
            let mut w = vec![0x25 << 25 | 6 << 17 | 255, at];
            w.extend(v_mov_literal(7, 0));
            w
        }
    };
    for k in 0..4u8 {
        w.extend(v_mov_literal(k, u32::from(k) + 1));
    }
    w.extend(v_mov_literal(4, at));
    w.extend(store);
    w.push(S_ENDPGM);
    w
}

/// Lowers `words` (a compute program of one thread) with or without marks.
fn build(from: From, words: &[u32], marks: bool) -> HostShader {
    let (root, sgprs) = match from {
        From::Root => (RootType::Descriptor, 2),
        From::Table | From::Memory => (RootType::Table, 1),
    };
    let used = UsedResource {
        kind: ResourceType::Uav,
        root,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    };
    let param = RootParam { root, table_offset_dwords: 0, sgprs, base_register: 0, user_data: 0, slot: 0 };
    let (layout, used, sgprs) = match from {
        From::Memory => (Vec::new(), Vec::new(), 0),
        _ => (vec![param], vec![used], sgprs),
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout,
        used,
        io: StageIo::Cs(ComputeIo { rsrc2: u32::from(sgprs) << 1, threads: [1, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let lowered = with_write_marks(marks, || {
        lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
    })
    .expect("lower");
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
        marks: lowered.marks,
        ray_queries: Default::default(),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    } else {
        eprintln!("no dxil.dll; validation skipped");
    }
    shader
}

/// The entry of a view whose byte 0 lies `offset` bytes into the copy's
/// first piece (its marks from [`BASE`] on), elements of `unit` bytes.
fn entry(offset: u32, unit: u32) -> [u32; 2] {
    crate::emit::mark_entry_words(BASE, u64::from(offset), unit)
}

/// Runs `shader` with the view's entry `e` (a root view's host words, or a
/// table's entry 0 with `views`), and returns, per device that ran, the
/// pieces marked (MARKS dwords that are not 0).
fn marked(shader: &HostShader, e: [u32; 2], views: &[View]) -> Vec<(&'static str, Vec<u32>)> {
    marked_at(shader, e, 0, views)
}

/// [`marked`] with the view at heap slot `slot` (the table's entry there).
/// Title memory by address: page 1 is copy 1 from byte 0, the copies' views
/// from heap slot 0 on.
fn marked_at(shader: &HostShader, e: [u32; 2], slot: usize, views: &[View]) -> Vec<(&'static str, Vec<u32>)> {
    // The view-heap table: the view's entry at `slot`, the sink's elsewhere
    // and last.
    let mut table: Vec<u32> = MARK_SINK_ENTRY.repeat(slot + 2);
    table[2 * slot..2 * slot + 2].copy_from_slice(&e);
    let directory = vec![0, 0, 1, 0, 0, 0, 0, 0];
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        ud[u.index as usize] = match u.root {
            RootType::Other(USER_VIEW_MARK) => e[0],
            RootType::Other(c) if c == USER_VIEW_MARK + 1 => e[1],
            RootType::Other(USER_MARK_VIEWS_LAST) => slot as u32 + 1,
            RootType::Other(USER_VIEW_BIAS | USER_MEMORY_BASE) => 0,
            RootType::Descriptor | RootType::Table => 0,
            other => panic!("unexpected user data {other:?}"),
        };
    }
    // Root views as the harness's root signature orders them: by slot, then
    // CBV, SRV, UAV.
    let mut kinds: Vec<(u8, u8)> =
        shader.root_srvs.iter().map(|&s| (s, 1)).chain(shader.root_uavs.iter().map(|&s| (s, 2))).collect();
    kinds.sort_unstable();
    assert!(shader.root_cbvs.is_empty());
    let mut roots = vec![(0, Root::Constants(ud))];
    for (n, &(slot, kind)) in kinds.iter().enumerate() {
        let arg = match (slot, kind) {
            (SLOT_MARK_VIEWS, 1) => Root::View { srv: true, data: table.clone() },
            (SLOT_MEMORY, 1) => Root::View { srv: true, data: directory.clone() },
            (SLOT_WRITTEN, 2) => Root::Uav(vec![0; MARK_BUFFER_DWORDS as usize]),
            // The title's view, or the notes of pages without a copy.
            (_, 2) => Root::Uav(vec![0; MEMORY_FAULTS as usize]),
            other => panic!("unexpected root view {other:?}"),
        };
        roots.push((1 + n as u32, arg));
    }
    let _one = crate::emit::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let host = match Host::new(warp) {
            Ok(host) => host,
            Err(e) => {
                eprintln!("no SM 6.6 {label} device ({e}); skipped");
                continue;
            }
        };
        let (root, pso) = host.compute_pipeline(shader).unwrap_or_else(|e| panic!("{label}: pipeline: {e}"));
        let roots = roots
            .iter()
            .map(|(p, r)| {
                (*p, match r {
                    Root::Constants(d) => Root::Constants(d.clone()),
                    Root::View { srv, data } => Root::View { srv: *srv, data: data.clone() },
                    Root::Uav(d) => Root::Uav(d.clone()),
                    Root::Table { sampler, index } => Root::Table { sampler: *sampler, index: *index },
                })
            })
            .collect();
        let all = host
            .dispatch(&root, &pso, &Dispatch { roots, views, samplers: &[], groups: [1, 1, 1] })
            .unwrap_or_else(|e| panic!("{label}: dispatch: {e}"));
        let marks = all.iter().find(|b| b.len() == MARK_BUFFER_DWORDS as usize).expect("the MARKS buffer");
        let set: Vec<u32> = (0..MARK_BUFFER_DWORDS).filter(|&i| marks[i as usize] != 0).collect();
        out.push((label, set));
    }
    assert!(!out.is_empty(), "no SM 6.6 device");
    out
}

/// `shader` marks exactly `pieces` (counted from [`BASE`]) on every device.
fn expect(shader: &HostShader, e: [u32; 2], views: &[View], pieces: &[u32]) {
    let want: Vec<u32> = pieces.iter().map(|p| BASE + p).collect();
    for (label, got) in marked(shader, e, views) {
        assert_eq!(got, want, "{label}");
    }
}

/// Marks on, every store operation named once.
fn complete(shader: &HostShader, ops: u32) {
    assert_eq!(shader.marks, MarkReport { complete: true, counted: ops, ticked: ops });
    assert!(shader.root_uavs.contains(&SLOT_WRITTEN));
}

#[test]
fn a_root_store_marks_the_piece_of_its_first_and_last_byte() {
    // Four dwords at byte 0 of a view 8 bytes before a piece's end: both
    // pieces.
    let s = build(From::Root, &program(From::Root, 0, mubuf(STORE_DWORDX4, 0, 4, true, false)), true);
    complete(&s, 1);
    expect(&s, entry(0xFFF8, 1), &[], &[0, 1]);
    // Inside one piece: that one.
    expect(&s, entry(0x100, 1), &[], &[0]);
    // A view whose byte 0 is in the copy's third piece.
    expect(&s, entry(2 << 16, 1), &[], &[2]);
    // One dword at 12: the second piece only.
    let one = build(From::Root, &program(From::Root, 12, mubuf(STORE_DWORD, 0, 4, true, false)), true);
    complete(&one, 1);
    expect(&one, entry(0xFFF8, 1), &[], &[1]);
}

#[test]
fn byte_and_short_stores_mark_the_bytes_they_change() {
    // A short at byte 3: bytes 3 and 4, across a piece's end at 4.
    let short = build(From::Root, &program(From::Root, 3, mubuf(STORE_SHORT, 0, 4, true, false)), true);
    complete(&short, 4);
    expect(&short, entry(0xFFFC, 1), &[], &[0, 1]);
    // A byte at 3: byte 3 only.
    let byte = build(From::Root, &program(From::Root, 3, mubuf(STORE_BYTE, 0, 4, true, false)), true);
    complete(&byte, 2);
    expect(&byte, entry(0xFFFC, 1), &[], &[0]);
}

#[test]
fn an_atomic_marks_its_dword() {
    let add = build(From::Root, &program(From::Root, 0, mubuf(ATOMIC_ADD, 0, 4, true, false)), true);
    complete(&add, 1);
    expect(&add, entry(0xFFFE, 1), &[], &[0, 1]);
    expect(&add, entry(0x10, 1), &[], &[0]);
    // Compare-exchange (data v0, v1) through a table view.
    let swap = build(From::Table, &program(From::Table, 4, mubuf(ATOMIC_CMPSWAP, 0, 4, true, false)), true);
    complete(&swap, 1);
    expect(&swap, entry(0xFFFA, 1), &[View::RawUav(64)], &[0, 1]);
}

#[test]
fn a_view_from_a_table_marks_through_its_slots_entry() {
    let s = build(From::Table, &program(From::Table, 8, mubuf(STORE_DWORD, 0, 4, true, false)), true);
    complete(&s, 1);
    assert!(s.root_srvs.contains(&SLOT_MARK_VIEWS));
    expect(&s, entry(0xFFF8, 1), &[View::RawUav(64)], &[1]);
    expect(&s, entry(0x20, 1), &[View::RawUav(64)], &[0]);
    // The sink's entry marks the sink only.
    let sink: Vec<u32> = vec![MARK_SINK];
    for (label, got) in marked(&s, MARK_SINK_ENTRY, &[View::RawUav(64)]) {
        assert_eq!(got, sink, "{label}");
    }
}

#[test]
fn a_typed_store_marks_its_element_by_the_views_element_bytes() {
    // Element 1 of 16-byte elements, the view 16 bytes before a piece's end:
    // bytes 16 to 31 of the view, the second piece.
    let s = build(From::Table, &program(From::Table, 1, mubuf(STORE_FORMAT_XYZW, 0, 4, false, true)), true);
    complete(&s, 1);
    let data = [0u32; 64];
    let view = || View::TypedUav { data: &data, format: DXGI_FORMAT_R32G32B32A32_FLOAT, elem_bytes: 16 };
    expect(&s, entry(0xFFF0, 16), &[view()], &[1]);
    // Element 1 straddling a piece's end (the view 24 bytes before it).
    expect(&s, entry(0xFFE8, 16), &[view()], &[0, 1]);
}

#[test]
fn without_marks_nothing_of_them_is_emitted() {
    for from in [From::Root, From::Table] {
        let words = program(from, 0, mubuf(STORE_DWORD, 0, 4, true, false));
        let off = build(from, &words, false);
        assert_eq!(off.marks, MarkReport::default());
        assert!(!off.root_uavs.contains(&SLOT_WRITTEN));
        assert!(!off.root_srvs.contains(&SLOT_MARK_VIEWS));
        assert!(off.user_data.iter().all(|u| !matches!(u.root, RootType::Other(c) if (USER_VIEW_MARK..=USER_MARK_VIEWS_LAST).contains(&c))));
        // The same program lowered twice without marks: the same DXIL.
        assert_eq!(off.dxil, build(from, &words, false).dxil);
    }
}

/// Completeness is by operation ids: an id not named, named twice, or a
/// name that is no counted operation each leave the marks incomplete.
#[test]
fn marks_are_complete_only_when_every_store_is_named_once() {
    use crate::emit::bitcode::V;
    let (a, b, c) = (V::Inst(1), V::Inst(2), V::Inst(3));
    assert!(MarkReport::of(&[a, b], &[b, a]).complete);
    assert!(MarkReport::of(&[], &[]).complete);
    let unnamed = MarkReport::of(&[a, b], &[a]);
    assert_eq!(unnamed, MarkReport { complete: false, counted: 2, ticked: 1 });
    // Over-named: `a` twice stands in for `b`, which no mark covers.
    assert!(!MarkReport::of(&[a, b], &[a, a]).complete);
    assert!(!MarkReport::of(&[a], &[a, a]).complete);
    // A name of an operation not counted.
    assert!(!MarkReport::of(&[a], &[a, c]).complete);
}

#[test]
fn the_root_limit_counts_marks_own_views() {
    let s = build(From::Root, &program(From::Root, 0, mubuf(STORE_DWORD, 0, 4, true, false)), true);
    let off = build(From::Root, &program(From::Root, 0, mubuf(STORE_DWORD, 0, 4, true, false)), false);
    // MARKS (a root view of ours, 2 dwords) and the view's two host words.
    assert!(s.root_dwords(true) >= off.root_dwords(true) + 2);
    assert!(crate::emit::marks_fit(&[&s], true));
    let many = vec![&s; 64 / s.root_dwords(true) as usize + 1];
    assert!(!crate::emit::marks_fit(&many, true));
}

/// A store by address (`global_store_*`) marks through the entry of its
/// copy's view (the copies' slots from `USER_MEMORY_BASE` on), at the byte
/// the directory gives: 16 bytes at 8 before a piece's end of the copy.
#[test]
fn a_store_by_address_marks_through_its_copys_slot() {
    let s = build(From::Memory, &program(From::Memory, 0x1_FFF8, GLOBAL_STORE_DWORDX4), true);
    complete(&s, 1);
    assert!(s.root_srvs.contains(&SLOT_MEMORY));
    // Heap slot 0: the null copy; slot 1: copy 1, of more than a piece.
    let views = [View::RawUav(4), View::RawUav(0x4100)];
    expect_at(&s, entry(0, 1), 1, &views, &[0, 1]);
    expect_at(&s, entry(0x20, 1), 1, &views, &[1]);
}

/// [`expect`] with the view at heap slot `slot`.
fn expect_at(shader: &HostShader, e: [u32; 2], slot: usize, views: &[View], pieces: &[u32]) {
    let want: Vec<u32> = pieces.iter().map(|p| BASE + p).collect();
    for (label, got) in marked_at(shader, e, slot, views) {
        assert_eq!(got, want, "{label}");
    }
}
