//! `VICTORY_ROOT_ARG_SKIP=1`: a draw's graphics root arguments that the host
//! list already holds are not set again. Off by default.
//!
//! Every draw and mesh dispatch of the title sets all of its pipeline's root
//! arguments on the host list ([`crate::draw::State::bind`]): the user-data
//! constants (up to 64 dwords) and each root view, whether or not they
//! changed since the draw before (a G-buffer pass: some 2,250 draws of one
//! pixel program a frame, in runs of a few dozen per pipeline). D3D12 keeps
//! root arguments across draws and across `SetPipelineState`; only
//! `SetGraphicsRootSignature` (and a new recording) leaves them undefined. So
//! an argument set again to the value it holds changes nothing the card
//! does, and leaving the call out is exact.
//!
//! What the host list holds is tracked per [`crate::draw::State`], keyed by
//! root parameter, and forgotten ([`RootArgs::clear`]) wherever that state's
//! own tracking of the root signature is: at every `SetGraphicsRootSignature`
//! it records, on every heap change, on `State::reset`, on `State::replay`,
//! on host-list or recording-epoch changes (`follow_host_list`), and around
//! indirect executions (`execute_indirect`). Every graphics root argument
//! `bind` sets goes through here, so a parameter one program uses for a root
//! view of ours and another for the title's is still known by the value set
//! last. Compute arguments are not filtered (the layer's own compute passes
//! share those lists).
//!
//! A line every 600 frames counts the calls asked for and left out.
//!
//! Ported from Darner `f08e807`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the switch is on (read once; off when unset).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_ROOT_ARG_SKIP");
        if on {
            tracing::info!("VICTORY_ROOT_ARG_SKIP=1: graphics root arguments the host list already holds are not set again");
        }
        on
    })
}

/// The kind of a root argument (a parameter's type is fixed by its root
/// signature; kept with the value all the same).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Cbv,
    Srv,
    Uav,
    Table,
}

/// What one host list holds of the graphics root arguments set through
/// here since its root signature was last set.
#[derive(Default)]
pub(crate) struct RootArgs {
    /// Root constants by parameter: the dwords set from offset 0.
    constants: Vec<(u32, Vec<u32>)>,
    /// Root views and one-view tables by parameter: kind and GPU address
    /// (or descriptor handle).
    views: Vec<(u32, Kind, u64)>,
}

impl RootArgs {
    /// Nothing is known any more (a root signature was set, or something
    /// else may have set arguments).
    pub(crate) fn clear(&mut self) {
        self.constants.clear();
        self.views.clear();
    }

    /// Whether no graphics root arguments are currently tracked.
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.constants.is_empty() && self.views.is_empty()
    }

    /// Whether `values` must be set at `param` (from offset 0); noted as
    /// held if so.
    pub(crate) fn constants(&mut self, param: u32, values: &[u32]) -> bool {
        count(CONSTANTS_ASKED);
        match self.constants.iter_mut().find(|(p, _)| *p == param) {
            Some((_, held)) if held.as_slice() == values => {
                count(CONSTANTS_LEFT_OUT);
                false
            }
            Some((_, held)) => {
                held.clear();
                held.extend_from_slice(values);
                true
            }
            None => {
                self.constants.push((param, values.to_vec()));
                true
            }
        }
    }

    /// Whether the view or table `value` of `kind` must be set at `param`;
    /// noted as held if so.
    pub(crate) fn view(&mut self, param: u32, kind: Kind, value: u64) -> bool {
        count(VIEWS_ASKED);
        match self.views.iter_mut().find(|(p, ..)| *p == param) {
            Some((_, k, v)) if *k == kind && *v == value => {
                count(VIEWS_LEFT_OUT);
                false
            }
            Some(entry) => {
                *entry = (param, kind, value);
                true
            }
            None => {
                self.views.push((param, kind, value));
                true
            }
        }
    }
}

const CONSTANTS_ASKED: usize = 0;
const CONSTANTS_LEFT_OUT: usize = 1;
const VIEWS_ASKED: usize = 2;
const VIEWS_LEFT_OUT: usize = 3;
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn count(which: usize) {
    COUNTS[which].fetch_add(1, Relaxed);
}

/// The 600-frame line: called at each graphics bind with the switch on.
pub(crate) fn report() {
    static FROM: AtomicU64 = AtomicU64::new(u64::MAX);
    let frame = crate::frame::current();
    let from = FROM.load(Relaxed);
    if from == u64::MAX {
        let _ = FROM.compare_exchange(u64::MAX, frame, Relaxed, Relaxed);
        return;
    }
    if frame < from + 600 || FROM.compare_exchange(from, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let frames = (frame - from) as f64;
    let [ca, cl, va, vl] = COUNTS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "graphics root arguments a frame over {frames:.0} frames (VICTORY_ROOT_ARG_SKIP): constants set {:.0} of {:.0} asked \
         ({:.0} left out as held), root views and one-view tables set {:.0} of {:.0} ({:.0} left out)",
        ca - cl,
        ca,
        cl,
        va - vl,
        va,
        vl
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn an_argument_is_set_again_only_when_it_changed() {
        let mut held = RootArgs::default();
        assert!(held.constants(0, &[1, 2, 3, 4]));
        assert!(!held.constants(0, &[1, 2, 3, 4]));
        assert!(held.constants(0, &[1, 2, 3, 5]));
        // A shorter set is another set (the dwords past it keep what they
        // held, but this one is not known to equal the one before).
        assert!(held.constants(0, &[1, 2, 3]));
        assert!(!held.constants(0, &[1, 2, 3]));
        // Another parameter has its own.
        assert!(held.constants(1, &[1, 2, 3]));
        assert!(held.view(2, Kind::Cbv, 0x1000));
        assert!(!held.view(2, Kind::Cbv, 0x1000));
        assert!(held.view(2, Kind::Cbv, 0x1100));
        assert!(held.view(3, Kind::Srv, 0x1100));
        // The same value of another kind at a parameter is set.
        assert!(held.view(3, Kind::Table, 0x1100));
        assert!(!held.view(3, Kind::Table, 0x1100));
    }

    #[test]
    fn nothing_is_held_after_a_root_signature() {
        let mut held = RootArgs::default();
        assert!(held.constants(0, &[7]));
        assert!(held.view(1, Kind::Uav, 9));
        assert!(!held.is_empty());
        held.clear();
        assert!(held.is_empty());
        assert!(held.constants(0, &[7]));
        assert!(held.view(1, Kind::Uav, 9));
    }

    /// A parameter a program uses for one of our views, and another program
    /// of the same root signature for the title's: the value set last is
    /// what is held, whichever set it.
    #[test]
    fn the_value_set_last_is_held_whoever_set_it() {
        let mut held = RootArgs::default();
        assert!(held.view(4, Kind::Srv, 0xA000)); // the title's view
        assert!(held.view(4, Kind::Srv, 0xB000)); // ours, same parameter
        assert!(held.view(4, Kind::Srv, 0xA000)); // the title's again: set
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum SlotState {
        Constants(Vec<u32>),
        View(Kind, u64),
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Cmd {
        NewList(usize, u64),
        Replay,
        SetHeaps([usize; 2]),
        SetGfxRootSig(usize),
        SetCmpRootSig(usize),
        SetGfxConstants(u32, Vec<u32>),
        SetGfxView(u32, Kind, u64),
        SetCmpConstants(u32, Vec<u32>),
        SetCmpView(u32, Kind, u64),
        ExecuteIndirect,
        Draw,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct DrawSnapshot {
        list: (usize, u64),
        heaps: [usize; 2],
        gfx_root_sig: usize,
        gfx_slots: BTreeMap<u32, SlotState>,
        cmp_root_sig: usize,
        cmp_slots: BTreeMap<u32, SlotState>,
    }

    enum Op {
        SwitchList(usize, u64),
        Replay,
        SetHeaps([usize; 2]),
        BindGfx {
            root_sig: usize,
            constants: Vec<(u32, Vec<u32>)>,
            views: Vec<(u32, Kind, u64)>,
        },
        BindCmp {
            root_sig: usize,
            constants: Vec<(u32, Vec<u32>)>,
            views: Vec<(u32, Kind, u64)>,
        },
        ExecuteIndirect,
    }

    fn simulate(ops: &[Op], skip: bool) -> (Vec<Cmd>, Vec<DrawSnapshot>) {
        let mut cmds = Vec::new();
        let mut snaps = Vec::new();

        // Tracker state (mirrors `draw::State`)
        let mut host_list = (0usize, 0u64);
        let mut host_heaps = [0usize; 2];
        let mut host_heaps_set = false;
        let mut host_roots = [0usize; 2];
        let mut root_args = RootArgs::default();
        let mut cur_heaps = [1usize, 2usize];

        // Effective D3D12 hardware command-list state
        let mut gpu_list = (0usize, 0u64);
        let mut gpu_heaps = [0usize; 2];
        let mut gpu_gfx_root = 0usize;
        let mut gpu_cmp_root = 0usize;
        let mut gpu_gfx_slots: BTreeMap<u32, SlotState> = BTreeMap::new();
        let mut gpu_cmp_slots: BTreeMap<u32, SlotState> = BTreeMap::new();

        let mut follow = |list_now: (usize, u64),
                          host_list: &mut (usize, u64),
                          host_roots: &mut [usize; 2],
                          host_heaps: &mut [usize; 2],
                          host_heaps_set: &mut bool,
                          root_args: &mut RootArgs| {
            if *host_list != list_now {
                *host_list = list_now;
                *host_roots = [0; 2];
                *host_heaps = [0; 2];
                *host_heaps_set = false;
                root_args.clear();
            }
        };

        for op in ops {
            match op {
                Op::SwitchList(ptr, rec_epoch) => {
                    gpu_list = (*ptr, *rec_epoch);
                    gpu_heaps = [0; 2];
                    gpu_gfx_root = 0;
                    gpu_cmp_root = 0;
                    gpu_gfx_slots.clear();
                    gpu_cmp_slots.clear();
                    cmds.push(Cmd::NewList(*ptr, *rec_epoch));
                }
                Op::Replay => {
                    host_list = (0, 0);
                    host_roots = [0; 2];
                    host_heaps = [0; 2];
                    host_heaps_set = false;
                    root_args.clear();
                    gpu_heaps = [0; 2];
                    gpu_gfx_root = 0;
                    gpu_cmp_root = 0;
                    gpu_gfx_slots.clear();
                    gpu_cmp_slots.clear();
                    cmds.push(Cmd::Replay);
                }
                Op::SetHeaps(h) => {
                    cur_heaps = *h;
                }
                Op::BindGfx { root_sig, constants, views } => {
                    follow(gpu_list, &mut host_list, &mut host_roots, &mut host_heaps, &mut host_heaps_set, &mut root_args);
                    if !host_heaps_set || host_heaps != cur_heaps {
                        host_heaps = cur_heaps;
                        host_heaps_set = true;
                        host_roots = [0; 2];
                        root_args.clear();
                        gpu_heaps = cur_heaps;
                        gpu_gfx_root = 0;
                        gpu_cmp_root = 0;
                        gpu_gfx_slots.clear();
                        gpu_cmp_slots.clear();
                        cmds.push(Cmd::SetHeaps(cur_heaps));
                    }
                    if host_roots[0] != *root_sig {
                        host_roots[0] = *root_sig;
                        root_args.clear();
                        gpu_gfx_root = *root_sig;
                        gpu_gfx_slots.clear();
                        cmds.push(Cmd::SetGfxRootSig(*root_sig));
                    }
                    for (param, vals) in constants {
                        if !skip || root_args.constants(*param, vals) {
                            gpu_gfx_slots.insert(*param, SlotState::Constants(vals.clone()));
                            cmds.push(Cmd::SetGfxConstants(*param, vals.clone()));
                        }
                    }
                    for &(param, kind, value) in views {
                        if !skip || root_args.view(param, kind, value) {
                            gpu_gfx_slots.insert(param, SlotState::View(kind, value));
                            cmds.push(Cmd::SetGfxView(param, kind, value));
                        }
                    }
                    cmds.push(Cmd::Draw);
                    snaps.push(DrawSnapshot {
                        list: gpu_list,
                        heaps: gpu_heaps,
                        gfx_root_sig: gpu_gfx_root,
                        gfx_slots: gpu_gfx_slots.clone(),
                        cmp_root_sig: gpu_cmp_root,
                        cmp_slots: gpu_cmp_slots.clone(),
                    });
                }
                Op::BindCmp { root_sig, constants, views } => {
                    follow(gpu_list, &mut host_list, &mut host_roots, &mut host_heaps, &mut host_heaps_set, &mut root_args);
                    if !host_heaps_set || host_heaps != cur_heaps {
                        host_heaps = cur_heaps;
                        host_heaps_set = true;
                        host_roots = [0; 2];
                        root_args.clear();
                        gpu_heaps = cur_heaps;
                        gpu_gfx_root = 0;
                        gpu_cmp_root = 0;
                        gpu_gfx_slots.clear();
                        gpu_cmp_slots.clear();
                        cmds.push(Cmd::SetHeaps(cur_heaps));
                    }
                    if host_roots[1] != *root_sig {
                        host_roots[1] = *root_sig;
                        gpu_cmp_root = *root_sig;
                        gpu_cmp_slots.clear();
                        cmds.push(Cmd::SetCmpRootSig(*root_sig));
                    }
                    for (param, vals) in constants {
                        gpu_cmp_slots.insert(*param, SlotState::Constants(vals.clone()));
                        cmds.push(Cmd::SetCmpConstants(*param, vals.clone()));
                    }
                    for &(param, kind, value) in views {
                        gpu_cmp_slots.insert(param, SlotState::View(kind, value));
                        cmds.push(Cmd::SetCmpView(param, kind, value));
                    }
                    cmds.push(Cmd::Draw);
                    snaps.push(DrawSnapshot {
                        list: gpu_list,
                        heaps: gpu_heaps,
                        gfx_root_sig: gpu_gfx_root,
                        gfx_slots: gpu_gfx_slots.clone(),
                        cmp_root_sig: gpu_cmp_root,
                        cmp_slots: gpu_cmp_slots.clone(),
                    });
                }
                Op::ExecuteIndirect => {
                    root_args.clear();
                    // Simulate indirect helper clobbering unknown graphics args on the list
                    gpu_gfx_slots.clear();
                    cmds.push(Cmd::ExecuteIndirect);
                    root_args.clear();
                }
            }
        }
        (cmds, snaps)
    }

    /// Strips exact redundant graphics root-argument calls from a baseline
    /// command stream using only D3D12 command-stream semantics.
    fn strip_exact_duplicates(baseline: &[Cmd]) -> Vec<Cmd> {
        let mut out = Vec::with_capacity(baseline.len());
        let mut consts: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let mut views: BTreeMap<u32, (Kind, u64)> = BTreeMap::new();
        for cmd in baseline {
            match cmd {
                Cmd::NewList(..) | Cmd::Replay | Cmd::SetHeaps(_) | Cmd::SetGfxRootSig(_) | Cmd::ExecuteIndirect => {
                    consts.clear();
                    views.clear();
                    out.push(cmd.clone());
                }
                Cmd::SetGfxConstants(param, vals) => {
                    if consts.get(param).is_some_and(|v| v == vals) {
                        continue;
                    }
                    consts.insert(*param, vals.clone());
                    out.push(cmd.clone());
                }
                Cmd::SetGfxView(param, kind, value) => {
                    if views.get(param) == Some(&(*kind, *value)) {
                        continue;
                    }
                    views.insert(*param, (*kind, *value));
                    out.push(cmd.clone());
                }
                _ => out.push(cmd.clone()),
            }
        }
        out
    }

    #[test]
    fn differential_check_same_calls_minus_exact_duplicates() {
        // Deterministic LCG generating 3,000 mixed operations (~10,000+ root-arg calls).
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng >> 32
        };

        let mut ops = Vec::with_capacity(3000);
        let mut list_ptr = 0x1000usize;
        let mut rec_epoch = 1u64;
        ops.push(Op::SwitchList(list_ptr, rec_epoch));

        let kinds = [Kind::Cbv, Kind::Srv, Kind::Uav, Kind::Table];
        let const_pool: [Vec<u32>; 4] = [
            vec![10, 20, 30, 40],
            vec![10, 20, 30, 41],
            vec![10, 20, 30],
            vec![99, 88, 77, 66, 55],
        ];
        let mut cur_sig = 100usize;

        for _ in 0..3000 {
            let roll = next() % 100;
            match roll {
                0..=2 => {
                    // New recording on same list (reset) or another list.
                    if next() % 2 == 0 {
                        rec_epoch += 1;
                    } else {
                        list_ptr = 0x1000 + ((next() % 4) as usize) * 0x100;
                        rec_epoch += 1;
                    }
                    ops.push(Op::SwitchList(list_ptr, rec_epoch));
                }
                3..=4 => ops.push(Op::Replay),
                5..=7 => ops.push(Op::SetHeaps([1 + (next() % 3) as usize, 10 + (next() % 2) as usize])),
                8..=10 => ops.push(Op::ExecuteIndirect),
                11..=22 => {
                    // Interleaved compute dispatch (must never skip or corrupt gfx state).
                    let cmp_sig = 500 + (next() % 2) as usize;
                    let c = const_pool[(next() % 4) as usize].clone();
                    let v = 0x8000_0000 + (next() % 4) * 0x100;
                    ops.push(Op::BindCmp {
                        root_sig: cmp_sig,
                        constants: vec![(0, c)],
                        views: vec![(1, Kind::Srv, v), (2, Kind::Uav, v + 0x40)],
                    });
                }
                _ => {
                    // Graphics draw (G-buffer style runs sharing root signatures and args).
                    if next() % 8 == 0 {
                        cur_sig = 100 + (next() % 3) as usize;
                    }
                    let c0 = const_pool[(next() % 4) as usize].clone();
                    let mut views = Vec::new();
                    for p in 1..=4u32 {
                        let kind = kinds[(p as usize + (next() % 2) as usize) % kinds.len()];
                        let addr = 0x4000_0000 + (next() % 3) * 0x100;
                        views.push((p, kind, addr));
                    }
                    ops.push(Op::BindGfx {
                        root_sig: cur_sig,
                        constants: vec![(0, c0)],
                        views,
                    });
                }
            }
        }

        let (base_cmds, base_snaps) = simulate(&ops, false);
        let (skip_cmds, skip_snaps) = simulate(&ops, true);

        // 1. Every draw/dispatch sees bit-for-bit identical effective GPU state.
        assert_eq!(base_snaps.len(), skip_snaps.len());
        assert_eq!(base_snaps, skip_snaps, "effective D3D12 state diverged at a draw/dispatch");

        // 2. Command stream with skip ON equals baseline minus exact duplicates.
        let expected_cmds = strip_exact_duplicates(&base_cmds);
        assert_eq!(skip_cmds, expected_cmds, "emitted call stream differs from baseline minus exact duplicates");

        // 3. Confirm meaningful skipping actually occurred.
        assert!(
            skip_cmds.len() < base_cmds.len(),
            "expected duplicate calls to be skipped ({} vs {})",
            skip_cmds.len(),
            base_cmds.len()
        );
    }
}
