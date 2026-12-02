//! Write marks (`VICTORY_WRITE_MARKS=1`, [`super::super::write_marks`]): every
//! store and atomic that can reach a host copy of title memory stores a 1 for
//! the 64 KiB pieces its first and last byte lie in, into the MARKS buffer
//! ([`super::super::shader::SLOT_WRITTEN`]), so the host's compare may skip
//! the pieces no shader changed. Where a view's bytes lie comes from its mark
//! entry `[w0, w1]` (`shader.rs`, [`super::super::shader::mark_entry_words`]):
//! for a root view, two user-data dwords the host computes
//! ([`super::super::shader::USER_VIEW_MARK`]); for a view picked from the
//! heap (tables, the heap itself, raw twins, the copies of title memory by
//! address), the host's table of entries by heap slot
//! ([`super::super::shader::SLOT_MARK_VIEWS`]).
//!
//! Each mark is emitted inside the store's own guarded block, after it, and
//! names the store operations it covers; [`Lower::mark_report`] says whether
//! every store operation of the shader is covered.

use std::collections::HashMap;

use super::super::bitcode::{Attr, Bin, Tag, V};
use super::super::shader::{
    MARK_OFFSET_BITS, MARK_PIECE_SHIFT, MARK_SINK, MARK_SINK_DWORDS, MARK_UNIT_SHIFT, MarkReport, SLOT_MARK_VIEWS,
    SLOT_WRITTEN, USER_MARK_VIEWS_LAST, USER_VIEW_MARK,
};
use super::Lower;
use crate::native::RootType;

#[cfg(all(test, windows))]
mod tests;

/// What the lowering keeps for write marks.
#[derive(Default)]
pub(super) struct Marks {
    /// The heap slot each handle made from the view heap was made from (the
    /// slot actually read: a raw twin's, a copy's of title memory by address).
    slots: HashMap<V, V>,
    /// Mark entries read from the host's table, by block and heap slot.
    entries: HashMap<(usize, V), (V, V)>,
    /// The store operations the marks emitted cover.
    named: Vec<V>,
}

impl Lower<'_> {
    /// Whether this translation writes marks.
    fn marking(&self) -> bool {
        self.s.marks.is_some()
    }

    /// Notes the heap slot `index` handle `h` was made from, for a later
    /// mark: every view handle that may be written (the UAV bit), bounded
    /// ones (raw twins) too.
    pub(super) fn note_written(&mut self, h: V, index: V, sampler: bool, props: (u32, u32)) {
        if self.marking() && !sampler && props.0 & 0x1000 != 0 {
            self.wmarks.slots.insert(h, index);
        }
    }

    /// The mark entry of the view handle `h` stands for, if it is a view
    /// whose stores reach title memory: picked from the heap (its slot's
    /// entry in the host's table), or a title root UAV (its host words).
    fn mark_entry(&mut self, h: V) -> Option<(V, V)> {
        if let Some(&index) = self.wmarks.slots.get(&h) {
            return Some(self.mark_view(index));
        }
        let slot = self.s.root_uavs.iter().find(|r| r.1 == h)?.0;
        if self.s.marks.as_ref().is_some_and(|m| m.ours.contains(&h)) {
            return None;
        }
        let w0 = self.host_word(RootType::Other(USER_VIEW_MARK), slot, 0);
        let w1 = self.host_word(RootType::Other(USER_VIEW_MARK + 1), slot, 0);
        Some((w0, w1))
    }

    /// The entry of heap slot `index` in the host's table, read in the
    /// current block (once per block). The slot is clamped to the table's
    /// last entry, the sink's.
    fn mark_view(&mut self, index: V) -> (V, V) {
        let c = self.cur;
        if let Some(&e) = self.wmarks.entries.get(&(c, index)) {
            return e;
        }
        let (i32t, res) = (self.s.t.i32, self.s.t.res_ret);
        let last = self.host_word(RootType::Other(USER_MARK_VIEWS_LAST), 0, 0);
        // (As `dx.op.binary` UMin, see `heap_handle`.)
        let slot = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
        self.s.m.tag(slot, Tag::Clamp);
        let k3 = self.s.m.i32(3);
        let byte = self.s.m.bin(c, Bin::Shl, slot, k3);
        let table = self.s.root_srv_handle(SLOT_MARK_VIEWS);
        let (iu, both, align) = (self.s.m.undef(i32t), self.s.m.i8(3), self.s.m.i32(4));
        let r = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &[table, byte, iu, both, align]);
        let (w0, w1) = (self.s.m.extract(c, r, 0), self.s.m.extract(c, r, 1));
        let e = (self.as_int(w0), self.as_int(w1));
        self.wmarks.entries.insert((c, index), e);
        e
    }

    /// Marks a store through `h` (the operations `ops`) of the bytes from
    /// `at` on: with `element`, `at` is `[element index, offset]` and the
    /// bytes begin at the index times the view's element bytes (from its
    /// entry) plus the offset; else `at[0]` is the byte. `len` bytes, or one
    /// element when none. A handle with no entry marks nothing (and its
    /// operations stay unnamed: the shader's marks are not complete).
    pub(super) fn mark_at(&mut self, h: V, at: [V; 2], element: bool, len: Option<u32>, ops: &[V]) {
        if !self.marking() {
            return;
        }
        let Some((w0, w1)) = self.mark_entry(h) else {
            return;
        };
        let c = self.cur;
        let k = self.s.m.i32(MARK_UNIT_SHIFT);
        let unit = self.s.m.bin(c, Bin::LShr, w1, k);
        let first = if element {
            let bytes = self.s.m.bin(c, Bin::Mul, at[0], unit);
            self.s.m.bin(c, Bin::Add, bytes, at[1])
        } else {
            at[0]
        };
        let last = match len {
            Some(1) => first,
            Some(n) => {
                let n = self.s.m.i32(n - 1);
                self.s.m.bin(c, Bin::Add, first, n)
            }
            None => {
                let one = self.s.m.i32(1);
                let more = self.s.m.bin(c, Bin::Sub, unit, one);
                self.s.m.bin(c, Bin::Add, first, more)
            }
        };
        self.mark_byte(w0, w1, first);
        if last != first {
            self.mark_byte(w0, w1, last);
        }
        self.wmarks.named.extend_from_slice(ops);
    }

    /// Marks a buffer store whose `dx.op` arguments are `args` (handle,
    /// coordinates, values...): typed (an element of the view's element
    /// bytes at `args[1]`) or raw (`count` dwords at the byte `args[1]`, or
    /// at element `args[1]` and offset `args[2]` of a structured view).
    pub(super) fn mark_buffer_store(&mut self, args: &[V], typed: bool, count: u32, op: V) {
        if !self.marking() {
            return;
        }
        let iu = self.s.m.undef(self.s.t.i32);
        if typed {
            let zero = self.s.m.i32(0);
            self.mark_at(args[0], [args[1], zero], true, None, &[op]);
        } else {
            self.mark_at(args[0], [args[1], args[2]], args[2] != iu, Some(4 * count), &[op]);
        }
    }

    /// Stores 1 into the MARKS dword of byte `b` of the view with entry
    /// `[w0, w1]`: `min(w0 + ((w1 & 0xFFFF) + b) >> 16, last of the sink)`.
    fn mark_byte(&mut self, w0: V, w1: V, b: V) {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let bits = self.s.m.i32(MARK_OFFSET_BITS);
        let within = self.s.m.bin(c, Bin::And, w1, bits);
        let t = self.s.m.bin(c, Bin::Add, within, b);
        let shift = self.s.m.i32(MARK_PIECE_SHIFT);
        let piece = self.s.m.bin(c, Bin::LShr, t, shift);
        let at = self.s.m.bin(c, Bin::Add, w0, piece);
        let last = self.s.m.i32(MARK_SINK + MARK_SINK_DWORDS - 1);
        let at = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[at, last]);
        self.s.m.tag(at, Tag::Clamp);
        let k2 = self.s.m.i32(2);
        let byte = self.s.m.bin(c, Bin::Shl, at, k2);
        let marks = self.s.root_uav_handle(SLOT_WRITTEN);
        let (iu, one, mask, align) = (self.s.m.undef(i32t), self.s.m.i32(1), self.s.m.i8(1), self.s.m.i32(4));
        let void = self.s.t.void;
        self.s.op(
            c,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[marks, byte, iu, one, iu, iu, iu, mask, align],
        );
    }

    /// What the marks cover (all zero without marks).
    pub(super) fn mark_report(&self) -> MarkReport {
        match &self.s.marks {
            Some(m) => MarkReport::of(&m.counted, &self.wmarks.named),
            None => MarkReport::default(),
        }
    }
}
