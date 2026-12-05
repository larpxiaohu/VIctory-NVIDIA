//! Runtime ownership classification for card-resident title buffers
//! (`VICTORY_CARD_OWNER=1`, off by default).
//!
//! Inspired by Larp's ownership partitioning (`heapfeed.rs`, `wcheap.rs`,
//! `bufobj.rs`, `copyback.rs`; GPL-3.0-or-later), adapted to pure runtime
//! classification at the D3D12.X / XMem API boundary with zero title hooks:
//!
//! 1. **GPU-only (`GpuOnly` / `GpuOnlyProbe`)** — GPU-written and never
//!    CPU-read (registered non-window card buffers `>= VICTORY_CARD_OWNER_MIN_KB`
//!    KiB, default 64 KiB, in write-combined memory with no read `Map` and no
//!    CPU writes after the initial upload — covering 64 KiB..1 MiB skinned mesh
//!    / vertex output buffers and UAV scratch/output buffers):
//!    - Card-only: no `Card::before` hash twin, no GPU compare, no `RelayFetch`,
//!      no `land_card` write-back merge.
//!    - After a short probe window (`GPU_ONLY_PROBE_FRAMES` distinct GPU-write
//!      frames with zero interior CPU writes after initial upload), locked into
//!      strict `GpuOnly`: no CPU upload over it after the first upload.
//!    - Safety net: any CPU read `Map` or write `Map` immediately demotes the
//!      buffer to `Shared`; any interior write-watch dirty page during the probe
//!      window also demotes it to `Shared` so CPU+GPU rings never drop CPU writes.
//!
//! 2. **CPU-to-GPU (`CpuToGpu`)** — CPU-written and GPU-read:
//!    - Every registered card buffer begins in `CpuToGpu`: one-way upload of the
//!      exact dirty 4 KiB ranges only, zero `Card::before` / compare / land-back.
//!    - If a shader declares a write over a buffer lying wholly inside XMem
//!      `gpu_ro` memory while `gpu_ro::owner_ro_intact()` holds, we do **not** clip
//!      blindly (avoiding the v1.8.1 `VICTORY_GPU_RO_SKIP` unverified-clip hazard):
//!      instead the buffer enters `RoProbe` for `RO_PROBE_WRITES` (4) full GPU
//!      compares and only promotes back to verified `CpuToGpu` if every compare
//!      finds 0 changed bytes and `RO_EPOCH` is unchanged. Any observed GPU byte
//!      change or `gpu_ro` protection change permanently disables RO skip on it.
//!
//! 3. **Truly shared (`Shared` / `RoProbe`)** — existing bidirectional compare /
//!    relay / `land_card` / `merge_under_writes` path (cacheable/non-WC GPU-written
//!    buffers, `< 64 KiB` readback/exposure/counter buffers, read-`Map`ped buffers,
//!    mixed CPU+GPU writers, giant shared heaps, loose windows):
//!    - Ownership-aware clash resolution when `VICTORY_LAND_TITLE_WINS=1`:
//!      card wins (`mode = 0`, never pushing `notes.kept` back to VRAM over GPU
//!      output) on standalone GPU-written buffers that have no observed CPU writes
//!      after GPU writes (e.g., cacheable skinning/vertex output buffers); title
//!      wins only on truly CPU-owned (`gpu_ro`) or genuinely CPU+GPU shared ranges
//!      (buffers with observed post-GPU CPU writes, `>= 128 MiB` shared heap, or
//!      loose windows).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// Creation / Map hints passed from `resource.rs` into `shadow::Entry` and
/// `Shadow::owner` (zero title hooks, pure D3D12 API metadata).
pub(crate) mod hints {
    /// Created with `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS` (`0x4`).
    pub(crate) const ALLOW_UAV: u8 = 1 << 0;
    /// Created on a committed/placed `READBACK` or `WRITE_BACK` heap (not `Backing::Address`).
    pub(crate) const HEAP_READBACK: u8 = 1 << 1;
    /// `ID3D12Resource::Map` was called with null or non-empty `pReadRange`.
    pub(crate) const CPU_READ_MAP: u8 = 1 << 2;
    /// `ID3D12Resource::Map` (write-only) or `Unmap` (non-empty written range) was called.
    pub(crate) const CPU_WRITE_MAP: u8 = 1 << 3;
}

/// Internal per-buffer ownership state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum CardOwner {
    /// CPU-written, GPU-read: one-way upload of exact dirty ranges only, no land back.
    CpuToGpu = 0,
    /// WC `>= min_bytes` GPU-written buffer observing `GPU_ONLY_PROBE_FRAMES`
    /// distinct frames with 0 interior CPU writes before locking strict `GpuOnly`.
    /// Already skips GPU-to-CPU write-back (`Card::before` / compare / `land_card`).
    GpuOnlyProbe = 1,
    /// Card-only GPU-written buffer: no write-back merge AND no CPU upload over it
    /// after the first upload.
    GpuOnly = 2,
    /// `gpu_ro` buffer that received a shader write declaration: runs `RO_PROBE_WRITES`
    /// full GPU compares to verify 0 GPU-written bytes before promoting to `CpuToGpu`.
    RoProbe = 3,
    /// Truly shared: existing bidirectional compare / relay / `land_card` path.
    Shared = 4,
}

impl CardOwner {
    #[inline]
    pub(crate) fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::CpuToGpu,
            1 => Self::GpuOnlyProbe,
            2 => Self::GpuOnly,
            3 => Self::RoProbe,
            _ => Self::Shared,
        }
    }

    /// Maps the 5 internal states to the 3 diagnostic reporting buckets:
    /// `0 = GpuOnly`, `1 = CpuToGpu`, `2 = Shared`.
    #[inline]
    pub(crate) fn bucket(self) -> usize {
        match self {
            Self::GpuOnly | Self::GpuOnlyProbe => BUCKET_GPU_ONLY,
            Self::CpuToGpu => BUCKET_CPU_TO_GPU,
            Self::Shared | Self::RoProbe => BUCKET_SHARED,
        }
    }
}

pub(crate) const BUCKET_GPU_ONLY: usize = 0;
pub(crate) const BUCKET_CPU_TO_GPU: usize = 1;
pub(crate) const BUCKET_SHARED: usize = 2;

/// Distinct frames with GPU writes and 0 interior CPU writes required to promote
/// `GpuOnlyProbe` -> strict `GpuOnly` (skips `Step::Refresh` + `watch` entirely).
pub(crate) const GPU_ONLY_PROBE_FRAMES: u8 = 2;

/// Clean (0-diff) GPU compares required to promote `RoProbe` -> verified `CpuToGpu`.
pub(crate) const RO_PROBE_WRITES: u8 = 4;

/// Action returned by [`OwnerState::on_gpu_write`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuWriteAction {
    /// Card-only (`GpuOnly` / `GpuOnlyProbe`): skip `defer_gpu_write`; caller
    /// still calls `list.note_batch_write` and marks `written = true`.
    SkipWriteBackCardOnly,
    /// Runtime-verified `gpu_ro` (`CpuToGpu`): skip `defer_gpu_write`.
    SkipWriteBackVerifiedRo,
    /// Existing `Shared` / `RoProbe` path: declare GPU write as before.
    DeclareShared,
}

/// Reason a buffer demoted out of `GpuOnly` / `GpuOnlyProbe` via a CPU write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DemoteReason {
    WriteMap,
    InteriorCpuWrite,
}

/// Whether runtime card ownership classification is active (`VICTORY_CARD_OWNER=1`;
/// off by default). Read once.
#[inline]
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if test::active() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_OWNER").is_some_and(|v| v == "1"))
}

/// Minimum logical buffer size (bytes) eligible for `GpuOnly` classification
/// (`VICTORY_CARD_OWNER_MIN_KB`, default 64 KiB so tiny `< 64 KiB` exposure /
/// occlusion / readback rings always stay `Shared` while 64 KiB..1 MiB skinning
/// and vertex output buffers qualify for `GpuOnly`).
#[inline]
pub(crate) fn min_bytes() -> u64 {
    #[cfg(test)]
    if let Some(m) = test::min_bytes_override() {
        return m;
    }
    static MIN: OnceLock<u64> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_CARD_OWNER_MIN_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(64)
            .saturating_mul(1024)
    })
}

/// Reads switches up front so title threads never touch the environment.
pub(crate) fn warm() {
    let _ = (on(), min_bytes());
}

/// Monotonic epoch bumped whenever `gpu_ro` loses a range (protection changed to
/// writable, freed, or aliased). Forces any verified-RO `CpuToGpu` buffer to
/// re-check `gpu_ro` before skipping shader writes.
static RO_EPOCH: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(crate) fn ro_epoch() -> u64 {
    RO_EPOCH.load(Ordering::Acquire)
}

#[inline]
pub(crate) fn bump_ro_epoch() {
    RO_EPOCH.fetch_add(1, Ordering::AcqRel);
}

// Per-OwnerState bitflags.
const FLAG_CPU_READ_MAP: u8 = 1 << 0;
const FLAG_CPU_WRITE_AFTER_GPU: u8 = 1 << 1;
const FLAG_RO_FAILED: u8 = 1 << 2;
const FLAG_FIRST_UPLOAD_DONE: u8 = 1 << 3;
const FLAG_HEAP_READBACK: u8 = 1 << 4;
const FLAG_ALLOW_UAV: u8 = 1 << 5;
const FLAG_COUNTED: u8 = 1 << 6;
const FLAG_RO_VERIFIED: u8 = 1 << 7;

/// Lock-free per-`Shadow` ownership metadata (32 bytes, zero heap allocations).
pub(crate) struct OwnerState {
    class: AtomicU8,
    flags: AtomicU8,
    probe_writes: AtomicU8,
    ro_clean_compares: AtomicU8,
    probe_last_frame: AtomicU64,
    ro_epoch: AtomicU64,
    size_bytes: AtomicU64,
}

impl OwnerState {
    pub(crate) const fn new() -> Self {
        Self {
            class: AtomicU8::new(CardOwner::Shared as u8),
            flags: AtomicU8::new(0),
            probe_writes: AtomicU8::new(0),
            ro_clean_compares: AtomicU8::new(0),
            probe_last_frame: AtomicU64::new(0),
            ro_epoch: AtomicU64::new(0),
            size_bytes: AtomicU64::new(0),
        }
    }

    #[inline]
    pub(crate) fn class(&self) -> CardOwner {
        CardOwner::from_u8(self.class.load(Ordering::Acquire))
    }

    #[inline]
    pub(crate) fn is_gpu_only(&self) -> bool {
        self.class.load(Ordering::Acquire) == CardOwner::GpuOnly as u8
    }

    #[inline]
    pub(crate) fn is_gpu_only_or_probe(&self) -> bool {
        let c = self.class.load(Ordering::Acquire);
        c == CardOwner::GpuOnly as u8 || c == CardOwner::GpuOnlyProbe as u8
    }

    #[inline]
    pub(crate) fn is_gpu_only_probe(&self) -> bool {
        self.class.load(Ordering::Acquire) == CardOwner::GpuOnlyProbe as u8
    }

    #[inline]
    pub(crate) fn is_ro_probe(&self) -> bool {
        self.class.load(Ordering::Acquire) == CardOwner::RoProbe as u8
    }

    #[inline]
    pub(crate) fn cpu_read_seen(&self) -> bool {
        self.flags.load(Ordering::Acquire) & (FLAG_CPU_READ_MAP | FLAG_HEAP_READBACK) != 0
    }

    #[inline]
    pub(crate) fn cpu_written_after_gpu(&self) -> bool {
        self.flags.load(Ordering::Acquire) & FLAG_CPU_WRITE_AFTER_GPU != 0
    }

    #[inline]
    pub(crate) fn first_upload_done(&self) -> bool {
        self.flags.load(Ordering::Acquire) & FLAG_FIRST_UPLOAD_DONE != 0
    }

    #[inline]
    pub(crate) fn ro_failed(&self) -> bool {
        self.flags.load(Ordering::Acquire) & FLAG_RO_FAILED != 0
    }

    /// Initializes ownership state for a newly created card-backed `Shadow`.
    /// Non-window registered buffers start in `CpuToGpu`; windows start in `Shared`.
    pub(crate) fn init_card(&self, len: u64, window: bool, entry_hints: u8) {
        if !on() {
            return;
        }
        let mut f = FLAG_COUNTED;
        if entry_hints & hints::ALLOW_UAV != 0 {
            f |= FLAG_ALLOW_UAV;
        }
        if entry_hints & hints::HEAP_READBACK != 0 {
            f |= FLAG_HEAP_READBACK;
        }
        if entry_hints & hints::CPU_READ_MAP != 0 {
            f |= FLAG_CPU_READ_MAP;
        }
        let initial = if window { CardOwner::Shared } else { CardOwner::CpuToGpu };
        self.size_bytes.store(len, Ordering::Relaxed);
        self.class.store(initial as u8, Ordering::Release);
        let prev = self.flags.fetch_or(f, Ordering::AcqRel);
        if prev & FLAG_COUNTED == 0 {
            let b = initial.bucket();
            LIVE_COUNT[b].fetch_add(1, Ordering::Relaxed);
            LIVE_BYTES[b].fetch_add(len, Ordering::Relaxed);
        }
    }

    /// Applies late-arriving `Entry` hints (e.g., `Map` calls that raced with
    /// `make_buffer_shadow` under `VICTORY_RESIDENCY_UNLOCK=1`).
    pub(crate) fn apply_hints(&self, entry_hints: u8, gpu_written: bool) {
        if !on() || entry_hints == 0 {
            return;
        }
        let mut f = 0u8;
        if entry_hints & hints::ALLOW_UAV != 0 {
            f |= FLAG_ALLOW_UAV;
        }
        if entry_hints & hints::HEAP_READBACK != 0 {
            f |= FLAG_HEAP_READBACK;
        }
        if f != 0 {
            self.flags.fetch_or(f, Ordering::AcqRel);
        }
        if entry_hints & hints::CPU_READ_MAP != 0 {
            self.note_cpu_read_map();
        }
        if entry_hints & hints::CPU_WRITE_MAP != 0 && gpu_written {
            self.note_cpu_write_after_gpu(DemoteReason::WriteMap);
        }
    }

    /// Removes this buffer from the live census on `Drop for Shadow`.
    pub(crate) fn on_drop(&self) {
        if self.flags.fetch_and(!FLAG_COUNTED, Ordering::AcqRel) & FLAG_COUNTED != 0 {
            let b = self.class().bucket();
            let len = self.size_bytes.load(Ordering::Relaxed);
            LIVE_COUNT[b].fetch_sub(1, Ordering::Relaxed);
            LIVE_BYTES[b].fetch_sub(len, Ordering::Relaxed);
        }
    }

    /// Atomically transitions `class` from `from` to `to`, keeping the live
    /// 3-class census balanced.
    fn transition(&self, from: CardOwner, to: CardOwner) -> bool {
        if self
            .class
            .compare_exchange(from as u8, to as u8, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }
        if self.flags.load(Ordering::Acquire) & FLAG_COUNTED != 0 {
            let old_b = from.bucket();
            let new_b = to.bucket();
            if old_b != new_b {
                let len = self.size_bytes.load(Ordering::Relaxed);
                LIVE_COUNT[old_b].fetch_sub(1, Ordering::Relaxed);
                LIVE_BYTES[old_b].fetch_sub(len, Ordering::Relaxed);
                LIVE_COUNT[new_b].fetch_add(1, Ordering::Relaxed);
                LIVE_BYTES[new_b].fetch_add(len, Ordering::Relaxed);
            }
        }
        true
    }

    /// Forces transition to `Shared` from any non-`Shared` state; returns the
    /// prior state if a transition occurred.
    fn force_shared(&self) -> Option<CardOwner> {
        loop {
            let cur = self.class();
            if cur == CardOwner::Shared {
                return None;
            }
            if self.transition(cur, CardOwner::Shared) {
                return Some(cur);
            }
        }
    }

    /// Notes that at least one initial CPU->VRAM upload completed on this buffer.
    #[inline]
    pub(crate) fn note_first_upload(&self) {
        if self.flags.load(Ordering::Relaxed) & FLAG_FIRST_UPLOAD_DONE == 0 {
            self.flags.fetch_or(FLAG_FIRST_UPLOAD_DONE, Ordering::Release);
        }
    }

    /// Notes a CPU read `ID3D12Resource::Map` on this buffer. Immediately demotes
    /// `GpuOnly` / `GpuOnlyProbe` to `Shared` so GPU writes land back to title RAM.
    pub(crate) fn note_cpu_read_map(&self) {
        self.flags.fetch_or(FLAG_CPU_READ_MAP, Ordering::AcqRel);
        let cur = self.class();
        if matches!(cur, CardOwner::GpuOnly | CardOwner::GpuOnlyProbe) && self.force_shared().is_some() {
            DEMOTED_READ_MAP.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Notes a genuine title CPU write occurring AFTER the GPU has written this
    /// buffer. Demotes `GpuOnly` / `GpuOnlyProbe` to `Shared` so CPU writes are
    /// never dropped, and unlocks `title_wins` on this `Shared` buffer.
    pub(crate) fn note_cpu_write_after_gpu(&self, reason: DemoteReason) {
        self.flags.fetch_or(FLAG_CPU_WRITE_AFTER_GPU, Ordering::AcqRel);
        let cur = self.class();
        if matches!(cur, CardOwner::GpuOnly | CardOwner::GpuOnlyProbe) && self.force_shared().is_some() {
            match reason {
                DemoteReason::WriteMap => DEMOTED_WRITE_MAP.fetch_add(1, Ordering::Relaxed),
                DemoteReason::InteriorCpuWrite => DEMOTED_CPU_WRITE.fetch_add(1, Ordering::Relaxed),
            };
        }
    }

    /// Notes that a GPU compare/merge found actual GPU-written bytes in this
    /// buffer (or `gpu_ro` protection was revoked/aliased). Permanently disables
    /// `RoProbe` / verified-RO skipping on this buffer.
    pub(crate) fn note_ro_dirty(&self) {
        let prev = self.flags.fetch_or(FLAG_RO_FAILED, Ordering::AcqRel);
        if prev & FLAG_RO_VERIFIED != 0 {
            self.flags.fetch_and(!FLAG_RO_VERIFIED, Ordering::AcqRel);
        }
        self.ro_clean_compares.store(0, Ordering::Release);
        let cur = self.class();
        if cur == CardOwner::RoProbe || (cur == CardOwner::CpuToGpu && prev & FLAG_RO_VERIFIED != 0) {
            if self.transition(cur, CardOwner::Shared) {
                DEMOTED_RO_DIRTY.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Called at `Shadow::copy_back_done` for a buffer in `RoProbe` after a
    /// flight's compare/landing completed with 0 observed GPU modifications.
    pub(crate) fn note_ro_clean_compare(&self, still_wholly_ro: bool) {
        if !self.is_ro_probe() {
            return;
        }
        if !still_wholly_ro
            || self.ro_failed()
            || !crate::gpu_ro::owner_ro_intact()
            || self.ro_epoch.load(Ordering::Acquire) != ro_epoch()
        {
            self.note_ro_dirty();
            return;
        }
        let clean = self.ro_clean_compares.fetch_add(1, Ordering::AcqRel).saturating_add(1);
        if clean >= RO_PROBE_WRITES {
            self.flags.fetch_or(FLAG_RO_VERIFIED, Ordering::AcqRel);
            if self.transition(CardOwner::RoProbe, CardOwner::CpuToGpu) {
                PROMOTED_RO_VERIFIED.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Classifies a GPU write declaration (`shader_writes_marked` or
    /// `gpu_writes_marked`) on a non-window card buffer and records traffic stats.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_gpu_write(
        &self,
        is_shader: bool,
        clamped_bytes: u64,
        len: u64,
        is_wc: bool,
        wholly_ro: bool,
        frame: u64,
    ) -> GpuWriteAction {
        let cur = self.class();

        // Fast path: already locked into strict `GpuOnly`.
        if cur == CardOwner::GpuOnly {
            if !self.cpu_read_seen() && !self.cpu_written_after_gpu() {
                note_gpu_write(BUCKET_GPU_ONLY, clamped_bytes);
                return GpuWriteAction::SkipWriteBackCardOnly;
            }
            let _ = self.force_shared();
            note_gpu_write(BUCKET_SHARED, clamped_bytes);
            return GpuWriteAction::DeclareShared;
        }

        // Fast path: probing `GpuOnlyProbe`.
        if cur == CardOwner::GpuOnlyProbe {
            if !self.cpu_read_seen() && !self.cpu_written_after_gpu() {
                // Promote after `GPU_ONLY_PROBE_FRAMES` distinct GPU-write frames
                // once initial upload has completed with 0 interior CPU writes.
                if self.first_upload_done() && frame != 0 {
                    let prev_frame = self.probe_last_frame.load(Ordering::Relaxed);
                    if frame > prev_frame
                        && self
                            .probe_last_frame
                            .compare_exchange(prev_frame, frame, Ordering::AcqRel, Ordering::Relaxed)
                            .is_ok()
                    {
                        let n = self.probe_writes.fetch_add(1, Ordering::AcqRel).saturating_add(1);
                        if n >= GPU_ONLY_PROBE_FRAMES
                            && !self.cpu_read_seen()
                            && !self.cpu_written_after_gpu()
                            && self.transition(CardOwner::GpuOnlyProbe, CardOwner::GpuOnly)
                        {
                            PROMOTED_GPU_ONLY.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                note_gpu_write(BUCKET_GPU_ONLY, clamped_bytes);
                return GpuWriteAction::SkipWriteBackCardOnly;
            }
            let _ = self.force_shared();
            note_gpu_write(BUCKET_SHARED, clamped_bytes);
            return GpuWriteAction::DeclareShared;
        }

        // Verified or candidate `gpu_ro` shader write (never copy destinations).
        if cur == CardOwner::CpuToGpu && is_shader && wholly_ro && !self.ro_failed() && crate::gpu_ro::owner_ro_intact() {
            let epoch = ro_epoch();
            let verified = self.flags.load(Ordering::Acquire) & FLAG_RO_VERIFIED != 0;
            if verified && self.ro_epoch.load(Ordering::Acquire) == epoch {
                note_gpu_write(BUCKET_CPU_TO_GPU, clamped_bytes);
                return GpuWriteAction::SkipWriteBackVerifiedRo;
            }
            // Start (or restart after RO_EPOCH change) runtime verification probe.
            self.flags.fetch_and(!FLAG_RO_VERIFIED, Ordering::AcqRel);
            self.ro_clean_compares.store(0, Ordering::Release);
            self.ro_epoch.store(epoch, Ordering::Release);
            let _ = self.transition(CardOwner::CpuToGpu, CardOwner::RoProbe);
            note_gpu_write(BUCKET_SHARED, clamped_bytes);
            return GpuWriteAction::DeclareShared;
        }

        // First real GPU write on a `CpuToGpu` buffer: decide `GpuOnlyProbe` vs `Shared`.
        if cur == CardOwner::CpuToGpu {
            let eligible_gpu_only =
                is_wc && len >= min_bytes() && !self.cpu_read_seen() && !self.cpu_written_after_gpu();
            if eligible_gpu_only && self.transition(CardOwner::CpuToGpu, CardOwner::GpuOnlyProbe) {
                if frame != 0 {
                    self.probe_last_frame.store(frame, Ordering::Release);
                }
                note_gpu_write(BUCKET_GPU_ONLY, clamped_bytes);
                return GpuWriteAction::SkipWriteBackCardOnly;
            }
            let _ = self.transition(CardOwner::CpuToGpu, CardOwner::Shared);
            note_gpu_write(BUCKET_SHARED, clamped_bytes);
            return GpuWriteAction::DeclareShared;
        }

        // `RoProbe`: if a copy destination (`!is_shader`) writes it or `gpu_ro`
        // is no longer active/intact, abort the RO probe immediately.
        if cur == CardOwner::RoProbe
            && (!is_shader
                || !wholly_ro
                || !crate::gpu_ro::owner_ro_intact()
                || self.ro_epoch.load(Ordering::Acquire) != ro_epoch())
        {
            self.note_ro_dirty();
        }

        note_gpu_write(BUCKET_SHARED, clamped_bytes);
        GpuWriteAction::DeclareShared
    }

    /// Ownership-aware clash policy for `Shared` landings (`land_card`,
    /// `card_merge_relay`, `card_merge`) when `VICTORY_CARD_OWNER=1`:
    /// - GPU-written standalone buffers with no observed post-GPU CPU writes
    ///   (e.g., cacheable skinning / vertex output buffers): **card wins**
    ///   (`false`), preventing stale title bytes from overwriting GPU output.
    /// - Truly CPU-owned (`gpu_ro`) or genuinely CPU+GPU shared ranges (post-GPU
    ///   CPU writes observed, `>= 128 MiB` graphics heap, or loose windows):
    ///   **title wins** (`true`).
    #[inline]
    pub(crate) fn title_wins_for_shared(&self, is_window: bool, len: u64, in_gpu_ro: bool) -> bool {
        let allow = in_gpu_ro
            || is_window
            || len >= crate::land_clash::HEAP_VIEW_BYTES
            || self.cpu_written_after_gpu();
        if allow {
            LAND_TITLE_WINS.fetch_add(1, Ordering::Relaxed);
        } else {
            LAND_CARD_WINS.fetch_add(1, Ordering::Relaxed);
        }
        allow
    }
}

// ----- Diagnostic Counters -----

/// Live card buffers and their logical bytes per bucket: `[GpuOnly, CpuToGpu, Shared]`.
static LIVE_COUNT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static LIVE_BYTES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Per-period CPU->VRAM upload traffic per bucket: bytes and ops.
static UP_BYTES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static UP_OPS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Per-period CPU refresh bytes & ops skipped because the buffer is strict `GpuOnly`
/// (either at `Shadow::refresh` before pushing `Step::Refresh`, or inside `Shadow::update`).
static GPU_ONLY_SKIP_REFRESH_BYTES: AtomicU64 = AtomicU64::new(0);
static GPU_ONLY_SKIP_REFRESH_OPS: AtomicU64 = AtomicU64::new(0);
static GPU_ONLY_SKIP_UP_BYTES: AtomicU64 = AtomicU64::new(0);
static GPU_ONLY_SKIP_UP_OPS: AtomicU64 = AtomicU64::new(0);

/// Per-period measured CPU time (ns) spent on active (non-skipped) card buffer
/// refreshes/watch/uploads and landings, used to calibrate CPU ms saved per frame.
static ACTIVE_UP_NS: AtomicU64 = AtomicU64::new(0);
static ACTIVE_UP_CALLS: AtomicU64 = AtomicU64::new(0);
static ACTIVE_LAND_NS: AtomicU64 = AtomicU64::new(0);
static ACTIVE_LAND_BYTES: AtomicU64 = AtomicU64::new(0);

/// Per-period GPU-write traffic per bucket: bytes and ops.
static GW_BYTES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static GW_OPS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Per-period `Shared` landing clash policy decisions (when `VICTORY_LAND_TITLE_WINS=1`).
static LAND_CARD_WINS: AtomicU64 = AtomicU64::new(0);
static LAND_TITLE_WINS: AtomicU64 = AtomicU64::new(0);

/// Cumulative promotion / demotion counters since start.
static PROMOTED_GPU_ONLY: AtomicU64 = AtomicU64::new(0);
static PROMOTED_RO_VERIFIED: AtomicU64 = AtomicU64::new(0);
static DEMOTED_READ_MAP: AtomicU64 = AtomicU64::new(0);
static DEMOTED_WRITE_MAP: AtomicU64 = AtomicU64::new(0);
static DEMOTED_CPU_WRITE: AtomicU64 = AtomicU64::new(0);
static DEMOTED_RO_DIRTY: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn note_upload(bucket: usize, bytes: u64) {
    if bytes != 0 && bucket < 3 {
        UP_BYTES[bucket].fetch_add(bytes, Ordering::Relaxed);
        UP_OPS[bucket].fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn note_skip_refresh(bytes: u64) {
    GPU_ONLY_SKIP_REFRESH_BYTES.fetch_add(bytes, Ordering::Relaxed);
    GPU_ONLY_SKIP_REFRESH_OPS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_skip_upload(bytes: u64) {
    if bytes != 0 {
        GPU_ONLY_SKIP_UP_BYTES.fetch_add(bytes, Ordering::Relaxed);
        GPU_ONLY_SKIP_UP_OPS.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn note_active_upload_ns(ns: u64) {
    ACTIVE_UP_NS.fetch_add(ns, Ordering::Relaxed);
    ACTIVE_UP_CALLS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_active_land_ns(ns: u64, bytes: u64) {
    ACTIVE_LAND_NS.fetch_add(ns, Ordering::Relaxed);
    ACTIVE_LAND_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_gpu_write(bucket: usize, bytes: u64) {
    if bytes != 0 && bucket < 3 {
        GW_BYTES[bucket].fetch_add(bytes, Ordering::Relaxed);
        GW_OPS[bucket].fetch_add(1, Ordering::Relaxed);
    }
}

/// Snapshot of traffic shares for reporting and tests.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TrafficShare {
    pub(crate) gpu_only_bytes: u64,
    pub(crate) cpu_to_gpu_bytes: u64,
    pub(crate) shared_bytes: u64,
    pub(crate) skipped_bytes: u64,
}

impl TrafficShare {
    pub(crate) fn pcts(&self) -> (f64, f64, f64) {
        let total = self.gpu_only_bytes + self.cpu_to_gpu_bytes + self.shared_bytes;
        if total == 0 {
            return (0.0, 0.0, 0.0);
        }
        let inv = 100.0 / total as f64;
        (
            self.gpu_only_bytes as f64 * inv,
            self.cpu_to_gpu_bytes as f64 * inv,
            self.shared_bytes as f64 * inv,
        )
    }

    pub(crate) fn skipped_pct(&self) -> f64 {
        let total = self.gpu_only_bytes + self.cpu_to_gpu_bytes + self.shared_bytes;
        if total == 0 {
            return 0.0;
        }
        (self.skipped_bytes as f64 * 100.0 / total as f64).min(100.0)
    }
}

/// Estimates CPU milliseconds saved per frame from skipped refresh/watch ops and
/// skipped write-back declarations, calibrated directly from the same period's
/// measured `active_up_ns` and `active_land_ns`.
pub(crate) fn estimate_cpu_saved_ms(
    frames: f64,
    skipped_refresh_ops: u64,
    active_up_ops: u64,
    active_up_ns: u64,
    skipped_gw_bytes: u64,
    shared_gw_bytes: u64,
    active_land_ns: u64,
) -> (f64, f64) {
    let frames = frames.max(1.0);
    let up_ns_per_op = if active_up_ops > 0 {
        active_up_ns as f64 / active_up_ops as f64
    } else {
        0.0
    };
    let refresh_saved_ms = (skipped_refresh_ops as f64 * up_ns_per_op) / frames / 1e6;
    let land_ns_per_decl_byte = if shared_gw_bytes > 0 {
        active_land_ns as f64 / shared_gw_bytes as f64
    } else {
        0.0
    };
    let land_saved_ms = (skipped_gw_bytes as f64 * land_ns_per_decl_byte) / frames / 1e6;
    (refresh_saved_ms, land_saved_ms)
}

/// Periodic diagnostic summary line reporting live buffer counts, the share of
/// card traffic skipped per ownership class, and calibrated CPU ms saved/frame.
/// Called alongside `mirror_line()`.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let frames = frames.max(1.0);
    let live_n = [
        LIVE_COUNT[BUCKET_GPU_ONLY].load(Ordering::Relaxed),
        LIVE_COUNT[BUCKET_CPU_TO_GPU].load(Ordering::Relaxed),
        LIVE_COUNT[BUCKET_SHARED].load(Ordering::Relaxed),
    ];
    let live_mb = [
        LIVE_BYTES[BUCKET_GPU_ONLY].load(Ordering::Relaxed) as f64 / (1u64 << 20) as f64,
        LIVE_BYTES[BUCKET_CPU_TO_GPU].load(Ordering::Relaxed) as f64 / (1u64 << 20) as f64,
        LIVE_BYTES[BUCKET_SHARED].load(Ordering::Relaxed) as f64 / (1u64 << 20) as f64,
    ];
    let up = [
        UP_BYTES[BUCKET_GPU_ONLY].swap(0, Ordering::Relaxed),
        UP_BYTES[BUCKET_CPU_TO_GPU].swap(0, Ordering::Relaxed),
        UP_BYTES[BUCKET_SHARED].swap(0, Ordering::Relaxed),
    ];
    let _up_ops = [
        UP_OPS[BUCKET_GPU_ONLY].swap(0, Ordering::Relaxed),
        UP_OPS[BUCKET_CPU_TO_GPU].swap(0, Ordering::Relaxed),
        UP_OPS[BUCKET_SHARED].swap(0, Ordering::Relaxed),
    ];
    let skip_ref_bytes = GPU_ONLY_SKIP_REFRESH_BYTES.swap(0, Ordering::Relaxed);
    let skip_ref_ops = GPU_ONLY_SKIP_REFRESH_OPS.swap(0, Ordering::Relaxed);
    let skip_up_bytes = GPU_ONLY_SKIP_UP_BYTES.swap(0, Ordering::Relaxed);
    let skip_up_ops = GPU_ONLY_SKIP_UP_OPS.swap(0, Ordering::Relaxed);
    let active_up_ns = ACTIVE_UP_NS.swap(0, Ordering::Relaxed);
    let active_up_calls = ACTIVE_UP_CALLS.swap(0, Ordering::Relaxed);
    let active_land_ns = ACTIVE_LAND_NS.swap(0, Ordering::Relaxed);
    let active_land_bytes = ACTIVE_LAND_BYTES.swap(0, Ordering::Relaxed);
    let gw = [
        GW_BYTES[BUCKET_GPU_ONLY].swap(0, Ordering::Relaxed),
        GW_BYTES[BUCKET_CPU_TO_GPU].swap(0, Ordering::Relaxed),
        GW_BYTES[BUCKET_SHARED].swap(0, Ordering::Relaxed),
    ];
    let _gw_ops = [
        GW_OPS[BUCKET_GPU_ONLY].swap(0, Ordering::Relaxed),
        GW_OPS[BUCKET_CPU_TO_GPU].swap(0, Ordering::Relaxed),
        GW_OPS[BUCKET_SHARED].swap(0, Ordering::Relaxed),
    ];
    let land_card = LAND_CARD_WINS.swap(0, Ordering::Relaxed);
    let land_title = LAND_TITLE_WINS.swap(0, Ordering::Relaxed);

    let total_skip_refresh_bytes = skip_ref_bytes.saturating_add(skip_up_bytes);
    let total_skip_refresh_ops = skip_ref_ops.saturating_add(skip_up_ops);
    let skipped_gw_bytes = gw[BUCKET_GPU_ONLY].saturating_add(gw[BUCKET_CPU_TO_GPU]);
    let skipped_bytes = total_skip_refresh_bytes.saturating_add(skipped_gw_bytes);

    let share = TrafficShare {
        gpu_only_bytes: up[BUCKET_GPU_ONLY] + total_skip_refresh_bytes + gw[BUCKET_GPU_ONLY],
        cpu_to_gpu_bytes: up[BUCKET_CPU_TO_GPU] + gw[BUCKET_CPU_TO_GPU],
        shared_bytes: up[BUCKET_SHARED] + gw[BUCKET_SHARED],
        skipped_bytes,
    };
    let (p_gpu, p_cpu, p_shared) = share.pcts();
    let p_skipped = share.skipped_pct();
    let (ref_saved_ms, land_saved_ms) = estimate_cpu_saved_ms(
        frames,
        total_skip_refresh_ops,
        active_up_calls,
        active_up_ns,
        skipped_gw_bytes,
        gw[BUCKET_SHARED],
        active_land_ns,
    );
    let total_saved_ms = ref_saved_ms + land_saved_ms;
    let mb_f = |b: u64| b as f64 / frames / 1e6;

    tracing::info!(
        "card ownership (VICTORY_CARD_OWNER=1, min={} KiB): live bufs gpu_only={} ({:.1} MB) cpu_to_gpu={} ({:.1} MB) \
         shared={} ({:.1} MB); skipped share {:.1}% ({:.1} MB/f, {:.0} refresh+watch ops/f); \
         traffic (MB/f): gpu_only={:.1} ({:.1}%, skip_ref={:.1}, init_up={:.1}, gpu_w={:.1}) \
         | cpu_to_gpu={:.1} ({:.1}%, up={:.1}, ro_skip={:.1}) | shared={:.1} ({:.1}%, up={:.1}, gpu_w={:.1}); \
         CPU ms/f: est_saved={:.2} ms (refresh_watch={:.2} + land={:.2}), measured_active up={:.2} ms ({:.0} ops) \
         land={:.2} ms ({:.1} MB); shared land policy: card_wins={} title_wins={}; \
         since start: promoted gpu_only={} ro_verified={}, demoted read_map={} write_map={} cpu_write={} ro_dirty={}",
        min_bytes() >> 10,
        live_n[0],
        live_mb[0],
        live_n[1],
        live_mb[1],
        live_n[2],
        live_mb[2],
        p_skipped,
        mb_f(skipped_bytes),
        total_skip_refresh_ops as f64 / frames,
        mb_f(share.gpu_only_bytes),
        p_gpu,
        mb_f(total_skip_refresh_bytes),
        mb_f(up[BUCKET_GPU_ONLY]),
        mb_f(gw[BUCKET_GPU_ONLY]),
        mb_f(share.cpu_to_gpu_bytes),
        p_cpu,
        mb_f(up[BUCKET_CPU_TO_GPU]),
        mb_f(gw[BUCKET_CPU_TO_GPU]),
        mb_f(share.shared_bytes),
        p_shared,
        mb_f(up[BUCKET_SHARED]),
        mb_f(gw[BUCKET_SHARED]),
        total_saved_ms,
        ref_saved_ms,
        land_saved_ms,
        active_up_ns as f64 / frames / 1e6,
        active_up_calls as f64 / frames,
        active_land_ns as f64 / frames / 1e6,
        mb_f(active_land_bytes),
        land_card,
        land_title,
        PROMOTED_GPU_ONLY.load(Ordering::Relaxed),
        PROMOTED_RO_VERIFIED.load(Ordering::Relaxed),
        DEMOTED_READ_MAP.load(Ordering::Relaxed),
        DEMOTED_WRITE_MAP.load(Ordering::Relaxed),
        DEMOTED_CPU_WRITE.load(Ordering::Relaxed),
        DEMOTED_RO_DIRTY.load(Ordering::Relaxed),
    );
}

#[cfg(test)]
pub(crate) mod test {
    use std::cell::Cell;

    thread_local! {
        static ON: Cell<bool> = const { Cell::new(false) };
        static MIN_OVERRIDE: Cell<Option<u64>> = const { Cell::new(None) };
    }

    pub(crate) fn active() -> bool {
        ON.with(Cell::get)
    }

    pub(crate) fn min_bytes_override() -> Option<u64> {
        MIN_OVERRIDE.with(Cell::get)
    }

    pub(crate) struct Guard {
        prev_on: bool,
        prev_min: Option<u64>,
    }

    impl Guard {
        #[allow(dead_code)]
        pub(crate) fn enable() -> Self {
            Self::enable_with_min(None)
        }

        pub(crate) fn enable_with_min(min_bytes: Option<u64>) -> Self {
            let prev_on = ON.with(|c| c.replace(true));
            let prev_min = MIN_OVERRIDE.with(|c| c.replace(min_bytes));
            Self { prev_on, prev_min }
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            ON.with(|c| c.set(self.prev_on));
            MIN_OVERRIDE.with(|c| c.set(self.prev_min));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_off_when_unset() {
        // Without `test::Guard` and without env var set, `on()` must be false.
        if std::env::var_os("VICTORY_CARD_OWNER").is_none() {
            assert!(!on());
        }
    }

    #[test]
    fn wc_skinning_buffer_promotes_to_gpu_only_after_probe() {
        let _g = test::Guard::enable_with_min(Some(64 << 10));
        let st = OwnerState::new();
        st.init_card(256 << 10, false, hints::ALLOW_UAV);
        assert_eq!(st.class(), CardOwner::CpuToGpu);

        // First GPU write moves to GpuOnlyProbe (already skips write-back!).
        assert_eq!(
            st.on_gpu_write(true, 256 << 10, 256 << 10, true, false, 1),
            GpuWriteAction::SkipWriteBackCardOnly
        );
        assert_eq!(st.class(), CardOwner::GpuOnlyProbe);

        // First upload completes.
        st.note_first_upload();

        // Across GPU_ONLY_PROBE_FRAMES distinct frames with 0 CPU writes, promotes to GpuOnly.
        for f in 2..=(1 + u64::from(GPU_ONLY_PROBE_FRAMES)) {
            assert_eq!(
                st.on_gpu_write(true, 256 << 10, 256 << 10, true, false, f),
                GpuWriteAction::SkipWriteBackCardOnly
            );
        }
        assert_eq!(st.class(), CardOwner::GpuOnly);
        assert!(st.is_gpu_only());
        st.on_drop();
    }

    #[test]
    fn tiny_wc_readback_buffer_stays_shared() {
        let _g = test::Guard::enable_with_min(Some(64 << 10));
        let st = OwnerState::new();
        // 8 KiB exposure / readback buffer (< 64 KiB min) must NEVER skip write-back.
        st.init_card(8 << 10, false, hints::ALLOW_UAV);
        assert_eq!(
            st.on_gpu_write(true, 8 << 10, 8 << 10, true, false, 1),
            GpuWriteAction::DeclareShared
        );
        assert_eq!(st.class(), CardOwner::Shared);
        st.on_drop();
    }

    #[test]
    fn read_map_or_cpu_write_demotes_gpu_only_to_shared() {
        let _g = test::Guard::enable_with_min(Some(64 << 10));
        // 1. Read Map demotes immediately.
        let st1 = OwnerState::new();
        st1.init_card(128 << 10, false, hints::ALLOW_UAV);
        st1.on_gpu_write(true, 128 << 10, 128 << 10, true, false, 1);
        assert_eq!(st1.class(), CardOwner::GpuOnlyProbe);
        st1.note_cpu_read_map();
        assert_eq!(st1.class(), CardOwner::Shared);
        assert_eq!(
            st1.on_gpu_write(true, 128 << 10, 128 << 10, true, false, 2),
            GpuWriteAction::DeclareShared
        );
        st1.on_drop();

        // 2. Interior CPU write after GPU write (e.g. RT instance ring) demotes to Shared.
        let st2 = OwnerState::new();
        st2.init_card(128 << 10, false, hints::ALLOW_UAV);
        st2.on_gpu_write(true, 128 << 10, 128 << 10, true, false, 1);
        st2.note_first_upload();
        st2.note_cpu_write_after_gpu(DemoteReason::InteriorCpuWrite);
        assert_eq!(st2.class(), CardOwner::Shared);
        assert!(st2.cpu_written_after_gpu());
        st2.on_drop();
    }

    #[test]
    fn ro_probe_verifies_four_clean_compares_and_invalidates_on_epoch_or_dirty() {
        let _g = test::Guard::enable_with_min(Some(64 << 10));
        let _plan = crate::gpu_ro::test::plan();
        let st = OwnerState::new();
        st.init_card(128 << 10, false, 0);

        // First shader write on a gpu_ro buffer MUST NOT clip blindly: enters RoProbe.
        assert_eq!(
            st.on_gpu_write(true, 128 << 10, 128 << 10, false, true, 1),
            GpuWriteAction::DeclareShared
        );
        assert_eq!(st.class(), CardOwner::RoProbe);

        for _ in 0..(RO_PROBE_WRITES - 1) {
            st.note_ro_clean_compare(true);
            assert_eq!(st.class(), CardOwner::RoProbe);
        }
        st.note_ro_clean_compare(true);
        assert_eq!(st.class(), CardOwner::CpuToGpu);

        // Now verified: skips write-back while RO_EPOCH matches.
        assert_eq!(
            st.on_gpu_write(true, 128 << 10, 128 << 10, false, true, 5),
            GpuWriteAction::SkipWriteBackVerifiedRo
        );

        // If gpu_ro changes (protection revoked / aliased), RO_EPOCH bumps -> re-probes!
        bump_ro_epoch();
        assert_eq!(
            st.on_gpu_write(true, 128 << 10, 128 << 10, false, true, 6),
            GpuWriteAction::DeclareShared
        );
        assert_eq!(st.class(), CardOwner::RoProbe);

        // If a shader actually modifies a byte, permanently demotes to Shared (never re-probes).
        st.note_ro_dirty();
        assert_eq!(st.class(), CardOwner::Shared);
        assert!(st.ro_failed());
        assert_eq!(
            st.on_gpu_write(true, 128 << 10, 128 << 10, false, true, 7),
            GpuWriteAction::DeclareShared
        );
        st.on_drop();
    }

    #[test]
    fn shared_title_wins_policy_protects_non_wc_skinning_buffers() {
        let _g = test::Guard::enable_with_min(Some(64 << 10));
        let st = OwnerState::new();
        // Standalone non-WC 256 KiB skinning buffer: stays Shared (for safe CPU readbacks
        // if any), but has 0 post-GPU CPU writes -> CARD WINS (never overwrites GPU output).
        st.init_card(256 << 10, false, hints::ALLOW_UAV);
        st.on_gpu_write(true, 256 << 10, 256 << 10, false, false, 1);
        assert_eq!(st.class(), CardOwner::Shared);
        assert!(!st.title_wins_for_shared(false, 256 << 10, false));

        // Same buffer, range inside CPU-owned gpu_ro -> title wins.
        assert!(st.title_wins_for_shared(false, 256 << 10, true));

        // Giant 174 MiB shared graphics heap -> title wins.
        assert!(st.title_wins_for_shared(false, 174 << 20, false));

        // Loose window -> title wins.
        assert!(st.title_wins_for_shared(true, 1 << 20, false));

        // Once genuine post-GPU CPU write is observed -> title wins.
        st.note_cpu_write_after_gpu(DemoteReason::InteriorCpuWrite);
        assert!(st.title_wins_for_shared(false, 256 << 10, false));
        st.on_drop();
    }

    #[test]
    fn traffic_share_percentages_sum_to_100() {
        let s = TrafficShare {
            gpu_only_bytes: 500,
            cpu_to_gpu_bytes: 300,
            shared_bytes: 200,
            skipped_bytes: 550,
        };
        let (g, c, sh) = s.pcts();
        assert!((g - 50.0).abs() < 1e-6);
        assert!((c - 30.0).abs() < 1e-6);
        assert!((sh - 20.0).abs() < 1e-6);
        assert!((s.skipped_pct() - 55.0).abs() < 1e-6);
        assert_eq!(TrafficShare::default().pcts(), (0.0, 0.0, 0.0));
        assert_eq!(TrafficShare::default().skipped_pct(), 0.0);

        let (ref_ms, land_ms) = estimate_cpu_saved_ms(10.0, 1000, 500, 5_000_000, 100 << 20, 50 << 20, 10_000_000);
        // 1000 skipped ops * (5ms/500 ops) / 10 frames = 1.0 ms/f;
        // 100 MiB skipped * (10ms/50 MiB) / 10 frames = 2.0 ms/f.
        assert!((ref_ms - 1.0).abs() < 1e-6);
        assert!((land_ms - 2.0).abs() < 1e-6);
    }
}
