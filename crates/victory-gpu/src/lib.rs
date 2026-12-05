//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
mod ahead;
mod ambient;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
mod card_owner;
#[cfg(windows)]
mod compose;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(windows)]
mod cpu_counts;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
#[cfg(windows)]
mod flicker_diag;
#[cfg(windows)]
mod cores;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
#[cfg(windows)]
mod external;
pub mod fence;
pub mod frame;
pub mod foxhound;
pub mod mapper;
/// The window in front and its program, named for lines (`VICTORY_FOCUS_REAL`).
#[cfg(windows)]
pub mod front;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
mod gpu_ro;
#[cfg(windows)]
mod gpudetile;
#[cfg(windows)]
mod heap_marks;
#[cfg(windows)]
mod host;
#[cfg(windows)]
pub mod hwrt;
/// The F1 settings menu is shown (`host/menu.rs`): the title gets no keyboard meanwhile
/// (read by the input module).
pub static SETTINGS_MENU_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Counts the times F1's KEY BINDINGS wrote the mouse and keyboard bindings file: the input
/// module reads the file again when it changes.
pub static MNK_BINDINGS_CHANGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Optional hook called just before the F1 settings menu terminates the process for a restart
/// (registered by input to stop pad rumble and release DualSense adaptive triggers).
static ON_MENU_EXIT: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

pub fn set_on_menu_exit(hook: fn()) {
    let _ = ON_MENU_EXIT.set(hook);
}

#[cfg(windows)]
pub(crate) fn run_on_menu_exit() {
    if let Some(hook) = ON_MENU_EXIT.get() {
        hook();
    }
}
/// Low-latency input path (`VICTORY_INPUT_FAST=1`, off by default):
/// decouples raw mouse/keyboard `WM_INPUT` onto a dedicated message-only thread,
/// refreshes FOXHOUND/MAPPER readings on `GetCurrentReading` (with 4 ms background
/// pad polling), and trims default mouse smoothing/return tails without changing FPS.
pub fn fast_input() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INPUT_FAST").is_some_and(|v| v == "1"))
}
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod port;
#[cfg(windows)]
mod land;
mod land_clash;
pub mod list;
#[cfg(windows)]
mod mirror;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod picked;
#[cfg(windows)]
pub(crate) mod pm4_fast;
#[cfg(windows)]
mod pool;
#[cfg(windows)]
mod reflect_fast;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
#[cfg(windows)]
mod residency;
pub mod resource;
pub mod save_share;
pub mod root;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod refresh_split;
#[cfg(windows)]
mod root_args;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
mod sampled;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
pub mod shader_key;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod tiles;
pub mod signature;
#[cfg(windows)]
pub mod streamline;
mod switch;
#[cfg(all(windows, any(feature = "diagnostics", feature = "ab")))]
mod ab;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texture;
mod frame_trace;
pub mod timeline;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod write_marks;
#[cfg(windows)]
mod wswatch;
#[cfg(windows)]
mod texback;

#[cfg(windows)]
pub use host::adapter;
#[cfg(windows)]
pub use host::{MenuPadButton, push_menu_pad_button};
#[cfg(windows)]
pub use host::on_failure;
/// Drops spare D3D12 upload scratch buffers to reclaim Windows committed memory.
/// Returns the bytes freed; call before retrying a failed `VirtualAlloc(MEM_COMMIT)`.
#[cfg(windows)]
pub use host::trim_spare_chunks_all as trim_spare_chunks;
#[cfg(windows)]
pub use host::stall::watcher as card_stall_watcher;
/// Registers what the streaming module says of its requests in flight, for
/// the last-submissions file (`VICTORY_LAST_FILE=1`, `host/last_file.rs`).
#[cfg(windows)]
pub use host::last_file::streaming as last_file_streaming;
pub use host::log_defrag_counters;
/// Reserves the address space for memory shaders read by address; call it
/// first thing, before the process's other allocations can fill [4 GiB, 2^37).
#[cfg(windows)]
pub use upload::reserve_space as reserve_upload_space;

/// Whether `switch` is on now, if it is one of those `VICTORY_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}

/// For a run of the title, not for the tools: the process on the cores with the larger
/// last-level cache, where a processor has them on one half (`VICTORY_CACHE_CORES`).
#[cfg(windows)]
pub fn place_process() {
    cores::place_process();
}

/// For a thread of another crate below the frame's in priority (DirectStorage's): on the
/// half the process was not placed on ([`place_process`]) or on Intel E-cores
/// (`VICTORY_SLOW_CORES_BG=1`); nothing where neither applies.
#[cfg(windows)]
pub fn keep_off_the_frames_cores(what: &str) {
    cores::keep_off_the_frames_cores(what);
}

/// For a frame-critical thread of another crate (e.g. `xmem` mapping workers): softly
/// prefers performance cores on Intel hybrid CPUs under `VICTORY_FAST_CORES_CRIT=1`;
/// no-op when unset.
#[cfg(windows)]
pub fn keep_critical_on_fast_cores(what: &str) {
    if !host::affinity::prefer_p_cores(what) {
        cores::keep_critical_on_fast_cores(what);
    }
}

/// How `victory-hle` handles the title's `SetThreadGroupAffinity` masks under
/// `VICTORY_HYBRID_PCORE=1`.
#[cfg(windows)]
pub use host::affinity::TitleAffinityMode;

/// Whether `VICTORY_HYBRID_PCORE=1` opt-in hybrid P-core / E-core affinity mode
/// is enabled (strictly false when unset).
#[cfg(windows)]
pub fn hybrid_pcore_enabled() -> bool {
    host::affinity::hybrid_pcore_enabled()
}

/// Effective title-affinity mode when `VICTORY_HYBRID_PCORE=1` is active.
#[cfg(windows)]
pub fn hybrid_title_affinity_mode() -> TitleAffinityMode {
    host::affinity::title_affinity_mode()
}

/// Remaps an Xbox title processor mask onto physical P-cores and compute-tile
/// E-cores on hybrid CPUs when `VICTORY_HYBRID_PCORE=1`; strict identity when
/// unset or on homogeneous desktop CPUs.
#[cfg(windows)]
pub fn remap_title_affinity_mask(mask: usize) -> usize {
    host::affinity::remap_title_affinity_mask(mask)
}

/// The logical processors [`keep_off_the_frames_cores`] leaves a thread on.
pub fn off_the_frames_cores() -> usize {
    #[cfg(windows)]
    {
        cores::off_the_frames_cores()
    }
    #[cfg(not(windows))]
    {
        std::thread::available_parallelism().map_or(4, |n| n.get())
    }
}

/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}

/// Frames the title has presented, the number frame generation's log lines
/// carry, for logs.
pub fn frames_presented() -> u64 {
    queue::frame_count()
}
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_section_gone, title_memory_view};
#[cfg(windows)]
pub use gpu_ro::{noting as gpu_ro_noting, title_memory_gpu_readonly, title_memory_gpu_writable, warm as gpu_ro_warm};
#[cfg(windows)]
pub use shadow::title_memory_write_combined;
#[cfg(windows)]
pub use watch::{
    SoftViews, kernel_writing, soft_view_guards, stream_written as stream_memory_written,
    title_memory_allocated, title_memory_freed, title_memory_freed_gathered, title_memory_made_real,
    title_memory_notes_gathered, title_memory_reading, title_memory_remapped, title_memory_remapping,
    title_memory_splitting, title_memory_unmapping, title_memory_written, title_placeholder_reserved,
    use_lazy_views, use_soft_views,
    writing as kernel_will_write,
};
